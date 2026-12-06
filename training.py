"""MiniCPM-assisted training for the Xiaomi OCR recognizer on scanned form fields."""
import hashlib
import io
import json
import random
import shutil
from pathlib import Path

import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein
from transformers import AutoModelForImageTextToText, AutoProcessor

from mirage_ocr import PROMPTS, prepare_image, raw_prompt

BASE = "Lucasgitguy-co/Xiaomi-OCR-0-Mirage"
BASE_REV = "b8cca5412d8e1359cefe8e635898aeef05bec88a"
TEACHER = "openbmb/MiniCPM-OCR-1.0"
TEACHER_REV = "883ca368d17335b9ce5aa6fef4d000ef0684fcaa"
DATA = "nielsr/funsd"
DATA_REV = "7e7eeeedd84ce86540eb83cbbf7c75a3fcc7c7a5"
SEED = 7231


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    pending.replace(path)


def fields(row):
    # The source encodes entities as B/I pairs 1/2, 3/4, 5/6. O tokens stand alone.
    groups = []
    previous = None
    for word, box, tag in zip(row["words"], row["bboxes"], row["ner_tags"], strict=True):
        if tag not in (2, 4, 6) or previous not in (tag - 1, tag):
            groups.append([])
        groups[-1].append((word, box))
        previous = tag
    page = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    for pos, group in enumerate(groups):
        words, boxes = zip(*group)
        label = " ".join(" ".join(words).split())
        left, top, right, bottom = zip(*boxes)
        x0 = max(0, int(min(left) * page.width / 1000) - 2)
        y0 = max(0, int(min(top) * page.height / 1000) - 2)
        x1 = min(page.width, round(max(right) * page.width / 1000) + 2)
        y1 = min(page.height, round(max(bottom) * page.height / 1000) + 2)
        if 2 <= len(label) <= 120 and x1 > x0 and y1 > y0:
            yield pos, label, page.crop((x0, y0, x1, y1))


def examples(split, per_page):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    source = hf_hub_download(DATA, f"data/{split}-00000-of-00001.parquet",
                             repo_type="dataset", revision=DATA_REV)
    rows = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        page_id = f"{split}/{row['id']}"
        candidates = list(fields(row))
        random.Random(f"{SEED}/{page_id}").shuffle(candidates)
        for pos, label, image in candidates[:per_page]:
            rows.append((f"{page_id}/{pos}", label, image))
    if not rows:
        raise ValueError(f"No usable crops in {split}")
    return rows


def student_inputs(processor, image, target=None):
    prompt = raw_prompt(PROMPTS["text"])
    image = prepare_image(image)
    batch = processor(text=[prompt], images=[image], return_tensors="pt")
    if target is None:
        return batch
    # Append tokens directly so a BPE boundary cannot change the final prompt token.
    suffix = processor.tokenizer.encode(target, add_special_tokens=False)
    suffix.append(processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    answer = torch.tensor([suffix])
    prefix = batch["input_ids"]
    batch["labels"] = torch.cat([torch.full_like(prefix, -100), answer], dim=1)
    batch["input_ids"] = torch.cat([prefix, answer], dim=1)
    batch["attention_mask"] = torch.cat([batch["attention_mask"], torch.ones_like(answer)], dim=1)
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"] = torch.cat([batch["mm_token_type_ids"], torch.zeros_like(answer)], dim=1)
    return batch


@torch.inference_mode()
def recognize(model, processor, batch):
    batch = batch.to(model.device)
    generated = model.generate(**batch, do_sample=False, max_new_tokens=160, repetition_penalty=1.0)
    return processor.decode(generated[0, batch.input_ids.shape[1]:], skip_special_tokens=True).strip()


def load_model(repo, rev=None, device="cuda"):
    model = AutoModelForImageTextToText.from_pretrained(repo, revision=rev, dtype=torch.bfloat16)
    return model.to(device).eval(), AutoProcessor.from_pretrained(repo, revision=rev)


def teacher_labels(rows, root, commit):
    path = root / "teacher.json"
    labels = json.loads(path.read_text()) if path.exists() else {}
    missing = [row for row in rows if row[0] not in labels]
    if not missing:
        if not any(item["teacher"] for item in labels.values()):
            raise RuntimeError("Cached MiniCPM results contain no transcriptions")
        return labels
    model, proc = load_model(TEACHER, TEACHER_REV)
    message = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "Text Recognition:"}]}]
    prompt = proc.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    for count, (key, reference, image) in enumerate(missing, 1):
        prediction = recognize(model, proc, proc(text=[prompt], images=[image], return_tensors="pt"))
        # Keep teacher line breaks only when every non-whitespace character matches the annotation.
        agrees = "".join(prediction.split()) == "".join(reference.split())
        labels[key] = {"teacher": prediction, "target": prediction if agrees else reference, "agrees": agrees}
        if count % 64 == 0 or count == len(missing):
            write_json(path, labels)
            commit()
            print(f"MiniCPM transcribed {len(labels)}/{len(rows)} fields", flush=True)
    if not any(item["teacher"] for item in labels.values()):
        raise RuntimeError("MiniCPM returned empty text for every crop")
    return labels


def add_adapter(model):
    from peft import LoraConfig, get_peft_model

    projections = ["q_proj", "v_proj", "o_proj", "down_proj"]
    targets = [name for name, _ in model.named_modules()
               if ".language_model.layers." in name and name.split(".")[-1] in projections]
    if not targets:
        raise RuntimeError("Could not locate Xiaomi language-model projections")
    return get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=targets, lora_dropout=0.0))


def fit(model, processor, rows, labels, root, commit):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    model = add_adapter(model).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=4e-5)
    # Revisit gold-labelled examples on which the teacher made a character error once.
    order = rows + [row for row in rows if not labels[row[0]]["agrees"]]
    random.Random(SEED).shuffle(order)
    start = 0
    checkpoint = root / "progress.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["next"]
    for first in range(start, len(order), 8):
        group = order[first:first + 8]
        optimizer.zero_grad(set_to_none=True)
        for key, _, image in group:
            inputs = student_inputs(processor, image, labels[key]["target"]).to(model.device)
            loss = model(**inputs, use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss for {key}")
            (loss / len(group)).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        done = first + len(group)
        if done % 128 == 0 or done == len(order):
            pending = root / "progress.tmp"
            torch.save({"adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
                        "next": done}, pending)
            pending.replace(checkpoint)
            commit()
            print(f"Trained on {done}/{len(order)} examples", flush=True)
    return model.eval().merge_and_unload()


def evaluate(model, processor, rows):
    return {key: recognize(model, processor, student_inputs(processor, im)) for key, _, im in rows}


def metrics(rows, predictions):
    edits = chars = exact = 0
    for key, reference, _ in rows:
        prediction = " ".join(predictions[key].split())
        edits += Levenshtein.distance(reference, prediction)
        chars += len(reference)
        exact += reference == prediction
    return {"fields": len(rows), "characters": chars, "edits": edits,
            "cer": edits / chars, "exact_match": exact / len(rows)}


def train(root, commit):
    torch.manual_seed(SEED)
    root.mkdir(parents=True, exist_ok=True)
    output = root / "Ultimate-ocr-v2"
    receipt = root / "files.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    rows, test = examples("train", 6), examples("test", 4)
    labels = teacher_labels(rows, root, commit)
    torch.cuda.empty_cache()
    model, proc = load_model(BASE, BASE_REV)
    baseline_file = root / "baseline.json"
    if not baseline_file.exists():
        write_json(baseline_file, evaluate(model, proc, test))
        commit()
    baseline = json.loads(baseline_file.read_text())
    merged = fit(model, proc, rows, labels, root, commit)
    output.mkdir(exist_ok=True)
    merged.save_pretrained(output)
    proc.save_pretrained(output)
    for name in ("mirage_ocr.py", "LICENSE", "NOTICE"):
        shutil.copyfile(Path(__file__).with_name(name), output / name)
    del model, merged
    torch.cuda.empty_cache()
    reloaded, proc = load_model(str(output))
    predictions = evaluate(reloaded, proc, test)
    base_score, score = metrics(test, baseline), metrics(test, predictions)
    report = {"student": [BASE, BASE_REV], "teacher": [TEACHER, TEACHER_REV],
              "dataset": [DATA, DATA_REV], "seed": SEED, "train_fields": len(rows),
              "teacher_agreements": sum(x["agrees"] for x in labels.values()),
              "test_pages": len({k.rsplit("/", 1)[0] for k, _, _ in test}),
              "baseline": base_score, "candidate": score, "lower_observed_cer": score["cer"] < base_score["cer"]}
    write_json(output / "evaluation.json", report)
    write_json(output / "predictions.json", [{"id": k, "reference": ref, "baseline": baseline[k],
               "candidate": predictions[k]} for k, ref, _ in test])
    (output / "README.md").write_text(
        "# Ultimate-ocr-v2\n\nXiaomi-OCR-0-Mirage fine-tuned with MiniCPM-OCR-1.0 "
        "on English FUNSD field crops. See evaluation.json for pinned inputs and sample sizes.\n\n"
        f"Held-out field character error rate was {score['cer']:.2%}. The original scored "
        f"{base_score['cer']:.2%} on the same crops. Full-page parsing was not evaluated.\n\n"
        "Run `python mirage_ocr.py scan.png --model . --backend transformers --task text --no-mirage`. "
        "Install cactus-compute and omit --no-mirage for Mirage boxes with --json.\n")
    files = {}
    for file in sorted(output.iterdir()):
        if file.is_file():
            with file.open("rb") as stream:
                files[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(receipt, files)
    commit()
    print(json.dumps(report, indent=2), flush=True)
    return files
