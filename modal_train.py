import hashlib
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SOURCES = ("training.py", "mirage_ocr.py", "LICENSE", "NOTICE")
app = modal.App("ultimate-ocr-v2")
volume = modal.Volume.from_name("ultimate-ocr-v2", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("libgomp1")
         .pip_install("torch==2.14.0", "torchvision==0.29.0", "transformers==5.22.1",
                      "peft==0.21.3", "accelerate", "pillow", "pyarrow", "rapidfuzz")
         .env({"HF_HOME": "/storage/hf", "TOKENIZERS_PARALLELISM": "false"}))
for name in SOURCES:
    image = image.add_local_file(HERE / name, f"/root/{name}")


@app.function(image=image, gpu="A10G", memory=24576, timeout=7200, max_containers=1,
              volumes={"/storage": volume})
def run_training(run_key: str):
    from training import train
    volume.reload()
    return train(Path("/storage/runs") / run_key, volume.commit)


@app.local_entrypoint()
def main(output_dir: str = "."):
    digest = hashlib.sha256()
    for name in (*SOURCES, "modal_train.py"):
        digest.update((HERE / name).read_bytes())
    run_key = digest.hexdigest()[:20]
    checksums = run_training.remote(run_key)
    destination = Path(output_dir) / "runs" / run_key / "Ultimate-ocr-v2"
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in checksums.items():
        path = destination / name
        if path.exists():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
                    continue
        pending = path.with_suffix(path.suffix + ".partial")
        actual = hashlib.sha256()
        with pending.open("wb") as stream:
            for chunk in volume.read_file(f"/runs/{run_key}/Ultimate-ocr-v2/{name}"):
                stream.write(chunk)
                actual.update(chunk)
        if actual.hexdigest() != expected:
            raise OSError(f"Checksum mismatch for {name}")
        pending.replace(path)
    print(destination.resolve())
    print(json.dumps(json.loads((destination / "evaluation.json").read_text()), indent=2))
