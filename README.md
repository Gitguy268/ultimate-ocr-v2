<div align="center">

# Ultimate-ocr-v2

A Xiaomi-OCR-0-Mirage fine-tune for fields on scanned forms.

[![CI](https://github.com/Gitguy268/ultimate-ocr-v2/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/ultimate-ocr-v2/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v2)

</div>

This project trains a Xiaomi-OCR-0-Mirage recognizer on cropped fields from English scanned forms. MiniCPM-OCR-1.0 transcribes each training crop. When it matches the human annotation character for character after removing whitespace, the student learns its transcription, including line breaks. When they disagree, the student learns the human reference and revisits that field once. The original Mirage script supplies the inference prompt, image preparation and optional bounding boxes.

## Weights

The merged model is a standard transformers folder. The trained weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v2), with [GGUF](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v2-GGUF) and [MLX](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v2-MLX) versions. To put them where the code expects them, run this from the project folder (`pip install huggingface_hub` gives you `hf`):

```sh
hf download Lucasgitguy-co/Ultimate-OCR-v2 --local-dir Ultimate-ocr-v2
```

## Train on Modal and retrieve the model

Run `modal run modal_train.py` from this folder with an authenticated Modal CLI. It submits a single A10G job with a two-hour function timeout and downloads the merged model, processor, inference script, evaluation and predictions into the folder given by `--output-dir` (default: the current folder), verifying file hashes. If the client disconnects, rerun the same command after the remote run finishes. Completed stages and optimizer checkpoints are stored on the Modal volume `ultimate-ocr-v2`.

## Measurement

The seeded run samples up to six fields per official FUNSD training page and four per official test page. It uses rank-8 LoRA on Xiaomi language layers. The original and the reloaded exported weights read exactly the same held-out crops using greedy decoding. The report includes case-sensitive character error rate and exact-match accuracy after whitespace normalization. These numbers measure field transcription. Full-page reading order, box detection, tables, formulas and multilingual OCR require separate benchmarks.

On 200 held-out fields from 50 FUNSD test pages:

| Model | Character error rate | Exact match |
|---|---:|---:|
| Xiaomi-OCR-0-Mirage | 5.77% | 64.5% |
| Ultimate-ocr-v2 | 3.79% | 74.5% |

The teacher agreed with the human annotation on 768 of 894 training fields.

## Run inference after training

From the downloaded model directory, run `python mirage_ocr.py scan.png --model . --backend transformers --task text --no-mirage` with Torch 2.14.0, torchvision 0.29.0, Transformers 5.22.1 and Pillow installed. For bounding boxes install rapidfuzz, huggingface_hub and cactus-compute 4.2.0, then replace `--no-mirage` with `--json`. Use `--task doc` for full-page parsing.

The training code pins both model revisions and the dataset. The included inference script, LICENSE and NOTICE come from the Xiaomi-OCR-0-Mirage repository. Sources are [Xiaomi-OCR-0-Mirage](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-Mirage), [MiniCPM-OCR-1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0) and [FUNSD, Jaume, Ekenel and Thiran (2019)](https://guillaumejaume.github.io/FUNSD/).
