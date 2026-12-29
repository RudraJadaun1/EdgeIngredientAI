<p align="center">
  <img src="assets/banner.svg" alt="EdgeIngredientAI Banner" width="100%" />
</p>

# EdgeIngredientAI-13.5M (v2)

A **13.42 MB** (**14.5 MB** full bundle) on-device OCR-proof food ingredient NER and dietary risk engine for Android, iOS, and cross-platform ONNX CPU runtimes.

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-rudrajadaun%2FEdgeIngredientAI-ffd21e?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/rudrajadaun/EdgeIngredientAI)
[![ONNX INT8](https://img.shields.io/badge/ONNX%20INT8-13.42%20MB-10b981?style=flat-square)](https://huggingface.co/rudrajadaun/EdgeIngredientAI)
[![Full Mobile Bundle](https://img.shields.io/badge/Mobile%20Bundle-14.5%20MB-0ea5e9?style=flat-square)](https://huggingface.co/rudrajadaun/EdgeIngredientAI)
[![OCR Validation F1](https://img.shields.io/badge/OCR--Noisy%20F1-94.73%25-6366f1?style=flat-square)](https://huggingface.co/rudrajadaun/EdgeIngredientAI)
[![CPU Latency](https://img.shields.io/badge/CPU%20Latency-37.75%20ms-f59e0b?style=flat-square)](https://huggingface.co/rudrajadaun/EdgeIngredientAI)
[![Knowledge Base](https://img.shields.io/badge/Global%20%2B%20FSSAI%20KB-1%2C065%20Ingredients-8b5cf6?style=flat-square)](https://huggingface.co/rudrajadaun/EdgeIngredientAI)
[![License](https://img.shields.io/badge/License-Apache%202.0-334155?style=flat-square)](https://huggingface.co/rudrajadaun/EdgeIngredientAI)

**EdgeIngredientAI** is a completely offline food-label analysis stack built for mobile camera scanners. Instead of relying on cloud LLM APIs or brittle regexes, it combines three lightweight components into a single **14.5 MB** deployable bundle that runs in **~38 ms** on CPU:

1. **`EdgeIngredientAI-v2` (`13.42 MB` INT8 ONNX):** A 13.5M-parameter 17-class BIO token classifier derived from `google/electra-small-discriminator` (30,522 WordPiece vocab, zero SentencePiece dependency), trained on **25,000** OpenFoodFacts English ingredient lists plus **5,000** synthetic Indian FSSAI labels augmented with **3x synthetic mobile-camera OCR noise** (`0/O`, `1/I/l`, `5/S` substitutions, word merges/splits, deletions, and clipped prefixes).
2. **`FSSAI & INS Post-Processing Engine` (`0 MB`, `< 2 ms`):** Deterministic non-ingredient section filter (strips Nutrition tables, RDA blurbs, addresses, and storage copy), strict exact INS/E-code resolver (including OCR-mangled parentheses like `Colour 1150d1` -> `INS 150d`), FSSAI grouped-code expander (`Emulsifiers (322(i), 471, 472e)`), and length-guarded `token_sort_ratio` canonical matcher.
3. **`Global + Indian FSSAI Knowledge Base` (`378 KB` JSON):** **1,065** deduplicated packaged-food ingredient profiles covering hidden sugars, refined starches, industrial seed oils, allergens, preservatives, artificial sweeteners, and INS/E-numbers with glycemic impact, risk tier (`SAFE` / `CAUTION` / `AVOID`), and 1-sentence consumer explanations.

<p align="center">
  <img src="assets/training_and_footprint.png" alt="Validation Progression and INT8 Footprint" width="100%" />
</p>

## Key Measured Results

- **94.73% F1 on 3x OCR-corrupted validation splits:** Reaches `0.9473` F1 (`0.9410` Precision, `0.9536` Recall, `0.1155` Val Loss) by Epoch 2 on NVIDIA A100 in FP32 + TF32 (NaN-free), improving `+2.43` F1 points over Epoch 1 (`0.9230`).
- **74% footprint reduction via dynamic INT8 quantization:** Compresses `model.safetensors` (`51.50 MB`) down to **`13.42 MB`** (`model_quantized.onnx`), keeping the entire offline mobile deployment bundle (`model_quantized.onnx` + `tokenizer.json` + `config.json` + `ingredient_knowledge_base.json`) at **`14.5 MB`**.
- **3.9x faster with 0 hallucinations on real-world noisy back-of-pack OCR:** On an uncropped, crumpled Indian instant-noodle pack (`Maggi Veg Atta Noodles`), adding the section filter, capped clause fallback, and strict FSSAI INS unwrapper cut local CPU latency from `146.16 ms` to **`37.75 ms`**, eliminated all **11** false positives, and resolved `Colour 1150d1` -> **Caramel Color Class IV (`INS 150d`, 99.37% confidence)**.

<p align="center">
  <img src="assets/pipeline_ablation.png" alt="Real-World OCR Ablation and Knowledge Base Distribution" width="100%" />
</p>

## Training & Validation Progression

| Checkpoint | Training Loss | Validation Loss | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| Epoch 1 (`google/electra-small-discriminator`) | `0.1518` | `0.1672` | `91.14%` | `93.49%` | `92.30%` |
| **Epoch 2 (Exported v2)** | **`0.0930`** | **`0.1155`** | **`94.10%`** | **`95.36%`** | **`94.73%`** |

## Real-World Noisy Back-of-Pack Ablation

| Pipeline Stage | Local CPU Latency | False Positives | Real Ingredients Caught | `Colour 1150d1` Resolution |
|---|---:|---:|---:|---|
| Raw Unfiltered OCR + `WRatio` Fallback | `146.16 ms` | `11` | `3 / 4` | Misclassified as `Tartrazine` |
| **v2 + Section Filter & Strict INS Engine** | **`37.75 ms`** | **`0`** | **`4 / 4`** | **`Caramel Color Class IV` (`INS 150d`, `99.37%`)** |

## Repository Artifacts

| File | Size | Purpose | Required on Mobile? |
|---|---:|---|---|
| `model_quantized.onnx` | `13.42 MB` | Dynamic INT8 ONNX token-classification graph | Yes |
| `tokenizer.json` | `695 KB` | Standard WordPiece vocabulary (30,522 tokens) | Yes |
| `ingredient_knowledge_base.json` | `378 KB` | 1,065 global & Indian FSSAI ingredient profiles | Yes |
| `config.json` | `2 KB` | Model config + 17-label BIO `id2label` / `label2id` | Yes |
| `tokenizer_config.json` | `351 B` | Tokenizer metadata | Optional |
| `mobile_pipeline_spec.json` | `17.3 KB` | Draft 2020-12 input/output JSON schemas & UI rules | Reference |
| `model.safetensors` | `51.50 MB` | FP32 PyTorch weights for further fine-tuning | No |

## Label Taxonomy (17 BIO Tags)

Predicts `O`, `B-*`, and `I-*` across 8 fixed dietary categories:
`ADDED_SUGAR` | `STARCH` | `HARMFUL_ADDITIVE` | `PRESERVATIVE` | `REFINED_OIL` | `ARTIFICIAL_SWEETENER` | `ALLERGEN` | `HEALTHY_WHOLE_FOOD`

## Quickstart (Zero-PyTorch ONNX Runtime)

```bash
pip install onnxruntime "tokenizers<1" huggingface_hub numpy
```

```python
import json
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO_ID = "rudrajadaun/EdgeIngredientAI"

onnx_path = hf_hub_download(REPO_ID, "model_quantized.onnx")
tok_path = hf_hub_download(REPO_ID, "tokenizer.json")
cfg_path = hf_hub_download(REPO_ID, "config.json")

session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
tokenizer = Tokenizer.from_file(tok_path)
tokenizer.enable_truncation(max_length=256)
id2label = {int(k): v for k, v in json.loads(open(cfg_path).read())["id2label"].items()}

text = "Ingred1ents: Ref1ned Wheat FI0ur (Ma1da), Pa1m0lein 0i1, 5ugar, S0y Lec1thin (1N5 322), Colour (150d)"
enc = tokenizer.encode(text)

valid_inputs = {i.name for i in session.get_inputs()}
ort_in = {
    k: np.array([v], dtype=np.int64)
    for k, v in [
        ("input_ids", enc.ids),
        ("attention_mask", enc.attention_mask),
        ("token_type_ids", enc.type_ids),
    ]
    if k in valid_inputs
}

logits = session.run(None, ort_in)[0][0]
preds = np.argmax(logits, axis=-1)

for pid, (st, en) in zip(preds, enc.offsets):
    if st != en and id2label[int(pid)] != "O":
        print(f"{id2label[int(pid)]:24s} -> {text[st:en]}")
```

## Local CPU Web Tester (`test_ui_v2.py`)

Run the included zero-dependency local web UI against the exported ONNX bundle:

```bash
pip install -r requirements.txt
hf download rudrajadaun/EdgeIngredientAI --local-dir EdgeIngredientAI_v2_Export
python test_ui_v2.py
```

Then open `http://127.0.0.1:8765` in your browser to test raw mobile-camera OCR text, inspect token-level latency, and verify FSSAI INS/E-number decoding.

## Limitations & Safety Note

- Optimized for English and Indian-English FSSAI packaged-food labels.
- Mobile camera OCR can miss folded, curved, or glossy text on physical packaging; this model is intended for informational guidance only, and users with severe food allergies should always verify the physical ingredient label.
