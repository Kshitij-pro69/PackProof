# PackProof

**Does the front of the pack match the back?**

PackProof checks front-of-pack nutrition and ingredient claims against EU Regulation 1924/2006 Annex thresholds and a first-ingredient wholegrain rule, using packet photos (barcode + OCR), Open Food Facts barcode lookups, or pasted ingredient labels.

## Features

- **Photo check:** reads EAN/UPC barcodes with `zxing-cpp` and falls back to cropped PaddleOCR mobile models (`en` / `latin`) with automatic per-serving to per-100 g conversion.
- **Barcode lookup:** queries Open Food Facts API v2 and evaluates all detected claims.
- **Paste a label:** classifies multilingual ingredient text with an ONNX XLM-RoBERTa ingredient tagger and estimates missing nutrient values with LightGBM (always shown as indicative estimates, never as mismatches).
- **API + UI in one server:** FastAPI serves `/health`, `/api/barcode/{code}`, `/api/check`, `/api/ocr`, and `/docs`, with the Gradio UI mounted at `/`.

## Models (Downloaded from Hugging Face)

Model weights are not committed to this repository (`models/` is git-ignored). Both trained models are hosted on Hugging Face and downloaded automatically during the Docker build via `huggingface_hub.snapshot_download`:

- **Ingredient tagger (ONNX):** [`KshitijKadyan/packproof-ingredient-tagger`](https://huggingface.co/KshitijKadyan/packproof-ingredient-tagger) → `models/tagger/`
- **Nutrient estimator (LightGBM):** [`KshitijKadyan/packproof-nutrient-estimator`](https://huggingface.co/KshitijKadyan/packproof-nutrient-estimator) → `models/nutrient/`

For local development, you can download them once into `models/tagger/` and `models/nutrient/` using `huggingface_hub.snapshot_download`. If a model directory is absent locally, the tagger falls back to keyword classification and missing-nutrient estimates are omitted.

## Local Setup

```bash
pip install -r requirements-dev.txt
pytest -q
uvicorn src.labellens.api:app --host 0.0.0.0 --port 8080
```

## Docker

```bash
docker build -t packproof .
docker run -p 8080:8080 packproof
```

## Disclaimer

Data from [Open Food Facts](https://world.openfoodfacts.org/), available under the Open Database License (ODbL). Information only, not health advice. This tool does not check allergens. Always read the pack.
