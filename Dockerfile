FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=0 \
    FLAGS_use_mkldnn=0 \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    PADDLE_PDX_CACHE_HOME=/app/.paddlex

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY app/ app/

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/models/tagger /app/models/nutrient /app/.paddlex \
    && chown -R appuser:appuser /app

USER appuser

# Pre-download both Hugging Face models and PaddleOCR mobile models at build time.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='KshitijKadyan/packproof-ingredient-tagger', local_dir='/app/models/tagger')"
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='KshitijKadyan/packproof-nutrient-estimator', local_dir='/app/models/nutrient')"
RUN python -c "import numpy as np; from src.labellens.ocr import ocr_text_with_status; img = np.full((120, 400, 3), 255, dtype=np.uint8); [ocr_text_with_status(img, lang=lg, model_size='mobile') for lg in ('en', 'latin')]"

EXPOSE 8080

CMD ["sh", "-c", "uvicorn src.labellens.api:app --host 0.0.0.0 --port ${PORT:-8080}"]
