FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/app/src

WORKDIR /app

# Install CPU-only PyTorch first to keep the image lightweight
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.3.1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download dense encoder so Hugging Face Spaces startup is instant
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')"

COPY src/ ./src/
COPY api.py config.yaml DISCLAIMER.md ./
COPY data/ ./data/
COPY results/ ./results/
COPY index/ ./index/

EXPOSE 7860

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
