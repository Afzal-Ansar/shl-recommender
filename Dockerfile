FROM python:3.11-slim

WORKDIR /app
ENV HF_HOME=/app/.hf_cache PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build embeddings + FAISS index at image-build time so cold starts are fast
# and /health responds without downloading anything.
RUN python ingest.py --catalog data/catalog.json

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
