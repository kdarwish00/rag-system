# EmbeddingGemma On-Device RAG Demo

This is a minimal Retrieval-Augmented Generation (RAG) demo using Google's EmbeddingGemma for on-device embeddings. It builds a small FAISS index from local files and exposes simple endpoints to ingest and query.

Reference: [Introducing EmbeddingGemma](https://developers.googleblog.com/en/introducing-embeddinggemma/)

## Requirements

-   Python 3.10+
-   macOS or Linux (CPU is fine). For GPU, ensure PyTorch CUDA build is installed.

## Install & Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Quickstart Demo

1. Place text files in `data/` (a `sample.txt` is provided).
2. Ingest and build the index:

```bash
curl -X POST http://localhost:8000/ingest
```

3. Query:

```bash
curl -s -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"What sizes does Matryoshka support?","top_k":3}' | jq
```

## Environment Variables

-   `EMBEDDING_MODEL`: default `google/embedding-gemma-3-768` (must exist in sentence-transformers/Transformers ecosystem)
-   `INDEX_DIR`: default `indexes`
-   `DATA_DIR`: default `data`
-   `EMBEDDING_DEVICE`: e.g., `cpu`, `cuda`, `mps`

## Notes

-   Designed to run offline with on-device embeddings and FAISS.
-   You can swap the generator with Gemma 3n or any local LLM later.
-   The retriever uses cosine similarity when embeddings are normalized.
