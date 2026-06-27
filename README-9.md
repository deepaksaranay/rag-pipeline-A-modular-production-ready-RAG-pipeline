# 🔍 RAG Pipeline — Production-Ready Retrieval-Augmented Generation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Tests](https://github.com/yourusername/rag-project/actions/workflows/tests.yml/badge.svg)](https://github.com/yourusername/rag-project/actions/workflows/tests.yml)
[![Coverage](https://img.shields.io/badge/coverage-90%25-brightgreen.svg)](https://github.com/yourusername/rag-project)

A modular, production-ready **Retrieval-Augmented Generation (RAG)** pipeline with support for multiple vector stores, LLM providers, and document formats. Designed for extensibility, observability, and easy deployment.

---

## ✨ Features

- **Modular Architecture** — Swap vector stores, embedders, and LLMs with minimal config changes
- **Multi-format Ingestion** — PDF, DOCX, HTML, Markdown, plain text, and web URLs
- **Smart Chunking** — Semantic, recursive, and sentence-aware text splitting strategies
- **Hybrid Search** — Dense + sparse retrieval (BM25 + vector similarity)
- **Reranking** — Cross-encoder reranking for improved retrieval precision
- **REST API** — FastAPI-powered endpoints with streaming support
- **Observability** — Structured logging, LangSmith tracing, and Prometheus metrics
- **Async-first** — Built on `asyncio` for high-throughput workloads

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                        RAG Pipeline                       │
├──────────────┬───────────────────────┬───────────────────┤
│  Ingestion   │      Retrieval        │    Generation     │
│              │                       │                   │
│ ┌──────────┐ │ ┌───────────────────┐ │ ┌───────────────┐ │
│ │  Loader  │ │ │  Vector Store     │ │ │  LLM Client   │ │
│ │ PDF/DOCX │ │ │  (Chroma/Pinecone)│ │ │ OpenAI/Claude │ │
│ └────┬─────┘ │ └────────┬──────────┘ │ └──────┬────────┘ │
│      │       │          │            │        │          │
│ ┌────▼─────┐ │ ┌────────▼──────────┐ │ ┌──────▼────────┐ │
│ │  Chunker │ │ │  Reranker         │ │ │  Prompt Eng.  │ │
│ └────┬─────┘ │ └────────┬──────────┘ │ └──────┬────────┘ │
│      │       │          │            │        │          │
│ ┌────▼─────┐ │ ┌────────▼──────────┐ │ ┌──────▼────────┐ │
│ │ Embedder │─┼─│  Context Builder  │─┼─│   Streamer    │ │
│ └──────────┘ │ └───────────────────┘ │ └───────────────┘ │
└──────────────┴───────────────────────┴───────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- [Poetry](https://python-poetry.org/) or pip
- An OpenAI / Anthropic API key (or local Ollama)

### Installation

```bash
git clone https://github.com/yourusername/rag-project.git
cd rag-project

# Using Poetry (recommended)
poetry install

# Or pip
pip install -r requirements.txt
```

### Configuration

```bash
cp configs/config.example.yaml configs/config.yaml
# Edit configs/config.yaml with your API keys and vector store settings
```

Or use environment variables:

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export CHROMA_HOST="localhost"
export CHROMA_PORT="8000"
```

### Ingest Documents

```bash
# Ingest a directory of PDFs
python -m src.ingestion.ingest --source ./docs/my-docs --collection "my-knowledge-base"

# Ingest a single URL
python -m src.ingestion.ingest --url https://example.com/docs --collection "web-docs"
```

### Query the Pipeline

```python
from src.core.pipeline import RAGPipeline

pipeline = RAGPipeline.from_config("configs/config.yaml")

response = pipeline.query(
    question="What is the refund policy?",
    collection="my-knowledge-base",
    top_k=5,
)

print(response.answer)
print(response.sources)
```

### Start the API Server

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8080 --reload
```

Visit `http://localhost:8080/docs` for the interactive Swagger UI.

---

## 📁 Project Structure

```
rag-project/
├── src/
│   ├── core/               # Pipeline orchestration & interfaces
│   │   ├── pipeline.py     # Main RAGPipeline class
│   │   ├── interfaces.py   # Abstract base classes
│   │   └── config.py       # Config loading & validation
│   ├── ingestion/          # Document loading & chunking
│   │   ├── loaders/        # PDF, DOCX, HTML, URL loaders
│   │   ├── chunkers/       # Text splitting strategies
│   │   └── ingest.py       # CLI ingestion entry point
│   ├── retrieval/          # Vector store & search
│   │   ├── embedders/      # Embedding model wrappers
│   │   ├── stores/         # Chroma, Pinecone, Weaviate clients
│   │   └── rerankers/      # Cross-encoder reranking
│   ├── generation/         # LLM clients & prompt engineering
│   │   ├── llm_clients/    # OpenAI, Anthropic, Ollama
│   │   └── prompts/        # Prompt templates
│   ├── api/                # FastAPI REST interface
│   │   ├── main.py
│   │   ├── routers/
│   │   └── schemas.py
│   └── utils/              # Logging, metrics, helpers
├── tests/
│   ├── unit/
│   └── integration/
├── configs/
│   ├── config.example.yaml
│   └── logging.yaml
├── scripts/
│   ├── setup_vectorstore.sh
│   └── benchmark.py
├── docs/
│   ├── architecture.md
│   ├── configuration.md
│   └── api_reference.md
├── .github/
│   ├── workflows/
│   │   ├── tests.yml
│   │   └── lint.yml
│   └── ISSUE_TEMPLATE/
├── pyproject.toml
├── Makefile
└── docker-compose.yml
```

---

## ⚙️ Configuration

See [`configs/config.example.yaml`](configs/config.example.yaml) for a full reference.

Key sections:

| Section | Description |
|---|---|
| `ingestion` | Chunking strategy, chunk size, overlap |
| `embedding` | Model provider, model name, batch size |
| `vector_store` | Backend (chroma/pinecone/weaviate), connection settings |
| `retrieval` | Top-k, reranker, hybrid search weights |
| `generation` | LLM provider, model, temperature, max tokens |
| `api` | Host, port, CORS, rate limiting |

---

## 🧪 Testing

```bash
# Run all tests
make test

# Unit tests only
pytest tests/unit/ -v

# Integration tests (requires running vector store)
pytest tests/integration/ -v --integration

# Coverage report
make coverage
```

---

## 🐳 Docker

```bash
# Start the full stack (API + ChromaDB)
docker-compose up -d

# Ingest documents into the running stack
docker-compose exec api python -m src.ingestion.ingest --source /data/docs
```

---

## 📊 Benchmarks

Benchmarked on a 10K-document corpus (mixed PDFs & Markdown):

| Metric | Value |
|---|---|
| Ingestion throughput | ~500 docs/min |
| P95 query latency | ~320ms |
| Retrieval MRR@5 | 0.84 |
| End-to-end latency (streaming) | ~850ms TTFT |

Run your own: `python scripts/benchmark.py --collection your-collection`

---

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.

```bash
# Setup dev environment
make dev-install

# Before committing
make lint
make test
```

---

## 📜 License

MIT — see [LICENSE](LICENSE).

---

## 🙏 Acknowledgements

Built with [LangChain](https://langchain.com/), [ChromaDB](https://www.trychroma.com/), [FastAPI](https://fastapi.tiangolo.com/), and inspiration from the open-source RAG community.
