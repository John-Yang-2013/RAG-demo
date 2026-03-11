# RAG Demo - Retrieval-Augmented Generation

A simple Retrieval-Augmented Generation demo with **FastAPI backend** and **React + TypeScript frontend**.

## Features

- **Local LLM**: Uses Ollama for running language models locally
- **LangChain 1.x RAG Pipeline**: Intelligent chunking, dense embeddings, and vector retrieval
- **Hybrid Search**: Combines dense vector (cosine) + sparse BM25 via `EnsembleRetriever` for better recall
- **Reranking**: Cross-encoder (`cross-encoder/ms-marco-MiniLM-L-2-v2`) reranks retrieved chunks for higher precision
- **FastAPI Backend**: Modern, async Python API server with automatic docs
- **React + TypeScript Frontend**: Type-safe interactive web UI
- **Document Upload**: Upload and index `.txt` documents for RAG

## Prerequisites

- Python 3.12 via `pyenv` (virtualenv name: `ragdemo`)
- Node.js 18+
- [Ollama](https://ollama.ai) installed and running

## Quick Start

### 1. Start Ollama

```bash
# Download and run Ollama
ollama pull deepseek-r1  # or any other model
ollama serve
```

### 2. Setup Backend

```bash
pyenv activate ragdemo
cd backend
pip install -r requirements.txt
python app.py
```

Backend will run on `http://localhost:8000`

### 3. Setup Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend will run on `http://localhost:3000`

## Project Structure

```
.
├── backend/              # FastAPI server (Python)
│   ├── app.py           # Main FastAPI application
│   ├── rag_engine.py    # LangChain RAG pipeline (chunking, hybrid retrieval, reranking, LLM)
│   └── requirements.txt
├── frontend/            # React + TypeScript UI
│   ├── src/
│   ├── public/
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts   # Dev server (port 3000) + /api proxy → 8000
├── samples/             # Sample .txt documents for testing
└── README.md
```

## API Endpoints

All endpoints available at http://localhost:8000

**Documentation:**
- Interactive API docs: http://localhost:8000/docs (Swagger UI)
- ReDoc: http://localhost:8000/redoc

**Endpoints:**
- `POST /api/upload` - Upload and index documents
- `POST /api/query` - Query the RAG system
- `GET /api/documents` - List indexed documents
- `DELETE /api/documents/<id>` - Delete a document
- `GET /api/models` - Get available Ollama models
- `GET /api/health` - Health check

## Configuration

Edit `backend/.env` to customise (see `backend/.env.example` for all options):
- `OLLAMA_MODEL` — Ollama model to use (default: `deepseek-r1`; alternatives: `mistral`, `llama3`, `phi3`)
- `EMBEDDING_MODEL` — HuggingFace model for embeddings (default: `all-MiniLM-L6-v2`)
- `TOP_K` — number of final chunks returned per query (default: `3`)
- `USE_HYBRID` — `true` to enable hybrid BM25+vector search, `false` for dense-only (default: `true`)
- `RERANK_MODEL` — cross-encoder model for reranking (default: `cross-encoder/ms-marco-MiniLM-L-2-v2`; set to empty string to disable)
- `PORT` — backend server port (default: `8000`)

Chunk size/overlap are set in `RAGEngine.__init__` in `rag_engine.py` via `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)`.

## Tech Stack

**Backend:**
- FastAPI — Modern async web framework
- LangChain 1.x — RAG pipeline orchestration (`langchain`, `langchain-classic`, `langchain-core`, `langchain-community`)
- `langchain-huggingface` + `all-MiniLM-L6-v2` — Dense sentence embeddings (384-dim, bi-encoder, normalized)
- `langchain-community` `BM25Retriever` + `langchain-classic` `EnsembleRetriever` — Hybrid BM25+vector search
- `langchain-classic` `CrossEncoderReranker` + `cross-encoder/ms-marco-MiniLM-L-2-v2` — Cross-encoder reranker
- `langchain-ollama` `ChatOllama` — Local LLM integration
- `langchain-core` `InMemoryVectorStore` — In-memory vector store
- `langchain-text-splitters` `RecursiveCharacterTextSplitter` — Sentence-aware text chunking
- Uvicorn — ASGI server
- Pydantic — Data validation with type hints

**Frontend:**
- React 18.2 — UI framework
- TypeScript — Type-safe JavaScript
- Axios — HTTP client
- CSS3 — Styling

**Infrastructure:**
- Ollama — Local LLM runtime
- LangChain `InMemoryVectorStore` — In-memory document index
