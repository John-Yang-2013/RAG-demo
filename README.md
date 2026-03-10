# RAG Demo - Retrieval-Augmented Generation

A simple Retrieval-Augmented Generation demo with **FastAPI backend** and **React + TypeScript frontend**.

## Features

- **Local LLM**: Uses Ollama for running language models locally
- **Vector Embeddings**: In-memory vector store with embeddings
- **FastAPI Backend**: Modern, async Python API server with automatic docs
- **React + TypeScript Frontend**: Type-safe interactive web UI
- **Document Upload**: Upload and index documents for RAG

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
│   ├── rag_engine.py    # RAG logic (chunking, retrieval, LLM)
│   ├── embeddings.py    # Embedding generation
│   ├── vector_store.py  # In-memory vector store
│   └── requirements.txt
├── frontend/            # React + TypeScript UI
│   ├── src/
│   ├── public/
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts   # Dev server (port 3000) + /api proxy → 8000
├── samples/             # Sample .txt documents for testing
├── ARCHITECTURE.md      # Technical architecture & data flows
├── CLAUDE.md            # AI assistant project reference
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

Edit `backend/rag_engine.py` `RAGEngine.__init__` to customise:
- `llm_model` — Ollama model to use (default: `deepseek-r1`; alternatives: `mistral`, `llama3`, `phi3`)
- `embedding_model` — HuggingFace Sentence Transformers model (default: `all-MiniLM-L6-v2`)
- `top_k` — number of chunks retrieved per query (default: `3`)
- `chunk_size` / `overlap` — text chunking parameters in `_chunk_text()`

## Tech Stack

**Backend:**
- FastAPI - Modern async web framework
- Pydantic - Data validation with type hints
- Uvicorn - ASGI server
- Sentence Transformers - Embeddings
- Requests - HTTP client for Ollama

**Frontend:**
- React 18.2 - UI framework
- TypeScript - Type-safe JavaScript
- Axios - HTTP client
- CSS3 - Styling

**Infrastructure:**
- Ollama - Local LLM runtime
- In-memory vector store - Document indexing
