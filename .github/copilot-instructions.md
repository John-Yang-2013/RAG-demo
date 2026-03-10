# RAG Demo — Copilot / AI Assistant Instructions

This file is the single source of truth for AI assistants (GitHub Copilot, Claude, etc.) working on this project.

---

## Project Overview

A full-stack **Retrieval-Augmented Generation (RAG)** demo that:
1. Lets users upload `.txt` documents via a React UI
2. Chunks, embeds, and stores them in an in-memory vector store
3. Accepts natural-language questions and answers them using locally-retrieved context + a local LLM (Ollama)

---

## Stack

| Layer | Technology |
|---|---|
| Frontend | React 18, TypeScript 5, Vite 5, Axios |
| Backend | Python 3.12, FastAPI, Uvicorn |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim) |
| Vector store | In-memory (`numpy` cosine similarity) |
| LLM | Ollama (`deepseek-r1` by default — any local model works) |

---

## Repo Structure

```
RAG-demo/
├── backend/
│   ├── app.py            # FastAPI routes + CORS setup; reads .env via python-dotenv
│   ├── rag_engine.py     # Orchestrator: chunking, embedding, retrieval, LLM call
│   ├── embeddings.py     # EmbeddingGenerator (SentenceTransformer wrapper)
│   ├── vector_store.py   # InMemoryVectorStore (cosine search, chunk management)
│   ├── requirements.txt
│   ├── .env              # Local config (gitignored) — copy from .env.example
│   └── .env.example      # Template: PORT, OLLAMA_*, EMBEDDING_MODEL, TOP_K
├── frontend/
│   ├── vite.config.ts    # Dev server on :3000, proxies /api → :8000
│   ├── tsconfig.json     # TypeScript 5 strict mode, moduleResolution: bundler
│   ├── package.json
│   ├── .env.example      # Informational — no runtime .env needed (proxy handles routing)
│   └── src/
│       ├── App.tsx        # Tab layout, state management, API orchestration
│       ├── App.css        # Reserved for App-level overrides (global styles in index.css)
│       ├── index.css      # Global styles: layout, header, tabs, container
│       └── components/
│           ├── DocumentUpload.tsx / .css  # Drag-and-drop .txt upload
│           ├── QueryInput.tsx / .css      # Question input form
│           ├── QueryResult.tsx / .css     # Answer box + source list (shows filename)
│           └── DocumentList.tsx / .css    # Indexed docs grid + delete
└── samples/
    ├── machine-learning.txt
    └── python-guide.txt
```

---

## Development Setup

### Prerequisites
- **Python 3.12** via `pyenv` (virtualenv name: `ragdemo`)
- **Node.js 18+**
- **Ollama** running at `http://localhost:11434`

### Backend

```bash
pyenv activate ragdemo
cd backend
pip install -r requirements.txt

# Start the API server (http://localhost:8000)
python app.py
```

Swagger UI: http://localhost:8000/docs  
ReDoc:       http://localhost:8000/redoc

### Frontend

```bash
cd frontend
npm install          # requires Node ≥ 18

# Start dev server (http://localhost:3000, proxies /api → :8000)
npm run dev

# Production build
npm run build
```

### Ollama

```bash
ollama pull deepseek-r1   # or mistral, llama3, phi3, gemma, etc.
ollama serve              # starts on http://localhost:11434
```

---

## API Reference

All routes are served on `http://localhost:8000`.

| Method | Path | Description |
|---|---|---|
| `GET`  | `/api/health` | Health check |
| `POST` | `/api/upload` | Upload a `.txt` file, chunk + embed it |
| `POST` | `/api/query`  | `{ "query": "..." }` → answer + sources |
| `GET`  | `/api/documents` | List indexed documents |
| `DELETE` | `/api/documents/{doc_id}` | Delete a document (all its chunks) |
| `GET`  | `/api/models` | List available Ollama models |

---

## Key Design Decisions

### Environment Configuration (`backend/.env`)
- `app.py` loads `backend/.env` at startup via `python-dotenv` (`load_dotenv()`)
- All RAGEngine parameters (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `EMBEDDING_MODEL`, `TOP_K`) and the server `PORT` can be overridden without touching code
- Frontend has no `.env` at runtime — the Vite dev proxy (`/api → http://localhost:8000`) handles all API routing

### Text Chunking (`rag_engine.py :: _chunk_text`)
- Each uploaded document is split into overlapping chunks (~1 000 chars, 100-char overlap)
- Chunk boundaries prefer sentence endings (`.` + space) over hard character cuts
- **Important**: after computing `next_start = end - overlap`, `start` is set to `next_start if next_start > start else end` — if the chunk was smaller than the overlap (e.g. because a sentence boundary was found very early in the window), the overlap is skipped entirely and `start` jumps past the chunk end. Without this guard, a sentence boundary near `start` would make `end - overlap ≤ start`, causing an infinite loop or hundreds of tiny micro-chunks.
- Every chunk is embedded independently and stored with `{doc_id, filename, chunk_index}` metadata
- `doc_id` is a UUID assigned per upload (shared across all chunks of one file)
- All chunks from one document are embedded in a **single batch** call (`embed_batch`) — one model forward-pass for efficiency

### Vector Store (`vector_store.py`)
- Pure in-memory: `dict[chunk_id → {text, metadata}]` + `dict[chunk_id → np.float32 embedding]`
- Similarity search = cosine similarity over all stored embeddings (brute-force, fine for demos)
- `delete_by_doc_id(doc_id)` removes all chunks for a logical document
- `list_documents()` groups chunks by `doc_id` and returns one entry per uploaded file

### LLM Integration (`rag_engine.py :: _generate_answer`)
- Calls Ollama REST API (`POST /api/generate`, `stream: false`)
- Builds a simple prompt: system instruction → retrieved context → user question
- Default model: `deepseek-r1` (override via `OLLAMA_MODEL` in `.env`)
- Timeout: 60 s

### macOS Stability (`backend/app.py`, `backend/embeddings.py`)
- `TOKENIZERS_PARALLELISM=false` — must be set **before any import** (first line of `app.py`) to prevent HuggingFace tokenizers from forking worker processes, which causes semaphore leaks and SIGKILL (exit 137) on macOS
- `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` — set in `app.py` before imports and in `backend/.env` to limit OpenMP/MKL thread spawning when `model.encode()` is called from a `run_in_executor` worker thread
- `torch.set_num_threads(1)` — called at module import time in `embeddings.py` as an additional safeguard against PyTorch internal thread pool issues
- RAGEngine is initialised inside the FastAPI `lifespan` context manager using `await loop.run_in_executor(None, lambda: RAGEngine(...))` so the event loop starts before any heavy loading begins
- CPU-bound `add_document()` and `query()` calls are dispatched with `await loop.run_in_executor(None, ...)` so the event loop stays free during embedding and LLM calls

### Frontend API Calls
- Vite dev server proxies `/api/*` to `http://localhost:8000` (see `vite.config.ts`)
- Never set `Content-Type: multipart/form-data` manually when uploading — axios must generate the multipart boundary automatically
- No explicit API base URL in React code — just use `/api/...`

---

## Configuration

### Changing the LLM model
Set in `backend/.env`:
```
OLLAMA_MODEL=mistral
```
Or edit `RAGEngine.__init__` default directly in `rag_engine.py`.

### Changing the embedding model
```
EMBEDDING_MODEL=all-MiniLM-L6-v2  # any SentenceTransformer model
```

### Tuning retrieval
```
TOP_K=3            # chunks returned per query
```
Chunk size / overlap are parameters in `_chunk_text()` (rag_engine.py).

### Changing the server port
```
PORT=8000          # in backend/.env
```
Also update the proxy target in `frontend/vite.config.ts`.

---

## Known Limitations (Demo Scope)

- **In-memory only**: all indexed documents are lost when the backend restarts
- **`.txt` files only**: no PDF, Markdown, or DOCX support
- **Single-user**: no auth, no multi-tenancy
- **No streaming**: LLM response is returned all at once
- **Brute-force search**: `O(n)` over all chunks — use FAISS/Chroma for production

---

## Dependency Notes

| Package | Why / Notes |
|---|---|
| `numpy>=1.26.0` | Python 3.12 requires ≥1.26 (1.24.x has no 3.12 wheels) |
| `sentence-transformers>=2.7.0` | Stable API for Python 3.12; downloads HF model on first run |
| `uvicorn[standard]>=0.24.0` | `[standard]` adds `websockets` + `httptools` for full async |
| `pydantic>=2.6.0` | FastAPI 0.104+ uses Pydantic v2 internally |
| `python-multipart>=0.0.9` | Required for `UploadFile` form parsing in FastAPI |
| `python-dotenv>=1.0.0` | Loads `backend/.env` into `os.environ` at startup |
| `typescript ^5.0.0` | `moduleResolution: "bundler"` (in tsconfig) was introduced in TS 5.0 |

---

## Common Commands

```bash
# Verify backend loads cleanly
cd backend && python -c "from rag_engine import RAGEngine; print('OK')"

# Type-check frontend
cd frontend && npx tsc --noEmit

# Check available Ollama models
curl http://localhost:11434/api/tags | python -m json.tool
```

---

## System Architecture

### Component Overview

```
┌─────────────────────────────────────────────────────┐
│         React + TypeScript Frontend                 │
│         (http://localhost:3000)                     │
└──────────────────────┬──────────────────────────────┘
                       │ HTTP/REST (JSON)
┌──────────────────────▼──────────────────────────────┐
│            FastAPI Backend API                      │
│         (http://localhost:8000)                     │
│    Auto-documented: /docs, /redoc                   │
├──────────────────────────────────────────────────────┤
│  ┌──────────────────────────────────────────────┐  │
│  │         RAG Engine (Orchestrator)            │  │
│  │                                              │  │
│  │  ┌────────────────────────────────────────┐ │  │
│  │  │    Embedding Generator                 │ │  │
│  │  │  (Sentence Transformers)               │ │  │
│  │  │  Converts text to 384-dim vectors      │ │  │
│  │  └────────────────────────────────────────┘ │  │
│  │                                              │  │
│  │  ┌────────────────────────────────────────┐ │  │
│  │  │    Vector Store (In-Memory)            │ │  │
│  │  │  Stores embeddings + document text     │ │  │
│  │  └────────────────────────────────────────┘ │  │
│  │                                              │  │
│  │  ┌────────────────────────────────────────┐ │  │
│  │  │    LLM Interface (Ollama API)          │ │  │
│  │  │  Sends queries to local model          │ │  │
│  │  └────────────────────────────────────────┘ │  │
│  └──────────────────────────────────────────────┘  │
└──────────────────────┬──────────────────────────────┘
                       │ HTTP
┌──────────────────────▼──────────────────────────────┐
│              Ollama LLM Server                      │
│         (http://localhost:11434)                    │
│                                                      │
│  ┌────────────────────────────────────────────┐   │
│  │           Language Model                   │   │
│  │  (deepseek-r1, mistral, llama3, phi3 …)   │   │
│  │  Runs locally — no API calls to OpenAI    │   │
│  └────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────┘
```

### Data Flows

**Document Upload**
```
User uploads .txt file
    → Frontend POST /api/upload
    → RAGEngine.add_document()
    → _chunk_text()  (~1000 char chunks, 100 char overlap, sentence-boundary aware)
    → EmbeddingGenerator.embed_batch(all_chunks)  ← single model forward-pass
    → InMemoryVectorStore.add() per chunk  {doc_id, filename, chunk_index}
    → Returns logical doc_id (UUID shared by all chunks)
```

**Query**
```
User types question
    → Frontend POST /api/query
    → RAGEngine.query()
    → EmbeddingGenerator.embed_text(question)
    → InMemoryVectorStore.search()  cosine similarity → top_k chunks
    → Build prompt: system + retrieved chunks + question
    → Ollama POST /api/generate  (stream: false, timeout: 60s)
    → Return {answer, sources[{filename, similarity, preview}]}
```

### Backend Components

| File | Responsibility |
|---|---|
| `app.py` | FastAPI app, CORS, route handlers, dotenv loading |
| `rag_engine.py` | Orchestration: chunking, embedding dispatch, retrieval, LLM call |
| `embeddings.py` | `EmbeddingGenerator` — wraps SentenceTransformer, `embed_text()`, `embed_batch()` |
| `vector_store.py` | `InMemoryVectorStore` — cosine search, `delete_by_doc_id()`, `list_documents()` |

### Frontend Components

| File | Responsibility |
|---|---|
| `App.tsx` | Tab layout, shared state, axios calls to `/api/*` |
| `DocumentUpload.tsx` | Drag-and-drop `.txt` upload; do NOT set `Content-Type` header manually |
| `QueryInput.tsx` | Question text input & submit |
| `QueryResult.tsx` | Renders answer + sources with filename and relevance % |
| `DocumentList.tsx` | Lists indexed docs (grouped by `doc_id`), delete button |

---

## Performance Notes

- **First startup**: ~5 s to download + load the embedding model (~100 MB)
- **Subsequent embeds**: ~100 ms per chunk
- **Query embedding**: ~50 ms
- **Cosine search**: O(n) — fine up to ~10k chunks; use FAISS/Chroma for production

## Future Improvements

- Persistent vector store (SQLite / Chroma / Pinecone)
- Streaming LLM responses
- PDF / Markdown / DOCX ingestion
- Multi-user with auth
- Hybrid search (semantic + keyword BM25)
- Docker deployment
