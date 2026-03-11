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
| RAG Framework | LlamaIndex (`llama-index-core`) |
| Embeddings | `HuggingFaceEmbedding` (`all-MiniLM-L6-v2`, 384-dim, bi-encoder) |
| Vector store | LlamaIndex `VectorStoreIndex` (in-memory) |
| Hybrid search | `BM25Retriever` + `QueryFusionRetriever` (Reciprocal Rank Fusion) |
| Reranker | `SentenceTransformerRerank` (`cross-encoder/ms-marco-MiniLM-L-2-v2`) |
| LLM | Ollama (`deepseek-r1` by default — any local model works) |

---

## Repo Structure

```
RAG-demo/
├── backend/
│   ├── app.py            # FastAPI routes + CORS setup; reads .env via python-dotenv
│   ├── rag_engine.py     # LlamaIndex RAG pipeline: chunking, embedding, retrieval, LLM
│   ├── requirements.txt
│   ├── .env              # Local config (gitignored) — copy from .env.example
│   └── .env.example      # Template: PORT, OLLAMA_*, EMBEDDING_MODEL, TOP_K, USE_HYBRID, RERANK_MODEL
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
- All RAGEngine parameters (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `EMBEDDING_MODEL`, `TOP_K`, `USE_HYBRID`, `RERANK_MODEL`) and the server `PORT` can be overridden without touching code
- Frontend has no `.env` at runtime — the Vite dev proxy (`/api → http://localhost:8000`) handles all API routing

### Text Chunking (`rag_engine.py` — LlamaIndex `SentenceSplitter`)
- LlamaIndex's `SentenceSplitter` handles all chunking automatically — no hand-written loop needed
- Configured with `chunk_size=1000`, `chunk_overlap=100` in `RAGEngine.__init__`
- Breaks text at sentence boundaries before falling back to character limits
- Every chunk (node) is stored in the `VectorStoreIndex` with `{doc_id, filename}` metadata
- `doc_id` is a UUID assigned per upload (shared across all nodes of one file) and used as the LlamaIndex `ref_doc_id`
- LlamaIndex embeds all nodes in a single `index.insert(document)` call — one model forward-pass per document

### Vector Store (`rag_engine.py` — LlamaIndex `VectorStoreIndex`)
- `VectorStoreIndex([])` creates a pure in-memory index (no external DB)
- `index.insert(document)` parses, embeds, and stores all nodes atomically
- `index.delete_ref_doc(doc_id)` removes all nodes belonging to a logical document
- `index.ref_doc_info` maps each `doc_id` → `RefDocInfo(node_ids=[...])` for chunk counting
- The dense vector leg uses `index.as_retriever(similarity_top_k=N)` for cosine similarity search

### Hybrid Search (`rag_engine.py` — `BM25Retriever` + `QueryFusionRetriever`)
- Enabled by default; controlled by `USE_HYBRID` env var
- **Two retrieval legs** run in parallel per query:
  - *Dense*: `VectorStoreIndex` cosine similarity over HuggingFace embeddings
  - *Sparse*: `BM25Retriever` keyword match over the same nodes (term frequency based)
- `BM25Retriever.from_defaults(nodes=all_nodes, similarity_top_k=top_k*2)` is rebuilt from `index.docstore.docs` on every query — always in sync with the live index
- `QueryFusionRetriever(mode="reciprocal_rerank", num_queries=1)` merges both ranked lists using **Reciprocal Rank Fusion** (RRF); `num_queries=1` skips LLM-based query expansion to avoid extra Ollama calls
- Each leg fetches `top_k * 2` candidates; RRF narrows to `top_k * 2` merged candidates before the reranker
- Hybrid outperforms dense-only when queries contain rare keywords or exact terms not captured well by embeddings

### Reranking (`rag_engine.py` — `SentenceTransformerRerank`)
- Controlled by `RERANK_MODEL` env var (empty string disables it)
- Default model: `cross-encoder/ms-marco-MiniLM-L-2-v2` (~80 MB, no API key needed)
- A **cross-encoder** scores each (query, chunk) pair jointly — more accurate than bi-encoder cosine similarity
- Applied as a LlamaIndex `node_postprocessor` after retrieval, before response synthesis
- Reranks the `top_k * 2` fusion candidates down to the final `top_k` nodes
- Pattern: retrieve wider (`top_k*2`) → rerank → synthesize with top `top_k` — avoids missing relevant chunks while keeping the LLM prompt concise

### LLM Integration (`rag_engine.py` — LlamaIndex `Ollama` + `compact` synthesizer)
- `Settings.llm = Ollama(model=..., base_url=..., request_timeout=60.0)`
- `RetrieverQueryEngine.from_args(retriever=..., node_postprocessors=[reranker], response_mode="compact")` wires the hybrid retriever + reranker + synthesizer together
- The compact synthesizer trims and combines the final top-k chunks to fit the context window, then calls Ollama once
- Default model: `deepseek-r1` (override via `OLLAMA_MODEL` in `.env`)
- `get_available_models()` still uses a raw `requests.get` to `/api/tags` — LlamaIndex's Ollama integration does not expose model listing

### macOS Stability (`backend/app.py`, `backend/rag_engine.py`)
- `TOKENIZERS_PARALLELISM=false` — must be set **before any import** (first line of `app.py`) to prevent HuggingFace tokenizers from forking worker processes, which causes semaphore leaks and SIGKILL (exit 137) on macOS
- `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` — set in `app.py` before imports and in `backend/.env` to limit OpenMP/MKL thread spawning when `model.encode()` is called from a `run_in_executor` worker thread
- `torch.set_num_threads(1)` — called at module import time in `rag_engine.py` as an additional safeguard against PyTorch internal thread pool issues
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
TOP_K=3            # final chunks returned per query (reranker narrows to this)
USE_HYBRID=true    # false = dense-only (faster, less recall)
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-2-v2  # empty = disable reranking
```
Chunk size / overlap are `SentenceSplitter` parameters in `RAGEngine.__init__` (`rag_engine.py`).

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

---

## Dependency Notes

| Package | Why / Notes |
|---|---|
| `llama-index-core>=0.10.0` | Core RAG framework: VectorStoreIndex, SentenceSplitter, query engine, response synthesis, SentenceTransformerRerank, QueryFusionRetriever |
| `llama-index-llms-ollama>=0.1.0` | LlamaIndex Ollama LLM integration |
| `llama-index-embeddings-huggingface>=0.1.0` | LlamaIndex HuggingFace bi-encoder embeddings; pulls in `sentence-transformers` and `torch` transitively |
| `llama-index-retrievers-bm25>=0.1.0` | BM25 sparse retriever for the keyword leg of hybrid search; pulls in `bm25s` and `PyStemmer` |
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
│  │         RAG Engine (LlamaIndex)              │  │
│  │                                              │  │
│  │  ┌────────────────────────────────────────┐ │  │
│  │  │    HuggingFaceEmbedding                │ │  │
│  │  │  (all-MiniLM-L6-v2, 384-dim)          │ │  │
│  │  │  Converts text to dense vectors        │ │  │
│  │  └────────────────────────────────────────┘ │  │
│  │                                              │  │
│  │  ┌────────────────────────────────────────┐ │  │
│  │  │    VectorStoreIndex (In-Memory)        │ │  │
│  │  │  SentenceSplitter + cosine retrieval   │ │  │
│  │  └────────────────────────────────────────┘ │  │
│  │                                              │  │
│  │  ┌────────────────────────────────────────┐ │  │
│  │  │    Ollama LLM (via LlamaIndex)         │ │  │
│  │  │  Compact response synthesizer          │ │  │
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
    → LlamaIndex Document(text, metadata={filename, doc_id}, id_=doc_id)
    → index.insert(document)
        → SentenceSplitter  (~1000 char chunks, 100 char overlap, sentence-boundary aware)
        → HuggingFaceEmbedding.embed_batch(all_chunks)  ← single model forward-pass
        → VectorStoreIndex stores all nodes with ref_doc_id=doc_id
    → Returns logical doc_id (UUID used as LlamaIndex ref_doc_id)
```

**Query**
```
User types question
    → Frontend POST /api/query
    → RAGEngine.query()
    → HuggingFaceEmbedding.embed_text(question)
    ┌─ Dense leg ────────────────────────────────────────────────────────┐
    │  VectorStoreIndex cosine similarity search  → top_k*2 nodes       │
    └────────────────────────────────────────────────────────────────────┘
    ┌─ Sparse leg (USE_HYBRID=true) ─────────────────────────────────────┐
    │  BM25Retriever keyword search over all nodes  → top_k*2 nodes     │
    └────────────────────────────────────────────────────────────────────┘
        ↓ QueryFusionRetriever (Reciprocal Rank Fusion)
        merged/reordered top_k*2 candidates
        ↓ SentenceTransformerRerank cross-encoder (RERANK_MODEL set)
        final top_k nodes, precision-scored
    → LlamaIndex compact synthesizer: stuff chunks into prompt
    → Ollama LLM generates answer
    → Return {answer, sources[{filename, similarity, preview}]}
```

### Backend Components

| File | Responsibility |
|---|---|
| `app.py` | FastAPI app, CORS, route handlers, dotenv loading |
| `rag_engine.py` | LlamaIndex RAG pipeline: `VectorStoreIndex`, `SentenceSplitter`, `HuggingFaceEmbedding`, `BM25Retriever`, `QueryFusionRetriever`, `SentenceTransformerRerank`, `Ollama` |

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

- **First startup**: ~5–10 s to load the embedding model (~100 MB) and initialise LlamaIndex; cross-encoder reranker model (~80 MB) loads on first query
- **Upload (embed + index)**: ~100–500 ms per document (all chunks in one `index.insert` call)
- **Query embedding**: ~50 ms
- **BM25 index rebuild**: negligible — `BM25Retriever.from_defaults` over in-memory nodes is O(n) and fast at demo scale
- **Reranker latency**: ~50–200 ms per query (cross-encoder scores `top_k*2` pairs); disable with `RERANK_MODEL=` if speed is critical
- **Retrieval**: O(n) cosine similarity over nodes — fine up to ~10k chunks; swap to `ChromaVectorStore` or `FaissVectorStore` for production
- **LLM generation**: depends on Ollama model and hardware (typically 1–30 s)

## Future Improvements

- Persistent vector store (swap to `ChromaVectorStore`, `FaissVectorStore`, or `PineconeVectorStore` in LlamaIndex)
- Streaming LLM responses (LlamaIndex supports async streaming query engines)
- PDF / Markdown / DOCX ingestion (LlamaIndex `SimpleDirectoryReader` supports 40+ formats)
- Multi-user with auth
- Docker deployment
