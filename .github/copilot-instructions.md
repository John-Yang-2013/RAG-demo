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
| RAG Framework | LangChain 1.x (`langchain`, `langchain-classic`, `langchain-core`, `langchain-community`) |
| Embeddings | `langchain-huggingface` `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`, 384-dim, bi-encoder, normalized) |
| Vector store | `langchain-core` `InMemoryVectorStore` |
| Hybrid search | `langchain-community` `BM25Retriever` + `langchain-classic` `EnsembleRetriever` (weighted fusion) |
| Reranker | `langchain-classic` `CrossEncoderReranker` + `langchain-community` `HuggingFaceCrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-2-v2`) |
| LLM | Ollama (`deepseek-r1` by default via `langchain-ollama` `ChatOllama`) |

---

## Repo Structure

```
RAG-demo/
├── backend/
│   ├── app.py            # FastAPI routes + CORS setup; reads .env via python-dotenv
│   ├── rag_engine.py     # LangChain RAG pipeline: chunking, embedding, hybrid retrieval, reranking, LLM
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

### Text Chunking (`rag_engine.py` — `RecursiveCharacterTextSplitter`)
- `langchain-text-splitters` `RecursiveCharacterTextSplitter` handles all chunking — no hand-written loop needed
- Configured with `chunk_size=1000`, `chunk_overlap=100`, `separators=["\n\n", "\n", ". ", " ", ""]` in `RAGEngine.__init__`
- Tries to split at paragraph breaks, then newlines, then sentence endings, then words — always respects boundaries before hard character limits
- Every chunk is a LangChain `Document` with `metadata={"filename": ..., "doc_id": ...}` plus a `_chunk_id` added after indexing
- `doc_id` is a UUID assigned per upload, shared across all chunks of one file
- `splitter.create_documents([content], metadatas=[{...}])` returns all chunks in one call; `vector_store.add_documents(chunks)` returns the list of assigned chunk IDs

### Vector Store (`rag_engine.py` — `langchain-core` `InMemoryVectorStore`)
- `InMemoryVectorStore(embedding=self.embeddings)` — pure in-memory store, no external DB
- `vector_store.add_documents(chunks)` embeds and stores all chunks, returns a list of string chunk IDs
- `vector_store.delete(ids=chunk_ids)` removes a document's chunks by their chunk IDs
- `vector_store.as_retriever(search_type="similarity", search_kwargs={"k": N})` returns a cosine similarity retriever
- `vector_store.similarity_search_with_score(query, k=N)` returns `(Document, float)` pairs; scores are inner-product similarity on normalized embeddings (0–1, higher = more similar)
- **Note**: `similarity_search_with_relevance_scores` is **not** implemented by `InMemoryVectorStore` — always use `similarity_search_with_score` for score lookup

### Hybrid Search (`rag_engine.py` — `BM25Retriever` + `EnsembleRetriever`)
- Enabled by default; controlled by `USE_HYBRID` env var
- **Two retrieval legs** per query:
  - *Dense*: `InMemoryVectorStore.as_retriever(search_type="similarity", k=top_k*2)` — cosine similarity
  - *Sparse*: `langchain-community` `BM25Retriever.from_documents(self._all_chunks, k=top_k*2)` — BM25 keyword match (backed by `rank-bm25`)
- `BM25Retriever` is rebuilt from `self._all_chunks` on every query — always in sync with live index after uploads/deletes
- `langchain-classic` `EnsembleRetriever(retrievers=[vector_retriever, bm25_retriever], weights=[0.5, 0.5])` merges both ranked lists using **Reciprocal Rank Fusion** (RRF) with equal weights
- Each leg fetches `top_k * 2` candidates; the ensemble narrows to `top_k * 2` merged candidates before the reranker
- Hybrid outperforms dense-only when queries contain rare keywords or exact terms not captured well by embeddings

### Reranking (`rag_engine.py` — `CrossEncoderReranker` + `ContextualCompressionRetriever`)
- Controlled by `RERANK_MODEL` env var (empty string disables it)
- Default model: `cross-encoder/ms-marco-MiniLM-L-2-v2` (~80 MB, no API key needed)
- A **cross-encoder** (`langchain-community` `HuggingFaceCrossEncoder`) scores each (query, chunk) pair jointly — more accurate than bi-encoder cosine similarity
- `langchain-classic` `CrossEncoderReranker(model=cross_encoder, top_n=top_k)` wraps it as a LangChain document compressor
- `langchain-classic` `ContextualCompressionRetriever(base_compressor=reranker, base_retriever=ensemble_retriever)` applies reranking transparently after ensemble retrieval
- The cross-encoder model is **lazy-loaded** on first query and cached — avoids the ~80 MB cold-load at server startup
- Pattern: retrieve wider (`top_k*2`) → rerank → synthesize with top `top_k` — avoids missing relevant chunks while keeping the LLM prompt concise

### LLM Integration (`rag_engine.py` — `langchain-ollama` `ChatOllama` + `create_stuff_documents_chain`)
- `langchain-ollama` `ChatOllama(model=..., base_url=...)` — local Ollama integration, no API key needed
- `langchain-classic` `create_stuff_documents_chain(self.llm, self._prompt)` builds a LangChain LCEL chain that stuffs context chunks into the prompt and calls the LLM once
- Prompt template: `ChatPromptTemplate.from_messages([("system", "...{context}"), ("human", "{input}")])` — `{context}` receives the retrieved `Document` objects, `{input}` is the user query
- `doc_chain.invoke({"input": query_text, "context": final_docs})` returns the LLM's string answer
- The retrieval step (`.invoke()`) and the generation step (`doc_chain.invoke()`) are intentionally **separate** — this allows source attribution scoring (via `similarity_search_with_score`) between the two steps
- Default model: `deepseek-r1` (override via `OLLAMA_MODEL` in `.env`)
- `get_available_models()` uses a raw `requests.get` to `/api/tags` — `langchain-ollama` does not expose model listing

### macOS Stability (`backend/app.py`, `backend/rag_engine.py`)
- `TOKENIZERS_PARALLELISM=false` — must be set **before any import** (first line of `app.py`) to prevent HuggingFace tokenizers from forking worker processes, which causes semaphore leaks and SIGKILL (exit 137) on macOS
- `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` — set in `app.py` before imports and in `backend/.env` to limit OpenMP/MKL thread spawning when `model.encode()` is called from a `run_in_executor` worker thread
- `torch.set_num_threads(1)` — called at module import time in `rag_engine.py` as an additional safeguard against PyTorch internal thread pool issues
- `RAGEngine` is initialised inside the FastAPI `lifespan` context manager using `await loop.run_in_executor(None, lambda: RAGEngine(...))` so the event loop starts before any heavy loading begins
- CPU-bound `add_document()` and `query()` calls are dispatched with `await loop.run_in_executor(None, ...)` so the event loop stays free during embedding and LLM calls (LangChain LCEL `.invoke()` is synchronous and runs cleanly in a thread pool executor)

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
Chunk size / overlap are `RecursiveCharacterTextSplitter` parameters in `RAGEngine.__init__` (`rag_engine.py`).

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
| `langchain>=1.0` | New agent architecture (1.x); also re-exports core LCEL primitives |
| `langchain-classic>=1.0` | Classic LangChain patterns: `EnsembleRetriever`, `ContextualCompressionRetriever`, `CrossEncoderReranker`, `create_stuff_documents_chain` |
| `langchain-core>=1.0` | Core abstractions: `Document`, `ChatPromptTemplate`, `InMemoryVectorStore`, runnable protocol |
| `langchain-community>=0.4` | Community retrievers and tools: `BM25Retriever`, `HuggingFaceCrossEncoder` |
| `langchain-huggingface>=0.1` | `HuggingFaceEmbeddings` — bi-encoder embeddings; pulls in `sentence-transformers` and `torch` transitively |
| `langchain-ollama>=0.1` | `ChatOllama` — local Ollama LLM integration |
| `langchain-text-splitters>=0.3` | `RecursiveCharacterTextSplitter` — text chunking with configurable separators |
| `rank-bm25>=0.2.2` | BM25 algorithm backend for `langchain-community` `BM25Retriever` |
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
│  │       RAG Engine (LangChain 1.x)            │  │
│  │                                              │  │
│  │  ┌────────────────────────────────────────┐ │  │
│  │  │    HuggingFaceEmbeddings               │ │  │
│  │  │  (all-MiniLM-L6-v2, 384-dim)          │ │  │
│  │  │  Converts text to dense vectors        │ │  │
│  │  └────────────────────────────────────────┘ │  │
│  │                                              │  │
│  │  ┌────────────────────────────────────────┐ │  │
│  │  │    InMemoryVectorStore (LangChain)     │ │  │
│  │  │  RecursiveCharacterTextSplitter chunks │ │  │
│  │  └────────────────────────────────────────┘ │  │
│  │                                              │  │
│  │  ┌────────────────────────────────────────┐ │  │
│  │  │    ChatOllama (langchain-ollama)        │ │  │
│  │  │  stuff_documents_chain synthesizer     │ │  │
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
    → RecursiveCharacterTextSplitter.create_documents([content], metadatas=[{filename, doc_id}])
        → ~1000 char chunks, 100 char overlap, tries \n\n → \n → ". " → " " before hard splits
    → InMemoryVectorStore.add_documents(chunks)
        → HuggingFaceEmbeddings.embed_documents(all_chunk_texts) ← single batch forward-pass
        → stores chunks with generated chunk IDs
    → chunk IDs saved to self._docs[doc_id], chunks appended to self._all_chunks
    → Returns logical doc_id (UUID)
```

**Query**
```
User types question
    → Frontend POST /api/query
    → RAGEngine.query()
    → HuggingFaceEmbeddings.embed_query(question)
    ┌─ Dense leg ────────────────────────────────────────────────────────┐
    │  InMemoryVectorStore cosine similarity  → top_k*2 Documents       │
    └────────────────────────────────────────────────────────────────────┘
    ┌─ Sparse leg (USE_HYBRID=true) ─────────────────────────────────────┐
    │  BM25Retriever over self._all_chunks    → top_k*2 Documents       │
    └────────────────────────────────────────────────────────────────────┘
        ↓ EnsembleRetriever (Reciprocal Rank Fusion, weights 0.5/0.5)
        merged/reordered top_k*2 candidates
        ↓ CrossEncoderReranker via ContextualCompressionRetriever (RERANK_MODEL set)
        final top_k Documents, precision-scored
    → similarity_search_with_score() for source attribution scores
    → create_stuff_documents_chain(ChatOllama, prompt).invoke({input, context})
    → Ollama LLM generates answer
    → Return {answer, sources[{filename, similarity, preview}]}
```

### Backend Components

| File | Responsibility |
|---|---|
| `app.py` | FastAPI app, CORS, route handlers, dotenv loading |
| `rag_engine.py` | LangChain RAG pipeline: `InMemoryVectorStore`, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, `BM25Retriever`, `EnsembleRetriever`, `CrossEncoderReranker`, `ContextualCompressionRetriever`, `ChatOllama`, `create_stuff_documents_chain` |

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

- **First startup**: ~5–10 s to load the `HuggingFaceEmbeddings` model (~100 MB); cross-encoder reranker (~80 MB) lazy-loads on first query
- **Upload (embed + index)**: ~100–500 ms per document (`add_documents` embeds all chunks in one batch)
- **Query embedding**: ~50 ms
- **BM25 index rebuild**: negligible — `BM25Retriever.from_documents` over `self._all_chunks` is O(n) and fast at demo scale
- **Reranker latency**: ~50–200 ms per query (cross-encoder scores `top_k*2` pairs); disable with `RERANK_MODEL=` if speed is critical
- **Retrieval**: O(n) cosine similarity over vectors in `InMemoryVectorStore` — fine up to ~10k chunks; swap to a `Chroma`, `FAISS`, or `Pinecone` integration in LangChain for production
- **LLM generation**: depends on Ollama model and hardware (typically 1–30 s)

## Future Improvements

- Persistent vector store (swap `InMemoryVectorStore` with `Chroma`, `FAISS`, or `PineconeVectorStore` in LangChain)
- Streaming LLM responses (LangChain LCEL supports `.stream()` and `.astream()` on any chain)
- PDF / Markdown / DOCX ingestion (LangChain `document_loaders` supports 40+ formats via `langchain-community`)
- Multi-user with auth
- Docker deployment
