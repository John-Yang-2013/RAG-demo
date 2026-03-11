import os

# Must be set before tokenizers / sentence-transformers / torch are imported.
# Prevents the Rust tokenizers library from spawning worker processes,
# which cause semaphore leaks and SIGKILL (exit 137) on macOS.
# OMP/MKL thread limits prevent PyTorch deadlocking when model.encode() is
# called from a run_in_executor thread on macOS.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from dotenv import load_dotenv

# Load .env BEFORE any downstream module reads os.getenv()
load_dotenv()

import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
from rag_engine import RAGEngine
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# Silence verbose third-party loggers
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("langchain").setLevel(logging.WARNING)
logging.getLogger("langchain_core").setLevel(logging.WARNING)
logging.getLogger("langchain_community").setLevel(logging.WARNING)
logging.getLogger("langchain_classic").setLevel(logging.WARNING)

rag_engine: RAGEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise heavy resources after the event loop starts."""
    global rag_engine
    loop = asyncio.get_event_loop()
    logger.info("Loading RAG engine (embedding model may take ~5 s on first run)...")
    # Load the model in a thread so the event loop stays live during startup
    rag_engine = await loop.run_in_executor(None, lambda: RAGEngine(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        llm_model=os.getenv("OLLAMA_MODEL", "deepseek-r1"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        top_k=int(os.getenv("TOP_K", "3")),
        use_hybrid=os.getenv("USE_HYBRID", "true").lower() == "true",
        rerank_model=os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-2-v2"),
    ))
    logger.info("RAG engine ready ✓")
    yield
    # shutdown: nothing to clean up for in-memory store

# Create FastAPI app
app = FastAPI(
    title="RAG Demo API",
    description="Retrieval-Augmented Generation API",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class QueryRequest(BaseModel):
    query: str

class HealthResponse(BaseModel):
    status: str
    timestamp: str

class UploadResponse(BaseModel):
    success: bool
    document_id: str
    filename: str
    message: str

class DocumentListResponse(BaseModel):
    documents: list
    count: int

class DeleteResponse(BaseModel):
    success: bool
    message: str

class ModelsResponse(BaseModel):
    models: list


def _engine() -> RAGEngine:
    """Return the RAGEngine or raise 503 if still starting up."""
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="Server is still starting up, please retry in a moment")
    return rag_engine


@app.get("/api/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    return HealthResponse(
        status="ok",
        timestamp=datetime.now().isoformat()
    )

@app.post("/api/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and index a document"""
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file selected")

        if not file.filename.endswith('.txt'):
            raise HTTPException(status_code=400, detail="Only .txt files are supported")

        content = await file.read()
        content = content.decode('utf-8')

        # Run CPU-bound embedding in a thread so the event loop stays free
        engine = _engine()
        loop = asyncio.get_event_loop()
        doc_id = await loop.run_in_executor(
            None, engine.add_document, file.filename, content
        )

        return UploadResponse(
            success=True,
            document_id=doc_id,
            filename=file.filename,
            message="Document indexed successfully"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/query")
async def query(request: QueryRequest):
    """Query the RAG system"""
    try:
        if not request.query or not request.query.strip():
            raise HTTPException(status_code=400, detail="Query is required")

        # Run CPU-bound embedding + blocking Ollama HTTP call in a thread
        engine = _engine()
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, engine.query, request.query
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error querying: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/documents", response_model=DocumentListResponse)
async def list_documents():
    """List all indexed documents"""
    try:
        documents = _engine().list_documents()
        return DocumentListResponse(
            documents=documents,
            count=len(documents)
        )
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/documents/{doc_id}", response_model=DeleteResponse)
async def delete_document(doc_id: str):
    """Delete a document"""
    try:
        success = _engine().delete_document(doc_id)
        if not success:
            raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")
        
        return DeleteResponse(
            success=True,
            message=f"Document {doc_id} deleted"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/models", response_model=ModelsResponse)
async def get_models():
    """Get available Ollama models"""
    try:
        models = _engine().get_available_models()
        return ModelsResponse(models=models)
    except Exception as e:
        logger.error(f"Error getting models: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting RAG Demo API Server...")
    logger.info("Make sure Ollama is running on http://localhost:11434")
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
