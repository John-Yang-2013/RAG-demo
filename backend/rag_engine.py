import logging
import uuid
import requests
import torch
from typing import List, Dict

# Prevent PyTorch from spawning multiple threads when called from a
# run_in_executor thread -- avoids deadlocks on macOS.
torch.set_num_threads(1)

from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever

logger = logging.getLogger(__name__)

# Silence LlamaIndex's verbose internal loggers
logging.getLogger("llama_index").setLevel(logging.WARNING)
logging.getLogger("llama_index.core.indices").setLevel(logging.WARNING)


class RAGEngine:
    """RAG Engine powered by LlamaIndex.

    Uses:
    - LlamaIndex VectorStoreIndex (in-memory) for chunk storage and dense retrieval
    - HuggingFaceEmbedding (all-MiniLM-L6-v2) for dense embeddings
    - BM25Retriever for sparse keyword retrieval
    - QueryFusionRetriever (Reciprocal Rank Fusion) for hybrid search
    - SentenceTransformerRerank (cross-encoder) for result reranking
    - SentenceSplitter for intelligent text chunking
    - Ollama as the local LLM backend
    """

    def __init__(
        self,
        ollama_base_url: str = "http://localhost:11434",
        llm_model: str = "deepseek-r1",
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 3,
        use_hybrid: bool = True,
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-2-v2",
    ):
        self.ollama_url = ollama_base_url
        self.llm_model = llm_model
        self.top_k = top_k
        self.use_hybrid = use_hybrid
        # Empty string disables reranking
        self.rerank_model = rerank_model.strip() if rerank_model else ""

        logger.info(f"Loading embedding model: {embedding_model}")
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=embedding_model,
            device="cpu",
        )

        logger.info(f"Configuring LLM: {llm_model} via {ollama_base_url}")
        Settings.llm = Ollama(
            model=llm_model,
            base_url=ollama_base_url,
            request_timeout=60.0,
        )

        # SentenceSplitter: ~1,000-char chunks with 100-char overlap, sentence-aware
        Settings.node_parser = SentenceSplitter(chunk_size=1000, chunk_overlap=100)

        # In-memory vector index -- no external DB required
        self.index = VectorStoreIndex([])

        # Registry: doc_id -> {filename, full_text_length} for listings
        self._docs: Dict[str, Dict] = {}

        logger.info(
            f"RAGEngine ready | hybrid={'on' if use_hybrid else 'off'} | "
            f"reranker='{self.rerank_model or 'off'}'"
        )
        self._check_ollama_connection()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_ollama_connection(self) -> None:
        """Verify Ollama is reachable at startup."""
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=2)
            r.raise_for_status()
            logger.info("\u2713 Ollama connected successfully")
        except requests.exceptions.RequestException as e:
            logger.warning(f"\u26a0 Ollama not responding: {e}")
            logger.warning(f"Make sure Ollama is running at {self.ollama_url}")

    def _build_retriever(self):
        """Build a retriever based on current config.

        - Pure vector (default): cosine similarity over the VectorStoreIndex.
        - Hybrid: combines dense vector + sparse BM25 via Reciprocal Rank Fusion.
          Candidate pool is top_k * 2 from each leg; RRF re-orders them before the
          reranker (or final response synthesis) picks the top_k.
        """
        candidate_k = self.top_k * 2  # wider net before reranking narrows it down

        vector_retriever = self.index.as_retriever(similarity_top_k=candidate_k)

        if not self.use_hybrid:
            return vector_retriever

        # BM25 is rebuilt from the current docstore nodes on every query so it
        # always reflects the latest indexed content.
        all_nodes = list(self.index.docstore.docs.values())
        if not all_nodes:
            return vector_retriever

        bm25_retriever = BM25Retriever.from_defaults(
            nodes=all_nodes,
            similarity_top_k=candidate_k,
        )

        return QueryFusionRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            similarity_top_k=candidate_k,
            # num_queries=1 means: use the original query as-is, no LLM-based
            # query expansion (avoids an extra Ollama round-trip).
            num_queries=1,
            # Reciprocal Rank Fusion merges the two ranked lists.
            mode="reciprocal_rerank",
            verbose=False,
        )

    # ------------------------------------------------------------------
    # Document management
    # ------------------------------------------------------------------

    def add_document(self, filename: str, content: str) -> str:
        """Parse, embed, and index a document.

        LlamaIndex feeds the Document through SentenceSplitter -> HuggingFaceEmbedding
        automatically, then stores all resulting nodes in the in-memory VectorStoreIndex.

        Args:
            filename: Original file name (stored in node metadata).
            content:  Full text content of the document.

        Returns:
            Logical doc_id (UUID shared by all chunks of this document).
        """
        doc_id = str(uuid.uuid4())
        document = Document(
            text=content,
            metadata={"filename": filename, "doc_id": doc_id},
            id_=doc_id,
        )
        self.index.insert(document)

        ref_info = self.index.ref_doc_info.get(doc_id)
        chunk_count = len(ref_info.node_ids) if ref_info else 1
        logger.info(f"Indexed '{filename}' -> {chunk_count} chunk(s), id={doc_id}")

        self._docs[doc_id] = {
            "filename": filename,
            "full_text_length": len(content),
        }
        return doc_id

    def delete_document(self, doc_id: str) -> bool:
        """Remove all chunks belonging to a logical document from the index.

        Args:
            doc_id: The document UUID returned by add_document.

        Returns:
            True if deleted, False if doc_id was not found.
        """
        if doc_id not in self._docs:
            return False
        self.index.delete_ref_doc(doc_id, delete_from_docstore=True)
        del self._docs[doc_id]
        logger.info(f"Deleted document {doc_id}")
        return True

    def list_documents(self) -> List[Dict]:
        """Return one summary entry per logical document."""
        results = []
        for doc_id, info in self._docs.items():
            ref_info = self.index.ref_doc_info.get(doc_id)
            chunk_count = len(ref_info.node_ids) if ref_info else 0
            results.append({
                "id": doc_id,
                "text": info["filename"],
                "metadata": {"filename": info["filename"], "doc_id": doc_id},
                "full_text_length": info["full_text_length"],
                "chunk_count": chunk_count,
            })
        return results

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(self, query_text: str) -> Dict:
        """Retrieve top-k relevant chunks and generate a grounded answer.

        Pipeline:
        1. Embed the query with HuggingFaceEmbedding.
        2a. [hybrid=on]  BM25 sparse retrieval  ─┐
                                                   ├─ Reciprocal Rank Fusion → top_k*2 candidates
        2b. [hybrid=on]  Dense vector retrieval  ─┘
            [hybrid=off] Dense vector retrieval only
        3. [reranker=on] SentenceTransformerRerank cross-encoder → top_k final nodes
        4. LlamaIndex compact synthesizer stuffs chunks into a prompt → Ollama answer.

        Args:
            query_text: The user's natural-language question.

        Returns:
            Dict with keys: query, answer, sources (list of {doc_id, filename,
            similarity, preview}).
        """
        logger.info(f"Processing query: {query_text}")

        if not self._docs:
            return {
                "query": query_text,
                "answer": "No documents have been indexed yet. Please upload some documents first.",
                "sources": [],
                "error": "No documents",
            }

        retriever = self._build_retriever()

        node_postprocessors = []
        if self.rerank_model:
            node_postprocessors.append(
                SentenceTransformerRerank(
                    model=self.rerank_model,
                    top_n=self.top_k,
                )
            )

        query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            node_postprocessors=node_postprocessors,
            response_mode="compact",
        )
        response = query_engine.query(query_text)

        sources = [
            {
                "doc_id": node.metadata.get("doc_id", ""),
                "filename": node.metadata.get("filename", ""),
                "similarity": round(float(node.score or 0.0), 3),
                "preview": node.text[:300] + ("..." if len(node.text) > 300 else ""),
            }
            for node in response.source_nodes
        ]

        answer = str(response).strip()
        logger.info(f"Generated answer (length: {len(answer)})")
        return {"query": query_text, "answer": answer, "sources": sources}

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_available_models(self) -> List[str]:
        """Return the list of models available in Ollama."""
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            logger.info(f"Available models: {models}")
            return models
        except Exception as e:
            logger.error(f"Error getting models: {e}")
            return []
