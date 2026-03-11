import logging
import uuid
import requests
import torch
from typing import List, Dict, Optional

# Prevent PyTorch from spawning multiple threads when called from a
# run_in_executor thread -- avoids deadlocks on macOS.
torch.set_num_threads(1)

# LangChain 1.x package layout:
#   langchain_core      — core abstractions (Documents, prompts, vectorstores, runnables)
#   langchain_huggingface — HuggingFace embedding integration
#   langchain_ollama    — Ollama LLM integration
#   langchain_community — community retrievers (BM25)
#   langchain_classic   — classic chain patterns (EnsembleRetriever, rerankers, chains)
#   langchain_text_splitters — text splitting utilities
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import CrossEncoderReranker
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain

logger = logging.getLogger(__name__)

# Silence verbose third-party loggers
for _log in ("langchain", "langchain_core", "langchain_community", "langchain_classic"):
    logging.getLogger(_log).setLevel(logging.WARNING)


class RAGEngine:
    """RAG Engine powered by LangChain 1.x.

    Pipeline:
    - RecursiveCharacterTextSplitter  — sentence-aware chunking (1 000 chars, 100 overlap)
    - HuggingFaceEmbeddings           — dense bi-encoder (all-MiniLM-L6-v2, 384-dim)
    - InMemoryVectorStore             — in-memory dense vector store
    - BM25Retriever                   — sparse keyword retrieval leg
    - EnsembleRetriever               — hybrid = dense + BM25, weighted (0.5 / 0.5)
    - CrossEncoderReranker            — cross-encoder precision pass (ms-marco-MiniLM-L-2-v2)
    - ContextualCompressionRetriever  — wraps retriever + reranker into one interface
    - create_stuff_documents_chain    — LCEL chain: context-stuffed prompt → ChatOllama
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
        self.top_k = top_k
        self.use_hybrid = use_hybrid
        self.rerank_model = rerank_model.strip() if rerank_model else ""
        self.ollama_url = ollama_base_url

        # --- Embeddings (bi-encoder, 384-dim, CPU) ---
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # --- Vector store (in-memory, no external DB) ---
        self.vector_store = InMemoryVectorStore(embedding=self.embeddings)

        # --- Text splitter ---
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # --- LLM ---
        logger.info(f"Configuring LLM: {llm_model} via {ollama_base_url}")
        self.llm = ChatOllama(
            model=llm_model,
            base_url=ollama_base_url,
            timeout=60,
        )

        # --- RAG prompt ---
        self._prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a helpful assistant. Answer the user's question using "
                "only the provided context. If the context does not contain "
                "enough information, say so clearly.\n\nContext:\n{context}",
            ),
            ("human", "{input}"),
        ])

        # --- Cross-encoder reranker (lazy-loaded on first query) ---
        self._cross_encoder_model = None

        # --- Document registry: doc_id → {filename, chunk_ids, full_text_length} ---
        self._docs: Dict[str, Dict] = {}

        # --- All current chunks kept in sync for BM25 rebuild ---
        self._all_chunks: List[Document] = []

        logger.info(
            f"RAGEngine ready | hybrid={'on' if use_hybrid else 'off'} | "
            f"reranker='{self.rerank_model or 'off'}'"
        )
        self._check_ollama_connection()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_ollama_connection(self) -> None:
        """Warn at startup if Ollama is not reachable."""
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=2)
            r.raise_for_status()
            logger.info("\u2713 Ollama connected successfully")
        except requests.exceptions.RequestException as e:
            logger.warning(f"\u26a0 Ollama not responding: {e}")
            logger.warning(f"Make sure Ollama is running at {self.ollama_url}")

    def _get_cross_encoder(self):
        """Lazy-load the HuggingFace cross-encoder on first use."""
        if self._cross_encoder_model is None and self.rerank_model:
            from langchain_community.cross_encoders import HuggingFaceCrossEncoder
            logger.info(f"Loading cross-encoder: {self.rerank_model}")
            self._cross_encoder_model = HuggingFaceCrossEncoder(
                model_name=self.rerank_model
            )
        return self._cross_encoder_model

    def _build_retriever(self):
        """Assemble the retriever chain based on current config.

        Retrieval strategy:
        - hybrid=on : EnsembleRetriever merges dense vector + BM25 (weights 0.5/0.5).
                      Each leg fetches top_k*2 candidates; the ensemble deduplicates
                      and re-scores before the reranker (or synthesis) chooses top_k.
        - hybrid=off: Plain VectorStoreRetriever (cosine similarity only).

        Reranking (when rerank_model is set):
        - CrossEncoderReranker scores every (query, chunk) pair jointly.
        - ContextualCompressionRetriever wraps the base retriever + reranker into
          a single Retriever interface, so the rest of the chain stays unchanged.
        """
        candidate_k = self.top_k * 2

        vector_retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": candidate_k},
        )

        if self.use_hybrid and self._all_chunks:
            bm25_retriever = BM25Retriever.from_documents(
                self._all_chunks,
                k=candidate_k,
            )
            base_retriever = EnsembleRetriever(
                retrievers=[vector_retriever, bm25_retriever],
                weights=[0.5, 0.5],
            )
        else:
            base_retriever = vector_retriever

        if self.rerank_model:
            reranker = CrossEncoderReranker(
                model=self._get_cross_encoder(),
                top_n=self.top_k,
            )
            return ContextualCompressionRetriever(
                base_compressor=reranker,
                base_retriever=base_retriever,
            )

        return base_retriever

    # ------------------------------------------------------------------
    # Document management
    # ------------------------------------------------------------------

    def add_document(self, filename: str, content: str) -> str:
        """Chunk, embed, and index a document.

        RecursiveCharacterTextSplitter splits the text into overlapping chunks,
        HuggingFaceEmbeddings encodes them, and InMemoryVectorStore stores
        the resulting vectors. The chunk IDs returned by add_documents() are
        tracked in _docs for deletion and BM25 rebuild.

        Args:
            filename: Original file name (stored in chunk metadata).
            content:  Full text content of the document.

        Returns:
            Logical doc_id (UUID shared across all chunks of this document).
        """
        doc_id = str(uuid.uuid4())
        chunks = self.splitter.create_documents(
            texts=[content],
            metadatas=[{"filename": filename, "doc_id": doc_id}],
        )
        chunk_ids = self.vector_store.add_documents(chunks)

        # Tag each chunk with its store ID so it can be found during BM25 lookups
        for chunk, cid in zip(chunks, chunk_ids):
            chunk.metadata["_chunk_id"] = cid

        self._all_chunks.extend(chunks)
        self._docs[doc_id] = {
            "filename": filename,
            "full_text_length": len(content),
            "chunk_ids": chunk_ids,
        }
        logger.info(f"Indexed '{filename}' \u2192 {len(chunks)} chunk(s), id={doc_id}")
        return doc_id

    def delete_document(self, doc_id: str) -> bool:
        """Remove all chunks belonging to a logical document.

        Deletes from InMemoryVectorStore by chunk IDs and purges the
        corresponding entries from _all_chunks (used by BM25).

        Args:
            doc_id: The document UUID returned by add_document.

        Returns:
            True if deleted, False if doc_id was not found.
        """
        if doc_id not in self._docs:
            return False
        chunk_ids = self._docs[doc_id]["chunk_ids"]
        self.vector_store.delete(ids=chunk_ids)
        self._all_chunks = [
            c for c in self._all_chunks if c.metadata.get("doc_id") != doc_id
        ]
        del self._docs[doc_id]
        logger.info(f"Deleted document {doc_id}")
        return True

    def list_documents(self) -> List[Dict]:
        """Return one summary entry per logical document."""
        return [
            {
                "id": doc_id,
                "text": info["filename"],
                "metadata": {"filename": info["filename"], "doc_id": doc_id},
                "full_text_length": info["full_text_length"],
                "chunk_count": len(info["chunk_ids"]),
            }
            for doc_id, info in self._docs.items()
        ]

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(self, query_text: str) -> Dict:
        """Retrieve relevant chunks and generate a grounded answer.

        Full pipeline per query:
        1. Build retriever (EnsembleRetriever or VectorStoreRetriever).
        2. [reranker=on] ContextualCompressionRetriever applies CrossEncoderReranker,
           reducing top_k*2 candidates to the final top_k.
        3. Fetch cosine-similarity scores from the vector store for source display.
        4. create_stuff_documents_chain (LCEL): formats docs into the prompt context
           and invokes ChatOllama to generate the answer string.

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

        # Step 1 + 2: Retrieve and optionally rerank
        retriever = self._build_retriever()
        retrieved_docs = retriever.invoke(query_text)
        final_docs = retrieved_docs[:self.top_k]

        # Step 3: Gather vector similarity scores for source attribution display
        # InMemoryVectorStore supports similarity_search_with_score (raw inner-product
        # scores on normalized embeddings) but not similarity_search_with_relevance_scores
        scored = self.vector_store.similarity_search_with_score(
            query_text, k=self.top_k * 2
        )
        score_map = {doc.page_content: float(score) for doc, score in scored}

        # Step 4: Generate answer via LCEL chain
        doc_chain = create_stuff_documents_chain(self.llm, self._prompt)
        answer = doc_chain.invoke({"input": query_text, "context": final_docs})

        sources = [
            {
                "doc_id": doc.metadata.get("doc_id", ""),
                "filename": doc.metadata.get("filename", ""),
                "similarity": round(score_map.get(doc.page_content, 0.0), 3),
                "preview": doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""),
            }
            for doc in final_docs
        ]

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
