import logging
import uuid
import requests
from typing import List, Dict
from embeddings import EmbeddingGenerator
from vector_store import InMemoryVectorStore

logger = logging.getLogger(__name__)

class RAGEngine:
    """Main RAG Engine that orchestrates embedding, storage, and retrieval"""
    
    def __init__(self, 
                 ollama_base_url: str = "http://localhost:11434",
                 llm_model: str = "deepseek-r1",
                 embedding_model: str = "all-MiniLM-L6-v2",
                 top_k: int = 3):
        """
        Initialize the RAG Engine
        
        Args:
            ollama_base_url: URL where Ollama is running
            llm_model: LLM model to use in Ollama
            embedding_model: Embedding model from HuggingFace
            top_k: Number of documents to retrieve for context
        """
        self.ollama_url = ollama_base_url
        self.llm_model = llm_model
        self.top_k = top_k
        
        # Initialize embedding generator
        logger.info(f"Initializing embedding generator with model: {embedding_model}")
        self.embedding_generator = EmbeddingGenerator(embedding_model)
        
        # Initialize vector store
        self.vector_store = InMemoryVectorStore(
            embedding_dim=self.embedding_generator.embedding_dim
        )
        
        # Check Ollama connection
        self._check_ollama_connection()
    
    def _check_ollama_connection(self):
        """Check if Ollama is running"""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=2)
            response.raise_for_status()
            logger.info("✓ Ollama connected successfully")
        except requests.exceptions.RequestException as e:
            logger.warning(f"⚠ Ollama not responding: {e}")
            logger.warning(f"Make sure Ollama is running at {self.ollama_url}")
    
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
        """
        Split text into overlapping chunks, preferring sentence boundaries.

        Args:
            text: Source text
            chunk_size: Approximate max characters per chunk
            overlap: Characters of overlap between consecutive chunks

        Returns:
            List of text chunks
        """
        if len(text) <= chunk_size:
            return [text]

        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                # Prefer to break at a sentence boundary
                bp = text.rfind('. ', start, end)
                if bp > start:
                    end = bp + 2  # include the period and space
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            # Advance start with overlap, but if the chunk was too small
            # (smaller than overlap), skip past it entirely to prevent
            # creating hundreds of tiny overlapping micro-chunks.
            next_start = end - overlap
            start = next_start if next_start > start else end

        return chunks

    def add_document(self, filename: str, content: str) -> str:
        """
        Add a document to the RAG system, splitting it into overlapping chunks.

        Args:
            filename: Name of the document
            content: Document content

        Returns:
            Logical document ID (shared by all chunks)
        """
        doc_id = str(uuid.uuid4())
        chunks = self._chunk_text(content)
        logger.info(f"Adding document: {filename} → {len(chunks)} chunk(s)")

        # Embed all chunks in a single batch (one model forward-pass) for efficiency
        embeddings = self.embedding_generator.embed_batch(chunks)

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            self.vector_store.add(
                text=chunk,
                embedding=embedding,
                metadata={'filename': filename, 'doc_id': doc_id, 'chunk_index': i}
            )

        logger.info(f"Document indexed with ID: {doc_id}")
        return doc_id
    
    def query(self, query_text: str) -> Dict:
        """
        Query the RAG system
        
        Args:
            query_text: The question or query
            
        Returns:
            Dictionary with answer and sources
        """
        logger.info(f"Processing query: {query_text}")
        
        if len(self.vector_store) == 0:
            return {
                'query': query_text,
                'answer': 'No documents have been indexed yet. Please upload some documents first.',
                'sources': [],
                'error': 'No documents'
            }
        
        # Generate embedding for the query
        query_embedding = self.embedding_generator.embed_text(query_text)
        
        # Retrieve relevant documents
        relevant_docs = self.vector_store.search(query_embedding, top_k=self.top_k)
        
        if not relevant_docs:
            return {
                'query': query_text,
                'answer': 'No relevant documents found.',
                'sources': [],
                'error': 'No relevant documents'
            }
        
        # Build context from retrieved documents (use full chunk text)
        context = "\n\n".join([
            f"Document {i+1}:\n{text}"
            for i, (_, text, _) in enumerate(relevant_docs)
        ])
        
        # Generate answer using Ollama
        answer = self._generate_answer(query_text, context)
        
        # Format sources – use chunk metadata to surface the original filename
        sources = [
            {
                'doc_id': self.vector_store.documents.get(doc_id, {}).get('metadata', {}).get('doc_id', doc_id),
                'filename': self.vector_store.documents.get(doc_id, {}).get('metadata', {}).get('filename', ''),
                'similarity': round(float(similarity), 3),
                'preview': text[:300] + ('...' if len(text) > 300 else '')
            }
            for doc_id, text, similarity in relevant_docs
        ]
        
        return {
            'query': query_text,
            'answer': answer,
            'sources': sources
        }
    
    def _generate_answer(self, query: str, context: str) -> str:
        """
        Generate an answer using Ollama
        
        Args:
            query: User query
            context: Context from retrieved documents
            
        Returns:
            Generated answer
        """
        prompt = f"""You are a helpful assistant. Answer the following question using ONLY the provided context. 
If the context doesn't contain relevant information, say so.

Context:
{context}

Question: {query}

Answer:"""
        
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.llm_model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.7
                },
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            answer = result.get('response', '').strip()
            
            logger.info(f"Generated answer (length: {len(answer)})")
            return answer
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error calling Ollama: {e}")
            return f"Error generating answer: {e}"
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete all chunks belonging to a logical document."""
        count = self.vector_store.delete_by_doc_id(doc_id)
        if count == 0:
            # Fallback: try deleting a raw chunk entry (legacy / un-chunked)
            return self.vector_store.delete(doc_id)
        return True

    def list_documents(self) -> List[Dict]:
        """List all indexed documents (one entry per logical document)."""
        return self.vector_store.list_documents()
    
    def get_available_models(self) -> List[str]:
        """Get list of available Ollama models"""
        try:
            response = requests.get(
                f"{self.ollama_url}/api/tags",
                timeout=5
            )
            response.raise_for_status()
            
            data = response.json()
            models = [model['name'] for model in data.get('models', [])]
            logger.info(f"Available models: {models}")
            return models
            
        except Exception as e:
            logger.error(f"Error getting models: {e}")
            return []
