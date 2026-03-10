import numpy as np
from typing import List, Dict, Tuple
import uuid
import logging

logger = logging.getLogger(__name__)

class InMemoryVectorStore:
    """Simple in-memory vector store for RAG"""
    
    def __init__(self, embedding_dim: int = 384):
        """
        Initialize the vector store
        
        Args:
            embedding_dim: Dimension of embeddings
        """
        self.embedding_dim = embedding_dim
        self.documents: Dict[str, Dict] = {}  # id -> {text, embedding, metadata}
        self.embeddings: Dict[str, np.ndarray] = {}
    
    def add(self, text: str, embedding: np.ndarray, metadata: Dict = None) -> str:
        """
        Add a document to the store
        
        Args:
            text: Document text
            embedding: Embedding vector
            metadata: Optional metadata
            
        Returns:
            Document ID
        """
        doc_id = str(uuid.uuid4())
        
        if len(embedding) != self.embedding_dim:
            raise ValueError(f"Embedding dimension mismatch: expected {self.embedding_dim}, got {len(embedding)}")
        
        self.documents[doc_id] = {
            'text': text,
            'metadata': metadata or {}
        }
        self.embeddings[doc_id] = embedding.astype(np.float32)
        
        logger.info(f"Added document {doc_id}")
        return doc_id
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[str, str, float]]:
        """
        Search for similar documents
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of (doc_id, text, similarity_score) tuples
        """
        if not self.embeddings:
            return []
        
        if len(query_embedding) != self.embedding_dim:
            raise ValueError(f"Query embedding dimension mismatch")
        
        # Calculate similarities
        similarities = []
        for doc_id, embedding in self.embeddings.items():
            similarity = self._cosine_similarity(query_embedding, embedding)
            similarities.append((doc_id, similarity))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Return top_k results
        results = []
        for doc_id, similarity in similarities[:top_k]:
            text = self.documents[doc_id]['text']
            results.append((doc_id, text, similarity))
        
        return results
    
    def get(self, doc_id: str) -> Dict:
        """Get a document by ID"""
        return self.documents.get(doc_id)
    
    def delete(self, doc_id: str) -> bool:
        """Delete a document"""
        if doc_id in self.documents:
            del self.documents[doc_id]
            del self.embeddings[doc_id]
            logger.info(f"Deleted document {doc_id}")
            return True
        return False
    
    def delete_by_doc_id(self, doc_id: str) -> int:
        """
        Delete all chunks belonging to a logical document.

        Args:
            doc_id: Document ID stored in chunk metadata

        Returns:
            Number of chunks deleted
        """
        ids_to_delete = [
            chunk_id
            for chunk_id, doc in self.documents.items()
            if doc.get('metadata', {}).get('doc_id') == doc_id
        ]
        for chunk_id in ids_to_delete:
            del self.documents[chunk_id]
            del self.embeddings[chunk_id]
        if ids_to_delete:
            logger.info(f"Deleted {len(ids_to_delete)} chunk(s) for doc_id={doc_id}")
        return len(ids_to_delete)

    def list_documents(self) -> List[Dict]:
        """List unique logical documents, grouping chunks by their doc_id."""
        seen: Dict[str, Dict] = {}
        for chunk_id, doc in self.documents.items():
            meta = doc.get('metadata', {})
            # Fall back to chunk_id for un-chunked legacy entries
            logical_id = meta.get('doc_id', chunk_id)
            if logical_id not in seen:
                seen[logical_id] = {
                    'id': logical_id,
                    'text': doc.get('text', '')[:100] + '...',
                    'metadata': meta,
                    'full_text_length': len(doc.get('text', '')),
                    'chunk_count': 1,
                }
            else:
                seen[logical_id]['full_text_length'] += len(doc.get('text', ''))
                seen[logical_id]['chunk_count'] += 1
        return list(seen.values())

    def list_all(self) -> List[Dict]:
        """Alias for list_documents – kept for backwards compatibility."""
        return self.list_documents()
    
    def clear(self):
        """Clear all documents"""
        self.documents.clear()
        self.embeddings.clear()
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(vec1, vec2) / (norm1 * norm2))
    
    def __len__(self) -> int:
        """Get number of documents"""
        return len(self.documents)
