"""Retriever interface for RAG."""

from __future__ import annotations

from .embeddings import EmbeddingModel
from .vector_store import FaissVectorStore


class Retriever:
    """Retrieve relevant chunks for a user query."""

    def __init__(self, embedding_model: EmbeddingModel, vector_store: FaissVectorStore):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Return ranked retrieval results."""
        query_embedding = self.embedding_model.encode([query])
        results = self.vector_store.search(query_embedding, top_k=top_k)
        return [
            {
                "rank": r["rank"],
                "score": r["score"],
                "source": r["source"],
                "chunk_id": r["chunk_id"],
                "text": r["text"],
            }
            for r in results
        ]

