from __future__ import annotations
from typing import List, Dict, Any, Optional
import numpy as np
import faiss

from .embeddings import EmbeddingModel


class VectorIndex:
    def __init__(self, embedding_model: EmbeddingModel) -> None:
        self.embedding_model = embedding_model
        self.index: Optional[faiss.Index] = None
        self.chunks: List[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def build(self, chunks: List[str]) -> None:
        self.chunks = chunks
        if not chunks:
            self.index = None
            self.embeddings = None
            return
        embeddings = self.embedding_model.encode(chunks)  # already float32 and normalized
        self.embeddings = embeddings
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.index is None or not self.chunks:
            return []
        q = self.embedding_model.encode_query(query).reshape(1, -1)
        scores, idxs = self.index.search(q, min(top_k, len(self.chunks)))
        scores = scores[0]
        idxs = idxs[0]
        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores, idxs):
            if idx == -1:
                continue
            results.append({
                "text": self.chunks[idx],
                "score": float(score),
                "index": int(idx),
            })
        return results
