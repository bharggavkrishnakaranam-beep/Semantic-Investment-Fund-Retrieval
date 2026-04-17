from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class VectorIndex:
    def __init__(self):
        self.embeddings = None
        self.ids: list[str] = []

    def fit(self, embeddings, ids: list[str]):
        self.embeddings = embeddings
        self.ids = list(ids)
        return self

    def search(self, query_vector, top_k: int = 5) -> list[tuple[str, float]]:
        if self.embeddings is None:
            raise ValueError("Index is empty. Call fit() first.")
        sims = cosine_similarity(query_vector, self.embeddings).flatten()
        if top_k >= len(sims):
            top_idx = np.argsort(-sims)
        else:
            top_idx = np.argpartition(-sims, top_k - 1)[:top_k]
            top_idx = top_idx[np.argsort(-sims[top_idx])]
        return [(self.ids[i], float(sims[i])) for i in top_idx]
