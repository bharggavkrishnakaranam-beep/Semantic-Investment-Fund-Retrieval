from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class BaseEmbedder:
    def fit(self, texts: list[str]):
        raise NotImplementedError

    def encode(self, texts: list[str]):
        raise NotImplementedError


@dataclass
class TfidfEmbedder(BaseEmbedder):
    max_features: int = 5000
    ngram_range: tuple[int, int] = (1, 2)
    stop_words: str | None = "english"

    def __post_init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            stop_words=self.stop_words,
        )

    def fit(self, texts: list[str]):
        return self.vectorizer.fit_transform(texts)

    def encode(self, texts: list[str]):
        return self.vectorizer.transform(texts)


@dataclass
class SentenceTransformerEmbedder(BaseEmbedder):
    model_name: str = "all-MiniLM-L6-v2"
    _model: Any | None = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts: list[str]):
        model = self._load()
        return model.encode(texts, normalize_embeddings=True)

    def encode(self, texts: list[str]):
        model = self._load()
        return model.encode(texts, normalize_embeddings=True)


def has_sentence_transformers() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except Exception:
        return False


def get_embedder(model: str) -> BaseEmbedder:
    model_key = (model or "").lower().strip()
    if model_key in {"sbert", "sentence-transformer", "sentence_transformers", "sentence"}:
        if not has_sentence_transformers():
            raise ImportError(
                "sentence-transformers is not installed. Install requirements-full.txt or use --model tfidf."
            )
        return SentenceTransformerEmbedder()
    if model_key in {"auto", "best"}:
        if has_sentence_transformers():
            return SentenceTransformerEmbedder()
        return TfidfEmbedder()
    return TfidfEmbedder()


def to_dense(matrix):
    if hasattr(matrix, "toarray"):
        return matrix.toarray()
    return np.asarray(matrix)
