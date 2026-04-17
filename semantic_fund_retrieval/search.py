from __future__ import annotations

from pathlib import Path

from .config import DEFAULT_FUNDS_CSV
from .data import build_corpus, load_funds
from .embeddings import get_embedder
from .index import VectorIndex
from .preprocess import normalize_text
from .rank import rank_funds


def search_funds_df(
    df,
    query: str,
    top_k: int = 5,
    model: str = "tfidf",
):
    if df.empty:
        return df.copy()
    corpus = build_corpus(df)

    embedder = get_embedder(model)
    doc_vectors = embedder.fit(corpus)
    index = VectorIndex().fit(doc_vectors, df["fund_id"].tolist())

    query_vec = embedder.encode([normalize_text(query)])
    candidate_k = min(max(top_k * 4, top_k), len(df))
    initial = index.search(query_vec, top_k=candidate_k)
    similarity = {fund_id: score for fund_id, score in initial}

    ranked = rank_funds(df, similarity, query)
    return ranked.head(top_k)


def search_funds(
    query: str,
    top_k: int = 5,
    model: str = "tfidf",
    data_path: Path | None = None,
):
    data_path = data_path or DEFAULT_FUNDS_CSV
    df = load_funds(data_path)
    return search_funds_df(df, query=query, top_k=top_k, model=model)
