from __future__ import annotations

import json
import math
from pathlib import Path

from .config import DEFAULT_QRELS_JSON
from .search import search_funds


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)
    return hits / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)
    return hits / len(relevant)


def average_precision(retrieved: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for idx, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            hits += 1
            score += hits / idx
    return score / len(relevant)


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg


def load_qrels(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate(model: str = "tfidf", top_k: int = 5, qrels_path: Path | None = None):
    qrels_path = qrels_path or DEFAULT_QRELS_JSON
    qrels = load_qrels(qrels_path)

    precision_scores = []
    recall_scores = []
    ap_scores = []
    ndcg_scores = []

    for item in qrels:
        query = item["query"]
        relevant = set(item["relevant_fund_ids"])
        results = search_funds(query, top_k=top_k, model=model)
        retrieved = results["fund_id"].tolist()

        precision_scores.append(precision_at_k(retrieved, relevant, top_k))
        recall_scores.append(recall_at_k(retrieved, relevant, top_k))
        ap_scores.append(average_precision(retrieved, relevant))
        ndcg_scores.append(ndcg_at_k(retrieved, relevant, top_k))

    metrics = {
        f"precision@{top_k}": sum(precision_scores) / len(precision_scores),
        f"recall@{top_k}": sum(recall_scores) / len(recall_scores),
        "map": sum(ap_scores) / len(ap_scores),
        f"ndcg@{top_k}": sum(ndcg_scores) / len(ndcg_scores),
    }
    return metrics
