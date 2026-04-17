from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .preprocess import normalize_text


RISK_LEVELS = {"low": 0.0, "medium": 0.5, "high": 1.0}


@dataclass
class QuerySignals:
    risk_preference: str | None
    wants_income: bool
    wants_low_cost: bool
    wants_growth: bool
    wants_esg: bool
    horizon: str


INCOME_TERMS = {"income", "dividend", "yield"}
LOW_COST_TERMS = {"low cost", "cheap", "low expense", "low fee", "low fees"}
GROWTH_TERMS = {"growth", "high growth", "aggressive", "innovation"}
ESG_TERMS = {"esg", "sustainable", "sustainability", "green"}


def infer_risk_preference(text: str) -> str | None:
    if "low risk" in text or "conservative" in text or "capital preservation" in text or "low volatility" in text:
        return "low"
    if "high risk" in text or "aggressive" in text or "speculative" in text:
        return "high"
    if "balanced" in text or "moderate" in text:
        return "medium"
    return None


def infer_horizon(text: str) -> str:
    if "5 year" in text or "long term" in text or "long-term" in text:
        return "5y"
    if "1 year" in text or "short term" in text or "short-term" in text:
        return "1y"
    return "3y"


def detect_terms(text: str, terms: set[str]) -> bool:
    return any(term in text for term in terms)


def infer_query_signals(query: str) -> QuerySignals:
    text = normalize_text(query)
    return QuerySignals(
        risk_preference=infer_risk_preference(text),
        wants_income=detect_terms(text, INCOME_TERMS),
        wants_low_cost=detect_terms(text, LOW_COST_TERMS),
        wants_growth=detect_terms(text, GROWTH_TERMS),
        wants_esg=detect_terms(text, ESG_TERMS),
        horizon=infer_horizon(text),
    )


def analyze_query(query: str) -> tuple[QuerySignals, dict[str, float]]:
    signals = infer_query_signals(query)
    weights = compute_weights(signals)
    return signals, weights


def normalize_series(series: pd.Series) -> pd.Series:
    min_val = series.min()
    max_val = series.max()
    if np.isclose(max_val, min_val):
        return pd.Series([0.0] * len(series), index=series.index)
    return (series - min_val) / (max_val - min_val)


def compute_weights(signals: QuerySignals) -> dict[str, float]:
    weights = {
        "semantic": 0.6,
        "risk": 0.15 if signals.risk_preference else 0.0,
        "performance": 0.15,
        "cost": 0.1,
        "income": 0.0,
        "esg": 0.0,
    }
    if signals.wants_income:
        weights["income"] = 0.15
        weights["semantic"] -= 0.05
    if signals.wants_low_cost:
        weights["cost"] = max(weights["cost"], 0.2)
        weights["semantic"] -= 0.05
    if signals.wants_growth:
        weights["performance"] = max(weights["performance"], 0.25)
        weights["semantic"] -= 0.05
    if signals.wants_esg:
        weights["esg"] = 0.1
        weights["semantic"] -= 0.05
    total = sum(weights.values())
    if total <= 0:
        return {"semantic": 1.0}
    return {k: v / total for k, v in weights.items() if v > 0}


def risk_match_score(fund_risk: str, desired: str | None) -> float:
    if not desired:
        return 0.0
    fund_val = RISK_LEVELS.get(fund_risk.lower().strip(), 0.5)
    desired_val = RISK_LEVELS.get(desired.lower().strip(), 0.5)
    return 1.0 - abs(fund_val - desired_val)


def pick_performance_column(horizon: str) -> str:
    if horizon == "1y":
        return "return_1y"
    if horizon == "5y":
        return "return_5y"
    return "return_3y"


def rank_funds(df: pd.DataFrame, similarity_scores: dict[str, float], query: str) -> pd.DataFrame:
    signals = infer_query_signals(query)
    weights = compute_weights(signals)
    candidates = df[df["fund_id"].isin(similarity_scores.keys())].copy()
    candidates["semantic_score"] = candidates["fund_id"].map(similarity_scores)

    perf_col = pick_performance_column(signals.horizon)
    candidates["performance_score"] = normalize_series(candidates[perf_col])
    candidates["cost_score"] = 1.0 - normalize_series(candidates["expense_ratio"])
    candidates["income_score"] = normalize_series(candidates["dividend_yield"])
    candidates["risk_score"] = candidates["risk_level"].apply(
        lambda x: risk_match_score(str(x), signals.risk_preference)
    )
    candidates["esg_score_norm"] = normalize_series(candidates["esg_score"])

    total = (
        candidates["semantic_score"] * weights.get("semantic", 0.0)
        + candidates["risk_score"] * weights.get("risk", 0.0)
        + candidates["performance_score"] * weights.get("performance", 0.0)
        + candidates["cost_score"] * weights.get("cost", 0.0)
        + candidates["income_score"] * weights.get("income", 0.0)
        + candidates["esg_score_norm"] * weights.get("esg", 0.0)
    )
    candidates["final_score"] = total
    return candidates.sort_values("final_score", ascending=False)
