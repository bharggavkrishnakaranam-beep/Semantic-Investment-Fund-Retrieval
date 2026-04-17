from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .preprocess import normalize_text


REQUIRED_COLUMNS = {
    "fund_id",
    "name",
    "type",
    "category",
    "risk_level",
    "expense_ratio",
    "return_1y",
    "return_3y",
    "return_5y",
    "sector_focus",
    "region",
    "dividend_yield",
    "esg_score",
    "style",
    "description",
    "aum_usd_mn",
    "inception_year",
}


def _parse_year(value) -> int:
    try:
        return pd.to_datetime(value, errors="coerce").year or 2000
    except Exception:
        return 2000


def _map_numeric_risk(value) -> str:
    try:
        val = float(value)
    except Exception:
        return "Medium"
    if val <= 2:
        return "Low"
    if val <= 4:
        return "Medium"
    return "High"


def normalize_fund_schema(df: pd.DataFrame) -> pd.DataFrame:
    if "fund_id" in df.columns:
        normalized = df.copy()
    elif "scheme_name" in df.columns:
        normalized = pd.DataFrame()
        temp = df.reset_index(drop=False).rename(columns={"index": "row_id"})
        normalized["fund_id"] = temp["row_id"].astype(str)
        normalized["name"] = temp["scheme_name"].astype(str)
        normalized["type"] = temp.get("sub_category", temp.get("category", "")).astype(str)
        normalized["category"] = temp.get("category", "").astype(str)
        normalized["risk_level"] = temp.get("risk_level", 0).apply(_map_numeric_risk)
        normalized["expense_ratio"] = temp.get("expense_ratio", 0.0).fillna(0.0)
        normalized["return_1y"] = temp.get("returns_1yr", 0.0).fillna(0.0)
        normalized["return_3y"] = temp.get("returns_3yr", 0.0).fillna(0.0)
        normalized["return_5y"] = temp.get("returns_5yr", 0.0).fillna(0.0)
        normalized["sector_focus"] = temp.get("sub_category", temp.get("category", "")).astype(str)
        normalized["region"] = "India"
        normalized["dividend_yield"] = 0.0
        normalized["esg_score"] = 0.0
        normalized["style"] = temp.get("sub_category", temp.get("category", "")).astype(str)
        normalized["description"] = (
            temp["scheme_name"].astype(str)
            + " by "
            + temp.get("amc_name", "").astype(str)
            + ". Category: "
            + temp.get("category", "").astype(str)
            + ". Sub-category: "
            + temp.get("sub_category", "").astype(str)
            + ". Fund manager: "
            + temp.get("fund_manager", "").astype(str)
        )
        normalized["aum_usd_mn"] = temp.get("fund_size_cr", 0.0).fillna(0.0)
        normalized["inception_year"] = (pd.Timestamp.now().year - temp.get("fund_age_yr", 0)).fillna(2000).astype(int)
    elif "Scheme_Code" in df.columns:
        normalized = pd.DataFrame()
        normalized["fund_id"] = df["Scheme_Code"].astype(str)
        normalized["name"] = df["Scheme_Name"].astype(str)
        normalized["type"] = df["Scheme_Type"].astype(str)
        normalized["category"] = df["Scheme_Category"].astype(str)
        normalized["risk_level"] = "Medium"
        normalized["expense_ratio"] = 0.0
        normalized["return_1y"] = 0.0
        normalized["return_3y"] = 0.0
        normalized["return_5y"] = 0.0
        normalized["sector_focus"] = df["Scheme_Category"].astype(str)
        normalized["region"] = "India"
        normalized["dividend_yield"] = 0.0
        normalized["esg_score"] = 0.0
        normalized["style"] = df["Scheme_NAV_Name"].fillna("core").astype(str)
        normalized["description"] = (
            df["Scheme_Name"].astype(str)
            + " by "
            + df["AMC"].astype(str)
            + ". Category: "
            + df["Scheme_Category"].astype(str)
        )
        normalized["aum_usd_mn"] = df["Average_AUM_Cr"].fillna(0.0)
        normalized["inception_year"] = df["Launch_Date"].apply(_parse_year)
    else:
        normalized = df.copy()

    # Ensure all required columns exist
    for col in REQUIRED_COLUMNS:
        if col not in normalized.columns:
            if col in {"expense_ratio", "return_1y", "return_3y", "return_5y", "dividend_yield", "esg_score"}:
                normalized[col] = 0.0
            elif col in {"aum_usd_mn", "inception_year"}:
                normalized[col] = 0
            else:
                normalized[col] = ""

    return normalized


def load_funds(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = normalize_fund_schema(df)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def build_document(row: pd.Series) -> str:
    parts = [
        row["name"],
        row["type"],
        row["category"],
        row["risk_level"],
        row["sector_focus"],
        row["region"],
        row["style"],
        row["description"],
        f"expense ratio {row['expense_ratio']}%",
        f"dividend yield {row['dividend_yield']}%",
        f"returns 1y {row['return_1y']}% 3y {row['return_3y']}% 5y {row['return_5y']}%",
    ]
    return normalize_text(" ".join(str(p) for p in parts if p is not None))


def build_corpus(df: pd.DataFrame) -> list[str]:
    return [build_document(row) for _, row in df.iterrows()]


def ensure_iterable_text(texts: Iterable[str]) -> list[str]:
    return [normalize_text(t) for t in texts]
