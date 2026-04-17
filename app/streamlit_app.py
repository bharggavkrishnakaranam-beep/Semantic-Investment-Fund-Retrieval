from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import streamlit as st
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Streamlit is not installed. Install requirements-full.txt to run the UI."
    ) from exc

import pandas as pd

from semantic_fund_retrieval.config import DEFAULT_FUNDS_CSV
from semantic_fund_retrieval.data import load_funds
from semantic_fund_retrieval.rank import analyze_query
from semantic_fund_retrieval.search import search_funds_df


st.set_page_config(page_title="Semantic Fund Retrieval", page_icon="SF", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    .stApp {
        background: #000000;
        color: #f8fafc;
        font-family: "IBM Plex Sans", sans-serif;
        font-size: 115%;
    }

    .app-title {
        font-family: "Space Grotesk", sans-serif;
        font-weight: 700;
        font-size: 1.35rem;
        letter-spacing: 0.08em;
        color: #ef4444;
        text-transform: uppercase;
        margin: 10px 0 6px 0;
    }

    .title-wrap {
        display: inline-block;
        margin: 10px 0 24px 8px;
    }

    .app-desc {
        font-size: 0.85rem;
        color: #e2e8f0;
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-radius: 6px;
        padding: 6px 10px;
        width: 100%;
        box-sizing: border-box;
    }

    .panel-wrap {
        display: flex;
        justify-content: center;
        margin: 10px 0 24px 0;
    }

    .search-panel {
        width: min(980px, 95%);
        border-radius: 14px;
        padding: 18px 20px;
        background: rgba(15, 23, 42, 0.7);
        box-shadow: 0 16px 35px rgba(0, 0, 0, 0.45);
    }

    .panel-divider {
        height: 100%;
        min-height: 160px;
        border-left: none;
        margin: 0 auto;
    }

    .section-outline {
        border: none;
        border-radius: 12px;
        padding: 12px 14px;
        background: rgba(2, 6, 23, 0.35);
    }

    .card {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.4);
    }

    .disclaimer {
        font-size: 0.85rem;
        color: #94a3b8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="title-wrap">
        <div class="app-title">Semantic Investment Fund Retrieval</div>
        <div class="app-desc">Semantic search and ranking for mutual funds and ETFs using NLP.</div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def cached_funds() -> pd.DataFrame:
    return load_funds(DEFAULT_FUNDS_CSV)


def summarize_signals(signals) -> str:
    parts = []
    if signals.risk_preference:
        parts.append(f"risk: {signals.risk_preference}")
    if signals.wants_income:
        parts.append("income focus")
    if signals.wants_low_cost:
        parts.append("low cost")
    if signals.wants_growth:
        parts.append("growth focus")
    if signals.wants_esg:
        parts.append("ESG focus")
    parts.append(f"horizon: {signals.horizon}")
    return ", ".join(parts)


def build_reasons(row: pd.Series, weights: dict[str, float]) -> str:
    mapping = {
        "semantic_score": ("semantic match", "semantic"),
        "performance_score": ("performance", "performance"),
        "cost_score": ("low cost", "cost"),
        "income_score": ("income", "income"),
        "risk_score": ("risk fit", "risk"),
        "esg_score_norm": ("ESG", "esg"),
    }
    contribs = []
    for col, (label, key) in mapping.items():
        weight = weights.get(key, 0.0)
        if weight <= 0:
            continue
        value = float(row.get(col, 0.0))
        contribs.append((weight * value, label))
    contribs.sort(reverse=True)
    return ", ".join(label for _, label in contribs[:2])


funds = cached_funds()

if "query_input" not in st.session_state:
    st.session_state.query_input = "low-risk retirement income fund"

st.markdown('<div class="panel-wrap"><div class="search-panel">', unsafe_allow_html=True)
panel_left, panel_divider, panel_right = st.columns([2, 0.08, 1])
with panel_left:
    st.markdown("<div class='section-outline'>", unsafe_allow_html=True)
    query = st.text_input(
        "Describe the fund you want",
        key="query_input",
        help="Try natural language like 'low-risk retirement income fund' or 'technology focused high growth ETF'.",
    )
    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
    search_now = st.button("Search", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with panel_divider:
    st.markdown("<div class='panel-divider'></div>", unsafe_allow_html=True)

with panel_right:
    st.markdown("<div class='section-outline'>", unsafe_allow_html=True)
    st.subheader("Advanced settings")
    with st.expander("Advanced settings", expanded=False):
        st.caption(
            "Embeddings turn text into vectors so similar queries and fund descriptions are near each other. "
            "TF-IDF is fast and keyword-focused; SBERT captures deeper meaning but is heavier."
        )
        model = st.selectbox("Embedding model", ["tfidf", "auto", "sbert"], index=0)
        top_k = st.slider("Top K", min_value=3, max_value=10, value=5)
        show_scores = st.checkbox("Show score breakdown", value=False)
    st.markdown(
        "<p class='disclaimer'>Not investment advice. Use this demo for research and educational purposes.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)
st.markdown("</div></div>", unsafe_allow_html=True)

if "results" not in st.session_state:
    st.session_state.results = None
    st.session_state.last_query = None
    st.session_state.last_signals = None
    st.session_state.last_weights = None

query = st.session_state.query_input.strip()

if query:
    if search_now or st.session_state.results is None or query != st.session_state.last_query:
        with st.spinner("Retrieving funds..."):
            results = search_funds_df(funds, query=query, top_k=top_k, model=model)
        signals, weights = analyze_query(query)
        results = results.copy()
        results["why_recommended"] = results.apply(build_reasons, axis=1, weights=weights)

        st.session_state.results = results
        st.session_state.last_query = query
        st.session_state.last_signals = signals
        st.session_state.last_weights = weights

if st.session_state.results is not None:
    results = st.session_state.results
    signals = st.session_state.last_signals
    weights = st.session_state.last_weights

    st.markdown("## Results")
    st.info(f"Query intent detected: {summarize_signals(signals)}")

    top_pick = results.iloc[0]
    metrics_cols = st.columns(3)
    metrics_cols[0].metric("Top match", top_pick["name"], top_pick["category"])
    metrics_cols[1].metric("Avg expense ratio", f"{results['expense_ratio'].mean():.2f}%")
    metrics_cols[2].metric("Avg 3Y return", f"{results['return_3y'].mean():.2f}%")

    base_cols = [
        "fund_id",
        "name",
        "category",
        "risk_level",
        "expense_ratio",
        "return_3y",
        "dividend_yield",
        "why_recommended",
        "final_score",
    ]
    if show_scores:
        score_cols = [
            "semantic_score",
            "performance_score",
            "cost_score",
            "income_score",
            "risk_score",
            "esg_score_norm",
        ]
        display_cols = base_cols + score_cols
    else:
        display_cols = base_cols

    st.dataframe(results[display_cols], use_container_width=True)

    chart_data = results.set_index("name")["final_score"]
    st.bar_chart(chart_data, height=240)

    st.download_button(
        "Download results as CSV",
        results.to_csv(index=False),
        file_name="fund_results.csv",
        mime="text/csv",
    )

    st.markdown("## Compare funds")
    options = results["fund_id"].tolist()
    selected = st.multiselect("Pick funds to compare", options)
    if selected:
        compare_cols = [
            "fund_id",
            "name",
            "category",
            "risk_level",
            "expense_ratio",
            "return_1y",
            "return_3y",
            "return_5y",
            "dividend_yield",
            "esg_score",
            "sector_focus",
            "region",
        ]
        st.dataframe(results[results["fund_id"].isin(selected)][compare_cols])
else:
    st.warning("Enter a query to start searching.")

st.divider()

st.subheader("Example queries")
st.write(
    "- technology focused high growth etf\n"
    "- dividend value stocks with steady income\n"
    "- esg balanced global allocation\n"
    "- inflation protected bond fund"
)
