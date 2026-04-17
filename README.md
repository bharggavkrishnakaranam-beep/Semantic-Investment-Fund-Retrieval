# Semantic Investment Fund Retrieval

This project implements the report's semantic fund retrieval system: a pipeline that ingests fund data, builds NLP embeddings, performs vector similarity search, and re-ranks results with financial signals like risk, performance, and expense ratio.

## Architecture

1. Data ingestion and preprocessing
2. Document construction (structured + unstructured fields)
3. Embedding generation (TF-IDF baseline or Sentence-BERT)
4. Vector indexing and similarity search
5. Hybrid ranking (semantic + risk + performance + cost + income)
6. Evaluation metrics (Precision@K, Recall, MAP, NDCG)
7. Optional Streamlit UI with filters and explanations

## Quickstart

```bash
cd /Users/karanambhargavkrishna/Documents/New\ project/semantic-fund-retrieval
python3 -m venv .venv
source .venv/bin/activate
pip install -r /Users/karanambhargavkrishna/Documents/New\ project/semantic-fund-retrieval/requirements.txt

# Run a search
python -m semantic_fund_retrieval search --query "low-risk retirement income fund" --top-k 5

# Evaluate retrieval quality on sample qrels
python -m semantic_fund_retrieval evaluate --top-k 5
```

## Semantic Embeddings (Optional)

Install the full stack if you want Sentence-BERT embeddings, FAISS indexing, and the Streamlit UI:

```bash
pip install -r /Users/karanambhargavkrishna/Documents/New\ project/semantic-fund-retrieval/requirements-full.txt

# Semantic embeddings
python -m semantic_fund_retrieval search --query "technology focused high growth etf" --model sbert

# UI (filters, explanations, comparisons)
streamlit run /Users/karanambhargavkrishna/Documents/New\ project/semantic-fund-retrieval/app/streamlit_app.py
```

## Data

Sample data lives in `data/funds.csv` and is intentionally synthetic. Replace it with real fund data from your preferred source (Kaggle, Yahoo Finance exports, internal datasets, etc.).

Expected columns:

- `fund_id`, `name`, `type`, `category`, `risk_level`, `expense_ratio`, `return_1y`, `return_3y`, `return_5y`
- `sector_focus`, `region`, `dividend_yield`, `esg_score`, `style`, `description`, `aum_usd_mn`, `inception_year`

## Notes

- The hybrid ranker interprets intent from the query (risk level, growth, income, ESG, and cost sensitivity).
- Results are explainable via the intermediate score columns in `semantic_fund_retrieval/rank.py`.
- This is a research scaffold; for production, add governance, compliance, and live market data pipelines.
