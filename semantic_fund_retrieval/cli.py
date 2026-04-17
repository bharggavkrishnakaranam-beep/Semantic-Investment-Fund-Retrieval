from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DEFAULT_FUNDS_CSV, DEFAULT_QRELS_JSON
from .evaluate import evaluate
from .search import search_funds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Semantic investment fund retrieval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search_parser = subparsers.add_parser("search", help="Run a semantic fund search")
    search_parser.add_argument("--query", required=True, help="Natural language query")
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument("--model", default="tfidf", help="tfidf | sbert | auto")
    search_parser.add_argument("--data", type=Path, default=DEFAULT_FUNDS_CSV)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate retrieval metrics")
    eval_parser.add_argument("--top-k", type=int, default=5)
    eval_parser.add_argument("--model", default="tfidf", help="tfidf | sbert | auto")
    eval_parser.add_argument("--qrels", type=Path, default=DEFAULT_QRELS_JSON)

    return parser


def render_results(df):
    cols = [
        "fund_id",
        "name",
        "category",
        "risk_level",
        "expense_ratio",
        "return_3y",
        "dividend_yield",
        "final_score",
    ]
    view = df[cols].copy()
    view["final_score"] = view["final_score"].round(4)
    view["return_3y"] = view["return_3y"].round(2)
    view["expense_ratio"] = view["expense_ratio"].round(2)
    view["dividend_yield"] = view["dividend_yield"].round(2)
    return view


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "search":
        results = search_funds(
            query=args.query,
            top_k=args.top_k,
            model=args.model,
            data_path=args.data,
        )
        view = render_results(results)
        print(view.to_string(index=False))
        return 0

    if args.command == "evaluate":
        metrics = evaluate(model=args.model, top_k=args.top_k, qrels_path=args.qrels)
        print(json.dumps(metrics, indent=2))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
