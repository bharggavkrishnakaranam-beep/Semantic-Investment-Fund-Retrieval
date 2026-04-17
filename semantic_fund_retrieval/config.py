from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_FUNDS_CSV = DATA_DIR / "comprehensive_mutual_funds_data.csv"
DEFAULT_QRELS_JSON = DATA_DIR / "queries.json"

DEFAULT_TOP_K = 5
DEFAULT_MODEL = "tfidf"
