"""Chemins du projet, utilisables depuis les scripts et les notebooks."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"
FIGURES = ROOT / "reports" / "figures"

CORD_DIR = RAW / "cord"
AMURD_DIR = RAW / "amurd"
CORU_DIR = RAW / "coru"
SROIE_DIR = RAW / "sroie"

TEST_IDS_FILE = SPLITS / "test_ids.json"

MODELS_DIR = ROOT / "models"
CATEGORY_MODEL = MODELS_DIR / "category_logreg.joblib"
DB_PATH = DATA / "docfinance.db"
