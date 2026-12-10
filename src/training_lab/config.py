"""Project paths and settings."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

# Everything the app stores (raw downloads, the database, settings) lives here. Default: ./data in the
# project; set TRAINING_LAB_DATA to keep it elsewhere (Docker uses /data).
DATA_DIR = Path(os.getenv("TRAINING_LAB_DATA") or PROJECT_ROOT / "data").expanduser()
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "training.duckdb"
TOKEN_DIR = Path(os.getenv("GARMINTOKENS", "~/.garminconnect")).expanduser()
SETTINGS_PATH = DATA_DIR / "settings.json"
