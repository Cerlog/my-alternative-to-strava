"""User preferences, edited on the Settings page and stored in <data dir>/settings.json.

Only things a person may reasonably want different live here; the analysis defaults
stay in code. Unknown keys in the file are ignored, missing keys fall back to DEFAULTS.
"""

import json
from pathlib import Path

from training_lab.config import SETTINGS_PATH

DEFAULTS: dict = {
    "display_name": "",
    # A session recorded twice (e.g. Zwift + watch) overlaps by at least this share of the shorter copy.
    "duplicate_min_overlap": 0.4,
    # Names a watch gives a ride it records next to an app; the kept copy takes the app's route name.
    "generic_activity_names": ["Indoor Cycling"],
    # Hours counted for a StrongLifts workout that logged no duration.
    "strength_default_hours": 0.9,
    # Garmin history to download on the first sync (YYYY-MM).
    "sync_start_month": "2024-01",
}


def load(path: Path | None = None) -> dict:
    try:
        stored = json.loads(Path(path or SETTINGS_PATH).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        stored = {}
    return {k: stored.get(k, v) for k, v in DEFAULTS.items()}


def save(values: dict, path: Path | None = None) -> dict:
    path = Path(path or SETTINGS_PATH)
    merged = {**load(path), **{k: v for k, v in values.items() if k in DEFAULTS}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(merged, indent=2))
    return merged


def get(key: str):
    return load()[key]
