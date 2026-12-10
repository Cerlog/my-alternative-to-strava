"""Fetch full-resolution (≈1 s) samples per activity into
data/raw/garmin/activity_details/<activity_id>.json.gz.

Activity IDs come from the raw activity files (not the database), so ingest
never depends on a transform having run. A finished activity never changes,
so each file is fetched once and then kept as immutable raw data.
"""

import gzip
import json
import os
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from training_lab.config import RAW_DIR
from training_lab.ingest.activities import ACTIVITIES_DIR

DETAILS_DIR = RAW_DIR / "garmin" / "activity_details"
# Garmin downsamples to maxChartSize points; this is far above any ride length
# in seconds, so we get every recorded sample. maxpoly=0 skips the GPS polyline.
MAX_CHART = 100_000


def activity_ids(activities_dir: Path = ACTIVITIES_DIR) -> list[int]:
    ids = []
    for f in sorted(activities_dir.glob("*.json")):
        ids += [a["activityId"] for a in json.loads(f.read_text())]
    return ids


def details_path(activity_id: int, out_dir: Path = DETAILS_DIR) -> Path:
    return out_dir / f"{activity_id}.json.gz"


def write_gz_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "wb") as raw, gzip.open(raw, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def ingest_details(
    client: Any,
    ids: Iterable[int] | None = None,
    out_dir: Path = DETAILS_DIR,
    pause_s: float = 0.5,
) -> list[Path]:
    """Fetch details for every activity without a raw file yet; return files written."""
    written = []
    for aid in activity_ids() if ids is None else ids:
        path = details_path(aid, out_dir)
        if path.exists():
            continue
        data = client.get_activity_details(str(aid), maxchart=MAX_CHART, maxpoly=0)
        write_gz_atomic(path, data)
        written.append(path)
        time.sleep(pause_s)  # be gentle with Garmin's API
    return written
