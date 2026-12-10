"""Shared month-by-month raw fetch: one immutable JSON file per calendar month."""

import json
import os
import tempfile
from collections.abc import Callable, Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any

LATE_SYNC_DAYS = 3

FetchFn = Callable[[str, str], list[dict[str, Any]] | None]


def iter_months(first: date, today: date) -> Iterator[tuple[date, date]]:
    """Yield (month_start, month_end) from first's month to today's, clipped to today."""
    cur = first.replace(day=1)
    while cur <= today:
        nxt = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield cur, min(nxt - timedelta(days=1), today)
        cur = nxt


def month_path(month_start: date, out_dir: Path) -> Path:
    return out_dir / f"{month_start:%Y-%m}.json"


def should_fetch(path: Path, month_start: date, month_end: date, today: date) -> bool:
    """Decide whether this month's raw file needs to be (re)fetched from Garmin.

    Missing files are always fetched. The current month, and a month that
    ended within LATE_SYNC_DAYS (watches can sync late), are refetched.
    Older months are final: their raw file is never rewritten.
    """
    if not path.exists():
        return True
    return (today - month_end).days <= LATE_SYNC_DAYS


def write_json_atomic(path: Path, data: Any) -> None:
    """Write via temp file + rename so a crash never leaves a half-written raw file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def ingest_monthly(
    fetch: FetchFn, first: date, out_dir: Path, today: date | None = None
) -> list[Path]:
    """Call fetch(start, end) for each month that needs it; return the files written."""
    today = today or date.today()
    written = []
    for start, end in iter_months(first, today):
        path = month_path(start, out_dir)
        if not should_fetch(path, start, end, today):
            continue
        write_json_atomic(path, fetch(start.isoformat(), end.isoformat()) or [])
        written.append(path)
    return written


def chunked(fetch: Callable[[str, str], Any], max_days: int = 28) -> FetchFn:
    """Wrap a range fetch so each request spans at most `max_days` (Garmin's daily-stats limit).

    List responses are concatenated; dict responses are returned as a list of chunks.
    """
    def run(start: str, end: str) -> Any:
        s, e = date.fromisoformat(start), date.fromisoformat(end)
        out: list[Any] = []
        while s <= e:
            chunk_end = min(s + timedelta(days=max_days - 1), e)
            part = fetch(s.isoformat(), chunk_end.isoformat())
            if isinstance(part, list):
                out.extend(part)
            elif part:
                out.append(part)
            s = chunk_end + timedelta(days=1)
        return out
    return run
