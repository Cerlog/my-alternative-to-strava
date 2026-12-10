"""Fetch new Garmin data and rebuild every table, without prompting.

Usage:  uv run python -m training_lab.refresh            (daily timer / "Refresh now" button)
        uv run python -m training_lab.refresh --no-details

Only months that can still change (current month + a few late-sync days) and
activities without per-second samples are fetched, so a daily run takes about
a minute. It never asks for a password: if the saved Garmin tokens no longer
work it exits with code 2 and asks you to run the interactive login once.
Each run is appended to data/refresh_log.jsonl. After rebuilding, alerts (elevated resting HR,
low readiness, new power records, 10k streaks, goals reached) are sent once each as desktop
notifications and logged in data/alerts.jsonl.
"""

import argparse
import json
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from garminconnect import GarminConnectAuthenticationError

from training_lab.config import DATA_DIR, RAW_DIR

LOG = DATA_DIR / "refresh_log.jsonl"
DEFAULT_START = "2024-01"


def first_month(raw_dir: Path = RAW_DIR) -> str:
    """Earliest month already in data/raw/garmin (so a refresh never shrinks history)."""
    months = sorted(p.stem for p in (raw_dir / "garmin").glob("*/*.json") if len(p.stem) == 7 and p.stem[4] == "-")
    if months:
        return months[0]
    from training_lab import settings

    return settings.get("sync_start_month") or DEFAULT_START


def last_run() -> dict | None:
    try:
        lines = LOG.read_text().strip().splitlines()
        return json.loads(lines[-1]) if lines else None
    except FileNotFoundError:
        return None


def _log(entry: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def send_alerts(desktop: bool = True) -> list[dict]:
    """Evaluate alerts on the freshly built database and notify the new ones."""
    from training_lab.db import connect
    from training_lab.stats import alerts, cycling, overview, readiness, walking, wellness

    with connect(read_only=True) as con:
        q = lambda sql: con.execute(sql).df()  # noqa: E731
        acts, well, sleep, steps = q("SELECT * FROM activities"), q("SELECT * FROM wellness_daily"), \
            q("SELECT * FROM sleep_daily"), q("SELECT * FROM daily_steps")
        curve = q("SELECT c.*, a.day FROM ride_power_curve c JOIN activities a USING (activity_id) WHERE a.sport = 'cycling'")
    base = wellness.rhr_baseline(well)
    load = cycling.training_load_model(acts)
    ready = readiness.daily_readiness(base, sleep, well, load)
    tenk = walking.tenk_days(steps)
    goals = None
    goals_csv = RAW_DIR / "manual" / "goals.csv"
    if goals_csv.exists():
        try:
            g = pd.read_csv(goals_csv).dropna(subset=["metric", "target"])
            cur = {"tenk_days_month": float(walking.month_to_date(tenk)),
                   "ctl": float(load["ctl"].iloc[-1]) if not load.empty else float("nan")}
            goals = overview.goal_progress(g, cur, {k: 0.0 for k in cur})  # only simple metrics outside the dashboard
            goals = goals[goals["metric"].isin(cur)]
        except (pd.errors.EmptyDataError, KeyError, ValueError):
            goals = None
    found = alerts.check(wellness.latest_status(base), ready, curve, acts[acts["sport"] == "cycling"],
                         walking.streaks(tenk), goals)
    return alerts.notify(found, desktop=desktop)


def run(details: bool = True, notify: bool = True) -> int:
    from training_lab.ingest.activities import ingest_activities
    from training_lab.ingest.garmin_auth import get_client
    from training_lab.ingest.metrics import (
        ensure_manual_weight_template, ingest_body_composition, ingest_ftp, ingest_personal_records,
        ingest_training_status, ingest_vo2max,
    )
    from training_lab.ingest.ride_details import ingest_details
    from training_lab.ingest.steps import ingest_steps
    from training_lab.ingest.wellness import ingest_wellness
    from training_lab.transform.__main__ import BUILDERS
    from training_lab.db import connect

    t0 = time.time()
    entry = {"started": datetime.now().isoformat(timespec="seconds"), "fetched": {}, "status": "ok"}
    try:
        client = get_client(interactive=False)
    except GarminConnectAuthenticationError:
        entry.update(status="login needed", message="Connect Garmin on the Settings page")
        _log(entry)
        print("Garmin tokens expired or missing. Log in once with:\n  uv run python -m training_lab.ingest.garmin_auth",
              file=sys.stderr)
        return 2
    try:
        first = date.fromisoformat(f"{first_month()}-01")
        for name, fn in [("steps", ingest_steps), ("activities", ingest_activities), ("vo2max", ingest_vo2max),
                         ("ftp", ingest_ftp), ("training_status", ingest_training_status),
                         ("body_composition", ingest_body_composition)]:
            entry["fetched"][name] = len(fn(client, first))
            print(f"{name}: {entry['fetched'][name]} file(s)", flush=True)
        for name, n in ingest_wellness(client, first).items():
            entry["fetched"][name] = n
            print(f"{name}: {n} file(s)", flush=True)
        entry["fetched"]["personal_records"] = len(ingest_personal_records(client))
        ensure_manual_weight_template()
        if details:
            entry["fetched"]["activity_details"] = len(ingest_details(client))
            print(f"activity_details: {entry['fetched']['activity_details']} file(s)", flush=True)
        with connect() as con:
            entry["rows"] = {table: int(build(con)) for table, build in BUILDERS}
        if notify:
            new = send_alerts()
            entry["alerts"] = [a["title"] for a in new]
            for a in new:
                print(f"alert: {a['title']}", flush=True)
    except Exception as e:  # noqa: BLE001 - log any failure for the dashboard, then re-raise
        entry.update(status="error", message=f"{type(e).__name__}: {e}")
        _log({**entry, "seconds": round(time.time() - t0)})
        raise
    entry["seconds"] = round(time.time() - t0)
    _log(entry)
    print(f"refresh done in {entry['seconds']} s")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--no-details", action="store_true", help="skip per-second samples of new activities")
    p.add_argument("--no-notify", action="store_true", help="don't evaluate or send alerts")
    a = p.parse_args()
    sys.exit(run(details=not a.no_details, notify=not a.no_notify))


if __name__ == "__main__":
    main()
