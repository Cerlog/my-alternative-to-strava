"""Alerts raised after each refresh (desktop notification + Overview list).

Each alert has a stable `key` so it's sent only once, however often the refresh
runs: e.g. "rhr:2026-11-27" or "record:power:1200:2026-11-24".
Checks look at the last few days only, so old history doesn't trigger alerts
the first time you run it.
"""

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from training_lab.config import DATA_DIR

ALERTS_LOG = DATA_DIR / "alerts.jsonl"
RECENT_DAYS = 3
RECORD_DURATIONS = {5: "5 s", 60: "1 min", 300: "5 min", 1200: "20 min", 3600: "60 min"}


def check(rhr_status: dict, readiness: pd.DataFrame, curve: pd.DataFrame, rides: pd.DataFrame,
          tenk_streak: dict, goals: pd.DataFrame | None, today: pd.Timestamp | None = None) -> list[dict]:
    """All alerts that apply right now. Returns dicts: key, level (info|warning), title, body"""
    today = (today or pd.Timestamp.today()).normalize()
    recent = today - pd.Timedelta(days=RECENT_DAYS)
    out = []

    if rhr_status.get("level") in ("watch", "warning"):
        out.append({"key": f"rhr:{today:%Y-%m-%d}", "level": "warning" if rhr_status["level"] == "warning" else "info",
                    "title": rhr_status["headline"], "body": rhr_status["detail"]})

    if not readiness.empty:
        last = readiness.iloc[-1]
        day = pd.Timestamp(last["day"])
        if day >= recent and last["score"] < 50:
            out.append({"key": f"readiness:{day:%Y-%m-%d}", "level": "warning",
                        "title": f"Readiness {last['score']:.0f}/100: recover",
                        "body": f"{last['notes']}. An easy day or rest is the better choice."})

    if not curve.empty:
        c = curve.assign(day=pd.to_datetime(curve["day"]))
        names = rides.set_index("activity_id")["name"] if not rides.empty else pd.Series(dtype=str)
        for d, label in RECORD_DURATIONS.items():
            cd = c[c["duration_s"] == d]
            new, old = cd[cd["day"] >= recent], cd[cd["day"] < recent]
            if not new.empty and not old.empty and new["power_w"].max() > old["power_w"].max():
                best = new.loc[new["power_w"].idxmax()]
                out.append({"key": f"record:power:{d}:{best['day']:%Y-%m-%d}", "level": "info",
                            "title": f"New {label} power record: {best['power_w']:.0f} W",
                            "body": f"Previous best {old['power_w'].max():.0f} W. Ride: {names.get(best['activity_id'], '')}"})

    if tenk_streak.get("current", 0) >= 2 and tenk_streak["current"] >= tenk_streak.get("longest", 0):
        out.append({"key": f"tenk:streak:{tenk_streak['current']}:{tenk_streak['current_start']:%Y-%m-%d}", "level": "info",
                    "title": f"10k-step streak record: {tenk_streak['current']} days",
                    "body": f"Every day since {tenk_streak['current_start']:%d %b} at 10,000+ steps."})

    if goals is not None and not goals.empty:
        for g in goals.itertuples():
            if g.status == "reached":
                out.append({"key": f"goal:{g.metric}:{g.target}", "level": "info",
                            "title": f"Goal reached: {g.label}",
                            "body": f"{g.metric} is {g.current:.1f} (target {g.target:g})."})
    return out


def sent_keys(log: Path | None = None) -> set[str]:
    log = log or ALERTS_LOG
    try:
        return {json.loads(line)["key"] for line in log.read_text().splitlines() if line.strip()}
    except FileNotFoundError:
        return set()


def recent_alerts(n: int = 10, log: Path | None = None) -> list[dict]:
    log = log or ALERTS_LOG
    try:
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    except FileNotFoundError:
        return []
    return rows[-n:][::-1]


def notify(alerts: list[dict], log: Path | None = None, desktop: bool = True) -> list[dict]:
    """Send alerts not sent before; append them to the log. Returns the new ones."""
    log = log or ALERTS_LOG
    done = sent_keys(log)
    new = [a for a in alerts if a["key"] not in done]
    if not new:
        return []
    log.parent.mkdir(parents=True, exist_ok=True)
    can_notify = desktop and shutil.which("notify-send")
    with log.open("a") as f:
        for a in new:
            f.write(json.dumps({**a, "sent": datetime.now().isoformat(timespec="seconds")}) + "\n")
            if can_notify:
                urgency = "critical" if a["level"] == "warning" else "normal"
                subprocess.run(["notify-send", "--app-name=Training lab", f"--urgency={urgency}",
                                "--icon=emblem-favorite", a["title"], a["body"]], check=False, timeout=10)
    return new
