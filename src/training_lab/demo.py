"""Synthetic demo data: try the app without a Garmin account.

    uv run python -m training_lab.demo                 # build into ./demo-data
    uv run python -m training_lab.demo --serve         # build if needed, then open the dashboard on it

Writes a fictional athlete's raw files (same shapes Garmin and StrongLifts produce) into
<dir>/raw and runs the normal transforms, so every page works exactly as with real data.
Deterministic: the same seed and end date give the same data. Never touches your real data folder.
"""

import argparse
import gzip
import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from training_lab.config import PROJECT_ROOT

DEFAULT_DIR = PROJECT_ROOT / "demo-data"
MONTHS = 14
SAMPLE_RIDES = 40  # newest rides that get per-second samples (keeps the demo small)
CURVE_S = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200]
ROUTES = ["Watopia Flat", "Volcano Climb", "Richmond Loop", "Innsbruck KOM", "Makuri Pretzel", "London Classique",
          "Yorkshire Rolling", "New York Park Loop", "Tempus Fugit", "Road to Sky"]


# --------------------------------------------------------------------------- one ride / run

def _rolling_best(x: np.ndarray, n: int) -> float:
    if len(x) < n:
        return float("nan")
    c = np.concatenate([[0.0], np.cumsum(x)])
    return float(((c[n:] - c[:-n]) / n).max())


def _ride_power(rng, minutes: int, ftp: float, kind: str) -> np.ndarray:
    """Per-second power: warm-up, a main set that depends on the ride type, cool-down."""
    n = minutes * 60
    p = np.full(n, 0.62 * ftp)
    p[:600] = np.linspace(0.45, 0.62, 600) * ftp
    p[-300:] = 0.45 * ftp
    if kind == "sweet spot":
        for k in range(3):
            a = 900 + k * 900
            p[a:a + 600] = 0.9 * ftp
    elif kind == "vo2":
        for k in range(5):
            a = 900 + k * 360
            p[a:a + 180] = 1.15 * ftp
    elif kind == "race":
        p[600:-300] = 0.82 * ftp
        for a in rng.integers(700, max(n - 400, 701), 8):
            p[a:a + 20] = 2.6 * ftp
    elif kind == "ftp test":
        p[1200:2400] = 1.02 * ftp
    p = p * (1 + rng.normal(0, 0.08, n)) + rng.normal(0, 8, n)
    for a in rng.integers(0, n - 15, max(2, minutes // 15)):  # short surges / sprints
        p[a:a + int(rng.integers(5, 15))] *= rng.uniform(1.5, 2.5)
    coast = rng.random(n) < 0.02
    p[coast] = 0
    return np.clip(p, 0, None)


def _hr_from_effort(effort: np.ndarray, rest: float, max_hr: float, drift: float) -> np.ndarray:
    """HR follows effort (0..1+) with a ~40 s lag and slow cardiac drift."""
    target = rest + 20 + (max_hr - rest - 20) * np.clip(effort, 0, 1.1) * 0.9
    target = target * (1 + drift * np.linspace(0, 1, len(effort)))
    hr = np.empty_like(target)
    hr[0] = rest + 25
    a = 1 / 40
    for i in range(1, len(target)):
        hr[i] = hr[i - 1] + a * (target[i] - hr[i - 1])
    return np.clip(hr, 0, max_hr)


def _samples(aid: int, start: datetime, cols: dict[str, np.ndarray], step_s: int = 1) -> dict:
    """Garmin activity-details JSON for the given per-second columns (keys are Garmin metric names)."""
    keys = ["directTimestamp", *cols]
    t0 = int(start.timestamp() * 1000)
    n = len(next(iter(cols.values())))
    idx = range(0, n, step_s)
    rows = [{"metrics": [t0 + i * 1000, *(round(float(v[i]), 2) for v in cols.values())]} for i in idx]
    return {"activityId": aid, "metricDescriptors": [{"metricsIndex": i, "key": k} for i, k in enumerate(keys)],
            "activityDetailMetrics": rows}


def _ride(rng, aid: int, start: datetime, ftp: float, indoor: bool, kind: str, minutes: int, with_samples: bool):
    p = _ride_power(rng, minutes, ftp, kind)
    hr = _hr_from_effort(pd.Series(p).rolling(30, min_periods=1).mean().to_numpy() / ftp, 52, 188, 0.03)
    cad = np.where(p > 0, rng.normal(88, 5, len(p)), 0)
    speed = np.where(p > 0, (np.maximum(p, 1) / 0.32) ** (1 / 3) * (0.98 if indoor else 0.95), 0.0)
    elev = 40 + np.cumsum(rng.normal(0, 0.15, len(p))) + (np.sin(np.arange(len(p)) / 600) * 30 if not indoor else 0)
    np_w = float(pd.Series(p).rolling(30, min_periods=30).mean().pow(4).mean() ** 0.25)
    if_ = np_w / ftp
    tss = minutes / 60 * if_ ** 2 * 100
    act = {
        "activityId": aid, "startTimeLocal": start.strftime("%Y-%m-%d %H:%M:%S"),
        "activityName": f"Zwift - {rng.choice(ROUTES)}" if indoor else rng.choice(["Morning Ride", "Afternoon Ride", "Evening Ride", "Coffee loop"]),
        "activityType": {"typeKey": "virtual_ride" if indoor else "road_biking"},
        "distance": float(speed.sum()), "duration": float(len(p)), "movingDuration": float((p > 0).sum()),
        "elevationGain": float(np.clip(np.diff(elev), 0, None).sum()), "averageSpeed": float(speed.mean()),
        "averageHR": float(hr.mean()), "maxHR": float(hr.max()), "avgPower": float(p.mean()), "maxPower": float(p.max()),
        "normPower": np_w, "max20MinPower": _rolling_best(p, 1200),
        "averageBikingCadenceInRevPerMinute": float(cad[cad > 0].mean()), "maxBikingCadenceInRevPerMinute": float(cad.max()),
        "calories": float(p.sum() / 1000 * 1.05), "activityTrainingLoad": tss * 1.1, "trainingStressScore": tss,
        "intensityFactor": if_, "aerobicTrainingEffect": float(np.clip(1 + tss / 35, 0, 5)),
        "anaerobicTrainingEffect": float(np.clip((p > 1.2 * ftp).mean() * 40, 0, 5)),
        **{f"maxAvgPower_{d}": _rolling_best(p, d) for d in CURVE_S if d <= len(p)},
    }
    zones = [0.55, 0.75, 0.9, 1.05, 1.2, 1.5]  # Coggan power zones as share of FTP
    zp = np.digitize(p, [z * ftp for z in zones]) + 1
    act |= {f"powerTimeInZone_{z}": float((zp == z).sum()) for z in range(1, 8)}
    zh = np.digitize(hr, [114, 133, 152, 171]) + 1
    act |= {f"hrTimeInZone_{z}": float((zh == z).sum()) for z in range(1, 6)}
    det = _samples(aid, start, {"directPower": p, "directHeartRate": hr, "directBikeCadence": cad, "directSpeed": speed,
                                "directElevation": elev, "sumDistance": np.cumsum(speed)}) if with_samples else None
    return act, det


def _run(rng, aid: int, start: datetime, pace_min_km: float, minutes: int, with_samples: bool):
    n = minutes * 60
    speed = 1000 / (pace_min_km * 60) * (1 + rng.normal(0, 0.04, n))
    speed[:300] *= 0.85
    hr = _hr_from_effort(np.full(n, 0.78) + rng.normal(0, 0.02, n), 52, 192, 0.04)
    act = {
        "activityId": aid, "startTimeLocal": start.strftime("%Y-%m-%d %H:%M:%S"), "activityName": "Lunch Run",
        "activityType": {"typeKey": "running"}, "distance": float(speed.sum()), "duration": float(n),
        "movingDuration": float(n), "elevationGain": float(rng.uniform(10, 60)), "averageSpeed": float(speed.mean()),
        "averageHR": float(hr.mean()), "maxHR": float(hr.max()), "calories": float(minutes * 11),
        "activityTrainingLoad": float(minutes * 1.4), "aerobicTrainingEffect": 2.8,
        "averageRunningCadenceInStepsPerMinute": float(rng.normal(166, 3)), "avgStrideLength": 105.0,
        "avgGroundContactTime": 255.0, "avgVerticalOscillation": 8.9,
        **{f"hrTimeInZone_{z}": float(v) for z, v in enumerate(np.bincount(np.digitize(hr, [114, 133, 152, 171]), minlength=5)[:5], 1)},
    }
    det = _samples(aid, start, {"directHeartRate": hr, "directSpeed": speed, "sumDistance": np.cumsum(speed)},
                   step_s=6) if with_samples else None
    return act, det


# --------------------------------------------------------------------------- whole history

def generate(raw: Path, end: date | None = None, seed: int = 7) -> dict[str, int]:
    """Write the raw files of a fictional athlete into `raw`. Returns counts per kind."""
    rng = np.random.default_rng(seed)
    end = end or date.today()
    start = (pd.Timestamp(end) - pd.DateOffset(months=MONTHS)).date().replace(day=1)
    days = pd.date_range(start, end, freq="D")
    g = raw / "garmin"
    dirs = {k: g / k for k in ["activities", "activity_details", "steps", "vo2max", "ftp", "training_status",
                               "personal_records", "body_composition"]}
    for k in ["resting_hr", "stress", "body_battery", "intensity_minutes", "sleep"]:
        dirs[k] = g / "wellness" / k
    for d in [*dirs.values(), raw / "stronglifts", raw / "manual"]:
        d.mkdir(parents=True, exist_ok=True)

    sick = {d.date() for d in pd.date_range(days[len(days) // 3], periods=6)}  # a cold a third of the way in
    vacation = {d.date() for d in pd.date_range(days[2 * len(days) // 3], periods=9)}
    acts, details, vo2 = [], {}, []
    aid = 900_000_000
    ride_days, run_days, lift_days = [], [], []
    for i, d in enumerate(days):
        dd = d.date()
        progress = i / len(days)
        ftp = 205 + 40 * progress + 4 * np.sin(i / 40)
        if dd in sick:
            continue
        wd = d.day_of_week
        if dd not in vacation and (wd in (1, 3, 5) or (wd == 6 and rng.random() < 0.5)) and rng.random() < 0.9:
            ride_days.append((d, ftp))
        if wd == 2 and rng.random() < 0.8 or (dd in vacation and rng.random() < 0.5):
            run_days.append((d, progress))
        if dd not in vacation and wd in (0, 2, 4) and rng.random() < 0.85:
            lift_days.append(d)

    sample_from = len(ride_days) - SAMPLE_RIDES
    for k, (d, ftp) in enumerate(ride_days):
        aid += 1
        kind = rng.choice(["endurance", "sweet spot", "vo2", "endurance", "race"], p=[0.4, 0.25, 0.15, 0.1, 0.1])
        if k % 40 == 20:
            kind = "ftp test"
        indoor = bool(rng.random() < (0.85 if d.month in (11, 12, 1, 2, 3) else 0.35))
        minutes = int(rng.integers(45, 80) if d.day_of_week != 5 else rng.integers(90, 150))
        when = datetime.combine(d.date(), datetime.min.time()) + timedelta(hours=int(rng.choice([7, 17, 18, 19])),
                                                                         minutes=int(rng.integers(0, 59)))
        act, det = _ride(rng, aid, when, ftp, indoor, kind, minutes, k >= sample_from)
        acts.append(act)
        if det:
            details[aid] = det
        if k % 3 == 0:
            vo2.append({"generic": None, "cycling": {"calendarDate": str(d.date()), "vo2MaxPreciseValue": round(42 + ftp / 30, 1)}})
    for k, (d, progress) in enumerate(run_days):
        aid += 1
        when = datetime.combine(d.date(), datetime.min.time()) + timedelta(hours=12, minutes=int(rng.integers(0, 40)))
        act, det = _run(rng, aid, when, 5.9 - 0.5 * progress + rng.normal(0, 0.1), int(rng.integers(25, 50)),
                        k >= len(run_days) - 10)
        acts.append(act)
        if det:
            details[aid] = det
        vo2.append({"generic": {"calendarDate": str(d.date()), "vo2MaxPreciseValue": round(44 + 4 * progress, 1)}, "cycling": None})
    for d in days[days.day_of_week == 6][::2]:  # a Sunday walk every other week
        aid += 1
        acts.append({"activityId": aid, "startTimeLocal": f"{d.date()} 15:00:00", "activityName": "Walk",
                     "activityType": {"typeKey": "walking"}, "distance": 5200.0, "duration": 3600.0,
                     "movingDuration": 3400.0, "elevationGain": 35.0, "averageSpeed": 1.44, "averageHR": 96.0,
                     "maxHR": 118.0, "calories": 260.0})

    def by_month(rows: list[dict], key) -> dict[str, list]:
        out: dict[str, list] = {}
        for r in rows:
            out.setdefault(key(r)[:7], []).append(r)
        return out

    for m, rows in by_month(acts, lambda r: r["startTimeLocal"]).items():
        (dirs["activities"] / f"{m}.json").write_text(json.dumps(rows))
    for a, det in details.items():
        with gzip.open(dirs["activity_details"] / f"{a}.json.gz", "wt") as f:
            json.dump(det, f)
    for m, rows in by_month(vo2, lambda r: (r["cycling"] or r["generic"])["calendarDate"]).items():
        (dirs["vo2max"] / f"{m}.json").write_text(json.dumps(rows))
    ftp_now = round(205 + 40)
    (dirs["ftp"] / f"{end:%Y-%m}.json").write_text(json.dumps(
        [{"from": str(end - timedelta(days=30)), "until": str(end), "series": "cycling", "value": float(ftp_now)}]))

    # Daily wellness: resting HR falls with fitness, rises when ill; steps, stress, sleep.
    steps, rhr, stress, bb, im, sleep = [], [], [], [], [], []
    for i, d in enumerate(days):
        ds, dd = str(d.date()), d.date()
        ill = dd in sick or dd - timedelta(days=1) in sick
        r = 58 - 6 * i / len(days) + rng.normal(0, 1.2) + (6 if ill else 0)
        rhr.append({"calendarDate": ds, "value": round(r)})
        steps.append({"calendarDate": ds, "totalSteps": int(rng.normal(14000 if dd in vacation else 9000, 2500)),
                      "totalDistance": 7000, "stepGoal": 10000})
        stress.append({"calendarDate": ds, "values": {"overallStressLevel": int(rng.normal(30, 6)),
                                                      "highStressDuration": 1800, "mediumStressDuration": 3600,
                                                      "lowStressDuration": 9000, "restStressDuration": 30000,
                                                      "totalDuration": 86000}})
        bb.append({"date": ds, "charged": int(rng.normal(60, 10)), "drained": int(rng.normal(58, 10)),
                   "bodyBatteryValuesArray": [[1, int(rng.normal(25, 5))], [2, int(rng.normal(85, 8))]]})
        im.append({"calendarDate": ds, "moderateValue": int(rng.integers(0, 40)), "vigorousValue": int(rng.integers(0, 30))})
        if i >= len(days) - 120:  # sleep tracking for the last ~4 months
            h = rng.normal(7.2, 0.6) - (1 if ill else 0)
            start_ms = int(datetime.combine(dd - timedelta(days=1), datetime.min.time()).timestamp() * 1000) + 23 * 3600_000
            sleep.append({"calendarDate": ds, "values": {
                "totalSleepTimeInSeconds": int(h * 3600), "deepTime": int(h * 0.2 * 3600), "lightTime": int(h * 0.55 * 3600),
                "remTime": int(h * 0.25 * 3600), "awakeTime": 900, "sleepScore": int(np.clip(rng.normal(78, 7), 40, 99)),
                "restingHeartRate": round(r - 3), "avgOvernightHrv": round(rng.normal(62, 6) - (12 if ill else 0)),
                "respiration": 14.5, "spO2": 95.0, "localSleepStartTimeInMillis": start_ms}})
    for m, rows in by_month(steps, lambda r: r["calendarDate"]).items():
        (dirs["steps"] / f"{m}.json").write_text(json.dumps(rows))
        (dirs["resting_hr"] / f"{m}.json").write_text(json.dumps([{"allMetrics": {"metricsMap": {
            "WELLNESS_RESTING_HEART_RATE": [x for x in rhr if x["calendarDate"][:7] == m]}}}]))
        (dirs["stress"] / f"{m}.json").write_text(json.dumps([x for x in stress if x["calendarDate"][:7] == m]))
        (dirs["body_battery"] / f"{m}.json").write_text(json.dumps([x for x in bb if x["date"][:7] == m]))
        (dirs["intensity_minutes"] / f"{m}.json").write_text(json.dumps([x for x in im if x["calendarDate"][:7] == m]))
        night = [x for x in sleep if x["calendarDate"][:7] == m]
        if night:
            (dirs["sleep"] / f"{m}.json").write_text(json.dumps(night))

    # StrongLifts 5x5: A/B alternating, +2.5 kg after a full 5x5, deload 10% after three misses.
    lifts = {"A": ["Squat", "Bench Press", "Barbell Row"], "B": ["Squat", "Overhead Press", "Deadlift"]}
    weight = {"Squat": 50.0, "Bench Press": 40.0, "Barbell Row": 40.0, "Overhead Press": 27.5, "Deadlift": 60.0}
    ceiling = {"Squat": 105.0, "Bench Press": 77.5, "Barbell Row": 70.0, "Overhead Press": 50.0, "Deadlift": 135.0}
    misses = dict.fromkeys(weight, 0)
    rows = []
    for n, d in enumerate(lift_days, 1):
        name = "A" if n % 2 else "B"
        start_t = datetime(2000, 1, 1, 7, 30) + timedelta(minutes=int(rng.integers(0, 40)))
        dur = round(float(rng.uniform(0.75, 1.15)), 2)
        ex_rows, volume = [], 0.0
        for ex in lifts[name]:
            sets = 1 if ex == "Deadlift" else 5
            w = weight[ex]
            # Easy far from the athlete's ceiling, increasingly likely to miss reps close to it.
            fail = rng.random() < 0.05 + 0.9 * np.clip((w / ceiling[ex] - 0.85) / 0.15, 0, 1)
            reps = [5] * sets
            if fail:
                reps[-1] = int(rng.integers(2, 5))
            volume += w * sum(reps)
            row = {"Date (yyyy/mm/dd)": d.strftime("%Y/%m/%d"), "Workout": n, "Workout Name": f"Workout {name}",
                   "Program Name": "StrongLifts 5x5", "Body Weight (KG)": 80, "Exercise": ex,
                   "Duration (hours)": dur, "Start Time (h:mm)": start_t.strftime("%-I:%M %p")}
            for s in range(1, 6):
                row[f"Set {s} (Reps)"] = reps[s - 1] if s <= sets else ""
                row[f"Set {s} (KG)"] = w if s <= sets else ""
            ex_rows.append(row)
            if fail:
                misses[ex] += 1
                if misses[ex] >= 3:
                    weight[ex] = round(weight[ex] * 0.9 / 2.5) * 2.5
                    misses[ex] = 0
            else:
                weight[ex] += 5.0 if ex == "Deadlift" else 2.5
                misses[ex] = 0
        for r in ex_rows:
            r["Workout Volume (KG)"] = volume
        rows += ex_rows
    pd.DataFrame(rows).to_csv(raw / "stronglifts" / "StrongLiftsDemo.csv", index=False)

    weigh = days[::7]
    pd.DataFrame({"date": weigh.date, "weight_kg": np.round(81 - 3 * np.arange(len(weigh)) / len(weigh)
                                                           + rng.normal(0, 0.3, len(weigh)), 1)}).to_csv(
        raw / "manual" / "body_weight.csv", index=False)
    s0, v0 = min(sick), min(vacation)
    pd.DataFrame([{"date": s0, "end_date": max(sick), "type": "illness", "note": "head cold"},
                  {"date": v0, "end_date": max(vacation), "type": "vacation", "note": "hiking trip"},
                  {"date": end - timedelta(days=40), "end_date": None, "type": "race", "note": "club time trial"}]
                 ).to_csv(raw / "manual" / "events.csv", index=False)
    (raw / "manual" / "goals.csv").write_text(
        f"label,metric,target,deadline,start_date\nFTP 260 W,ftp_w,260,{end + timedelta(days=120)},\n"
        f"Squat 100 kg,e1rm:Squat,100,{end + timedelta(days=180)},\n")
    return {"activities": len(acts), "with_samples": len(details), "lift_workouts": len(lift_days), "days": len(days)}


def build(data_dir: Path) -> dict[str, int]:
    """Run every transform on <data_dir>/raw into <data_dir>/training.duckdb (explicit paths: safe
    even when TRAINING_LAB_DATA points somewhere else)."""
    from training_lab.db import connect
    from training_lab.transform import activities as A
    from training_lab.transform.body import build_body_weight, build_personal_records
    from training_lab.transform.fitness import build_ftp, build_training_status, build_vo2max
    from training_lab.transform.ride_samples import build_ride_samples
    from training_lab.transform.steps import build_daily_steps
    from training_lab.transform.stronglifts import build_stronglifts
    from training_lab.transform.wellness import build_sleep, build_wellness

    raw, g = data_dir / "raw", data_dir / "raw" / "garmin"
    w = g / "wellness"
    with connect(data_dir / "training.duckdb") as con:
        return {
            "steps": build_daily_steps(con, g / "steps"),
            "activities": A.build_activities(con, g / "activities"),
            "power_curve": A.build_power_curve(con, g / "activities"),
            "zones": A.build_zones(con, g / "activities"),
            "vo2max": build_vo2max(con, g / "vo2max"),
            "ftp": build_ftp(con, g / "ftp"),
            "training_status": build_training_status(con, g / "training_status"),
            "samples": build_ride_samples(con, g / "activity_details"),
            "wellness": build_wellness(con, w / "resting_hr", w / "stress", w / "body_battery", w / "intensity_minutes"),
            "sleep": build_sleep(con, w / "sleep"),
            "weight": build_body_weight(con, g / "body_composition", raw / "manual" / "body_weight.csv"),
            "prs": build_personal_records(con, g / "personal_records"),
            "stronglifts": build_stronglifts(con, raw / "stronglifts"),
            "duplicates": A.drop_duplicate_recordings(con),
        }


def ensure(data_dir: Path) -> bool:
    """Create the demo in data_dir unless a database is already there. Returns True when it built one."""
    if (data_dir / "training.duckdb").exists():
        return False
    generate(data_dir / "raw")
    build(data_dir)
    (data_dir / "settings.json").write_text(json.dumps({"display_name": "Demo athlete"}))
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", type=Path, default=DEFAULT_DIR, help=f"where to put the demo (default {DEFAULT_DIR})")
    p.add_argument("--fresh", action="store_true", help="delete and rebuild the demo database")
    p.add_argument("--serve", action="store_true", help="open the dashboard on the demo afterwards")
    a = p.parse_args()
    d = a.dir.expanduser().resolve()
    if (d / "raw" / "garmin" / "activities").exists() and not (d / ".demo").exists():
        sys.exit(f"{d} holds data that isn't a demo; pick another --dir.")
    if a.fresh:
        (d / "training.duckdb").unlink(missing_ok=True)
    d.mkdir(parents=True, exist_ok=True)
    (d / ".demo").touch()
    if ensure(d):
        print(f"Demo data built in {d}")
    if a.serve:
        app = Path(__file__).parent / "app" / "main.py"
        env = {**os.environ, "TRAINING_LAB_DATA": str(d), "TRAINING_LAB_DEMO": "1"}
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], env=env, check=False)


if __name__ == "__main__":
    main()
