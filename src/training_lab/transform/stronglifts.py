"""Load StrongLifts 5x5 CSV exports from data/raw/stronglifts/*.csv.

Export from the StrongLifts app (Settings -> Export) and drop the CSV into
data/raw/stronglifts/.

- stronglifts_raw:  every CSV column as text (always, whatever the layout)
- stronglifts_workouts: one row per workout (name, duration, start time, volume)
- stronglifts_sets: one row per set (day, exercise, set_no, reps, weight_kg),
  mapped by recognising column names. Layouts understood:
    StrongLifts app export: Date (yyyy/mm/dd), Exercise, Set N (Reps), Set N (KG|LB)
                            (weight per set; bodyweight moves have 0 kg; timed sets skipped)
    long: Date, Exercise, Set, Reps, Weight (kg|lb)          one row per set
    wide: Date, Exercise, Weight (kg|lb), Set 1, Set 2, ...  reps per set column
  "Body Weight" columns are never used as the lift weight.
  Weights in a column whose name mentions "lb" are converted to kg.
  If the columns can't be recognised the table stays empty and
  `map_stronglifts` explains why (shown on the Strength page).
"""

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from training_lab.config import RAW_DIR
from training_lab.db import scalar

STRONGLIFTS_DIR = RAW_DIR / "stronglifts"
LB_TO_KG = 0.45359237
SETS_COLUMNS = ["day", "exercise", "set_no", "reps", "weight_kg", "source_file"]


def _find(cols: list[str], *patterns: str) -> str | None:
    for pat in patterns:
        for c in cols:
            if re.search(pat, c, re.IGNORECASE):
                return c
    return None


def _number(s: pd.Series) -> pd.Series:
    text = s.astype(str).str.extract(r"(-?\d+(?:[.,]\d+)?)")[0].str.replace(",", ".")
    return pd.to_numeric(text, errors="coerce")


def map_stronglifts(raw: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Map raw export rows to one row per set. Returns (sets, problem or None)."""
    empty = pd.DataFrame(columns=SETS_COLUMNS)
    if raw.empty:
        return empty, None
    cols = [c for c in raw.columns if c != "source_file"]
    set_cols = [c for c in cols if re.fullmatch(r"\s*set\s*#?\s*\d+.*", c, re.IGNORECASE)]
    plain = [c for c in cols if c not in set_cols]
    date_c = _find(plain, r"^date\b", r"date", r"time")
    ex_c = _find(plain, r"^exercise", r"exercise", r"^name$", r"lift")

    # Real StrongLifts export: per-set pairs "Set 1 (Reps)" + "Set 1 (KG)" (or LB); timed sets ignored.
    reps_pairs = {int(m.group(1)): c for c in set_cols if (m := re.fullmatch(r"\s*set\s*(\d+)\s*\(reps\)\s*", c, re.I))}
    kg_pairs = {int(m.group(1)): (c, m.group(2).lower()) for c in set_cols
                if (m := re.fullmatch(r"\s*set\s*(\d+)\s*\((kg|lbs?)\)\s*", c, re.I))}
    if date_c and ex_c and reps_pairs and kg_pairs:
        parts = []
        for n, reps_col in sorted(reps_pairs.items()):
            if n not in kg_pairs:
                continue
            kg_col, unit = kg_pairs[n]
            parts.append(pd.DataFrame({
                "day": pd.to_datetime(raw[date_c], errors="coerce").dt.normalize(),
                "exercise": raw[ex_c].astype(str).str.strip(),
                "set_no": n,
                "reps": _number(raw[reps_col]),
                "weight_kg": _number(raw[kg_col]) * (LB_TO_KG if unit.startswith("lb") else 1.0),
                "source_file": raw["source_file"] if "source_file" in raw else "",
            }))
        long = pd.concat(parts, ignore_index=True).dropna(subset=["day", "reps", "weight_kg"])
        long = long[long["reps"] > 0].astype({"set_no": int, "reps": int})
        return long[SETS_COLUMNS].sort_values(["day", "exercise", "set_no"]).reset_index(drop=True), None

    # Generic layouts. "Body weight" is never the lift weight.
    weight_c = _find([c for c in plain if not re.search(r"body", c, re.I)], r"weight", r"\bkg\b", r"\blbs?\b", r"load")
    reps_c = _find(plain, r"^reps?$", r"reps")
    set_c = _find(plain, r"^set\s*(#|no|number)?$")
    missing = [n for n, c in [("date", date_c), ("exercise", ex_c), ("weight", weight_c)] if c is None]
    if not (set_cols or reps_c):
        missing.append("reps")
    if missing:
        return empty, (f"Couldn't recognise the {', '.join(missing)} column(s) in the export. "
                       f"Columns found: {', '.join(cols)}")

    to_kg = LB_TO_KG if re.search(r"lb", weight_c, re.IGNORECASE) else 1.0
    base = pd.DataFrame({
        "day": pd.to_datetime(raw[date_c], errors="coerce").dt.normalize(),
        "exercise": raw[ex_c].astype(str).str.strip(),
        "weight_kg": _number(raw[weight_c]) * to_kg,
        "source_file": raw["source_file"] if "source_file" in raw else "",
    })
    if set_cols:  # wide: reps in "Set 1", "Set 2", ...
        long = base.join(raw[set_cols]).melt(
            id_vars=base.columns.tolist(), value_vars=set_cols, var_name="set_name", value_name="reps_raw")
        long["set_no"] = long["set_name"].str.extract(r"(\d+)")[0].astype(int)
        long["reps"] = _number(long["reps_raw"])
    else:  # long: one row per set
        long = base.assign(reps=_number(raw[reps_c]))
        long["set_no"] = _number(raw[set_c]) if set_c else long.groupby(["day", "exercise"]).cumcount() + 1
    long = long.dropna(subset=["day", "reps", "weight_kg"])
    long = long[long["reps"] > 0].astype({"set_no": int, "reps": int})
    return long[SETS_COLUMNS].sort_values(["day", "exercise", "set_no"]).reset_index(drop=True), None


def build_stronglifts(con: duckdb.DuckDBPyConnection, sl_dir: Path = STRONGLIFTS_DIR) -> int:
    """Recreate stronglifts_raw (all VARCHAR) and stronglifts_sets; return raw row count."""
    files = sorted(sl_dir.glob("*.csv"))
    if files:
        con.execute(
            """
            CREATE OR REPLACE TABLE stronglifts_raw AS
            SELECT * EXCLUDE (filename), parse_filename(filename) AS source_file
            FROM read_csv(?, all_varchar = true, union_by_name = true, filename = true)
            """,
            [[str(f) for f in files]],
        )
    else:
        con.execute("CREATE OR REPLACE TABLE stronglifts_raw (source_file VARCHAR)")
    con.execute(
        """
        CREATE OR REPLACE TABLE stronglifts_sets (
            day DATE, exercise VARCHAR, set_no INTEGER, reps INTEGER, weight_kg DOUBLE, source_file VARCHAR
        )
        """
    )
    raw = con.execute("SELECT * FROM stronglifts_raw").df()
    newest_first = {f.name: i for i, f in enumerate(sorted(files, key=lambda f: f.stat().st_mtime, reverse=True))}
    sets, _problem = map_stronglifts(raw)
    sets = newest_per_day(sets, newest_first)
    if not sets.empty:  # noqa: SIM102 (DuckDB reads the local `sets` DataFrame below)
        con.execute("INSERT INTO stronglifts_sets SELECT * FROM sets")
    con.execute(
        """
        CREATE OR REPLACE TABLE stronglifts_workouts (
            day DATE, workout_no DOUBLE, workout_name VARCHAR, program VARCHAR, duration_h DOUBLE,
            start_time VARCHAR, volume_kg DOUBLE, exercises INTEGER, source_file VARCHAR
        )
        """
    )
    workouts = newest_per_day(map_workouts(raw), newest_first)  # noqa: F841 (read by DuckDB below)
    if not workouts.empty:
        con.execute("INSERT INTO stronglifts_workouts SELECT * FROM workouts")
    return scalar(con, "SELECT count(*) FROM stronglifts_raw")


def newest_per_day(df: pd.DataFrame, rank: dict[str, int]) -> pd.DataFrame:
    """Each StrongLifts export holds the whole history, so two exports overlap. Keep, for every day,
    only the rows of the newest file (lowest rank = most recently saved) that has that day."""
    if df.empty or df["source_file"].nunique() < 2:
        return df
    r = df["source_file"].map(rank).fillna(len(rank))
    best = r.groupby(df["day"]).transform("min")
    return df[r == best].reset_index(drop=True)


WORKOUT_COLUMNS = ["day", "workout_no", "workout_name", "program", "duration_h", "start_time",
                   "volume_kg", "exercises", "source_file"]


def map_workouts(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per workout from the StrongLifts export's workout-level columns.

    The export repeats workout fields (name, duration, start time, total volume)
    on every exercise row; this keeps one copy per workout. Empty when the export
    doesn't have those columns.
    """
    cols = list(raw.columns)
    date_c = _find(cols, r"^date\b")
    name_c = _find(cols, r"^workout name")
    if raw.empty or not date_c or not name_c:
        return pd.DataFrame(columns=WORKOUT_COLUMNS)
    no_c, prog_c = _find(cols, r"^workout$"), _find(cols, r"^program")
    dur_c, start_c = _find(cols, r"^duration"), _find(cols, r"^start time")
    vol_c, ex_c = _find(cols, r"^workout volume"), _find(cols, r"^exercise")
    df = pd.DataFrame({
        "day": pd.to_datetime(raw[date_c], errors="coerce").dt.normalize(),
        "workout_no": _number(raw[no_c]) if no_c else np.nan,
        "workout_name": raw[name_c].astype(str).str.strip(),
        "program": raw[prog_c] if prog_c else None,
        "duration_h": _number(raw[dur_c]) if dur_c else np.nan,
        "start_time": pd.to_datetime(raw[start_c], format="%I:%M %p", errors="coerce").dt.strftime("%H:%M") if start_c else None,
        "volume_kg": _number(raw[vol_c]) if vol_c else np.nan,
        "exercise": raw[ex_c].astype(str) if ex_c else "",
        "source_file": raw["source_file"] if "source_file" in raw else "",
    }).dropna(subset=["day"])
    keys = ["day", "workout_no", "workout_name"]
    g = df.groupby(keys, dropna=False).agg(
        program=("program", "first"), duration_h=("duration_h", "first"), start_time=("start_time", "first"),
        volume_kg=("volume_kg", "first"), exercises=("exercise", "nunique"), source_file=("source_file", "first"),
    ).reset_index()
    return g[WORKOUT_COLUMNS].sort_values("day").reset_index(drop=True)
