import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from training_lab.ingest.monthly import chunked
from training_lab.stats import wellness as w
from training_lab.transform.wellness import parse_wellness


def write_raw(tmp_path, n_days=40, rhr=55.0, spike_days=(), worn_min=600):
    dirs = {k: tmp_path / k for k in ("rhr", "stress", "bb", "im")}
    for d in dirs.values():
        d.mkdir()
    days = pd.date_range("2026-01-01", periods=n_days)
    rhr_vals = [{"calendarDate": f"{d:%Y-%m-%d}", "value": rhr + (12 if i in spike_days else (i % 3) - 1)}
                for i, d in enumerate(days)]
    rhr_vals.append({"calendarDate": "2026-03-01", "value": None})
    (dirs["rhr"] / "2026-01.json").write_text(json.dumps(
        [{"allMetrics": {"metricsMap": {"WELLNESS_RESTING_HEART_RATE": rhr_vals}}}]))
    (dirs["stress"] / "2026-01.json").write_text(json.dumps(
        [{"calendarDate": f"{d:%Y-%m-%d}", "values": {"overallStressLevel": 30, "restStressDuration": worn_min * 60,
                                                         "lowStressDuration": None}} for d in days]
        + [{"calendarDate": "2026-03-02", "values": {"overallStressLevel": -1}}]))
    (dirs["bb"] / "2026-01.json").write_text(json.dumps([{
        "date": "2026-01-01", "charged": 40, "drained": 30,
        "bodyBatteryValueDescriptorDTOList": [{"bodyBatteryValueDescriptorIndex": 0, "bodyBatteryValueDescriptorKey": "timestamp"},
                                              {"bodyBatteryValueDescriptorIndex": 1, "bodyBatteryValueDescriptorKey": "bodyBatteryLevel"}],
        "bodyBatteryValuesArray": [[1, None], [2, 35], [3, 80], [4, 50]]}]))
    (dirs["im"] / "2026-01.json").write_text(json.dumps(
        [{"calendarDate": "2026-01-05", "moderateValue": 30, "vigorousValue": 10}]))
    return dirs


def test_parse_wellness_merges_sources(tmp_path):
    d = write_raw(tmp_path, n_days=3)
    df = parse_wellness(d["rhr"], d["stress"], d["bb"], d["im"]).set_index("day")
    first = df.loc["2026-01-01"]
    assert first["resting_hr"] == 54.0 and first["worn_min"] == 600 and first["stress_rest_min"] == 600
    assert (first["bb_min"], first["bb_max"], first["bb_charged"]) == (35, 80, 40)
    assert df.loc["2026-01-05", "im_vigorous"] == 10
    assert "2026-03-01" not in df.index.strftime("%Y-%m-%d")  # null RHR and no other source
    assert "2026-03-02" not in df.index.strftime("%Y-%m-%d")  # negative stress = no data


def wellness_frame(values, worn_min=600):
    days = pd.date_range("2026-01-01", periods=len(values))
    return pd.DataFrame({"day": days, "resting_hr": values, "worn_min": worn_min})


def test_baseline_excludes_today_and_flags_spike():
    vals = [55.0, 56.0, 54.0] * 10 + [70.0]
    base = w.rhr_baseline(wellness_frame(vals))
    last = base.iloc[-1]
    assert last["baseline"] == 55.0  # spike not part of its own baseline
    assert last["threshold"] == 60.0  # max(5 bpm, 2 x spread) with spread floored at 1.5
    assert bool(last["elevated"]) and not base["elevated"].iloc[:-1].any()
    assert base["baseline"].iloc[:7].isna().all()  # < 7 days of history


def test_short_wear_days_are_ignored():
    vals = [55.0] * 30 + [75.0]
    df = wellness_frame(vals)
    df.loc[30, "worn_min"] = 60  # watch worn 1 h that day
    base = w.rhr_baseline(df)
    assert base["day"].max() < pd.Timestamp("2026-01-31")
    q = w.rhr_quality(df).set_index("day")["quality"]
    assert q["2026-01-31"] == "too short" and q["2026-01-01"] == "reliable (8 h+)"


def test_episodes_group_and_grade():
    vals = [55.0, 56.0, 54.0] * 10 + [62.0, 63.0, 55.0, 55.0, 55.0, 61.5]
    base = w.rhr_baseline(wellness_frame(vals))
    loads = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=36), "load": 0.0})
    loads.loc[29, "load"] = 150.0  # hard day right before the first episode
    ep = w.elevated_episodes(base, loads)
    assert ep["days_elevated"].tolist() == [1, 2]  # newest first
    assert ep["severity"].tolist() == ["watch", "warning"]
    assert ep["load_before"].tolist() == [0.0, 150.0]


@pytest.mark.parametrize("tail, level", [
    ([55.0], "ok"),
    ([62.0], "watch"),
    ([62.0, 63.0], "warning"),
    ([66.0], "warning"),  # one day >= +8 bpm
])
def test_latest_status(tail, level):
    vals = [55.0, 56.0, 54.0] * 10 + tail
    df = wellness_frame(vals)
    base = w.rhr_baseline(df)
    assert w.latest_status(base, today=df["day"].max())["level"] == level


def test_latest_status_stale():
    df = wellness_frame([55.0] * 20)
    status = w.latest_status(w.rhr_baseline(df), today=pd.Timestamp("2026-03-01"))
    assert status["level"] == "no_data" and "days ago" in status["detail"]


def test_load_vs_rhr_detects_positive_link():
    rng = np.random.default_rng(0)
    load_vals = rng.choice([0.0, 0.0, 50.0, 150.0], size=60)
    rhr = [55.0] + [55.0 + 0.04 * l + rng.normal(0, 0.5) for l in load_vals[:-1]]
    df = wellness_frame(rhr)
    loads = pd.DataFrame({"day": df["day"], "load": load_vals})
    link = w.load_vs_rhr(w.rhr_baseline(df), loads)
    assert link["spearman"] > 0.5 and link["after_hard"] > link["after_rest"]
    assert "strong link" in w.insight_load(link) or "moderate link" in w.insight_load(link)


def test_weekly_intensity_minutes_vigorous_double():
    df = pd.DataFrame({"day": pd.to_datetime(["2026-01-05", "2026-01-06"]), "im_moderate": [30, 20], "im_vigorous": [10, 0]})
    out = w.weekly_intensity_minutes(df)
    assert out["total"].tolist() == [70]


def test_chunked_splits_ranges():
    calls = []

    def fetch(s, e):
        calls.append((s, e))
        return [s]

    assert chunked(fetch, max_days=28)("2026-01-01", "2026-01-31") == ["2026-01-01", "2026-01-29"]
    assert calls == [("2026-01-01", "2026-01-28"), ("2026-01-29", "2026-01-31")]
    assert chunked(lambda s, e: {"x": s}, 7)("2026-01-01", "2026-01-10") == [{"x": "2026-01-01"}, {"x": "2026-01-08"}]
