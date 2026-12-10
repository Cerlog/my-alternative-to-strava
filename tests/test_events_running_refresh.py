import json

import numpy as np
import pandas as pd
import pytest

from training_lab import refresh
from training_lab.stats import events as ev
from training_lab.stats import running as r


# ---------------------------------------------------------------- events
def test_load_save_roundtrip(tmp_path):
    path = tmp_path / "e.csv"
    path.write_text("date,end_date,type,note\n2026-01-05,,Illness,flu\n2026-01-01,2026-01-03,travel,\nbad,,note,x\n")
    e = ev.load_events(path)
    assert e["type"].tolist() == ["travel", "illness"]           # sorted, lower-cased, bad date dropped
    assert e.loc[1, "end_date"] == pd.Timestamp("2026-01-05")    # single-day: end = start
    ev.save_events(e, tmp_path / "out.csv")
    assert ev.load_events(tmp_path / "out.csv").equals(e)
    assert ev.load_events(tmp_path / "missing.csv").empty


def test_in_range_and_event_days(tmp_path):
    e = pd.DataFrame({"date": pd.to_datetime(["2026-01-01", "2026-02-01"]),
                      "end_date": pd.to_datetime(["2026-01-03", "2026-02-01"]), "type": ["illness", "race"], "note": ""})
    assert len(ev.in_range(e, pd.Timestamp("2026-01-03"), pd.Timestamp("2026-01-20"))) == 1
    assert len(ev.event_days(e)) == 4 and len(ev.event_days(e, {"illness"})) == 3


def test_readiness_validation_detects_lower_scores_before_illness():
    days = pd.date_range("2026-01-01", periods=40)
    score = np.full(40, 90.0)
    score[17:21] = [70, 60, 55, 65]  # 3 days before + illness start on day 20
    ready = pd.DataFrame({"day": days, "score": score})
    events = pd.DataFrame({"date": [days[20]], "end_date": [days[21]], "type": ["illness"], "note": ""})
    rng = np.random.default_rng(0)
    rides = pd.DataFrame({"day": days, "norm_power_w": 150 + (score - 80) * 0.5 + rng.normal(0, 0.5, 40), "avg_hr": 130.0})
    v = ev.readiness_validation(ready, events, rides)
    assert v["bad_mean"] < v["other_mean"] and v["warned_share"] == 1.0
    assert v["ride_n"] >= 30 and v["ride_rho"] > 0.5
    text = ev.validation_sentence(v)
    assert "dipped below 75" in text and "significant" in text


def test_readiness_validation_without_events():
    v = ev.readiness_validation(pd.DataFrame({"day": pd.date_range("2026-01-01", periods=3), "score": 80}),
                                ev.load_events(None) if False else pd.DataFrame(columns=ev.EVENT_COLUMNS), pd.DataFrame(columns=["day", "norm_power_w", "avg_hr"]))
    assert "No illness" in ev.validation_sentence(v)


# ---------------------------------------------------------------- running
@pytest.mark.parametrize("vdot, dist, expected_min", [(50, 5000, 19.95), (50, 42195, 190.8), (40, 10000, 50.05)])
def test_vdot_predictions_match_daniels_tables(vdot, dist, expected_min):
    assert r.predict_time(vdot, dist) == pytest.approx(expected_min, abs=0.4)


def test_race_predictions_riegel_from_best_outdoor_run():
    per = pd.DataFrame({"indoor": [False, True, False], "km": [5.0, 10.0, 2.0], "pace_min_km": [6.0, 5.0, 4.0]})
    p = r.race_predictions(40, per).set_index("race")
    assert p.loc["5 km", "riegel_time_min"] == pytest.approx(30.0)  # the 5 km outdoor run itself
    assert p.loc["10 km", "riegel_time_min"] == pytest.approx(30 * 2 ** 1.06)


def test_pace_zones_ordered():
    z = r.pace_zones(45)
    to_s = lambda p: int(p.split(":")[0]) * 60 + int(p.split(":")[1])
    fast = [to_s(p) for p in z["fast_pace"]]
    assert fast == sorted(fast, reverse=True)  # E slowest ... R fastest


def test_running_hr_profile_and_trace():
    t = np.arange(0, 1800, 6.0)
    s = pd.DataFrame({"activity_id": 1, "t_s": t, "hr": np.where(t > 600, 160.0, 130.0), "speed_mps": 2.5})
    prof = r.running_hr_profile(s)
    assert prof["lthr"] == pytest.approx(160.0, abs=1) and prof["runs"] == 1
    tr = r.run_trace(s)
    assert tr["pace_min_km"].iloc[-1] == pytest.approx(1000 / 2.5 / 60)


# ---------------------------------------------------------------- refresh
def test_first_month_and_last_run(tmp_path, monkeypatch):
    (tmp_path / "garmin" / "steps").mkdir(parents=True)
    for m in ["2025-03", "2024-07"]:
        (tmp_path / "garmin" / "steps" / f"{m}.json").write_text("[]")
    (tmp_path / "garmin" / "personal_records").mkdir()
    (tmp_path / "garmin" / "personal_records" / "2026-11-27.json").write_text("[]")  # not a month file
    assert refresh.first_month(tmp_path) == "2024-07"
    assert refresh.first_month(tmp_path / "empty") == refresh.DEFAULT_START
    monkeypatch.setattr(refresh, "LOG", tmp_path / "log.jsonl")
    assert refresh.last_run() is None
    refresh._log({"started": "2026-11-27T06:30:00", "status": "ok"})
    refresh._log({"started": "2026-11-28T06:30:00", "status": "login needed"})
    assert refresh.last_run()["status"] == "login needed"


def test_refresh_exits_2_when_login_needed(tmp_path, monkeypatch):
    from garminconnect import GarminConnectAuthenticationError

    import training_lab.ingest.garmin_auth as auth

    def no_login(interactive=True):
        raise GarminConnectAuthenticationError("expired")

    monkeypatch.setattr(auth, "get_client", no_login)
    monkeypatch.setattr(refresh, "LOG", tmp_path / "log.jsonl")
    assert refresh.run() == 2
    assert json.loads((tmp_path / "log.jsonl").read_text())["status"] == "login needed"
