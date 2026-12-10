from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from training_lab import serve
from training_lab.stats import alerts, cycling, training

APP = str(Path(__file__).parents[1] / "src/training_lab/app/main.py")


# ---------------------------------------------------------------- alerts
def test_alert_checks():
    today = pd.Timestamp("2026-11-27")
    curve = pd.DataFrame({"activity_id": [1, 2], "day": pd.to_datetime(["2026-10-01", "2026-11-26"]),
                          "duration_s": 1200, "power_w": [190.0, 200.0]})
    rides = pd.DataFrame({"activity_id": [1, 2], "name": ["old", "Zwift - Race"]})
    ready = pd.DataFrame({"day": [today], "score": [42], "notes": ["resting HR +9 bpm"]})
    streak = {"current": 3, "current_start": today - pd.Timedelta(days=2), "longest": 3}
    goals = pd.DataFrame({"metric": ["ctl"], "target": [20], "label": ["Fitness 20"], "status": ["reached"], "current": [21.0]})
    found = alerts.check({"level": "warning", "headline": "Resting HR clearly elevated", "detail": "x"},
                         ready, curve, rides, streak, goals, today)
    titles = [a["title"] for a in found]
    assert titles == ["Resting HR clearly elevated", "Readiness 42/100: recover", "New 20 min power record: 200 W",
                      "10k-step streak record: 3 days", "Goal reached: Fitness 20"]
    assert "Zwift - Race" in found[2]["body"]


def test_old_records_and_ok_status_dont_alert():
    curve = pd.DataFrame({"activity_id": [1, 2], "day": pd.to_datetime(["2026-01-01", "2026-02-01"]),
                          "duration_s": 60, "power_w": [300.0, 350.0]})  # a record, but not recent
    found = alerts.check({"level": "ok"}, pd.DataFrame(), curve, pd.DataFrame(columns=["activity_id", "name"]),
                         {"current": 0}, None, pd.Timestamp("2026-11-27"))
    assert found == []


def test_notify_sends_each_alert_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(alerts.shutil, "which", lambda _: "/usr/bin/notify-send")
    monkeypatch.setattr(alerts.subprocess, "run", lambda args, **kw: calls.append(args))
    log = tmp_path / "alerts.jsonl"
    a = [{"key": "rhr:2026-11-27", "level": "warning", "title": "Resting HR up", "body": "b"}]
    assert len(alerts.notify(a, log)) == 1 and len(calls) == 1
    assert "--urgency=critical" in calls[0]
    assert alerts.notify(a, log) == [] and len(calls) == 1  # already sent
    assert alerts.recent_alerts(5, log)[0]["title"] == "Resting HR up"


# ---------------------------------------------------------------- plan builder
def load_frame(ctl=20.0, days=60):
    rides = pd.DataFrame({"activity_id": range(days), "day": pd.date_range("2026-01-01", periods=days),
                          "training_load": ctl, "duration_s": 3600.0})
    return cycling.training_load_model(rides, today=pd.Timestamp("2026-01-01") + pd.Timedelta(days=days - 1))


def test_plan_reaches_target_within_ramp_and_tapers():
    load = load_frame()
    start_ctl = float(load["ctl"].iloc[-1])
    plan, s = training.build_plan(load, start_ctl + 15, load["day"].iloc[-1] + pd.Timedelta(days=84),
                                  ["Tue", "Thu", "Sat", "Sun"], max_ramp=5)
    assert s["reached"] and s["weeks"] == 12
    weekly = plan.groupby("week")["ctl"].last()
    assert (weekly.diff().dropna() <= 5.01).all()
    assert set(plan.loc[plan["load"] > 0, "weekday"]) == {"Tue", "Thu", "Sat", "Sun"}
    wk = plan.groupby("week")["load"].sum()
    assert wk[4] < wk[3] and wk[8] < wk[7]  # recovery weeks
    assert plan["tsb"].iloc[-1] > plan.loc[plan["week"] == 11, "tsb"].iloc[-1]  # taper freshens you up


def test_plan_out_of_reach_explains():
    load = load_frame()
    _, s = training.build_plan(load, 200, load["day"].iloc[-1] + pd.Timedelta(days=21), ["Sat"], max_ramp=5)
    assert not s["reached"] and "needs about" in s["notes"][0]
    assert training.build_plan(load, 40, load["day"].iloc[-1] + pd.Timedelta(days=3), ["Sat"])[0].empty


def test_session_for_load():
    typ = {"Free ride": 40.0, "Workout": 80.0, "Race": 100.0}
    assert training.session_for_load(0, typ) == "rest"
    assert training.session_for_load(20, typ).startswith("easy")
    assert training.session_for_load(45, typ).startswith("endurance")
    assert training.session_for_load(85, typ).startswith("structured")
    assert training.session_for_load(130, typ).startswith("hard")


# ---------------------------------------------------------------- year in review
def test_review_markdown_and_pdf(fixture_db):
    from training_lab.app import metrics
    from training_lab.stats import review

    metrics.base_frames.clear()
    metrics.all_series.clear()
    r = review.year_review(2026, metrics.base_frames())
    md = review.to_markdown(r)
    assert md.startswith("# 2026 in review") and "## Cycling" in md and "## Strength" in md
    assert review.to_pdf(r)[:5] == b"%PDF-"


def test_year_review_page(fixture_db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page("app_pages/year_review.py").run()
    assert not at.exception, at.exception
    assert any(b.label == "Download PDF" for b in at.get("download_button"))


# ---------------------------------------------------------------- phone access
def test_serve_refuses_without_password(monkeypatch):
    monkeypatch.setenv("DASHBOARD_PASSWORD", "short")
    monkeypatch.setattr("sys.argv", ["serve"])
    with pytest.raises(SystemExit) as e:
        serve.main()
    assert "DASHBOARD_PASSWORD" in str(e.value)
    assert serve.lan_ip().count(".") == 3


def test_password_gate_in_lan_mode(fixture_db, monkeypatch):
    monkeypatch.setenv("TRAINING_LAB_LAN", "1")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "correct-horse")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.metric and at.text_input(key="login_password")  # nothing shown before login
    at.text_input(key="login_password").set_value("wrong")
    at.button[0].click().run()
    assert at.error and not at.metric
    at.text_input(key="login_password").set_value("correct-horse")
    at.button[0].click().run()
    assert not at.exception and at.metric  # Overview visible


def test_no_gate_on_localhost(fixture_db, monkeypatch):
    monkeypatch.delenv("TRAINING_LAB_LAN", raising=False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception and at.metric
