import pandas as pd

from training_lab.stats import cycling, insights


def test_empty_inputs_give_empty_sentences():
    empty = pd.DataFrame(columns=["day", "vo2max", "start_local", "duration_s", "ftp_w", "method",
                                  "acute_load", "period_start", "duration_s", "best_w", "ef", "band", "share",
                                  "norm_power_w", "steps"])
    assert insights.vo2max(empty) == ""
    assert insights.ftp(empty, 300) == ""
    assert insights.power_curve(empty) == ""
    assert insights.efficiency(empty) == ""
    assert insights.intensity(empty) == ""
    assert insights.decoupling(None) == ""


def test_weekly_hours_compares_windows():
    today = pd.Timestamp("2026-06-30")
    starts = list(pd.date_range("2026-03-10", periods=12, freq="7D")) + list(pd.date_range("2026-06-05", periods=4, freq="7D"))
    rides = pd.DataFrame({"start_local": starts, "duration_s": [3600.0] * 12 + [7200.0] * 4})
    text = insights.weekly_hours(rides, today)
    assert "2.0 h/week" in text and "up" in text


def test_ftp_flags_stale_profile():
    est = pd.DataFrame({"day": pd.to_datetime(["2026-01-01"]), "ftp_w": [170.0], "method": ["95% of 20 min"]})
    assert "update it in Garmin Connect" in insights.ftp(est, 305.0)
    assert "update it" not in insights.ftp(est, 172.0)


def test_intensity_pattern_classification():
    def dist(low, mod, high):
        return pd.DataFrame({"period_start": pd.Timestamp("2026-01-01"),
                             "band": ["low (Z1–2)", "moderate (Z3)", "high (Z4–5)"], "share": [low, mod, high]})
    assert "polarized" in insights.intensity(dist(0.8, 0.05, 0.15))
    assert "pyramidal" in insights.intensity(dist(0.75, 0.18, 0.07))
    assert "threshold-heavy" in insights.intensity(dist(0.57, 0.37, 0.06))  # low > mod > high, but Z3-heavy
    assert "threshold-heavy" in insights.intensity(dist(0.3, 0.5, 0.2))


def test_load_model_sentence_mentions_peak():
    rides = pd.DataFrame({"activity_id": range(60), "day": pd.date_range("2026-01-01", periods=60),
                          "training_load": [80.0] * 30 + [0.0] * 30, "duration_s": [3600.0] * 60})
    load = cycling.training_load_model(rides, today=pd.Timestamp("2026-03-01"))
    text = insights.load_model(load)
    assert "peak was" in text and "down" in text


def test_decoupling_verdicts():
    assert "good aerobic endurance" in insights.decoupling(3.0)
    assert "drift" in insights.decoupling(8.0)
    others = pd.DataFrame({"decoupling_pct": [2.0, 4.0, 6.0]})
    assert "median across 3 rides is 4.0%" in insights.decoupling(3.0, others)


def test_steps_excludes_untracked():
    tracked = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=120), "steps": [8000] * 120})
    assert "8,000" in insights.steps(tracked, pd.Timestamp("2026-04-30"))
