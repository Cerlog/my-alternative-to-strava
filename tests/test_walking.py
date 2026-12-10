import pandas as pd
import pytest

from training_lab.stats import overview as ov
from training_lab.stats import walking as w


def steps_frame(values, start="2026-01-01"):
    return pd.DataFrame({"day": pd.date_range(start, periods=len(values)), "steps": values, "step_goal": 7500})


def test_threshold_is_fixed_not_garmin_goal():
    d = w.tenk_days(steps_frame([9999, 10000, 8000, None]))
    assert d["tenk"].tolist() == [False, True, False]  # untracked day dropped; goal of 7500 ignored


def test_streaks_break_on_missing_day_and_report_dates():
    s = steps_frame([12000, 11000, 10500, 3000, 15000, None, 10000, 10001])
    st = w.streaks(w.tenk_days(s), today=pd.Timestamp("2026-01-08"))
    assert st["longest"] == 3 and st["longest_start"] == pd.Timestamp("2026-01-01")
    assert st["longest_end"] == pd.Timestamp("2026-01-03")
    assert st["current"] == 2 and st["current_start"] == pd.Timestamp("2026-01-07")  # the gap on 01-06 broke it
    assert st["total"] == 6


def test_current_streak_survives_until_today_is_in():
    s = steps_frame([12000, 12000])  # last 10k day yesterday
    assert w.streaks(w.tenk_days(s), today=pd.Timestamp("2026-01-03"))["current"] == 2
    assert w.streaks(w.tenk_days(s), today=pd.Timestamp("2026-01-04"))["current"] == 0


def test_per_period_and_month_to_date():
    s = steps_frame([12000] * 3 + [5000] * 30 + [11000])  # Jan 1–3 10k, Feb 3 10k
    d = w.tenk_days(s)
    m = w.per_period(d, "M").set_index("period")
    assert m.loc["2026-01-01", "tenk_days"] == 3 and m.loc["2026-02-01", "tenk_days"] == 1
    assert m.loc["2026-01-01", "share"] == pytest.approx(3 / 31)
    assert len(w.per_period(d, "W")) == 6
    assert w.month_to_date(d, today=pd.Timestamp("2026-02-15")) == 1


def test_insight_and_goal():
    d = w.tenk_days(steps_frame([12000, 12000, 4000]))
    text = w.insight(d, w.streaks(d, today=pd.Timestamp("2026-01-03")), today=pd.Timestamp("2026-01-03"))
    assert "2 days with 10,000+ steps out of 3" in text and "Longest streak 2 days (01 Jan – 02 Jan 2026)" in text
    single = w.tenk_days(steps_frame([12000, 4000, 12000]))
    assert "No two 10k days in a row yet" in w.insight(single, w.streaks(single))
    goals = pd.DataFrame({"metric": ["tenk_days_month"], "target": [20], "deadline": [None]})
    prog = ov.goal_progress(goals, {"tenk_days_month": 5}, {"tenk_days_month": 0})
    assert prog["progress"].iloc[0] == pytest.approx(0.25)
