import numpy as np
import pandas as pd
import pytest

from training_lab.stats import cycling as c


def curve_rows(day, **powers):
    return [{"activity_id": 1, "day": pd.Timestamp(day), "duration_s": d, "power_w": p}
            for d, p in powers.items()]


def test_best_power_by_period_takes_max_per_block():
    curve = pd.DataFrame(
        [{"activity_id": 1, "day": pd.Timestamp("2026-01-05"), "duration_s": 60, "power_w": 300.0},
         {"activity_id": 2, "day": pd.Timestamp("2026-01-20"), "duration_s": 60, "power_w": 320.0},
         {"activity_id": 3, "day": pd.Timestamp("2026-03-02"), "duration_s": 60, "power_w": 280.0}]
    )
    out = c.best_power_by_period(curve)
    assert out["best_w"].tolist() == [320.0, 280.0]
    assert out["period_start"].tolist() == [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-02-16")]


def test_estimate_ftp_methods():
    # Perfect critical-power rider: P(t) = CP + W'/t with CP = 200 W, W' = 20 kJ.
    cp, wp = 200.0, 20_000.0
    rows = [{"activity_id": 1, "day": pd.Timestamp("2026-01-05"), "duration_s": t, "power_w": cp + wp / t}
            for t in (300, 600, 1200, 1800)]
    out = c.estimate_ftp(pd.DataFrame(rows))
    assert (out["day"] == pd.Timestamp("2026-01-05")).all()  # dated on the ride, not the block end
    by = out.set_index("method")["ftp_w"]
    assert by["critical power"] == pytest.approx(200.0)
    assert by["95% of 20 min"] == pytest.approx(0.95 * (cp + wp / 1200))


def test_vo2max_trend_uses_update_days_only():
    v = pd.DataFrame({"day": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-03-01"]),
                      "vo2max": [30.0, 40.0, 30.0, 35.0]})
    out = c.vo2max_trend(v)
    assert out["trend"].tolist() == [30.0, 35.0, 30.0, 35.0]  # one-off spike is damped


def rides_frame(loads, days, durations=None):
    n = len(loads)
    return pd.DataFrame({
        "activity_id": range(n), "day": pd.to_datetime(days), "training_load": loads,
        "duration_s": durations or [3600.0] * n,
    })


def test_training_load_model_recursion_and_rest_days():
    out = c.training_load_model(rides_frame([42.0], ["2026-01-01"]), today=pd.Timestamp("2026-01-03"))
    assert out["day"].tolist() == list(pd.date_range("2025-12-31", "2026-01-03"))
    assert out["load"].tolist() == [0.0, 42.0, 0.0, 0.0]
    assert out["ctl"].iloc[0] == 0.0  # builds up from zero, not seeded with the first ride
    assert out["ctl"].iloc[1] == pytest.approx(1.0)  # 0 + (42 - 0) / 42
    assert out["atl"].iloc[1] == pytest.approx(6.0)  # 0 + (42 - 0) / 7
    assert out["tsb"].iloc[1] == 0.0  # form going into the day uses yesterday's values
    assert out["tsb"].iloc[2] == pytest.approx(1.0 - 6.0)


def test_training_load_model_estimates_missing_load_from_duration():
    out = c.training_load_model(
        rides_frame([60.0, None], ["2026-01-01", "2026-01-02"], [3600.0, 1800.0]),
        today=pd.Timestamp("2026-01-02"),
    )
    assert out["load"].tolist() == [0.0, 60.0, 30.0]


def test_efficiency_factor_filters_unsteady_and_short():
    r = pd.DataFrame({
        "activity_id": [1, 2, 3], "day": pd.to_datetime(["2026-01-01"] * 3),
        "norm_power_w": [210.0, 260.0, 210.0], "avg_power_w": [200.0, 200.0, 200.0],
        "avg_hr": [140.0, 150.0, 140.0], "duration_s": [3600.0, 3600.0, 600.0],
    })
    out = c.efficiency_factor(r)
    assert out["activity_id"].tolist() == [1]  # 2: VI 1.3, 3: too short
    assert out["ef"].iloc[0] == pytest.approx(1.5)


def samples(minutes, power, hr_first, hr_second, step=1.0):
    t = np.arange(0, minutes * 60, step)
    # Switch HR at the midpoint of the analysed window (after 10 min warm-up / 5 min cool-down trim).
    switch = (600 + (t.max() - 300)) / 2 if minutes >= 35 else t.max() / 2
    hr = np.where(t < switch, hr_first, hr_second)
    return pd.DataFrame({"activity_id": 9, "t_s": t, "power_w": power, "hr": hr})


def test_aerobic_decoupling_detects_hr_drift():
    out = c.aerobic_decoupling(samples(60, 200.0, 140.0, 147.0))
    assert out["decoupling_pct"].iloc[0] == pytest.approx((1 - 140 / 147) * 100, abs=0.5)


def test_aerobic_decoupling_time_weighting_and_skips():
    steady = c.aerobic_decoupling(samples(60, 200.0, 140.0, 140.0, step=2.0))
    assert steady["decoupling_pct"].iloc[0] == pytest.approx(0.0)
    no_hr = samples(60, 200.0, 140.0, 140.0).assign(hr=np.nan)
    assert c.aerobic_decoupling(no_hr).empty
    assert c.aerobic_decoupling(samples(10, 200.0, 140.0, 150.0)).empty  # too short


def test_intensity_distribution_shares_sum_to_one():
    zones = pd.DataFrame({"activity_id": 1, "metric": ["hr"] * 4 + ["power"],
                          "zone": [1, 2, 3, 4, 1], "seconds": [1000.0, 2000.0, 600.0, 400.0, 9999.0]})
    rides = pd.DataFrame({"activity_id": [1], "day": pd.to_datetime(["2026-01-10"])})
    out = c.intensity_distribution(zones, rides).set_index("band")["share"]
    assert out.sum() == pytest.approx(1.0)
    assert out["low (Z1–2)"] == pytest.approx(0.75) and out["high (Z4–5)"] == pytest.approx(0.1)


def load_row(ctl, atl, tsb, day="2026-01-10"):
    return pd.DataFrame({"day": [pd.Timestamp(day)], "load": [0.0], "ctl": [ctl], "atl": [atl], "tsb": [tsb]})


@pytest.mark.parametrize("ctl, tsb, level", [
    (2.0, 0.0, "moderate"),
    (50.0, -30.0, "rest"),
    (50.0, -15.0, "easy"),
    (50.0, -5.0, "moderate"),
    (50.0, 10.0, "hard"),
])
def test_recommend_levels(ctl, tsb, level):
    assert c.recommend(load_row(ctl, ctl - tsb, tsb), pd.DataFrame())["level"] == level


def test_recommend_caps_hard_when_garmin_acwr_high():
    status = pd.DataFrame({"day": [pd.Timestamp("2026-01-09")], "acwr_status": ["HIGH"]})
    rec = c.recommend(load_row(50.0, 40.0, 10.0), status)
    assert rec["level"] == "moderate" and "HIGH" in rec["detail"]
