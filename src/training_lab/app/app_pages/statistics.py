import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from training_lab.app import metrics
from training_lab.app.data import explain, with_events
from training_lab.stats import overview as ov
from training_lab.stats import trends

st.title("Statistics")

series = metrics.all_series()
f = metrics.base_frames()
keys = [k for k, d in series.items() if len(d) >= 8]

# --------------------------------------------------------------------------- trend table
with st.container(border=True):
    st.subheader("Trends")
    since_label = st.segmented_control("Since", ["All data", "Last 12 months", "Last 6 months"], default="All data",
                                       key="trend_since", label_visibility="collapsed")
    since = {"Last 12 months": pd.Timestamp.today() - pd.DateOffset(years=1),
             "Last 6 months": pd.Timestamp.today() - pd.DateOffset(months=6)}.get(since_label)
    rows = []
    for k in keys:
        label, unit, _ = metrics.series_label(k)
        t = trends.trend(series[k], since=since)
        rows.append({"metric": label, "unit": unit, "verdict": t["verdict"], "per month": t["slope_per_month"],
                     "95% CI low": t["ci_low"], "95% CI high": t["ci_high"], "p (line)": t["p_value"],
                     "p (Mann-Kendall)": t["kendall_p"], "robust slope": t["theil_sen_per_month"], "n": t["n"],
                     "from": t["start"], "to": t["end"]})
    table = pd.DataFrame(rows)
    st.dataframe(
        table, hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["per month", "95% CI low", "95% CI high", "p (line)", "p (Mann-Kendall)", "robust slope"]}
        | {"from": st.column_config.DateColumn(), "to": st.column_config.DateColumn()},
        alt="Trend test results for every metric",
    )
    explain(
        "For each metric, three complementary tests over the chosen period:\n"
        "- **per month** with a **95% confidence interval**: the straight-line (least squares) trend. If the "
        "interval doesn't include 0, the trend is unlikely to be chance.\n"
        "- **p (line)** and **p (Mann-Kendall)**: the probability of seeing a trend this strong if there were "
        "none. Below 0.05 is conventionally 'significant'. Mann-Kendall only asks whether later values tend to "
        "be higher, so it isn't fooled by a few extreme points.\n"
        "- **robust slope** (Theil–Sen): the median of all pairwise slopes, insensitive to outliers.\n\n"
        "The verdict says **rising/falling** only when both tests agree. Caveats: points close in time aren't "
        "independent (yesterday's fitness predicts today's), which makes p-values look better than they are, "
        "especially for fitness; and a straight line is a simplification of seasons and training blocks, "
        "which the change points below capture better."
    )

# --------------------------------------------------------------------------- metric detail
with st.container(border=True):
    st.subheader("Metric detail: trend and change points")
    choice = st.selectbox("Metric", keys, format_func=lambda k: metrics.series_label(k)[0], key="stat_metric",
                          index=keys.index("ftp_w") if "ftp_w" in keys else 0)
    label, unit, desc = metrics.series_label(choice)
    d = series[choice]
    t = trends.trend(d)
    cps = trends.change_points(d)
    pts = alt.Chart(d).mark_circle(size=40, opacity=0.6).encode(
        x=alt.X("day:T", title=None), y=alt.Y("value:Q", title=f"{label} ({unit})" if unit else label, scale=alt.Scale(zero=False)),
        tooltip=["day:T", alt.Tooltip("value:Q", format=".1f")])
    seg = alt.Chart(cps).mark_rule(color="darkorange", strokeWidth=3).encode(x="start:T", x2="end:T", y="mean:Q",
                                                                            tooltip=["start:T", "end:T", alt.Tooltip("mean:Q", format=".1f"), "n:Q"])
    layers = [pts, seg]
    if not np.isnan(t["slope_per_month"]):
        x0 = d["day"].min()
        line = pd.DataFrame({"day": [x0, d["day"].max()]})
        months = (line["day"] - x0).dt.days / trends.DAYS_PER_MONTH
        intercept = d["value"].mean() - t["slope_per_month"] * ((d["day"] - x0).dt.days / trends.DAYS_PER_MONTH).mean()
        line["value"] = intercept + t["slope_per_month"] * months
        layers.append(alt.Chart(line).mark_line(strokeDash=[6, 4], color="gray").encode(x="day:T", y="value:Q"))
    st.altair_chart(with_events(alt.layer(*layers), d["day"]), alt=f"{label} over time with trend line and level shifts")
    st.dataframe(cps.round({"mean": 1}), hide_index=True, column_config={"start": st.column_config.DateColumn(), "end": st.column_config.DateColumn()},
                 alt="Detected segments with their average level")
    explain(
        f"**{label}** ({desc}). Dots are the data, the dashed grey line the straight-line trend, and the "
        "**orange bars** the segments found by change-point detection: periods with a stable average level, "
        "split where the level shifted (e.g. a new training block, a break, an illness). A split is only "
        "accepted if it explains clearly more than random noise would (BIC penalty), so few segments means "
        "a stable metric.",
        trends.trend_sentence(label, unit, t) + (f" {len(cps)} segments; latest level {cps['mean'].iloc[-1]:.1f} since "
                                                 f"{cps['start'].iloc[-1]:%d %b %Y}." if len(cps) else ""),
    )

# --------------------------------------------------------------------------- correlation explorer
with st.container(border=True):
    st.subheader("Correlation explorer")
    dm = ov.daily_metrics(f["acts"], f["load"], f["well"], f["sleep"], f["steps"], f["sessions"], f["rhr_base"])
    cols = [c for c in ov.METRIC_LABELS if c in dm and dm[c].notna().sum() >= 8]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        x = st.selectbox("Cause (x)", cols, index=cols.index("training_load") if "training_load" in cols else 0,
                         format_func=ov.METRIC_LABELS.get, key="corr_x")
        y_opts = [c for c in cols if c != x]
        y_default = next((c for c in ["rhr_deviation", "resting_hr", "ride_np"] if c in y_opts), y_opts[0])
        y = st.selectbox("Effect (y)", y_opts, index=y_opts.index(y_default),
                         format_func=ov.METRIC_LABELS.get, key="corr_y")
        lag = st.number_input("x days earlier", min_value=0, max_value=7, value=1, key="corr_lag")
    res = trends.correlate(dm, x, y, int(lag))
    if res["n"]:
        st.scatter_chart(res["data"], x="x", y="y", x_label=ov.METRIC_LABELS[x], y_label=ov.METRIC_LABELS[y],
                         alt="Scatter of the two chosen daily metrics")
    explain(
        "Pick any two daily metrics and a lag: **x days earlier** tests whether yesterday's (or last week's) "
        "x relates to today's y, e.g. training load → next-day resting HR, or sleep → next-day ride power. "
        "**Spearman ρ** runs from −1 to +1 and works on ranks, so it catches any steady up/down relationship "
        "and isn't thrown by outliers. Only days with both values count; many body metrics exist on few days "
        "because the watch wasn't worn.",
        trends.describe_correlation(res, ov.METRIC_LABELS[x], ov.METRIC_LABELS[y], int(lag)),
    )
