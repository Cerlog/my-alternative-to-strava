import altair as alt
import pandas as pd
import streamlit as st

from training_lab.app import metrics
from training_lab.app.data import explain
from training_lab.stats import overview as ov

st.title("Data coverage")

# --------------------------------------------------------------------------- refresh
with st.container(border=True):
    from training_lab import refresh

    last = refresh.last_run()
    with st.container(horizontal=True, vertical_alignment="center"):
        if last:
            when = pd.Timestamp(last["started"])
            msg = f"Last refresh {when:%d %b %Y %H:%M}: **{last['status']}**"
            if last.get("seconds") is not None:
                msg += f" in {last['seconds']} s"
            st.markdown(msg + (f" — {last['message']}" if last.get("message") else ""))
        else:
            st.markdown("Never refreshed from the dashboard or timer yet.")
    from training_lab.app import setup

    setup.sync_now("refresh_now", "Refresh now")
    explain(
        "**Refresh now** fetches what's new from Garmin (the current month, a few late-sync days of the previous "
        "one, and per-second samples of new activities) and rebuilds every table, usually in under a minute. "
        "To have it happen automatically every morning, use the daily timer in `deploy/` or the Docker setup "
        "(see the README). If Garmin asks for a new login, connect again on the **Settings** page."
    )

f = metrics.base_frames()
rides, acts = f["rides"], f["acts"]
sources = {
    "rides": rides["day"],
    "runs": acts.loc[acts["sport"] == "running", "day"],
    "rides with power": rides.loc[rides["avg_power_w"].notna(), "day"],
    "rides with heart rate": rides.loc[rides["avg_hr"].notna(), "day"],
    "StrongLifts workouts": f["workouts"]["day"],
    "steps": f["steps"].dropna(subset=["steps"])["day"],
    "resting HR (any)": f["well"].dropna(subset=["resting_hr"])["day"],
    "resting HR (worn 4 h+)": f["rhr_base"]["day"],
    "sleep": f["sleep"].loc[f["sleep"]["sleep_h"] >= 3, "day"],
    "body weight": f["weight"]["day"],
}
first = min(pd.to_datetime(s).min() for s in sources.values() if len(s))
start = st.selectbox("From", sorted({pd.Timestamp(year=y, month=1, day=1) for y in range(first.year, pd.Timestamp.today().year + 1)}),
                     index=None, placeholder="first record", format_func=lambda d: f"{d:%Y}", key="coverage_from") or first
end = pd.Timestamp.today().normalize()
cov = ov.coverage(sources, pd.Timestamp(start).replace(day=1), end)

with st.container(border=True):
    st.subheader("Share of days covered per month")
    st.altair_chart(
        alt.Chart(cov).mark_rect().encode(
            x=alt.X("month:T", title=None, axis=alt.Axis(format="%b %y")),
            y=alt.Y("source:N", title=None, sort=list(sources)),
            color=alt.Color("share:Q", title="days covered", scale=alt.Scale(scheme="blues", domain=[0, 1]),
                            legend=alt.Legend(format="%")),
            tooltip=["month:T", "source:N", "days_covered:Q", "days_in_month:Q", alt.Tooltip("share:Q", format=".0%")],
        ).properties(height=320),
        alt="Heatmap of data coverage per source and month",
    )
    explain(
        "For each data source, the share of days in each month that have data (dark = most days). Training "
        "sources (rides, workouts) are naturally not daily; body signals (steps, resting HR, sleep) are only "
        "as good as how often the watch is worn. Light rows are where analyses on the Health page have the "
        "least to go on."
    )

with st.container(border=True):
    st.subheader("Per source")
    rows = []
    for name, s in sources.items():
        s = pd.to_datetime(pd.Series(s)).dropna()
        last90 = s[s > end - pd.Timedelta(days=90)].dt.normalize().nunique()
        rows.append({"source": name, "days with data": s.dt.normalize().nunique(),
                     "first": s.min() if len(s) else pd.NaT, "last": s.max() if len(s) else pd.NaT,
                     "last 90 days": last90})
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={"first": st.column_config.DateColumn(), "last": st.column_config.DateColumn()},
                 alt="Coverage summary per data source")
    explain(
        "Total days with data, the first and last date, and how many of the last 90 days are covered. "
        "**To fill the biggest gaps:** wear the watch all day and at night (steps, resting HR, sleep, HRV), use "
        "an HR strap on Zwift (rides with heart rate), and add weigh-ins to `data/raw/manual/body_weight.csv`."
    )
