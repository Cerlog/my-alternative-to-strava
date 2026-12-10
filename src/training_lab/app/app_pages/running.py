import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from training_lab.app import data
from training_lab.app.data import explain
from training_lab.stats import cycling as cstats
from training_lab.stats import running as stats

st.title("Running")

runs = data.runs()
per = stats.per_run(runs)
if per.empty:
    st.info("No runs yet.")
    st.stop()
per["kind"] = per["indoor"].map({True: "Treadmill", False: "Outdoor"})

with st.container(horizontal=True):
    st.metric("Runs", len(per), border=True)
    st.metric("Distance", f"{per['km'].sum():.0f} km", border=True)
    st.metric("Treadmill runs", int(per["indoor"].sum()), border=True)
    st.metric("Last run", f"{per['day'].iloc[-1]:%d %b %Y}", border=True)
st.markdown(f":material/insights: **Your trend:** {stats.insight(per)}")


section = st.segmented_control("Section", ["Overview", "Zones & predictions", "Run detail"], default="Overview",
                               key="running_section", label_visibility="collapsed")

if section == "Overview":
    with st.container(border=True):
        st.subheader("Weekly distance")
        st.bar_chart(stats.weekly_volume(runs[runs["distance_m"] >= 500]), x="week", y="km",
                     alt="Running kilometres per week")
        explain(
            "Kilometres run per week (Monday–Sunday), weeks without runs shown as zero. Running volume "
            "should rise gradually: a common rule is no more than ~10% per week, because tendons and "
            "bones adapt more slowly than heart and lungs."
        )

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Pace per run")
        st.altair_chart(
            alt.Chart(per).mark_circle(size=60).encode(
                x=alt.X("day:T", title=None),
                y=alt.Y("pace_min_km:Q", title="min per km", scale=alt.Scale(reverse=True, zero=False)),
                color=alt.Color("kind:N", title=None),
                tooltip=["day:T", "km:Q", alt.Tooltip("pace_min_km:Q", format=".2f"), "avg_hr:Q"],
            ),
            alt="Pace per run over time, faster runs higher",
        )
        explain(
            "Average moving pace of each run in minutes per km; the axis is **reversed so faster is "
            "higher**. Treadmill pace relies on the watch's wrist estimate unless calibrated, so compare "
            "outdoor runs with outdoor runs. Pace alone mixes easy and hard runs; the efficiency chart "
            "corrects for effort."
        )

    with right, st.container(border=True):
        st.subheader("Running efficiency (speed / HR)")
        eff = per.dropna(subset=["efficiency"])
        if eff.empty:
            st.caption("Needs runs of 15+ minutes with heart rate.")
        else:
            st.scatter_chart(eff, x="day", y="efficiency", color="kind",
                             alt="Metres per minute per heartbeat for each run")
        explain(
            "Speed (metres per minute) divided by average heart rate: how far each heartbeat carries you. "
            "Like the cycling efficiency factor, it rises as your aerobic fitness and running economy "
            "improve, independent of how hard each run was. Heat, hills and fatigue lower it on the day."
        )

    with st.container(border=True):
        st.subheader("Running form")
        form = per.dropna(subset=["run_cadence"])
        form = form[form["run_cadence"] > 0]
        if form.empty:
            st.caption("No running-dynamics data.")
        else:
            folded = form.melt(id_vars=["day", "kind"], value_vars=["run_cadence", "stride_length_cm"],
                               var_name="metric", value_name="value")
            st.altair_chart(
                alt.Chart(folded).mark_circle(size=50).encode(
                    x=alt.X("day:T", title=None), y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
                    color=alt.Color("kind:N", title=None), row=alt.Row("metric:N", title=None),
                ).properties(height=160),
                alt="Running cadence and stride length per run",
            )
            explain(
                "- **Cadence** (steps per minute): speed = cadence × stride length. Many coaches suggest "
                "~165–180 spm for efficient running; a low cadence with long strides often means "
                "over-striding (landing ahead of your hips), which brakes you and loads the knees.\n"
                "- **Stride length** grows naturally as you get fitter and faster.\n\n"
                "Ground contact time and vertical oscillation need a chest strap with running dynamics "
                "and are shown in the table below where available."
            )

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("VO2max (running)")
        vo2 = data.vo2max_running()
        if vo2.empty:
            st.caption("No running VO2max values.")
        else:
            trend = cstats.vo2max_trend(vo2)
            st.line_chart(trend, x="day", y=["vo2max", "trend"], alt="Running VO2max and its trend")
            explain(
                "Garmin's running VO2max, estimated from pace vs heart rate on outdoor runs (treadmill "
                "runs don't update it). Separate from your cycling VO2max: running is weight-bearing and "
                "uses different muscles, so the two often differ by a few points."
            )

    with right, st.container(border=True):
        st.subheader("Recent runs")
        recent_runs = per.sort_values("day", ascending=False).head(15)
        num = ["km", "pace_min_km", "avg_hr", "run_cadence", "ground_contact_ms", "vertical_osc_cm"]
        st.dataframe(
            recent_runs[["day", "kind"]].join(recent_runs[num].round(2)),
            hide_index=True,
            column_config={"day": st.column_config.DateColumn("date")},
            alt="The 15 most recent runs",
        )

# --------------------------------------------------------------------------- zones & predictions
elif section == "Zones & predictions":
    vo2 = data.vo2max_running()
    if vo2.empty:
        st.info("Needs a running VO2max from Garmin (outdoor runs with heart rate).")
        st.stop()
    vdot = float(vo2["vo2max"].iloc[-1])
    run_samples = data.load(
        "SELECT s.* FROM ride_samples s JOIN activities a USING (activity_id) WHERE a.sport = 'running' AND s.hr IS NOT NULL")
    prof = stats.running_hr_profile(run_samples)
    with st.container(horizontal=True):
        st.metric("Running VO2max (VDOT)", f"{vdot:.1f}", border=True, help=f"Garmin, {vo2['day'].iloc[-1]:%d %b %Y}")
        st.metric("Running threshold HR", "–" if np.isnan(prof["lthr"]) else f"{prof['lthr']:.0f} bpm", border=True,
                  help=f"Highest 20-minute average HR across {prof['runs']} runs.")
        st.metric("Running max HR", "–" if np.isnan(prof["max_hr"]) else f"{prof['max_hr']:.0f} bpm", border=True)

    with st.container(border=True):
        st.subheader("Race time predictions")
        pred = stats.race_predictions(vdot, per)
        st.dataframe(pd.DataFrame({
            "race": pred["race"], "from VO2max (Daniels)": pred["vdot_time_min"].map(stats.format_minutes),
            "pace": pred["vdot_pace"], "from your best run (Riegel)": pred["riegel_time_min"].map(stats.format_minutes),
        }), hide_index=True, alt="Predicted race times from VO2max and from your best run")
        gap = pred["riegel_time_min"].iloc[0] / pred["vdot_time_min"].iloc[0] - 1 if pred["riegel_time_min"].notna().any() else np.nan
        explain(
            "Two independent predictions:\n"
            "- **From VO2max (Daniels' VDOT model):** what a runner with your VO2max *and well-developed running "
            "economy and endurance* could run. Treat it as your potential.\n"
            "- **From your best run (Riegel):** scales your fastest outdoor run of 3 km+ to other distances "
            "(time × (distance ratio)^1.06). It reflects what you've actually done, but an easy run predicts slowly.\n\n"
            "A big gap between them usually means running-specific fitness (economy, leg conditioning, pacing) "
            "lags your aerobic engine, which is typical for someone whose aerobic base comes from cycling, or "
            "that you haven't raced a hard effort yet.",
            "" if np.isnan(gap) else f"Your best-run prediction for 5 km is {gap:+.0%} slower than the VO2max prediction.",
        )

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Training paces")
        st.dataframe(stats.pace_zones(vdot), hide_index=True, alt="Daniels training pace zones in min/km")
        explain("Jack Daniels' training paces for your VDOT, in min/km. **E**asy should be most of your running; "
                "**T**hreshold is 'comfortably hard' (20–40 min total in a session); **I**ntervals are 3–5 min "
                "repeats; **R**epetitions are short, fast and fully recovered. Update as your VO2max changes.")
    with right, st.container(border=True):
        st.subheader("Running HR zones")
        if np.isnan(prof["lthr"]):
            st.caption("Needs runs of 20+ minutes with heart rate.")
        else:
            from training_lab.stats.physiology import hr_zone_bounds
            st.dataframe(hr_zone_bounds(prof["lthr"]), hide_index=True, alt="Running heart-rate zones")
        explain("Friel zones from your **running** threshold HR (highest 20-minute average in a run). Running "
                "zones sit a few beats higher than cycling ones because more muscle mass is working; use these "
                "for runs and the Cycling → HR zones for rides. Underestimated if no run was a hard 20+ minutes.")

# --------------------------------------------------------------------------- run detail
elif section == "Run detail":
    by_recent = per.sort_values("day", ascending=False)
    labels = {r.activity_id: f"{r.day:%Y-%m-%d} · {r.kind} · {r.km:.1f} km · {stats._pace(r.pace_min_km)}/km"
              for r in by_recent.itertuples()}
    aid = st.selectbox("Run", list(labels), format_func=labels.get, key="run_detail_id")
    run = per[per["activity_id"] == aid].iloc[0]
    samples = data.ride_samples(aid)
    with st.container(horizontal=True):
        st.metric("Distance", f"{run['km']:.2f} km", border=True)
        st.metric("Pace", f"{stats._pace(run['pace_min_km'])} /km", border=True)
        st.metric("Avg HR", "–" if pd.isna(run["avg_hr"]) else f"{run['avg_hr']:.0f}", border=True)
        st.metric("Cadence", "–" if pd.isna(run["run_cadence"]) or not run["run_cadence"] else f"{run['run_cadence']:.0f} spm", border=True)
    if samples.empty:
        st.info("No samples for this run.")
    else:
        trace = stats.run_trace(samples)
        with st.container(border=True):
            st.subheader("Pace and heart rate")
            base = alt.Chart(trace).encode(x=alt.X("minutes:Q", title="minutes"))
            st.altair_chart(
                alt.layer(
                    base.mark_line().encode(y=alt.Y("pace_min_km:Q", title="pace (min/km)", scale=alt.Scale(reverse=True, zero=False))),
                    base.mark_line(color="crimson").encode(y=alt.Y("hr:Q", title="heart rate (bpm)", scale=alt.Scale(zero=False))),
                ).resolve_scale(y="independent"),
                alt="Pace and heart rate through the run",
            )
            explain("Pace (blue, faster = higher) and heart rate (red), smoothed over 30 s. On an even-paced run, HR "
                    "creeping up while pace holds is cardiac drift; pace dropping at the same HR is fatigue. Treadmill "
                    "pace comes from the watch's wrist estimate unless calibrated. Your watch records about every 6 s "
                    "on runs, so short surges are smoothed out.")
