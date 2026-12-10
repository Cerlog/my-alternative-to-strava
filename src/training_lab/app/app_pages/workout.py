import altair as alt
import pandas as pd
import streamlit as st

from training_lab.app import data, metrics
from training_lab.app.data import explain, from_stats
from training_lab.stats import running, summaries

feed = metrics.feed()
if feed.empty:
    st.title("Workout")
    st.info("No sessions recorded yet.")
    st.stop()

order = feed.sort_values("start")["key"].tolist()  # oldest → newest
labels = {r.key: f"{data.session_label(r)}" for r in feed.itertuples()}


def step(n: int) -> None:
    cur = st.session_state.get("workout", order[-1])
    i = order.index(cur) if cur in order else len(order) - 1
    st.session_state["workout"] = order[min(max(i + n, 0), len(order) - 1)]


# Shareable link with a stable id (?id=a123 / ?id=s2026-11-24). Not bind="query-params": that would put the
# long formatted label in the URL, which changes whenever the label format does.
if st.session_state.get("workout") not in labels:
    st.session_state["workout"] = st.query_params.get("id") if st.query_params.get("id") in labels else order[-1]

with st.container(horizontal=True, vertical_alignment="bottom"):
    st.button("Older", icon=":material/chevron_left:", on_click=step, args=(-1,), key="wo_prev")
    key = st.selectbox("Workout", list(labels), format_func=labels.get, key="workout", label_visibility="collapsed")
    st.button("Newer", icon=":material/chevron_right:", on_click=step, args=(1,), key="wo_next")
st.query_params["id"] = key

r = feed[feed["key"] == key].iloc[0]
row = next(feed[feed["key"] == key].itertuples())
f = metrics.base_frames()

st.title(f"{summaries.SPORT_ICON.get(r['sport'], '')} {r['name']}")
st.caption(f"{r['start']:%A %d %B %Y · %H:%M} · {r['sport']}"
           + (" · indoor" if r["indoor"] is True and r["sport"] != "strength" else ""))

with st.container(horizontal=True):
    for label, value in data.session_stats(row):
        st.metric(label, value, border=True)
    if pd.notna(r["max_hr"]):
        st.metric("Max HR", f"{r['max_hr']:.0f} bpm", border=True)
    if pd.notna(r["calories"]) and r["calories"] > 0:
        st.metric("Calories", f"{r['calories']:.0f}", border=True)
    if pd.notna(r["aerobic_te"]):
        st.metric("Aerobic TE", f"{r['aerobic_te']:.1f}", border=True,
                  help="Garmin's aerobic training effect, 0–5 (3 = improving, 4 = highly improving).")

# --------------------------------------------------------------------------- body that day
day = r["day"]
rb = f["rhr_base"].assign(day=pd.to_datetime(f["rhr_base"]["day"]))
rb = rb[rb["day"] == day]
sl = f["sleep"].assign(day=pd.to_datetime(f["sleep"]["day"]))
sl = sl[(sl["day"] == day) & (sl["sleep_h"] >= 3)]
ld = f["load"]
form = None
if not ld.empty:
    form = ld.assign(day=pd.to_datetime(ld["day"])).set_index("day")["tsb"].asof(day - pd.Timedelta(days=1))
if not rb.empty or not sl.empty or (form is not None and pd.notna(form)):
    with st.container(border=True):
        st.subheader("Going into this session")
        with st.container(horizontal=True):
            if form is not None and pd.notna(form):
                st.metric("Form (TSB) the day before", f"{form:+.0f}",
                          help="Fitness minus fatigue from your load model. Very negative = carrying fatigue.")
            if not rb.empty:
                b = rb.iloc[0]
                st.metric("Resting HR", f"{b['resting_hr']:.0f} bpm",
                          None if pd.isna(b.get("baseline")) else f"{b['resting_hr'] - b['baseline']:+.0f} vs baseline",
                          delta_color="inverse")
            if not sl.empty:
                s = sl.iloc[0]
                st.metric("Sleep", f"{s['sleep_h']:.1f} h", help=f"Sleep score {s['score']:.0f}" if pd.notna(s["score"]) else None)
                if pd.notna(s["hrv_ms"]):
                    st.metric("Overnight HRV", f"{s['hrv_ms']:.0f} ms")

# --------------------------------------------------------------------------- strength
if r["sport"] == "strength":
    with st.container(border=True):
        st.subheader("Exercises")
        ex = summaries.strength_session(f["sets"], f["sessions"], day)
        if ex.empty:
            st.caption("No sets logged for this workout.")
        else:
            st.dataframe(
                ex, hide_index=True,
                column_config={
                    "exercise": "Exercise", "sets_reps": st.column_config.TextColumn("Reps per set"),
                    "top_kg": st.column_config.NumberColumn("Top weight", format="%.1f kg"),
                    "volume_kg": st.column_config.NumberColumn("Volume", format="%.0f kg"),
                    "e1rm_kg": st.column_config.NumberColumn("Est. 1RM", format="%.1f kg"),
                    "top_kg_change": st.column_config.NumberColumn("vs last time", format="%+.1f kg"),
                    "all_sets_done": st.column_config.CheckboxColumn("All 5s done"),
                },
                alt="Sets, weights and change since last time for each exercise in this workout",
            )
            st.bar_chart(ex, x="exercise", y="volume_kg", horizontal=True, x_label="volume (kg)", y_label="",
                         alt="Volume lifted per exercise in this workout")
        explain("Each exercise in this StrongLifts workout: reps in every set, the heaviest weight, tonnage "
                "(weight × reps), the best estimated 1RM (Epley) and how the top weight moved since the last "
                "time you did the exercise. **All 5s done** is StrongLifts' rule for adding weight next time.")

# --------------------------------------------------------------------------- ride / run detail
else:
    aid = int(r["activity_id"])
    samples = data.ride_samples(aid)
    if samples.empty:
        st.info("No per-second samples for this activity (run the ingest without --no-details to fetch them).")
    else:
        plot = samples.assign(minutes=samples["t_s"] / 60)
        base = alt.Chart(plot).encode(x=alt.X("minutes:Q", title="minutes"))
        with st.container(border=True):
            if r["sport"] == "running":
                st.subheader("Pace and heart rate")
                trace = running.run_trace(samples)
                tb = alt.Chart(trace).encode(x=alt.X("minutes:Q", title="minutes"))
                layers = [tb.mark_line().encode(
                    y=alt.Y("pace_min_km:Q", title="pace (min/km)", scale=alt.Scale(reverse=True, zero=False)))]
                if trace["hr"].notna().any():
                    layers.append(tb.mark_line(color="crimson").encode(
                        y=alt.Y("hr:Q", title="heart rate (bpm)", scale=alt.Scale(zero=False))))
                st.altair_chart(alt.layer(*layers).resolve_scale(y="independent"), alt="Pace and heart rate through the run")
            else:
                st.subheader("Power and heart rate")
                layers = []
                if plot["power_w"].notna().any():
                    layers.append(base.mark_line(opacity=0.7).encode(y=alt.Y("power_w:Q", title="power (W)")))
                if plot["hr"].gt(0).any():
                    layers.append(base.mark_line(color="crimson").encode(
                        y=alt.Y("hr:Q", title="heart rate (bpm)", scale=alt.Scale(zero=False))))
                if layers:
                    st.altair_chart(alt.layer(*layers).resolve_scale(y="independent"),
                                    alt="Power and heart rate through the ride")
            if plot["elevation_m"].notna().any():
                st.altair_chart(
                    base.mark_area(opacity=0.35, color="gray").encode(
                        y=alt.Y("elevation_m:Q", title="elevation (m)", scale=alt.Scale(zero=False))).properties(height=120),
                    alt="Elevation profile",
                )

    zones = data.load("SELECT metric, zone, seconds FROM activity_zones WHERE activity_id = ? ORDER BY metric, zone", (aid,))
    if not zones.empty and zones["seconds"].sum() > 0:
        with st.container(border=True):
            st.subheader("Time in zones")
            z = zones.assign(minutes=zones["seconds"] / 60, zone=("Z" + zones["zone"].astype(str)),
                             metric=zones["metric"].map({"hr": "Heart rate", "power": "Power"}))
            st.altair_chart(
                alt.Chart(z).mark_bar().encode(
                    x=alt.X("minutes:Q"), y=alt.Y("zone:N", title=None),
                    row=alt.Row("metric:N", title=None),
                    tooltip=["metric:N", "zone:N", alt.Tooltip("minutes:Q", format=".1f")],
                ).properties(height=alt.Step(18)),
                alt="Minutes in each heart-rate and power zone",
            )
            explain("Minutes in each of Garmin's zones (set on your watch/Garmin Connect). Most training should sit "
                    "in the low zones; the Cycling page's **Your zones** section uses zones derived from your own data.")

    if r["sport"] == "cycling":
        curve = data.power_curve()
        mine = curve[curve["activity_id"] == aid]
        if not mine.empty:
            with st.container(border=True):
                st.subheader("Power curve and best efforts")
                before = curve[pd.to_datetime(curve["day"]) <= day]
                best = before.groupby("duration_s", as_index=False)["power_w"].max()
                both = pd.concat([mine[["duration_s", "power_w"]].assign(curve="this ride"),
                                  best.assign(curve="best up to this ride")])
                st.altair_chart(
                    alt.Chart(both).mark_line(point=True).encode(
                        x=alt.X("duration_s:Q", title="duration (s)", scale=alt.Scale(type="log")),
                        y=alt.Y("power_w:Q", title="best average power (W)"), color=alt.Color("curve:N", title=None),
                        tooltip=["curve:N", "duration_s:Q", alt.Tooltip("power_w:Q", format=".0f")],
                    ),
                    alt="This ride's power curve against your best up to this ride",
                )
                efforts = from_stats(summaries.best_efforts, curve, aid)
                if efforts is not None and not efforts.empty:
                    medals = efforts[efforts["badge"].astype(bool)]
                    if not medals.empty:
                        st.markdown(" ".join(f":orange-badge[:material/trophy: {b} · {running.format_minutes(d / 60)}]"
                                             for b, d in zip(medals["badge"], medals["duration_s"])))
                    st.dataframe(efforts, hide_index=True, alt="This ride's best power per duration and its rank in your history")
                explain("Your best average power for each duration in this ride (blue) against the best you had "
                        "ever done **up to this ride**. Where the lines touch, this ride set a record. Trophies rank "
                        "each duration against your history, like Strava's best efforts.")

    with st.container(horizontal=True):
        if r["sport"] == "cycling" and st.button("Deeper analysis (decoupling, W′)", icon=":material/analytics:", key="wo_deep"):
            st.session_state.update(cycling_section="Ride detail", ride_detail_id=aid)
            st.switch_page("app_pages/cycling.py")
        if r["sport"] == "running" and st.button("Open in Running", icon=":material/analytics:", key="wo_deep_run"):
            st.session_state.update(running_section="Run detail", run_detail_id=aid)
            st.switch_page("app_pages/running.py")

# --------------------------------------------------------------------------- compared with similar
with st.container(border=True):
    st.subheader("Compared with your recent similar sessions")
    sim = summaries.similar(feed, key)
    if sim.empty or sim["sessions_compared"].max() == 0:
        st.caption("No earlier session of the same kind to compare with.")
    else:
        st.dataframe(
            sim.assign(difference=sim["this"] - sim["typical"]), hide_index=True,
            column_config={"metric": "Metric", "this": st.column_config.NumberColumn("This session", format="%.1f"),
                           "typical": st.column_config.NumberColumn("Typical", format="%.1f"),
                           "difference": st.column_config.NumberColumn("Difference", format="%+.1f"),
                           "sessions_compared": st.column_config.NumberColumn("Sessions compared")},
            alt="This session against the median of your last ten similar sessions",
        )
    explain("**Typical** is the median of your last 10 sessions of the same sport and setting (indoor or "
            "outdoor) before this one. The median ignores one-off very long or very short sessions.")
