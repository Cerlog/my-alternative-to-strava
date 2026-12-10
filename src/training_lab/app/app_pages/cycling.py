import altair as alt
import pandas as pd
import streamlit as st

from training_lab.app import data
from training_lab.app.data import explain, from_stats, week_start, with_events
from training_lab.stats import cycling as stats
from training_lab.stats import insights
from training_lab.stats import physiology as phys
from training_lab.stats import training as tstats

st.title("Cycling")

rides = data.rides()
if rides.empty:
    st.info("No rides yet.")
    st.stop()
rides["kind"] = rides["indoor"].map({True: "Indoor / Zwift", False: "Outdoor"})

section = st.segmented_control(
    "Section",
    ["Overview", "Fitness", "Power", "Intensity", "HR zones", "Ride detail", "Ride types", "Comebacks",
     "Planner", "Patterns", "Year on year", "Records"],
    default="Overview",
    key="cycling_section",
    label_visibility="collapsed",
)

# --------------------------------------------------------------------------- Overview
if section == "Overview":
    with st.container(horizontal=True):
        st.metric("Rides", len(rides), border=True)
        st.metric("Indoor / Zwift rides", int(rides["indoor"].sum()), border=True)
        st.metric("Hours", f"{rides['duration_s'].sum() / 3600:,.0f}", border=True)
        st.metric("Distance", f"{rides['distance_m'].sum() / 1000:,.0f} km", border=True)
        st.metric(
            "Garmin training load", f"{rides['training_load'].sum():,.0f}", border=True,
            help=f"Sum over the {rides['training_load'].notna().sum()} of {len(rides)} rides that have a load value.",
        )

    with st.container(border=True):
        st.subheader("Weekly ride hours")
        weekly = (
            rides.assign(week=week_start(rides["start_local"]), hours=rides["duration_s"] / 3600)
            .pivot_table(index="week", columns="kind", values="hours", aggfunc="sum", fill_value=0)
        )
        st.bar_chart(weekly, y_label="hours", alt="Ride hours per week, indoor and outdoor")
        explain(
            "Each bar is one week (Monday–Sunday), split into indoor/Zwift and outdoor time. "
            "This is your **training volume**: the most basic driver of endurance fitness. "
            "Look for **consistency** (bars every week) rather than single big weeks; gaps of "
            "several weeks are where fitness is lost.",
            insights.weekly_hours(rides),
        )

    with st.container(border=True):
        st.subheader("Recent rides")
        recent = rides.sort_values("start_local", ascending=False).head(20)
        st.dataframe(
            pd.DataFrame({
                "date": recent["start_local"],
                "name": recent["name"],
                "type": recent["kind"],
                "min": (recent["duration_s"] / 60).round(),
                "km": (recent["distance_m"] / 1000).round(1),
                "avg W": recent["avg_power_w"],
                "NP": recent["norm_power_w"],
                "avg HR": recent["avg_hr"],
                "load": recent["training_load"].round(),
                "aerobic TE": recent["aerobic_te"],
            }),
            hide_index=True,
            alt="The 20 most recent rides",
        )
        explain(
            "- **avg W**: average power. **NP** (normalized power): an estimate of what the ride "
            "'cost' physiologically; it weights hard surges more than average power does, so NP ≫ avg W "
            "means an uneven ride (intervals, hills, races).\n"
            "- **load**: Garmin's training load for the ride (based on EPOC, the after-burn your body "
            "needs to recover). Rough guide: < 75 light, 75–150 moderate, > 150 hard.\n"
            "- **aerobic TE**: Garmin training effect 0–5. 2–3 maintains fitness, 3–4 improves it, "
            "> 4 is highly improving / overreaching."
        )

# --------------------------------------------------------------------------- Fitness
elif section == "Fitness":
    left, right = st.columns(2)

    with left, st.container(border=True):
        st.subheader("VO2max (cycling)")
        vo2 = data.vo2max_cycling()
        if vo2.empty:
            st.caption("No cycling VO2max values yet.")
        else:
            st.metric("Latest Garmin VO2max", f"{vo2['vo2max'].iloc[-1]:.1f}",
                      help=f"Updated {vo2['day'].iloc[-1]:%Y-%m-%d}")
            layers = [
                alt.Chart(vo2).mark_line(interpolate="step-after", point=True)
                .encode(x=alt.X("day:T", title=None),
                        y=alt.Y("vo2max:Q", title="ml/kg/min", scale=alt.Scale(zero=False)),
                        tooltip=["day:T", "vo2max:Q"])
            ]
            trend = from_stats(stats.vo2max_trend, vo2)
            if trend is not None:
                layers.append(
                    alt.Chart(trend).mark_line(strokeDash=[6, 3], color="orange")
                    .encode(x="day:T", y="trend:Q")
                )
            st.altair_chart(alt.layer(*layers), alt="Garmin cycling VO2max over time")
            explain(
                "**VO2max** is the maximum oxygen your body can use per kg of body weight per minute: "
                "the ceiling of your aerobic engine. Garmin estimates it from power vs heart rate on "
                "rides with both, so the blue steps only move after such a ride. The dashed orange "
                "line is a 30-day rolling median that smooths out one-off jumps.\n\n"
                "Changes of ±1 are within Garmin's estimation noise; look at the direction over months. "
                "It responds to sustained aerobic volume and to hard intervals (Z4–5), and drops after "
                "a few weeks off.",
                insights.vo2max(vo2),
            )

    with right, st.container(border=True):
        st.subheader("FTP")
        ftp = data.ftp_history()
        profile_ftp = float(ftp["ftp_w"].iloc[-1]) if not ftp.empty else None
        if profile_ftp:
            st.metric("Garmin profile FTP", f"{profile_ftp:.0f} W",
                      help=f"Set {ftp['day'].iloc[-1]:%Y-%m-%d}. Garmin's power zones are based on this value.")
        estimate = from_stats(stats.estimate_ftp, data.power_curve())
        if estimate is not None and not estimate.empty:
            st.line_chart(estimate, x="day", y="ftp_w", color="method",
                          alt="Estimated FTP over time")
            explain(
                "**FTP** (functional threshold power) is roughly the highest power you can hold for "
                "about an hour. It anchors your training zones. Two independent estimates:\n"
                "- **95% of 20 min**: 95% of your best 20-minute power in the last 6 weeks. Only "
                "accurate if you rode a hard 20 minutes in that window.\n"
                "- **critical power**: fitted from your best 5, 10 and 20 min efforts per 6-week block "
                "(power-duration model). Less dependent on one effort.\n\n"
                "When both lines agree, the estimate is trustworthy. Easy-only weeks pull both down "
                "even if your real fitness didn't drop.",
                insights.ftp(estimate, profile_ftp),
            )

            st.markdown("**Power-to-weight**")
            weight = data.body_weight()
            if weight.empty:
                st.caption(
                    "No body weight yet. Add weigh-ins to `data/raw/manual/body_weight.csv` "
                    "(one line per weigh-in, e.g. `2026-11-27,78.4`) or log weight in Garmin Connect, "
                    "then rebuild with `uv run python -m training_lab.transform`."
                )
            else:
                wkg = stats.watts_per_kg(estimate[estimate["method"] == "95% of 20 min"], weight)
                st.line_chart(wkg, x="day", y="w_per_kg", alt="Estimated FTP per kg of body weight")
                explain(
                    "FTP divided by your body weight on that date (latest weigh-in before it). W/kg is "
                    "what decides climbing speed and Zwift race categories, and it improves either by "
                    "more power or less weight.",
                    insights.wkg(wkg),
                )

    with st.container(border=True):
        st.subheader("Garmin training status")
        status = data.training_status().dropna(subset=["acute_load"])
        if status.empty:
            st.caption("No training status data.")
        else:
            latest = status.iloc[-1]
            with st.container(horizontal=True):
                st.metric("Status", str(latest["status_phrase"]).rsplit("_", 1)[0].replace("_", " ").title(), border=True)
                st.metric("Acute load (7 d)", f"{latest['acute_load']:.0f}", border=True)
                st.metric("Chronic load (28 d)", f"{latest['chronic_load']:.0f}", border=True)
                st.metric("Acute : chronic", f"{latest['acwr']:.1f}", border=True,
                          help=f"Garmin rates this {latest['acwr_status']}")
            band = alt.Chart(status).mark_area(opacity=0.2).encode(
                x=alt.X("day:T", title=None), y=alt.Y("chronic_load_min:Q", title="load"),
                y2="chronic_load_max:Q",
            )
            lines = alt.Chart(status).transform_fold(
                ["acute_load", "chronic_load"], as_=["series", "value"]
            ).mark_line().encode(x="day:T", y="value:Q", color=alt.Color("series:N", title=None))
            st.altair_chart(band + lines, alt="Garmin acute and chronic training load with its optimal range")
            explain(
                "Garmin's own model, shown next to yours for comparison.\n"
                "- **acute load**: training load of the last 7 days (how tired you are).\n"
                "- **chronic load**: average over the last 28 days (what you're used to).\n"
                "- **shaded band**: the acute load Garmin considers productive for your chronic load.\n\n"
                "Acute **below** the band = not enough stimulus (detraining). **Inside** = productive. "
                "**Above** = high injury/overreaching risk. The **acute:chronic ratio** summarizes this: "
                "~0.8–1.3 is the usual 'sweet spot'.",
                insights.garmin_status(status),
            )

    with st.container(border=True):
        st.subheader("Your load model: fitness, fatigue, form")
        load = from_stats(stats.training_load_model, rides)
        if load is not None:
            curves = alt.Chart(load).transform_fold(
                ["ctl", "atl"], as_=["series", "value"]
            ).mark_line().encode(x=alt.X("day:T", title=None), y=alt.Y("value:Q", title="load"),
                                 color=alt.Color("series:N", title=None))
            form = alt.Chart(load).mark_bar(opacity=0.4).encode(x="day:T", y=alt.Y("tsb:Q", title="form (TSB)"))
            st.altair_chart(with_events(alt.layer(curves, form).resolve_scale(y="independent"), load["day"]),
                            alt="Fitness (CTL), fatigue (ATL) and form (TSB) per day")
            explain(
                "The classic **performance management** model, computed from your daily ride load:\n"
                "- **CTL (fitness)**: 42-day weighted average of daily load. Rises slowly with "
                "consistent training, decays slowly when you stop.\n"
                "- **ATL (fatigue)**: 7-day weighted average. Jumps after hard days, recovers in a week.\n"
                "- **TSB (form, bars)**: yesterday's fitness minus fatigue. Negative = tired from "
                "training (normal during a build), positive = fresh (good before an event, but "
                "a long positive stretch means you're losing fitness).\n\n"
                "A good build shows CTL rising steadily with TSB mostly between slightly and "
                "moderately negative. Units are Garmin load, not TSS.",
                insights.load_model(load),
            )

            st.subheader("Recommendation")
            rec = from_stats(stats.recommend, load, data.training_status())
            if rec is not None:
                show = {"rest": st.error, "easy": st.warning, "moderate": st.info, "hard": st.success}
                show.get(rec.get("level"), st.info)(rec.get("detail", ""), title=rec.get("headline"))
                explain(
                    "Based on form relative to fitness (TSB / CTL): below −50% → rest, −50% to −25% → "
                    "easy, −25% to +5% → normal training, above +5% → a hard session is fine. If Garmin "
                    "rates your acute:chronic load HIGH, a 'hard' suggestion is capped at moderate. "
                    "Rules of thumb, not tuned to you; listen to your body first."
                )

# --------------------------------------------------------------------------- Power
elif section == "Power":
    curve = data.power_curve()

    with st.container(border=True):
        st.subheader("Power curve by period")
        best = from_stats(stats.best_power_by_period, curve)
        if best is not None and not best.empty:
            recent_periods = sorted(best["period_start"].unique())[-6:]
            shown = best[best["period_start"].isin(recent_periods)]
            st.altair_chart(
                alt.Chart(shown).mark_line(point=True).encode(
                    x=alt.X("duration_s:Q", scale=alt.Scale(type="log"), title="duration (s, log)"),
                    y=alt.Y("best_w:Q", title="best power (W)"),
                    color=alt.Color("period_start:T", title="period", timeUnit="yearmonthdate"),
                    tooltip=["period_start:T", "duration_s:Q", "best_w:Q"],
                ),
                alt="Best power per duration for the last six periods",
            )
            explain(
                "Each line is one 6-week block: the best power you held for each duration "
                "(1 s on the left to 2 h on the right, log scale). Higher line = stronger in that block.\n"
                "- **left (1–30 s)**: sprint / neuromuscular power;\n"
                "- **middle (1–5 min)**: VO2max / anaerobic capacity;\n"
                "- **right (20–60 min)**: threshold and endurance (closest to FTP).\n\n"
                "Compare blocks at the same duration. A block with no hard efforts at a duration "
                "dips there even if you're fitter, so read it alongside what you trained.",
                insights.power_curve(best),
            )

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Power per ride")
        powered = rides.dropna(subset=["avg_power_w"])
        st.caption(f"{len(powered)} rides with a power source; outdoor rides have none.")
        st.scatter_chart(powered, x="start_local", y=["avg_power_w", "norm_power_w"],
                         y_label="watts", alt="Average and normalized power per ride")
        explain(
            "One dot pair per ride: **average power** and **normalized power (NP)**. The gap between "
            "them shows how uneven the ride was: steady endurance rides have NP ≈ average, intervals "
            "or races have NP well above it. A rising cloud over time at similar ride types means "
            "you're riding stronger.",
            insights.power_per_ride(rides),
        )

    with right, st.container(border=True):
        st.subheader("Efficiency factor (NP / HR)")
        ef = from_stats(stats.efficiency_factor, rides)
        if ef is not None and not ef.empty:
            st.scatter_chart(ef, x="day", y="ef", alt="Efficiency factor per ride")
            explain(
                "**Efficiency factor** = normalized power ÷ average heart rate, for steady rides only "
                "(≥ 20 min, NP within 10% of average power). It's watts per heartbeat: if it rises over "
                "weeks at similar efforts, your aerobic engine is improving. Heat, fatigue, caffeine "
                "and dehydration lower it on a given day, so look at the trend, not single dots.",
                insights.efficiency(ef),
            )

    with st.container(border=True):
        st.subheader("Cadence")
        cad_dist = stats.cadence_distribution(data.cycling_samples())
        cad_trend = stats.cadence_trend(rides)
        left, right = st.columns(2)
        with left:
            st.bar_chart(cad_dist, x="band", y="share", sort=False, y_label="share of pedalling time",
                         alt="Share of pedalling time per cadence band, all rides")
        with right:
            st.scatter_chart(cad_trend, x="day", y="avg_cadence", color="kind", y_label="rpm",
                             alt="Average cadence per ride over time")
        explain(
            "**Left:** how your pedalling time (all rides, coasting excluded) splits over cadence "
            "bands. **Right:** each ride's average cadence over time.\n\n"
            "Most riders settle at 80–95 rpm on flat and moderate efforts: it shifts work from the "
            "muscles to the heart and lungs, which recover faster. Low cadence (< 70 rpm) feels "
            "efficient but fatigues the legs sooner. Low-cadence 'strength' intervals are a deliberate "
            "exception.",
            insights.cadence(cad_dist, cad_trend),
        )

# --------------------------------------------------------------------------- Intensity
elif section == "Intensity":
    zones = data.zones()

    with st.container(border=True):
        st.subheader("Time in heart-rate zones per month")
        hr = zones[zones["metric"] == "hr"].merge(rides[["activity_id", "day"]], on="activity_id")
        hr["month"] = pd.to_datetime(hr["day"]).dt.to_period("M").dt.start_time
        hr["zone"] = "Z" + hr["zone"].astype(str)
        monthly = hr.pivot_table(index="month", columns="zone", values="seconds", aggfunc="sum", fill_value=0) / 3600
        st.bar_chart(monthly, y_label="hours", alt="Hours in each heart-rate zone per month")
        explain(
            "Hours ridden in each of Garmin's five heart-rate zones, per month:\n"
            "- **Z1–2**: easy / endurance: builds the aerobic base, recoverable daily;\n"
            "- **Z3**: tempo: feels productive but tiring, the 'grey zone';\n"
            "- **Z4**: threshold; **Z5**: VO2max and above: the hard sessions.\n\n"
            "Garmin's *power* zones are not shown: they use the 305 W profile FTP (set 2025-04), "
            "which puts almost all riding in zone 1."
        )

    with st.container(border=True):
        st.subheader("Intensity distribution")
        dist = from_stats(stats.intensity_distribution, zones, rides)
        if dist is not None and not dist.empty:
            st.area_chart(dist, x="period_start", y="share", color="band", stack="normalize",
                          alt="Share of riding time per intensity band per month")
            explain(
                "The same time, as a **share** per month in three bands: low (Z1–2), moderate (Z3), "
                "high (Z4–5). Research on endurance athletes favours mostly-easy distributions:\n"
                "- **polarized**: ~80% low, little moderate, ~15–20% high;\n"
                "- **pyramidal**: most low, less moderate, least high;\n"
                "- **threshold-heavy**: lots of Z3: tiring without the benefits of truly easy "
                "or truly hard work.",
                insights.intensity(dist),
            )

# --------------------------------------------------------------------------- Ride detail
elif section == "Ride detail":
    by_recent = rides.sort_values("start_local", ascending=False)
    labels = {
        r.activity_id: f"{r.start_local:%Y-%m-%d} · {r.name} · {r.duration_s / 60:.0f} min"
        for r in by_recent.itertuples()
    }
    aid = st.selectbox("Ride", list(labels), format_func=labels.get, key="ride_detail_id")
    ride = rides[rides["activity_id"] == aid].iloc[0]
    samples = data.ride_samples(aid)

    with st.container(horizontal=True):
        st.metric("Duration", f"{ride['duration_s'] / 60:.0f} min", border=True)
        st.metric("Avg power", "–" if pd.isna(ride["avg_power_w"]) else f"{ride['avg_power_w']:.0f} W", border=True)
        st.metric("NP", "–" if pd.isna(ride["norm_power_w"]) else f"{ride['norm_power_w']:.0f} W", border=True)
        st.metric("Avg HR", "–" if pd.isna(ride["avg_hr"]) else f"{ride['avg_hr']:.0f}", border=True)

    if samples.empty:
        st.info("No per-second samples for this ride. Run the ingest without --no-details.")
    else:
        with st.container(border=True):
            st.subheader("Power and heart rate")
            plot = samples.assign(minutes=samples["t_s"] / 60)
            base = alt.Chart(plot).encode(x=alt.X("minutes:Q", title="minutes"))
            layers = []
            if plot["power_w"].notna().any():
                layers.append(base.mark_line(opacity=0.7).encode(y=alt.Y("power_w:Q", title="power (W)")))
            if plot["hr"].notna().any():
                layers.append(base.mark_line(color="crimson").encode(y=alt.Y("hr:Q", title="heart rate (bpm)")))
            if layers:
                st.altair_chart(alt.layer(*layers).resolve_scale(y="independent"),
                                alt="Power and heart rate over the ride")
            explain(
                "Power (blue, left axis) and heart rate (red, right axis) through the ride. Heart rate "
                "lags power by 30–60 s, so short sprints barely show in HR. On a steady ride, watch "
                "whether HR **creeps up while power stays flat**: that's cardiac drift, measured below."
                + ("" if plot["hr"].notna().any() else
                   "\n\n**This ride has no heart-rate data** (no strap connected?), so only power is shown.")
            )

        with st.container(border=True):
            st.subheader("Aerobic decoupling")
            dec = from_stats(stats.aerobic_decoupling, samples)
            value = None
            if dec is not None and not dec.empty:
                value = float(dec["decoupling_pct"].iloc[0])
                st.metric("Decoupling (power : HR, half 2 vs half 1)", f"{value:.1f} %")
            elif dec is not None:
                st.caption("Not computed: needs power and heart rate on at least 80% of the ride, and 20+ minutes.")
            explain(
                "Compares **power per heartbeat** in the second half of the ride with the first half "
                "(after dropping the first 10 and last 5 minutes). If HR drifts up for the same power, "
                "the ratio falls and decoupling is positive.\n"
                "- **< 5%** on a steady endurance ride: good aerobic endurance at that intensity;\n"
                "- **5–10%**: some drift: the ride was near the limit of your aerobic endurance, or it "
                "was hot / you were under-fuelled;\n"
                "- **> 10%**: large drift, normal for intervals or races (not a steady effort).\n\n"
                "Only compare steady rides with each other.",
                insights.decoupling(value, data.all_decoupling()) if value is not None else "",
            )

        if samples["cadence"].fillna(0).gt(0).any():
            with st.container(border=True):
                st.subheader("Cadence in this ride")
                ride_cad = stats.cadence_distribution(samples)
                st.bar_chart(ride_cad, x="band", y="minutes", sort=False, y_label="minutes",
                             alt="Minutes pedalled in each cadence band in this ride")
                explain(
                    "Minutes pedalled in each cadence band during this ride (coasting excluded). "
                    "Compare with the all-rides cadence chart in the Power section.",
                    insights.cadence(ride_cad, stats.cadence_trend(rides[rides["activity_id"] == aid])),
                )

        if samples["power_w"].notna().any():
            with st.container(border=True):
                st.subheader("W′ balance")
                cpw = phys.cp_for_day(phys.cp_model(data.power_curve()), ride["day"])
                if cpw is None:
                    st.caption("Needs a critical-power model (5, 10 and 20 min bests in at least one 6-week block).")
                else:
                    wb = phys.w_prime_balance(samples, *cpw)
                    plot_wb = wb.assign(minutes=wb["t_s"] / 60)
                    base_wb = alt.Chart(plot_wb).encode(x=alt.X("minutes:Q", title="minutes"))
                    st.altair_chart(
                        alt.layer(
                            base_wb.mark_area(opacity=0.25, color="gray").encode(y=alt.Y("power_w:Q", title="power (W)")),
                            base_wb.mark_line(color="darkorange").encode(
                                y=alt.Y("wbal_pct:Q", title="W′ balance (%)", scale=alt.Scale(domain=[min(0, plot_wb["wbal_pct"].min()), 100]))),
                        ).resolve_scale(y="independent"),
                        alt="Remaining anaerobic capacity (W prime balance) through the ride",
                    )
                    explain(
                        "**W′** (W-prime) is your anaerobic reserve: the energy you can spend above your "
                        "**critical power (CP)**, roughly your FTP, before you have to slow down. The orange "
                        "line shows how full it is through the ride: every surge above CP drains it, riding "
                        "below CP refills it (faster the easier you ride). 0% = empty, which is the moment "
                        "you get dropped in a race. CP and W′ come from your best 5/10/20-min powers in the "
                        "6-week block before this ride.",
                        phys.wbal_insight(wb, *cpw),
                    )

# --------------------------------------------------------------------------- Year on year
elif section == "Year on year":
    monthly = stats.monthly_by_year(rides)
    load = stats.training_load_model(rides)
    compare = stats.same_date_last_year(load, monthly)

    with st.container(horizontal=True):
        for r in compare.itertuples():
            delta = None if pd.isna(r.last_year) else round(r.this_year - r.last_year, 1)
            st.metric(r.metric, f"{r.this_year:,.0f}", delta, border=True,
                      help=None if pd.isna(r.last_year) else f"Same date last year: {r.last_year:,.0f}")
    st.markdown(f":material/insights: **Your trend:** {insights.year_on_year(compare)}")

    with st.container(border=True):
        st.subheader("Cumulative hours through the year")
        cum = stats.cumulative_by_year(rides)
        st.line_chart(cum, x="day_of_year", y="hours", color="year", x_label="day of year",
                      alt="Cumulative ride hours per year by day of year")
        explain(
            "Each line adds up your ride hours from 1 January. Lines are aligned by day of the year, "
            "so at any point you can see whether you're ahead of or behind previous years. A steep "
            "section is a big training block; a flat one is a break."
        )

    with st.container(border=True):
        st.subheader("Hours per month, by year")
        monthly["year"] = monthly["year"].astype(str)
        st.bar_chart(monthly, x="month", y="hours", color="year", stack=False,
                     alt="Ride hours per calendar month for each year")
        explain(
            "Side-by-side bars per calendar month, one colour per year. Useful to spot seasonal "
            "patterns (e.g. more Zwift in winter) and whether this year's months beat last year's."
        )

    with st.container(border=True):
        st.subheader("Best power per year")
        by_year = stats.best_power_by_year(data.power_curve())
        st.altair_chart(
            alt.Chart(by_year.assign(year=by_year["year"].astype(str))).mark_line(point=True).encode(
                x=alt.X("duration_s:Q", scale=alt.Scale(type="log"), title="duration (s, log)"),
                y=alt.Y("best_w:Q", title="best power (W)"),
                color=alt.Color("year:N", title=None),
                tooltip=["year:N", "duration_s:Q", "best_w:Q"],
            ),
            alt="Best power per duration for each calendar year",
        )
        explain(
            "Your season-best power curve for each year. Where this year's line is above last year's, "
            "you're stronger at that duration; where it's below, you either lost fitness there or "
            "simply haven't ridden that hard this year yet.",
            insights.best_power_years(by_year),
        )

# --------------------------------------------------------------------------- Records
elif section == "Records":
    with st.container(border=True):
        st.subheader("Your cycling records")
        st.dataframe(stats.ride_records(rides, data.power_curve()), hide_index=True,
                     column_config={"day": st.column_config.DateColumn("date")},
                     alt="All-time cycling records from your rides")
        explain(
            "Computed from your own ride data: best power at key durations (with the ride it came from), "
            "longest, furthest, most climbing and hardest ride, and your biggest training week. These "
            "update automatically when a new ride beats them."
        )

    with st.container(border=True):
        st.subheader("Garmin personal records")
        prs = data.personal_records()
        if prs.empty:
            st.caption("No Garmin records fetched yet (run the ingest).")
        else:
            def fmt(r):
                v, u = r["value"], r["unit"]
                if u == "s":
                    h, rem = divmod(int(round(v)), 3600)
                    return f"{h}:{rem // 60:02d}:{rem % 60:02d}" if h else f"{rem // 60}:{rem % 60:02d}"
                return {"km": f"{v / 1000:.2f} km", "m": f"{v:.0f} m", "W": f"{v:.0f} W",
                        "steps": f"{v:,.0f}", "days": f"{v:.0f} days"}.get(u, f"{v:g}")

            shown = prs.assign(value=prs.apply(fmt, axis=1))
            st.dataframe(shown[["label", "value", "achieved_on", "activity_name"]], hide_index=True,
                         alt="Garmin personal records across all sports")
            explain(
                "Garmin's own all-time records across sports (including ones older than this "
                "dashboard's data, back to 2020). Garmin only provides the current records, so a dated "
                "snapshot is saved each time you run the ingest."
            )

# --------------------------------------------------------------------------- HR zones (own)
elif section == "HR zones":
    hr_samples = data.cycling_samples_hr_power()
    prof = phys.hr_profile(hr_samples, rides)
    if pd.isna(prof["lthr"]):
        st.info("Needs rides with both power and heart rate.")
        st.stop()
    with st.container(horizontal=True):
        st.metric("Max heart rate", f"{prof['max_hr']:.0f} bpm", border=True,
                  help="Highest 5-second average across all rides.")
        st.metric("Threshold heart rate (LTHR)", f"{prof['lthr']:.0f} bpm", border=True,
                  help=f"Average HR in your 3 best 20-minute power efforts (from {prof['lthr_rides']} rides).")
        st.metric("LTHR as % of max", f"{prof['lthr'] / prof['max_hr']:.0%}", border=True)
    left, right = st.columns([1, 2])
    with left, st.container(border=True):
        st.subheader("Your zones")
        st.dataframe(phys.hr_zone_bounds(prof["lthr"]), hide_index=True, alt="Heart-rate zone boundaries in bpm")
    with right, st.container(border=True):
        st.subheader("Hours per month in your zones")
        oz = phys.own_zone_time(hr_samples, rides, prof["lthr"])
        st.bar_chart(oz, x="month", y="hours", color="zone", alt="Monthly hours in personal heart-rate zones")
    explain(
        "Garmin's default HR zones are based on an estimated max HR. These are **your own**, anchored on "
        "your **lactate threshold heart rate (LTHR)**: the HR you can hold for about an hour, estimated "
        "from the average HR during your three hardest 20-minute efforts. Zones follow Joe Friel's "
        "cycling model (% of LTHR): Z1 < 81%, Z2 81–89%, Z3 90–93%, Z4 94–99%, Z5 ≥ 100%.\n\n"
        "Time in zones is recomputed second by second from your rides. Put these values into Garmin "
        "Connect (Heart Rate Zones → based on LTHR) so the watch uses them too. If your hardest 20-minute "
        "efforts weren't truly all-out, LTHR is underestimated and every zone sits a little low.",
    )

# --------------------------------------------------------------------------- Ride types
elif section == "Ride types":
    summary = tstats.ride_type_summary(rides)
    with st.container(border=True):
        st.subheader("What kind of riding you do")
        left, right = st.columns(2)
        with left:
            st.bar_chart(summary, x="ride_type", y="hours", horizontal=True, sort="-hours",
                         alt="Hours per ride type")
        with right:
            st.dataframe(summary.round(0), hide_index=True, alt="Summary per ride type")
        explain(
            "Rides are grouped by their name: **FTP test**, **Race** (races, crits, time trials), **Group "
            "ride / event** (group rides, pacers, fondos, tours), **Workout** (structured sessions), and the "
            "rest as **Free ride** (indoor) or **Outdoor ride**. Compare median NP, HR and load: races should "
            "be clearly harder than free rides; if they aren't, you may be riding races easy or free rides "
            "too hard (the 'grey zone').",
        )
    with st.container(border=True):
        st.subheader("Load per ride, by type")
        typed = rides.assign(ride_type=tstats.classify_rides(rides)).dropna(subset=["training_load"])
        st.scatter_chart(typed, x="start_local", y="training_load", color="ride_type",
                         alt="Garmin training load per ride coloured by ride type")
    with st.container(border=True):
        st.subheader("FTP tests")
        tests = tstats.ftp_test_results(rides, data.power_curve())
        if tests.empty:
            st.caption("No rides named as an FTP or ramp test.")
        else:
            st.dataframe(tests.round({"ftp_20min_w": 0, "ftp_ramp_w": 0}), hide_index=True,
                         column_config={"day": st.column_config.DateColumn("date")}, alt="FTP test results")
        explain(
            "Results from rides named as FTP tests. **20-min protocol**: FTP = 95% of the best 20 minutes. "
            "**Ramp test**: FTP ≈ 75% of the best 1-minute power. Use whichever matches the test you rode. "
            "A test every 6–8 weeks keeps your zones accurate; your estimated FTP on the Fitness section "
            "fills the gaps between tests.",
        )

# --------------------------------------------------------------------------- Comebacks
elif section == "Comebacks":
    load = stats.training_load_model(rides)
    br = tstats.breaks_and_comebacks(rides, load, data.power_curve())
    with st.container(border=True):
        st.subheader("Breaks and comebacks")
        if br.empty:
            st.caption("No breaks of two weeks or more.")
        else:
            st.dataframe(
                br.round({c: 0 for c in br.columns if c not in ('break_start', 'break_end')}), hide_index=True,
                column_config={"break_start": st.column_config.DateColumn("break from"),
                               "break_end": st.column_config.DateColumn("to"),
                               "ctl_lost_pct": st.column_config.NumberColumn("fitness lost", format="%.0f%%"),
                               "days_to_regain": st.column_config.NumberColumn("days to regain")},
                alt="Breaks from riding with fitness lost and recovery time",
            )
        explain(
            "Every gap of two weeks or more without a ride. **Fitness lost** compares fitness (CTL) the day "
            "before the break with the day you came back; **days to regain** counts days after your return "
            "until fitness was back where it was (empty = not regained before the next break). "
            "**p20 before / after**: best 20-minute power in the 6 weeks before the break vs the first 6 "
            "weeks back, showing how much real power you lost. Breaks from a very low base (CTL < 10) are "
            "left out of the averages.",
            tstats.comeback_insight(br),
        )
    with st.container(border=True):
        st.subheader("Fitness over time, with breaks")
        layers = [alt.Chart(load).mark_line().encode(x=alt.X("day:T", title=None), y=alt.Y("ctl:Q", title="fitness (CTL)"))]
        if not br.empty:
            layers.insert(0, alt.Chart(br).mark_rect(opacity=0.2, color="red").encode(x="break_start:T", x2="break_end:T"))
        st.altair_chart(with_events(alt.layer(*layers), load["day"]), alt="Fitness over time with breaks shaded")
        explain("Fitness (CTL) over time; red bands are the breaks. A steep drop during a band and a slow "
                "climb after it is the classic detraining-and-rebuild pattern: consistency beats big blocks.")

# --------------------------------------------------------------------------- Planner
elif section == "Planner":
    load = stats.training_load_model(rides)
    typical = tstats.typical_loads(rides)

    with st.container(border=True):
        st.subheader("Plan builder")
        wd = tstats.by_weekday(rides).sort_values("hours", ascending=False)
        usual_days = wd["weekday"].head(4).tolist()
        ctl_now = float(load["ctl"].iloc[-1]) if not load.empty else 0.0
        with st.container(horizontal=True, vertical_alignment="bottom"):
            target = st.number_input("Target fitness (CTL)", min_value=1.0, max_value=150.0,
                                     value=float(round(max(ctl_now + 15, 30))), step=1.0, key="plan_target")
            target_date = st.date_input("By", value=pd.Timestamp.today().normalize() + pd.Timedelta(weeks=12),
                                        min_value=pd.Timestamp.today().normalize() + pd.Timedelta(days=7), key="plan_date")
            ramp = st.number_input("Max ramp per week", min_value=1.0, max_value=10.0, value=5.0, step=0.5, key="plan_ramp")
        days_sel = st.pills("Training days", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], selection_mode="multi",
                            default=[d for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] if d in usual_days],
                            key="plan_days")
        with st.container(horizontal=True):
            recovery = st.toggle("Recovery week every 4th week", value=True, key="plan_recovery")
            taper = st.toggle("Taper in the final week", value=True, key="plan_taper")
        plan, summary = tstats.build_plan(load, target, pd.Timestamp(target_date), days_sel or usual_days,
                                          max_ramp=ramp, recovery_every=4 if recovery else 0, taper=taper)
        if plan.empty:
            st.caption(" ".join(summary["notes"]))
        else:
            plan["session"] = plan["load"].map(lambda x: tstats.session_for_load(x, typical))
            with st.container(horizontal=True):
                st.metric("Fitness now", f"{summary['ctl_now']:.0f}", border=True)
                st.metric(f"Fitness on {pd.Timestamp(target_date):%d %b}", f"{summary['ctl_end']:.0f}",
                          f"target {target:.0f}", delta_color="off", border=True)
                st.metric("Weeks", summary["weeks"], border=True)
                st.metric("Hardest planned day", f"{summary['peak_day_load']:.0f}", border=True,
                          help="Garmin load. Compare with your typical race load.")
            for note in summary["notes"]:
                st.warning(note, title="Target out of reach")
            hist = load.tail(42).assign(kind="history")
            both = pd.concat([hist, plan[["day", "load", "ctl", "atl", "tsb"]].assign(kind="plan")])
            st.altair_chart(
                alt.Chart(both).transform_fold(["ctl", "atl", "tsb"], as_=["series", "value"]).mark_line().encode(
                    x=alt.X("day:T", title=None), y=alt.Y("value:Q", title=None), color=alt.Color("series:N", title=None),
                    strokeDash=alt.StrokeDash("kind:N", title=None, sort=["history", "plan"])),
                alt="Fitness, fatigue and form for the generated plan",
            )
            weekly = plan.groupby("week").agg(starts=("day", "min"), load=("load", "sum"),
                                              fitness_end=("ctl", "last"), form_end=("tsb", "last")).reset_index()
            left, right = st.columns([2, 3])
            with left:
                st.dataframe(weekly.round({"load": 0, "fitness_end": 0, "form_end": 0}), hide_index=True, column_config={"starts": st.column_config.DateColumn()},
                             alt="Planned load and fitness per week")
            with right:
                st.dataframe(plan[plan["load"] > 0][["day", "weekday", "load", "session"]].round({"load": 0}), hide_index=True,
                             column_config={"day": st.column_config.DateColumn()}, alt="Planned training days")
            st.download_button("Download plan (CSV)", plan[["day", "weekday", "week", "load", "session", "ctl", "tsb"]].round({"load": 1, "ctl": 1, "tsb": 1})
                               .to_csv(index=False), file_name=f"plan-to-{pd.Timestamp(target_date):%Y-%m-%d}.csv",
                               mime="text/csv", icon=":material/download:", key="plan_download")
        explain(
            "Pick a fitness (CTL) target, a date and the days you can train; the builder works out a day-by-day "
            "load plan:\n"
            "- each **build week** raises fitness by an equal share of the gap, never faster than your max ramp "
            "(+3 to +7 per week is sustainable; faster raises illness and injury risk);\n"
            "- every 4th week is a **recovery week** at 60% load, so fatigue can clear and fitness consolidate;\n"
            "- the **taper** week drops daily load below your fitness, so you arrive fresher;\n"
            "- each week's load is split evenly over your training days. Default days are the four you ride most.\n\n"
            "The **session** column translates a day's load into a ride type, using your own typical loads "
            "(free ride ≈ " + f"{typical.get('Free ride', 0):.0f}, workout ≈ {typical.get('Workout', 0):.0f}, "
            f"race ≈ {typical.get('Race', 0):.0f}" + "). It's a load plan, not a coaching plan: adjust it "
            "to how you feel, and use the readiness score on the Health page day to day.",
        )

    st.subheader("Manual planner")
    st.markdown("Plan the next two weeks by entering a planned Garmin load per day. Your typical loads: "
                + ", ".join(f"**{k}** ≈ {v:.0f}" for k, v in sorted(typical.items(), key=lambda kv: kv[1])) + ".")
    start = pd.to_datetime(load["day"].iloc[-1]) + pd.Timedelta(days=1) if not load.empty else pd.Timestamp.today().normalize()
    default = pd.DataFrame({"day": pd.date_range(start, periods=14), "planned_load": 0.0})
    default["weekday"] = default["day"].dt.strftime("%a")
    plan = st.data_editor(
        default[["day", "weekday", "planned_load"]], hide_index=True, key="planner_loads",
        column_config={"day": st.column_config.DateColumn(disabled=True), "weekday": st.column_config.TextColumn(disabled=True),
                       "planned_load": st.column_config.NumberColumn("planned load", min_value=0, max_value=400, step=5)},
        alt="Editable plan of daily training load",
    )
    proj = tstats.project_load(load, plan["planned_load"].fillna(0).tolist(), start)
    history = load.tail(42).assign(kind="history")
    both = pd.concat([history, proj.assign(kind="plan")])
    with st.container(border=True):
        st.subheader("Projected fitness, fatigue and form")
        lines = alt.Chart(both).transform_fold(["ctl", "atl", "tsb"], as_=["series", "value"]).mark_line().encode(
            x=alt.X("day:T", title=None), y=alt.Y("value:Q", title=None), color=alt.Color("series:N", title=None),
            strokeDash=alt.StrokeDash("kind:N", title=None, sort=["history", "plan"]))
        st.altair_chart(lines, alt="Fitness, fatigue and form for the last 6 weeks and the planned 2 weeks")
        end = proj.iloc[-1]
        st.markdown(f":material/insights: **Plan result:** after 14 days fitness **{end['ctl']:.0f}** "
                    f"(now {load['ctl'].iloc[-1]:.0f}), form **{end['ctl'] - end['atl']:+.0f}**. "
                    f"Weekly ramp {(end['ctl'] - load['ctl'].iloc[-1]) / 2:+.1f}/week.")
        explain(
            "Type a planned load for each day (0 = rest) and the chart extends your fitness (CTL), fatigue "
            "(ATL) and form (TSB) with the same model as the Fitness section. Dashed = your plan.\n\n"
            "**Building:** aim for a CTL ramp of about +3 to +7 per week, with form mostly between −10 and "
            "−30% of fitness. **Before an event (taper):** cut volume over the last 7–10 days so form turns "
            "positive (fresh) while fitness drops only slightly. Plans aren't saved; they reset on reload.",
        )

# --------------------------------------------------------------------------- Patterns
elif section == "Patterns":
    wd = tstats.by_weekday(rides)
    tod = tstats.by_time_of_day(rides)
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Hours per weekday")
        st.bar_chart(wd, x="weekday", y="hours", sort=False, alt="Total ride hours per weekday")
    with right, st.container(border=True):
        st.subheader("Rides and power by time of day")
        st.bar_chart(tod, x="slot", y="rides", sort=False, alt="Number of rides per time of day")
        st.dataframe(tod.round(2), hide_index=True, alt="Median power and efficiency per time of day")
    explain(
        "When you ride. **Weekday**: total hours per day of the week, which shows your routine and which "
        "days are reliably free for long rides. **Time of day**: how many rides start in each slot and your "
        "median normalized power and efficiency (NP / HR) there. Many people are a few percent stronger in "
        "the late afternoon, when body temperature peaks; check whether that holds for you. Slots with "
        "only a few rides aren't reliable.",
        tstats.patterns_insight(wd, tod),
    )
    with st.container(border=True):
        st.subheader("Heat (outdoor rides)")
        heat = tstats.heat_effect(rides)
        if len(heat) < 5:
            st.caption(f"Only {len(heat)} outdoor rides with a temperature reading: too few to measure a heat "
                       "effect. Indoor rides record no temperature.")
            if not heat.empty:
                st.dataframe(heat, hide_index=True, alt="Outdoor rides with temperature")
        else:
            st.scatter_chart(heat, x="max_temp_c", y="avg_hr", alt="Average HR against temperature on outdoor rides")
        explain("Heat raises heart rate at the same power (more blood goes to the skin for cooling), "
                "roughly 1 bpm per degree above ~20 °C. Indoors a strong fan matters for the same reason.")
