"""Cached, read-only data access and shared helpers for the dashboard pages."""

from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from training_lab.db import connect


@st.cache_data(ttl=600, max_entries=64)
def load(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run a read-only query against data/training.duckdb (cached 10 min per query)."""
    with connect(read_only=True) as con:
        # No replacement scans: a missing table must be an error, not silently resolved
        # to a same-named Python object (e.g. the body_weight() loader below).
        con.execute("SET python_enable_replacements = false")
        return con.execute(sql, list(params)).df()


def rides() -> pd.DataFrame:
    return load("SELECT * FROM activities WHERE sport = 'cycling' ORDER BY start_local")


def power_curve() -> pd.DataFrame:
    return load(
        """
        SELECT c.activity_id, a.day, c.duration_s, c.power_w
        FROM ride_power_curve c JOIN activities a USING (activity_id)
        WHERE a.sport = 'cycling' ORDER BY a.day, c.duration_s
        """
    )


def zones() -> pd.DataFrame:
    return load(
        """
        SELECT z.* FROM activity_zones z JOIN activities a USING (activity_id)
        WHERE a.sport = 'cycling'
        """
    )


def vo2max_cycling() -> pd.DataFrame:
    return load("SELECT day, vo2max FROM vo2max_daily WHERE sport = 'cycling' ORDER BY day")


def ftp_history() -> pd.DataFrame:
    return load("SELECT day, ftp_w FROM ftp_history ORDER BY day")


def training_status() -> pd.DataFrame:
    return load("SELECT * FROM training_status_daily ORDER BY day")


def ride_samples(activity_id: int) -> pd.DataFrame:
    return load(
        "SELECT * FROM ride_samples WHERE activity_id = ? ORDER BY t_s", (int(activity_id),)
    )


def week_start(s: pd.Series) -> pd.Series:
    """Monday of each date's week, for weekly totals."""
    return pd.to_datetime(s).dt.to_period("W-SUN").dt.start_time


def from_stats(fn: Callable[..., Any], *args: Any) -> Any | None:
    """Call a stats function; show a placeholder while it is still a TODO(human).

    Returns None (and renders a note) if the function raises NotImplementedError.
    Any other error is shown in full so it can be debugged.
    """
    try:
        return fn(*args)
    except NotImplementedError:
        st.info(
            f"Implement `{fn.__name__}()` in `stats/{fn.__module__.rsplit('.', 1)[-1]}.py` "
            "to fill this section.",
            title="Not implemented yet",
            icon=":material/construction:",
        )
        return None
    except Exception as e:  # noqa: BLE001 - surface the user's stats bugs in the page
        st.exception(e)
        return None


@st.cache_data(ttl=600)
def all_decoupling() -> pd.DataFrame:
    """Aerobic decoupling for every powered ride (≈1 s; cached)."""
    from training_lab.stats.cycling import aerobic_decoupling

    with connect(read_only=True) as con:  # direct query: don't keep 750k raw rows in the cache too
        samples = con.execute(
            """
            SELECT s.* FROM ride_samples s JOIN activities a USING (activity_id)
            WHERE a.sport = 'cycling' AND a.avg_power_w IS NOT NULL
            """
        ).df()
    return aerobic_decoupling(samples)


def explain(how_to_read: str, trend: str = "") -> None:
    """Show the data-driven trend sentence and a collapsible explanation under a chart."""
    if trend:
        st.markdown(f":material/insights: **Your trend:** {trend}")
    with st.expander("How to read this", icon=":material/help:"):
        st.markdown(how_to_read)


def runs() -> pd.DataFrame:
    return load("SELECT * FROM activities WHERE sport = 'running' ORDER BY start_local")


def vo2max_running() -> pd.DataFrame:
    return load("SELECT day, vo2max FROM vo2max_daily WHERE sport = 'running' ORDER BY day")


def body_weight() -> pd.DataFrame:
    return load("SELECT * FROM body_weight ORDER BY day")


def personal_records() -> pd.DataFrame:
    return load("SELECT * FROM personal_records ORDER BY type_id")


def cycling_samples() -> pd.DataFrame:
    """Cadence samples for all rides (only the columns cadence analysis needs)."""
    return load(
        """
        SELECT s.activity_id, s.t_s, s.cadence FROM ride_samples s JOIN activities a USING (activity_id)
        WHERE a.sport = 'cycling' AND s.cadence IS NOT NULL
        """
    )


def wellness() -> pd.DataFrame:
    return load("SELECT * FROM wellness_daily ORDER BY day")


def all_activities() -> pd.DataFrame:
    return load("SELECT * FROM activities ORDER BY start_local")


def sleep() -> pd.DataFrame:
    return load("SELECT * FROM sleep_daily ORDER BY day")


def cycling_samples_hr_power() -> pd.DataFrame:
    """Per-second power + HR for all rides (for HR profile and own-zone time)."""
    return load(
        """
        SELECT s.activity_id, s.t_s, s.power_w, s.hr FROM ride_samples s JOIN activities a USING (activity_id)
        WHERE a.sport = 'cycling' AND s.hr IS NOT NULL
        """
    )


def events() -> pd.DataFrame:
    """Your journal events (read fresh: the file is small and edited from the Journal page)."""
    from training_lab.stats.events import load_events

    return load_events()


EVENT_COLORS = {"illness": "#d62728", "injury": "#8c564b", "travel": "#17becf", "race": "#ff7f0e",
                "vacation": "#2ca02c", "stress": "#9467bd", "alcohol": "#e377c2", "poor sleep": "#7f7f7f", "note": "#bcbd22"}


def event_layer(start=None, end=None):
    """Altair layer marking journal events (shaded spans + labelled rules) to add to any time chart.

    Returns None when there are no events in the range, so callers can skip it.
    """
    import altair as alt

    from training_lab.stats.events import in_range

    e = events()
    if start is not None and end is not None:
        e = in_range(e, pd.Timestamp(start), pd.Timestamp(end))
    if e.empty:
        return None
    e = e.assign(end_plot=e["end_date"] + pd.Timedelta(days=1))
    scale = alt.Scale(domain=list(EVENT_COLORS), range=list(EVENT_COLORS.values()))
    tip = [alt.Tooltip("date:T", title="from"), alt.Tooltip("end_date:T", title="to"), "type:N", "note:N"]
    span = alt.Chart(e).mark_rect(opacity=0.15).encode(
        x="date:T", x2="end_plot:T", color=alt.Color("type:N", title="event", scale=scale), tooltip=tip)
    rule = alt.Chart(e).mark_rule(strokeDash=[3, 3], opacity=0.8).encode(
        x="date:T", color=alt.Color("type:N", title="event", scale=scale), tooltip=tip)
    return span + rule


def with_events(chart, day_series=None):
    """chart + event overlay (shared x), limited to the chart's date range when given."""
    import altair as alt

    if day_series is not None and len(day_series):
        layer = event_layer(pd.to_datetime(day_series).min(), pd.to_datetime(day_series).max())
    else:
        layer = event_layer()
    return chart if layer is None else alt.layer(layer, chart).resolve_scale(color="independent")


# --------------------------------------------------------------------------- activity cards (Activities / Workout / Summaries)

def fmt_duration(hours: float) -> str:
    if pd.isna(hours):
        return "–"
    m = round(hours * 60)
    if m == 0:
        return f"{round(hours * 3600)} s" if hours > 0 else "0 min"
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m} min"


def session_stats(r) -> list[tuple[str, str]]:
    """The headline numbers Strava shows on an activity card, chosen per sport. `r` is a feed row."""
    out = [("Time", fmt_duration(r.duration_h))]
    if r.sport == "strength":
        if pd.notna(r.volume_kg):
            out.append(("Lifted", f"{r.volume_kg:,.0f} kg"))
        if pd.notna(r.exercises):
            out.append(("Exercises", f"{r.exercises:.0f}"))
        return out
    if pd.notna(r.distance_km) and r.distance_km > 0:
        out.append(("Distance", f"{r.distance_km:.1f} km" if r.distance_km >= 0.1 else f"{r.distance_km * 1000:.0f} m"))
        if r.distance_km < 0.1:  # an accidental start: pace/speed would be meaningless
            pass
        elif r.sport in ("running", "walking") and r.duration_h:
            pace = r.duration_h * 60 / r.distance_km
            out.append(("Pace", f"{int(pace)}:{round(pace % 1 * 60):02d} /km"))
        elif r.duration_h:
            out.append(("Speed", f"{r.distance_km / r.duration_h:.1f} km/h"))
    if pd.notna(r.elevation_m) and r.elevation_m > 0:
        out.append(("Elevation", f"{r.elevation_m:.0f} m"))
    if pd.notna(r.norm_power_w):
        out.append(("NP", f"{r.norm_power_w:.0f} W"))
    elif pd.notna(r.avg_power_w):
        out.append(("Avg power", f"{r.avg_power_w:.0f} W"))
    if pd.notna(r.avg_hr):
        out.append(("Avg HR", f"{r.avg_hr:.0f} bpm"))
    if pd.notna(r.load):
        out.append(("Load", f"{r.load:.0f}"))
    return out


def session_label(r) -> str:
    return f"{r.start:%a %d %b %Y · %H:%M} · {r.name} · {fmt_duration(r.duration_h)}"


def open_workout(key: str) -> None:
    """Jump to the Workout page showing one session (call from a button's `if`, not a callback)."""
    st.session_state["workout"] = key
    st.switch_page("app_pages/workout.py")


def activity_card(r, key_prefix: str) -> None:
    """One feed entry: sport icon, name, time and the sport's headline numbers, with an Open button."""
    from training_lab.stats.summaries import SPORT_ICON

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            where = " · indoor" if r.indoor is True and r.sport != "strength" else ""
            st.markdown(f"{SPORT_ICON.get(r.sport, SPORT_ICON['other'])} **{r.name}**  \n"
                        f":gray[{r.start:%A %d %b %Y · %H:%M}{where}]")
            if st.button("Open", key=f"{key_prefix}_{r.key}", icon=":material/arrow_forward:"):
                open_workout(r.key)
        with st.container(horizontal=True):
            for label, value in session_stats(r):
                st.metric(label, value)
