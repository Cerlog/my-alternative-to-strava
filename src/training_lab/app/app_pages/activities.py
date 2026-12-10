import pandas as pd
import streamlit as st

from training_lab.app import data, metrics
from training_lab.stats import summaries
from training_lab.stats.overview import SPORT_ORDER

st.title("Activities")

feed = metrics.feed()
if feed.empty:
    st.info("No sessions recorded yet.")
    st.stop()

today = pd.Timestamp.today().normalize()


def kpi(kind: str, label: str) -> None:
    start, end = summaries.period_bounds(kind, today)
    t = summaries.totals(summaries.in_period(feed, start, end))
    p = summaries.totals(summaries.in_period(feed, *summaries.shift(kind, start, -1)))
    st.metric(label, data.fmt_duration(t["hours"]), f"{t['hours'] - p['hours']:+.1f} h vs last {kind}", border=True,
              help=f"{t['sessions']} sessions, {t['distance_km']:.0f} km, {t['elevation_m']:.0f} m climbing.")


with st.container(horizontal=True):
    kpi("week", "This week")
    kpi("month", "This month")
    ytd = summaries.totals(feed[feed["day"] >= today.replace(month=1, day=1)])
    st.metric("This year", data.fmt_duration(ytd["hours"]), border=True,
              help=f"{ytd['sessions']} sessions, {ytd['distance_km']:,.0f} km, {ytd['elevation_m']:,.0f} m climbing.")
    st.metric("Sessions this year", ytd["sessions"], border=True)

sports = [s for s in SPORT_ORDER if s in set(feed["sport"])] + sorted(set(feed["sport"]) - set(SPORT_ORDER))
with st.container(horizontal=True, vertical_alignment="bottom"):
    chosen = st.pills("Sports", sports, selection_mode="multi", default=sports, key="feed_sports")
    query = st.text_input("Search", placeholder="Name contains…", key="feed_query", icon=":material/search:")

shown = feed[feed["sport"].isin(chosen or sports)]
if query:
    shown = shown[shown["name"].str.contains(query, case=False, na=False, regex=False)]
if shown.empty:
    st.info("No sessions match the filter.")
    st.stop()

n = st.session_state.setdefault("feed_n", 20)
page = shown.head(n)
weeks = page["day"].dt.to_period("W-SUN").dt.start_time
for week, g in page.groupby(weeks, sort=False):  # newest week first
    w = summaries.totals(summaries.in_period(shown, week, week + pd.Timedelta(days=6)))
    st.subheader(f"Week of {week:%d %b %Y}", divider="gray")
    st.caption(f"{data.fmt_duration(w['hours'])} · {w['sessions']} session{'s' if w['sessions'] != 1 else ''}"
               + (f" · {w['distance_km']:.0f} km" if w["distance_km"] else "")
               + (f" · {w['elevation_m']:.0f} m" if w["elevation_m"] else ""))
    for r in g.itertuples():
        data.activity_card(r, "feed")

if len(shown) > n:
    st.button(f"Show more ({len(shown) - n} older)", icon=":material/expand_more:", key="feed_more",
              on_click=lambda: st.session_state.update(feed_n=n + 20))
