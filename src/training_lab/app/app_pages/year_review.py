import pandas as pd
import streamlit as st

from training_lab.app import data, metrics
from training_lab.app.data import explain
from training_lab.stats import review

st.title("Year in review")

f = metrics.base_frames()
years = sorted(pd.to_datetime(f["days"]["day"]).dt.year.unique(), reverse=True)
if not years:
    st.info("No training data yet.")
    st.stop()
year = st.selectbox("Year", years, key="review_year")
r = review.year_review(int(year), f, data.events())
t, c, fit, s = r["totals"], r["cycling"], r["fitness"], r["strength"]

with st.container(horizontal=True):
    st.metric("Training hours", f"{t['hours']:.0f}", f"{t['hours'] - t['hours_prev']:+.0f} vs {year - 1}", border=True)
    st.metric("Sessions", t["sessions"], border=True)
    st.metric("Active days", t["active_days"], border=True)
    st.metric("Longest weekly streak", f"{t['longest_streak_weeks']} weeks", border=True)

left, right = st.columns(2)
with left, st.container(border=True):
    st.subheader("Hours by sport")
    st.bar_chart(r["by_sport"], x="sport", y=["hours", "hours_prev_year"], stack=False, horizontal=True,
                 alt=f"Training hours per sport in {year} and the year before")
with right, st.container(border=True):
    st.subheader("Hours per month")
    months = r["months"].rename_axis("month").reset_index(name="hours")
    months["month"] = pd.to_datetime(months["month"].astype(str) + f"-{year}", format="%m-%Y").dt.strftime("%b")
    st.bar_chart(months, x="month", y="hours", sort=False, alt=f"Training hours per month in {year}")

st.markdown(review.to_markdown(r).split("\n", 2)[2])  # the report body (title is the page title)

with st.container(horizontal=True):
    st.download_button("Download PDF", review.to_pdf(r), file_name=f"training-{year}-review.pdf", mime="application/pdf",
                       icon=":material/picture_as_pdf:", key="review_pdf")
    st.download_button("Download Markdown", review.to_markdown(r), file_name=f"training-{year}-review.md",
                       mime="text/markdown", icon=":material/download:", key="review_md")
explain(
    "A summary of one calendar year across all your data: training volume per sport against the previous year, "
    "records, how fitness, FTP and VO2max moved from January to December, strength per main lift (suspect "
    "StrongLifts sessions excluded), resting HR, sleep, steps and your journal events. The current year runs "
    "up to today. Download it as PDF to keep or share."
)
