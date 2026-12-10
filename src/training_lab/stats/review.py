"""Year in review: one calendar year summarised, as data, Markdown and PDF."""

import numpy as np
import pandas as pd

from training_lab.stats import cycling, overview, strength, walking


def year_review(year: int, f: dict, events: pd.DataFrame | None = None) -> dict:
    """Everything about one year, compared with the year before where it makes sense.

    `f` is the dashboard's base frames dict (acts, rides, days, load, curve, sessions,
    workouts, rhr_base, sleep, steps, vo2).
    Returns sections: totals, by_sport, cycling, fitness, strength, body, steps, months, events
    """
    start, end = pd.Timestamp(year=year, month=1, day=1), pd.Timestamp(year=year, month=12, day=31)
    pstart, pend = start - pd.DateOffset(years=1), end - pd.DateOffset(years=1)

    def within(df, col="day", a=start, b=end):
        d = pd.to_datetime(df[col])
        return df[(d >= a) & (d <= b)]

    days, pdays = within(f["days"]), within(f["days"], a=pstart, b=pend)
    by_sport = days.groupby("sport").agg(hours=("hours", "sum"), sessions=("sessions", "sum")).reset_index()
    prev_sport = pdays.groupby("sport")["hours"].sum()
    by_sport["hours_prev_year"] = by_sport["sport"].map(prev_sport).fillna(0.0)
    st = overview.streaks(days, today=min(end, pd.Timestamp.today().normalize())) if not days.empty else {}

    rides, prides = within(f["rides"]), within(f["rides"], a=pstart, b=pend)
    curve = within(f["curve"])
    best_power = {}
    for d, label in [(5, "5 s"), (60, "1 min"), (300, "5 min"), (1200, "20 min"), (3600, "60 min")]:
        c = curve[curve["duration_s"] == d]
        if not c.empty:
            b = c.loc[c["power_w"].idxmax()]
            best_power[label] = (float(b["power_w"]), pd.Timestamp(b["day"]))
    cyc = {
        "rides": len(rides), "rides_prev": len(prides),
        "hours": rides["duration_s"].sum() / 3600, "km": rides["distance_m"].sum() / 1000,
        "km_prev": prides["distance_m"].sum() / 1000,
        "longest": (rides.loc[rides["duration_s"].idxmax(), "name"], rides["duration_s"].max() / 3600) if len(rides) else None,
        "best_power": best_power,
    }

    load = f["load"].assign(day=pd.to_datetime(f["load"]["day"])) if not f["load"].empty else f["load"]
    ly = within(load) if not load.empty else load
    est = cycling.estimate_ftp(f["curve"])
    est = within(est[est["method"] == "95% of 20 min"])
    vo2 = within(f["vo2"][f["vo2"]["sport"] == "cycling"])
    fit = {
        "ctl_start": float(ly["ctl"].iloc[0]) if len(ly) else np.nan,
        "ctl_end": float(ly["ctl"].iloc[-1]) if len(ly) else np.nan,
        "ctl_peak": (float(ly["ctl"].max()), pd.Timestamp(ly.loc[ly["ctl"].idxmax(), "day"])) if len(ly) else None,
        "ftp_first": float(est["ftp_w"].iloc[0]) if len(est) else np.nan,
        "ftp_last": float(est["ftp_w"].iloc[-1]) if len(est) else np.nan,
        "ftp_best": float(est["ftp_w"].max()) if len(est) else np.nan,
        "vo2_first": float(vo2["vo2max"].iloc[0]) if len(vo2) else np.nan,
        "vo2_last": float(vo2["vo2max"].iloc[-1]) if len(vo2) else np.nan,
    }

    sess = within(strength.clean(f["sessions"])) if not f["sessions"].empty else f["sessions"]
    lifts = {}
    for ex in strength.MAIN_LIFTS:
        s = sess[sess["exercise"] == ex].dropna(subset=["e1rm_kg"]).sort_values("day") if not sess.empty else sess
        if len(s):
            lifts[ex] = (float(s["e1rm_kg"].iloc[0]), float(s["e1rm_kg"].iloc[-1]), float(s["e1rm_kg"].max()))
    # Workout count from the workout table, or from distinct session days if the export lacks workout columns.
    n_workouts = len(within(f["workouts"])) if not f["workouts"].empty else (sess["day"].nunique() if not sess.empty else 0)
    stren = {"workouts": n_workouts,
             "volume_t": float(sess["volume_kg"].sum() / 1000) if not sess.empty else 0.0, "lifts": lifts}

    base = within(f["rhr_base"]) if not f["rhr_base"].empty else f["rhr_base"]
    nights = within(f["sleep"][f["sleep"]["sleep_h"] >= 3])
    body = {"rhr_days": len(base), "rhr_median": float(base["resting_hr"].median()) if len(base) else np.nan,
            "rhr_low": float(base["resting_hr"].min()) if len(base) else np.nan,
            "elevated_days": int(base["elevated"].sum()) if len(base) else 0,
            "nights": len(nights), "sleep_median": float(nights["sleep_h"].median()) if len(nights) else np.nan}

    tenk = walking.tenk_days(within(f["steps"]))
    tstreak = walking.streaks(tenk, today=end)
    steps = {"tracked_days": len(tenk), "total": float(tenk["steps"].sum()) if len(tenk) else 0.0,
             "median": float(tenk["steps"].median()) if len(tenk) else np.nan,
             "tenk_days": int(tenk["tenk"].sum()) if len(tenk) else 0, "tenk_longest": tstreak["longest"]}

    months = days.assign(month=days["day"].dt.month).groupby("month")["hours"].sum().reindex(range(1, 13), fill_value=0.0)
    ev = events[(events["end_date"] >= start) & (events["date"] <= end)] if events is not None and not events.empty else None
    return {
        "year": year,
        "totals": {"hours": float(days["hours"].sum()), "hours_prev": float(pdays["hours"].sum()),
                   "sessions": int(days["sessions"].sum()), "active_days": int(days["day"].nunique()),
                   "longest_streak_weeks": st.get("longest_weeks", 0), "active_share": st.get("active_share", np.nan)},
        "by_sport": by_sport, "cycling": cyc, "fitness": fit, "strength": stren, "body": body, "steps": steps,
        "months": months, "events": ev,
    }


def _f(x, fmt="{:.0f}", none="–"):
    return none if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)


def to_markdown(r: dict) -> str:
    t, c, fit, s, b, st_ = r["totals"], r["cycling"], r["fitness"], r["strength"], r["body"], r["steps"]
    L = [f"# {r['year']} in review", ""]
    change = f" ({(t['hours'] / t['hours_prev'] - 1):+.0%} vs {r['year'] - 1})" if t["hours_prev"] else ""
    L += [f"**{t['hours']:.0f} hours** of training in {t['sessions']} sessions on {t['active_days']} days{change}. "
          f"Longest streak of training weeks: {t['longest_streak_weeks']}.", ""]
    L += ["## By sport", ""] + [f"- **{row.sport}**: {row.sessions:.0f} sessions, {row.hours:.0f} h (previous year {row.hours_prev_year:.0f} h)"
                               for row in r["by_sport"].itertuples()] + [""]
    busiest = r["months"].idxmax()
    L += [f"Busiest month: **{pd.Timestamp(year=r['year'], month=busiest, day=1):%B}** ({r['months'].max():.0f} h).", ""]
    if c["rides"]:
        L += ["## Cycling", "", f"{c['rides']} rides, {c['hours']:.0f} h, {c['km']:,.0f} km (previous year {c['km_prev']:,.0f} km)."]
        if c["longest"]:
            L.append(f"Longest ride: {c['longest'][0]} ({c['longest'][1]:.1f} h).")
        if c["best_power"]:
            L.append("Best power: " + ", ".join(f"{k} {v[0]:.0f} W ({v[1]:%d %b})" for k, v in c["best_power"].items()) + ".")
        L.append("")
    L += ["## Fitness", "",
          f"- Fitness (CTL): {_f(fit['ctl_start'])} → {_f(fit['ctl_end'])}"
          + (f", peak {fit['ctl_peak'][0]:.0f} on {fit['ctl_peak'][1]:%d %b}" if fit["ctl_peak"] else ""),
          f"- FTP estimate: {_f(fit['ftp_first'])} → {_f(fit['ftp_last'])} W (best {_f(fit['ftp_best'])} W)",
          f"- Cycling VO2max: {_f(fit['vo2_first'], '{:.1f}')} → {_f(fit['vo2_last'], '{:.1f}')}", ""]
    if s["workouts"]:
        L += ["## Strength", "", f"{s['workouts']} StrongLifts workouts, {s['volume_t']:.0f} t lifted."]
        L += [f"- {ex}: estimated 1RM {a:.1f} → {z:.1f} kg (best {m:.1f})" for ex, (a, z, m) in s["lifts"].items()] + [""]
    L += ["## Body", "",
          f"- Resting HR: median {_f(b['rhr_median'])} bpm, lowest {_f(b['rhr_low'])} on {b['rhr_days']} well-measured days, "
          f"{b['elevated_days']} elevated",
          f"- Sleep: {b['nights']} nights tracked, median {_f(b['sleep_median'], '{:.1f}')} h",
          f"- Steps: {st_['total']:,.0f} on {st_['tracked_days']} tracked days (median {_f(st_['median'], '{:,.0f}')}), "
          f"{st_['tenk_days']} days at 10k+, longest 10k streak {st_['tenk_longest']} day(s)", ""]
    if r["events"] is not None and len(r["events"]):
        L += ["## Events", ""] + [f"- {e.date:%d %b}: {e.type} — {e.note}" for e in r["events"].itertuples()]
    return "\n".join(L)


def to_pdf(r: dict) -> bytes:
    """A simple text PDF of the review (core fonts: Latin-1 only, so a few symbols are replaced)."""
    from fpdf import FPDF

    def clean(s: str) -> str:
        for a, b in {"→": "->", "–": "-", "—": "-", "≥": ">=", "·": "-", "’": "'"}.items():
            s = s.replace(a, b)
        return s.encode("latin-1", "replace").decode("latin-1")

    NL = {"new_x": "LMARGIN", "new_y": "NEXT"}  # each line starts back at the left margin
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    for line in to_markdown(r).splitlines():
        text = clean(line.replace("**", ""))
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 20); pdf.multi_cell(0, 11, text[2:], **NL); pdf.ln(2)
        elif line.startswith("## "):
            pdf.ln(2); pdf.set_font("Helvetica", "B", 13); pdf.multi_cell(0, 8, text[3:], **NL)
        elif not line.strip():
            pdf.ln(2)
        else:
            pdf.set_font("Helvetica", "", 10.5)
            pdf.multi_cell(0, 5.5, ("  " + text) if line.startswith("- ") else text, **NL)
    return bytes(pdf.output())
