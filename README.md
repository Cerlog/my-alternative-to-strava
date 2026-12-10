# Training lab

A private training log and analysis dashboard for your own computer. It pulls your Garmin Connect data
(rides, runs, walks, Zwift rides synced to Garmin, sleep, resting HR, HRV, steps) and StrongLifts 5×5
exports into one place, and shows:

- **Activities**: a feed of every session across sports, with a full summary per workout: power and heart
  rate traces, zones, power curve, best efforts, how it compares with your recent similar sessions, and
  how rested you were going in.
- **Summaries**: weekly and monthly reports with a calendar, comparisons with last period, your recent
  average and last year, highlights, fitness and recovery, and a Markdown download.
- **Sports**: cycling (FTP, critical power, fitness/fatigue/form, intensity distribution, decoupling, W′
  balance, a training planner), running (pace zones, race predictions), strength (estimated 1RMs,
  stalls and deloads, lift balance), walking and steps.
- **Body and insights**: resting HR baseline and alerts, HRV, sleep, readiness, a journal of illness,
  travel and races drawn on every chart, statistics across metrics, a year in review (PDF).

Everything runs locally. Your Garmin password goes only to Garmin; the app keeps Garmin's login token
and your data on your machine. There is no server, account or tracking.

> Not affiliated with Garmin, Zwift, Strava or StrongLifts. Garmin access uses the community
> [`garminconnect`](https://github.com/cyberjunky/python-garminconnect) library, not an official API,
> so it can break when Garmin changes things.

## Try it with demo data

A fictional athlete with 14 months of rides, runs, lifting, sleep and wellness, no account needed:

```bash
docker compose --profile demo up demo          # then open http://localhost:8502
# or, with uv installed:
uv run python -m training_lab.demo --serve
```

## Use it with your own data

### With Docker (recommended)

```bash
git clone <this repo> && cd training-lab
docker compose up -d
```

Open <http://localhost:8501>. The welcome page walks you through it:

1. **Connect Garmin Connect** with your email and password (and the code Garmin emails you, if you use
   two-step verification).
2. **Start first sync**: downloads your history since January 2024 (change the start month in Settings
   first if you like). This takes 10–30 minutes; later syncs take about a minute.
3. **Optional:** upload a StrongLifts export (in the app: Settings → Export data).

The container syncs again every day at 06:00. Set your time zone so that is local time, e.g.
`TZ=Europe/Copenhagen docker compose up -d` (or put `TZ=…` in a `.env` file next to `compose.yaml`).
All data lives in the `training-data` Docker volume.

### With uv (Python 3.12)

```bash
uv sync
uv run streamlit run src/training_lab/app/main.py
```

Data goes into `./data` (set `TRAINING_LAB_DATA` to put it elsewhere). For a daily sync without Docker,
see [`deploy/systemd`](deploy/systemd/README.md), or run `uv run python -m training_lab.scheduler`.

### On your phone

Serve it on your home network behind a password:

- uv: put `DASHBOARD_PASSWORD=…` in `.env` and run `uv run python -m training_lab.serve`.
- Docker: in `compose.yaml` change the port to `"8501:8501"`, then
  `DASHBOARD_PASSWORD=… TRAINING_LAB_LAN=1 docker compose up -d`.

It's plain HTTP: use it at home, not on public Wi-Fi. For access away from home use a private VPN
such as Tailscale rather than opening a port on your router.

## Settings

Under **Settings** you can reconnect Garmin, sync, upload StrongLifts exports and set:

- your name (for the greeting);
- how much two activities must overlap to count as one session recorded twice (for example by Zwift and
  by your watch), and the generic name your watch gives such rides, so the kept copy gets the route name;
- the default length of a StrongLifts workout without a logged duration;
- how far back the first sync downloads.

## How it works

```
Garmin Connect ──sync──▶ data/raw/garmin/…  ┐
StrongLifts CSV ─upload─▶ data/raw/stronglifts/ ├─ transform ─▶ data/training.duckdb ─▶ dashboard
Journal, goals, weight ─▶ data/raw/manual/  ┘
```

The raw downloads are kept unchanged; every table is rebuilt from them (`uv run python -m
training_lab.transform`). Backing up the data folder is all you need, and upgrades never need a migration.

Code layout: `ingest/` (Garmin downloads), `transform/` (raw → DuckDB), `stats/` (the analysis, as plain
pandas functions), `app/` (the Streamlit dashboard).

## Development

```bash
uv sync
uv run pytest            # unit tests and every dashboard page, on synthetic data
```

Tests never touch real data: they build small fixture databases and the demo dataset in temp folders.
