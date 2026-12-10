# Training analytics (personal)
- Python 3.12, uv/venv, DuckDB, Streamlit, pytest
- Data: Garmin (garminconnect), Zwift via Garmin, StrongLifts CSV
- data/raw/ is immutable; everything else is rebuilt from it
- Never commit data/, tokens or .env
- I implement all statistics and models myself.
  Scaffold, plumbing, tests and dashboard code
  (app/) are fine for you to write. For stats:
  explain and guide, leave TODO(human) for me.
