#!/bin/sh
# Dashboard in the foreground, daily Garmin sync in the background.
set -e
python -m training_lab.scheduler &
exec streamlit run src/training_lab/app/main.py \
    --server.address=0.0.0.0 --server.port=8501 --server.headless=true \
    --server.runOnSave=false --browser.gatherUsageStats=false
