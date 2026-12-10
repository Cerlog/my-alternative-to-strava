# Daily refresh (systemd user timer)

Install once:

    mkdir -p ~/.config/systemd/user
    cp deploy/systemd/training-lab-refresh.* ~/.config/systemd/user/
    systemctl --user daemon-reload
    systemctl --user enable --now training-lab-refresh.timer

Check:

    systemctl --user list-timers training-lab-refresh.timer
    journalctl --user -u training-lab-refresh.service -n 50

Run now:   systemctl --user start training-lab-refresh.service
Remove:    systemctl --user disable --now training-lab-refresh.timer

The service assumes the project is at ~/training-lab and uv at ~/.local/bin/uv.
If the Garmin login expires the run exits with code 2; connect again on the Settings page
(or run `uv run python -m training_lab.ingest.garmin_auth`) and the timer carries on.

# Phone access (optional, always on)

`uv run python -m training_lab.serve` serves the dashboard on your Wi-Fi with a password
(set `DASHBOARD_PASSWORD` in `.env`). To keep it running in the background:

    cp deploy/systemd/training-lab-dashboard.service ~/.config/systemd/user/
    systemctl --user daemon-reload
    systemctl --user enable --now training-lab-dashboard.service

Fedora Workstation's default firewall zone already allows ports 1025–65535, so port 8501
needs no firewall change. It's plain HTTP: use it on your home network only.
