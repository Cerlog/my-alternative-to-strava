"""Serve the dashboard on your home network so you can open it on your phone.

Usage:  uv run python -m training_lab.serve [--port 8501]

Requires DASHBOARD_PASSWORD in .env (8+ characters): every browser session must
enter it. Prints the address to open on the phone (same Wi-Fi). Plain HTTP:
fine at home, don't do this on public Wi-Fi. For access away from home, a
private VPN such as Tailscale is the safe option (not set up here).
"""

import argparse
import os
import socket
import sys

from training_lab.config import PROJECT_ROOT  # also loads .env

APP = PROJECT_ROOT / "src" / "training_lab" / "app" / "main.py"


def lan_ip() -> str:
    """The address other devices on the Wi-Fi reach this machine at (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))  # TEST-NET address: just selects the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8501)
    args = p.parse_args()
    password = os.getenv("DASHBOARD_PASSWORD", "")
    if len(password) < 8:
        sys.exit("Set DASHBOARD_PASSWORD (8+ characters) in .env first, e.g.\n"
                 "  echo 'DASHBOARD_PASSWORD=choose-something-long' >> .env")
    url = f"http://{lan_ip()}:{args.port}"
    print(f"Dashboard on your network: {url}\nOpen it on your phone (same Wi-Fi) and enter the password. Ctrl+C to stop.",
          flush=True)
    env = {**os.environ, "TRAINING_LAB_LAN": "1"}
    os.execvpe(sys.executable, [sys.executable, "-m", "streamlit", "run", str(APP),
                                "--server.address", "0.0.0.0", "--server.port", str(args.port),
                                "--server.headless", "true", "--browser.gatherUsageStats", "false"], env)


if __name__ == "__main__":
    main()
