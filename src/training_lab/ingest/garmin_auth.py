"""Garmin Connect login with cached tokens.

First run: the Settings page in the app (start_login / finish_login below), or in a terminal:
    uv run python -m training_lab.ingest.garmin_auth
That asks for the password (and MFA code if enabled) once. garminconnect
writes the tokens to TOKEN_DIR (dir 0700, file 0600). Later runs reuse them.
The password is never stored.
"""

import getpass
import os
from pathlib import Path

from garminconnect import Garmin, GarminConnectAuthenticationError

from training_lab.config import TOKEN_DIR


def get_client(token_dir: Path = TOKEN_DIR, interactive: bool = True) -> Garmin:
    """Return a logged-in Garmin client, reusing cached tokens when possible."""
    try:
        client = Garmin()
        client.login(str(token_dir))
        return client
    except GarminConnectAuthenticationError:
        if not interactive:
            raise

    email = os.getenv("GARMIN_EMAIL") or input("Garmin email: ")
    password = getpass.getpass("Garmin password: ")
    client = Garmin(email, password, prompt_mfa=lambda: input("MFA code: "))
    client.login(str(token_dir))  # also saves fresh tokens to token_dir
    return client


def is_connected(token_dir: Path = TOKEN_DIR) -> bool:
    """True when saved tokens exist (they may still have expired; a sync tells for sure)."""
    from garminconnect.client import token_file_path

    try:
        return token_file_path(str(token_dir)).exists()
    except ValueError:
        return False


def start_login(email: str, password: str, token_dir: Path = TOKEN_DIR) -> dict | None:
    """Log in from the app without a terminal prompt.

    Returns None when done (tokens saved), or the pending state when Garmin asks for an MFA code:
    pass it to finish_login() with the code. The state holds session cookies: keep it only in memory.
    Raises GarminConnectAuthenticationError on a wrong email or password.
    """
    client = Garmin(email.strip(), password, return_on_mfa=True)
    status, state = client.login()
    if status == "needs_mfa":
        return state
    client.client.dump(str(token_dir))
    return None


def finish_login(state: dict, code: str, token_dir: Path = TOKEN_DIR) -> None:
    client = Garmin()
    client.resume_login(state, code.strip())
    client.client.dump(str(token_dir))


def disconnect(token_dir: Path = TOKEN_DIR) -> None:
    """Forget the saved tokens (downloaded data stays)."""
    from garminconnect.client import token_file_path

    token_file_path(str(token_dir)).unlink(missing_ok=True)


if __name__ == "__main__":
    c = get_client()
    print(f"Logged in as {c.get_full_name()}; tokens in {TOKEN_DIR}")
