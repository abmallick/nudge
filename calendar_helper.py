"""Google Calendar integration for Home Chore Sentinel.

Expects a valid ``credentials.json`` (OAuth 2.0 Desktop client) in the
project root.  On first run it will open a browser for consent and cache
the token in ``token.json`` for subsequent headless use.

Uses the Calendar REST API directly via ``requests`` (bypasses httplib2
which has connectivity issues on certain platforms).
"""

import datetime
import json
import logging
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger("sentinel")

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
TOKEN_PATH = Path(__file__).parent / "token.json"
CREDS_PATH = Path(__file__).parent / "credentials.json"

CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"


def _get_credentials() -> Credentials:
    log.info("[calendar] Loading credentials …")
    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
        log.info("[calendar] Loaded token from %s (valid=%s, expired=%s)",
                 TOKEN_PATH, creds.valid, creds.expired)
    else:
        log.info("[calendar] No token.json found – will need fresh auth")

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            log.info("[calendar] Token expired – refreshing …")
            creds.refresh(Request())
            log.info("[calendar] Token refreshed successfully")
        else:
            log.info("[calendar] Running OAuth consent flow …")
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDS_PATH), SCOPES)
            creds = flow.run_local_server(port=0)
            log.info("[calendar] OAuth flow completed")
        TOKEN_PATH.write_text(creds.to_json())
        log.info("[calendar] Token saved to %s", TOKEN_PATH)
    else:
        log.info("[calendar] Credentials valid – no refresh needed")
    return creds


def _get_session() -> requests.Session:
    """Build a requests.Session with retry logic and auth headers."""
    log.info("[calendar] Building HTTP session …")
    creds = _get_credentials()

    session = requests.Session()

    # Retry on transient failures
    retry = Retry(
        total=3,
        backoff_factor=2,
        status_forcelist=[500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    # Set auth header
    session.headers["Authorization"] = f"Bearer {creds.token}"
    session.headers["Content-Type"] = "application/json"

    log.info("[calendar] HTTP session ready (token starts with %s…)", creds.token[:10])
    return session


def add_chore_event(summary: str, description: str = "", days_from_now: int = 0) -> str:
    """Create an all-day calendar event and return its ``htmlLink``.

    Parameters
    ----------
    summary : str
        Event title, e.g. "Do Laundry".
    description : str
        Optional body text.
    days_from_now : int
        How many days in the future to place the event (0 = today).
    """
    log.info("[calendar] add_chore_event called: summary=%r, days_from_now=%d", summary, days_from_now)
    session = _get_session()

    target_date = datetime.date.today() + datetime.timedelta(days=days_from_now)
    event_body = {
        "summary": summary,
        "description": description,
        "start": {"date": target_date.isoformat()},
        "end": {"date": (target_date + datetime.timedelta(days=1)).isoformat()},
    }

    url = f"{CALENDAR_API_BASE}/calendars/primary/events"
    log.info("[calendar] POST %s", url)
    log.info("[calendar] Event body: %s", json.dumps(event_body))

    try:
        resp = session.post(url, json=event_body, timeout=30)
        log.info("[calendar] Response status: %d", resp.status_code)
        if resp.status_code >= 400:
            log.error("[calendar] Response body: %s", resp.text[:500])
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        log.error("[calendar] Request TIMED OUT after 30s")
        raise
    except requests.exceptions.ConnectionError as exc:
        log.error("[calendar] Connection error: %s", exc)
        raise
    except requests.exceptions.HTTPError as exc:
        log.error("[calendar] HTTP error %s: %s", resp.status_code, resp.text[:500])
        raise

    event = resp.json()
    link = event.get("htmlLink", "")
    log.info("[calendar] ✅ Event created successfully: %s", link)
    return link
