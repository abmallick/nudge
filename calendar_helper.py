"""Google Calendar integration for Home Chore Sentinel.

Expects a valid ``credentials.json`` (OAuth 2.0 Desktop client) in the
project root.  On first run it will open a browser for consent and cache
the token in ``token.json`` for subsequent headless use.
"""

import datetime
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
TOKEN_PATH = Path(__file__).parent / "token.json"
CREDS_PATH = Path(__file__).parent / "credentials.json"


def _get_credentials() -> Credentials:
    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDS_PATH), SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_PATH.write_text(creds.to_json())
    return creds


def _get_service():
    return build("calendar", "v3", credentials=_get_credentials())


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
    service = _get_service()
    target_date = datetime.date.today() + datetime.timedelta(days=days_from_now)
    event_body = {
        "summary": summary,
        "description": description,
        "start": {"date": target_date.isoformat()},
        "end": {"date": (target_date + datetime.timedelta(days=1)).isoformat()},
    }
    event = (
        service.events()
        .insert(calendarId="primary", body=event_body)
        .execute()
    )
    return event.get("htmlLink", "")
