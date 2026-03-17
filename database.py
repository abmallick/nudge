"""SQLite state persistence for Home Chore Sentinel.

Schema
------
state(
    item_name     TEXT PRIMARY KEY,   -- e.g. "laundry", "bedsheet"
    first_detected_at  REAL,          -- epoch when the item was first seen
    last_seen_at       REAL,          -- epoch of the most recent sighting
    notified_flag      INTEGER DEFAULT 0  -- 1 once a calendar event has been created
)
"""

import sqlite3
import time
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(__file__).parent / "sentinel.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def get_db():
    conn = _connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS state (
                item_name        TEXT PRIMARY KEY,
                first_detected_at REAL,
                last_seen_at      REAL,
                notified_flag     INTEGER DEFAULT 0,
                description       TEXT DEFAULT ''
            )
            """
        )


def upsert_detection(item_name: str, description: str = "") -> None:
    """Mark *item_name* as detected right now.

    First call  → inserts with first_detected_at = last_seen_at = now.
    Later calls → only updates last_seen_at, preserving the original
                  first_detected_at so the duration calculation stays correct.
    """
    now = time.time()
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO state (item_name, first_detected_at, last_seen_at, notified_flag, description)
            VALUES (?, ?, ?, 0, ?)
            ON CONFLICT(item_name) DO UPDATE SET last_seen_at = excluded.last_seen_at
            """,
            (item_name, now, now, description),
        )


def get_state(item_name: str) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM state WHERE item_name = ?", (item_name,)
        ).fetchone()
    return dict(row) if row else None


def get_description(item_name: str) -> str | None:
    """Return the stored description for *item_name*, or None if untracked."""
    state = get_state(item_name)
    if state is None:
        return None
    return state.get("description", "")


def mark_notified(item_name: str) -> None:
    with get_db() as conn:
        conn.execute(
            "UPDATE state SET notified_flag = 1 WHERE item_name = ?",
            (item_name,),
        )


def reset_item(item_name: str) -> None:
    """Clear tracking for an item (e.g. bedsheet was changed)."""
    with get_db() as conn:
        conn.execute("DELETE FROM state WHERE item_name = ?", (item_name,))


def duration_hours(item_name: str) -> float:
    """Hours between first_detected_at and now, or 0 if untracked."""
    state = get_state(item_name)
    if state is None:
        return 0.0
    return (time.time() - state["first_detected_at"]) / 3600
