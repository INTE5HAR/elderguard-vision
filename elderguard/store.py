"""SQLite storage for incidents, the event log and the alert outbox.

An incident change and the messages it causes are written in one transaction, so a crash
cannot leave an open incident whose alert was forgotten.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .incident import Event, Incident, Status

_SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY, opened_at REAL NOT NULL, status TEXT NOT NULL, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, t REAL NOT NULL, kind TEXT NOT NULL,
    detail TEXT NOT NULL, incident_id TEXT
);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY, incident_id TEXT, kind TEXT NOT NULL, contact TEXT NOT NULL,
    text TEXT NOT NULL, buttons TEXT NOT NULL, created_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
    next_try REAL NOT NULL, last_error TEXT
);
CREATE INDEX IF NOT EXISTS outbox_pending ON outbox (status, next_try);
"""

_INCIDENT_FIELDS = {f.name for f in fields(Incident)}


@dataclass(frozen=True, slots=True)
class Message:
    id: int
    incident_id: str | None
    kind: str
    contact: str
    text: str
    buttons: tuple[str, ...]
    created_at: float
    status: str
    attempts: int
    last_error: str | None


class Store:
    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _query(self, sql: str, *args: object) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _run(self, sql: str, *args: object) -> None:
        with self._lock:
            self._db.execute(sql, args)

    # Incidents and events

    def save_incident(self, inc: Incident) -> None:
        self._run(
            "INSERT INTO incidents VALUES (?, ?, ?, ?) "
            "ON CONFLICT (id) DO UPDATE SET status = excluded.status, body = excluded.body",
            inc.id,
            inc.opened_at,
            inc.status.value,
            json.dumps(asdict(inc)),
        )

    def load_open_incident(self) -> Incident | None:
        rows = self._query(
            "SELECT body FROM incidents WHERE status != 'closed' ORDER BY opened_at DESC LIMIT 1"
        )
        return _incident(rows[0]) if rows else None

    def incidents(self) -> list[Incident]:
        rows = self._query("SELECT body FROM incidents ORDER BY opened_at DESC")
        return [_incident(r) for r in rows]

    def add_event(self, event: Event) -> None:
        self._run(
            "INSERT INTO events (t, kind, detail, incident_id) VALUES (?, ?, ?, ?)",
            event.t,
            event.kind,
            event.detail,
            event.incident_id,
        )

    def events(self, limit: int = 50) -> list[Event]:
        rows = self._query(
            "SELECT t, kind, detail, incident_id FROM events ORDER BY id DESC LIMIT ?", limit
        )
        return [Event(r["t"], r["kind"], r["detail"], r["incident_id"]) for r in rows]

    # Outbox

    def enqueue(
        self,
        now: float,
        kind: str,
        contact: str,
        text: str,
        buttons: tuple[str, ...] = (),
        incident_id: str | None = None,
    ) -> None:
        self._run(
            "INSERT INTO outbox (incident_id, kind, contact, text, buttons, created_at, next_try) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            incident_id,
            kind,
            contact,
            text,
            json.dumps(buttons),
            now,
            now,
        )

    def drop_pending(self, incident_id: str) -> None:
        """Unsent messages about this incident are out of date; newer ones replace them."""
        self._run(
            "UPDATE outbox SET status = 'dropped' WHERE incident_id = ? AND status = 'pending'",
            incident_id,
        )

    def drop_old_camera_messages(self) -> None:
        """After a restart, last week's camera warning is no longer news."""
        self._run(
            "UPDATE outbox SET status = 'dropped' WHERE incident_id IS NULL AND status = 'pending'"
        )

    def due_messages(self, now: float) -> list[Message]:
        rows = self._query(
            "SELECT * FROM outbox WHERE status = 'pending' AND next_try <= ? ORDER BY id", now
        )
        return [_message(r) for r in rows]

    def is_pending(self, message_id: int) -> bool:
        rows = self._query("SELECT status FROM outbox WHERE id = ?", message_id)
        return bool(rows) and rows[0]["status"] == "pending"

    def mark_sent(self, message_id: int) -> None:
        self._run(
            "UPDATE outbox SET status = 'sent', attempts = attempts + 1, last_error = NULL "
            "WHERE id = ?",
            message_id,
        )

    def mark_retry(self, message_id: int, next_try: float, error: str) -> None:
        self._run(
            "UPDATE outbox SET attempts = attempts + 1, next_try = ?, last_error = ? WHERE id = ?",
            next_try,
            error,
            message_id,
        )

    def messages(self, limit: int = 20) -> list[Message]:
        rows = self._query("SELECT * FROM outbox ORDER BY id DESC LIMIT ?", limit)
        return [_message(r) for r in rows]


def _incident(row: sqlite3.Row) -> Incident:
    body = {k: v for k, v in json.loads(row["body"]).items() if k in _INCIDENT_FIELDS}
    body["status"] = Status(body["status"])
    return Incident(**body)


def _message(row: sqlite3.Row) -> Message:
    return Message(
        id=row["id"],
        incident_id=row["incident_id"],
        kind=row["kind"],
        contact=row["contact"],
        text=row["text"],
        buttons=tuple(json.loads(row["buttons"])),
        created_at=row["created_at"],
        status=row["status"],
        attempts=row["attempts"],
        last_error=row["last_error"],
    )
