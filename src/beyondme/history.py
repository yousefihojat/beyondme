"""Conversation history, stored in SQLite inside the private data folder."""

from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          INTEGER PRIMARY KEY,
    title       TEXT    NOT NULL DEFAULT '',
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT    NOT NULL CHECK (role IN ('system', 'user', 'assistant')),
    content         TEXT    NOT NULL,
    model           TEXT,
    created_at      TEXT    NOT NULL,
    eval_count      INTEGER,
    duration_ms     INTEGER,
    sources_json    TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages (conversation_id, id);
"""

TITLE_LENGTH = 60


@dataclass(frozen=True)
class StoredMessage:
    id: int
    role: str
    content: str
    model: str | None
    created_at: str
    sources: tuple[int, ...] = ()


@dataclass(frozen=True)
class ConversationInfo:
    id: int
    title: str
    updated_at: str
    message_count: int


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


class HistoryStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(db_path.parent, 0o700)  # personal data: owner only
        self.db_path = db_path
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        self._migrate()
        self._db.commit()
        os.chmod(db_path, 0o600)

    def _migrate(self) -> None:
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(messages)")}
        if "sources_json" not in columns:  # databases created before Phase 3
            self._db.execute("ALTER TABLE messages ADD COLUMN sources_json TEXT")

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> HistoryStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def new_conversation(self, title: str = "") -> int:
        now = _now()
        cur = self._db.execute(
            "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)", (title, now, now)
        )
        self._db.commit()
        return int(cur.lastrowid)

    def add_message(self, conversation_id: int, role: str, content: str, *, model: str | None = None,
                    eval_count: int | None = None, duration_ms: int | None = None,
                    sources: list[int] | None = None) -> int:
        now = _now()
        with self._db:
            cur = self._db.execute(
                "INSERT INTO messages (conversation_id, role, content, model, created_at, eval_count, duration_ms,"
                " sources_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (conversation_id, role, content, model, now, eval_count, duration_ms,
                 json.dumps(sources) if sources else None),
            )
            self._db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            if role == "user":
                title = " ".join(content.split())[:TITLE_LENGTH]
                self._db.execute("UPDATE conversations SET title = ? WHERE id = ? AND title = ''",
                                 (title, conversation_id))
        return int(cur.lastrowid)

    def messages(self, conversation_id: int) -> list[StoredMessage]:
        rows = self._db.execute(
            "SELECT id, role, content, model, created_at, sources_json FROM messages"
            " WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        )
        return [StoredMessage(r["id"], r["role"], r["content"], r["model"], r["created_at"],
                              tuple(json.loads(r["sources_json"])) if r["sources_json"] else ()) for r in rows]

    def conversations(self, limit: int = 20) -> list[ConversationInfo]:
        rows = self._db.execute(
            "SELECT c.id, c.title, c.updated_at, COUNT(m.id) AS message_count FROM conversations c"
            " LEFT JOIN messages m ON m.conversation_id = c.id"
            " GROUP BY c.id ORDER BY c.updated_at DESC, c.id DESC LIMIT ?",
            (limit,),
        )
        return [ConversationInfo(**dict(r)) for r in rows]

    def exists(self, conversation_id: int) -> bool:
        return self._db.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone() is not None

    def latest_conversation_id(self) -> int | None:
        found = self.conversations(limit=1)
        return found[0].id if found else None

    def delete_conversation(self, conversation_id: int) -> bool:
        with self._db:
            cur = self._db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return cur.rowcount > 0
