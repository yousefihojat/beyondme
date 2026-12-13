"""Long-term memory: facts about the user, and an index of past conversations.

- Memories are short facts ("I am vegetarian", "my landlord is Lindenhof GmbH"),
  saved when the user asks or when the model calls the remember tool. Every
  chat can use them. The user can list and delete them.
- Turns are past question/answer pairs, indexed after each answer. The super
  session searches them, so it can answer from other conversations.

Both live in the same SQLite file as documents and history.
"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import sqlite_vec

from beyondme.text import fts_query, normalize_digits

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS memories (
    id              INTEGER PRIMARY KEY,
    text            TEXT NOT NULL,
    conversation_id INTEGER,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id              INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL,
    message_id      INTEGER NOT NULL UNIQUE,
    text            TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_conversation ON turns (conversation_id);
CREATE TABLE IF NOT EXISTS super_excluded (
    conversation_id INTEGER PRIMARY KEY,
    excluded_at     TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(text, memory_id UNINDEXED, tokenize = 'trigram remove_diacritics 1');
CREATE VIRTUAL TABLE IF NOT EXISTS turn_fts USING fts5(text, turn_id UNINDEXED, tokenize = 'trigram remove_diacritics 1');
"""

# A new memory this close to an existing one replaces it instead of being added twice.
SAME_MEMORY_DISTANCE = 0.1


@dataclass(frozen=True)
class Memory:
    id: int
    text: str
    conversation_id: int | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class Turn:
    id: int
    conversation_id: int
    message_id: int
    text: str
    created_at: str


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _pack(vector: Sequence[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


class MemoryStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(db_path.parent, 0o700)
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.enable_load_extension(True)
        sqlite_vec.load(self._db)
        self._db.enable_load_extension(False)
        self._db.executescript(SCHEMA)
        self._db.commit()
        os.chmod(db_path, 0o600)

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _ensure_vectors(self, table: str, dim: int) -> None:
        key = f"{table}_dim"
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            self._db.execute(f"CREATE VIRTUAL TABLE {table} USING vec0("
                             f"item_id INTEGER PRIMARY KEY, embedding float[{dim}] distance_metric=cosine)")
            self._db.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (key, str(dim)))
        elif int(row[0]) != dim:
            raise ValueError(f"{table} uses {row[0]}-dimension vectors, got {dim}; rebuild the index")

    def _has(self, table: str) -> bool:
        return self._db.execute("SELECT 1 FROM meta WHERE key = ?", (f"{table}_dim",)).fetchone() is not None

    def _nearest(self, table: str, vector: Sequence[float], k: int) -> list[tuple[int, float]]:
        if not self._has(table):
            return []
        rows = self._db.execute(f"SELECT item_id, distance FROM {table} WHERE embedding MATCH ? AND k = ?"
                                " ORDER BY distance", (_pack(vector), k))
        return [(int(r[0]), float(r[1])) for r in rows]

    # -- memories ----------------------------------------------------------------

    def remember(self, text: str, vector: Sequence[float], conversation_id: int | None = None) -> tuple[int, bool]:
        """Save a fact. Returns (id, is_new); a near-identical memory is updated instead."""
        text = " ".join(text.split())
        if not text:
            raise ValueError("a memory needs text")
        now = _now()
        with self._db:
            self._ensure_vectors("memory_vec", len(vector))
            nearest = self._nearest("memory_vec", vector, 1)
            if nearest and nearest[0][1] <= SAME_MEMORY_DISTANCE:
                memory_id = nearest[0][0]
                self._db.execute("UPDATE memories SET text = ?, updated_at = ? WHERE id = ?", (text, now, memory_id))
                self._db.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))
                self._db.execute("INSERT INTO memory_fts (text, memory_id) VALUES (?, ?)",
                                 (normalize_digits(text), memory_id))
                self._db.execute("UPDATE memory_vec SET embedding = ? WHERE item_id = ?", (_pack(vector), memory_id))
                return memory_id, False
            memory_id = int(self._db.execute(
                "INSERT INTO memories (text, conversation_id, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (text, conversation_id, now, now)).lastrowid)
            self._db.execute("INSERT INTO memory_fts (text, memory_id) VALUES (?, ?)", (normalize_digits(text), memory_id))
            self._db.execute("INSERT INTO memory_vec (item_id, embedding) VALUES (?, ?)", (memory_id, _pack(vector)))
        return memory_id, True

    def forget(self, memory_id: int) -> bool:
        with self._db:
            cur = self._db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._db.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))
            if self._has("memory_vec"):
                self._db.execute("DELETE FROM memory_vec WHERE item_id = ?", (memory_id,))
        return cur.rowcount > 0

    def memory(self, memory_id: int) -> Memory | None:
        row = self._db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return Memory(**dict(row)) if row else None

    def memories(self) -> list[Memory]:
        return [Memory(**dict(r)) for r in self._db.execute("SELECT * FROM memories ORDER BY id")]

    def search_memories(self, vector: Sequence[float], query: str, k: int) -> list[tuple[Memory, float | None]]:
        """Nearest memories by meaning, plus keyword matches (distance None)."""
        found: dict[int, float | None] = dict(self._nearest("memory_vec", vector, k))
        match = fts_query(query)
        if match:
            for row in self._db.execute("SELECT memory_id FROM memory_fts WHERE memory_fts MATCH ? ORDER BY rank"
                                        " LIMIT ?", (match, k)):
                found.setdefault(int(row[0]), None)
        results = [(m, d) for i, d in found.items() if (m := self.memory(i)) is not None]
        return sorted(results, key=lambda item: 1.0 if item[1] is None else item[1])

    # -- turns (past conversations) ------------------------------------------------

    def add_turn(self, conversation_id: int, message_id: int, text: str, vector: Sequence[float]) -> int:
        with self._db:
            self._ensure_vectors("turn_vec", len(vector))
            turn_id = int(self._db.execute(
                "INSERT INTO turns (conversation_id, message_id, text, created_at) VALUES (?, ?, ?, ?)",
                (conversation_id, message_id, text, _now())).lastrowid)
            self._db.execute("INSERT INTO turn_fts (text, turn_id) VALUES (?, ?)", (normalize_digits(text), turn_id))
            self._db.execute("INSERT INTO turn_vec (item_id, embedding) VALUES (?, ?)", (turn_id, _pack(vector)))
        return turn_id

    def indexed_message_ids(self) -> set[int]:
        return {int(r[0]) for r in self._db.execute("SELECT message_id FROM turns")}

    def turn(self, turn_id: int) -> Turn | None:
        row = self._db.execute("SELECT * FROM turns WHERE id = ?", (turn_id,)).fetchone()
        return Turn(**dict(row)) if row else None

    def search_turns(self, vector: Sequence[float], k: int,
                     exclude_conversation: int | None = None) -> list[tuple[Turn, float]]:
        results = []
        for turn_id, distance in self._nearest("turn_vec", vector, k + 10):
            turn = self.turn(turn_id)
            if turn is not None and turn.conversation_id != exclude_conversation:
                results.append((turn, distance))
        return results[:k]

    def exclude_conversation(self, conversation_id: int) -> None:
        """Remove a conversation from the super session and keep its future answers out too."""
        self.forget_conversation(conversation_id)
        with self._db:
            self._db.execute("INSERT OR IGNORE INTO super_excluded (conversation_id, excluded_at) VALUES (?, ?)",
                             (conversation_id, _now()))

    def include_conversation(self, conversation_id: int) -> bool:
        """Allow a conversation in the super session again (indexed at the next super session)."""
        with self._db:
            cur = self._db.execute("DELETE FROM super_excluded WHERE conversation_id = ?", (conversation_id,))
        return cur.rowcount > 0

    def excluded_conversations(self) -> set[int]:
        return {int(r[0]) for r in self._db.execute("SELECT conversation_id FROM super_excluded")}

    def forget_conversation(self, conversation_id: int) -> None:
        """Drop the index entries of a deleted conversation."""
        with self._db:
            ids = [r[0] for r in self._db.execute("SELECT id FROM turns WHERE conversation_id = ?", (conversation_id,))]
            for turn_id in ids:
                self._db.execute("DELETE FROM turn_fts WHERE turn_id = ?", (turn_id,))
                if self._has("turn_vec"):
                    self._db.execute("DELETE FROM turn_vec WHERE item_id = ?", (turn_id,))
            self._db.execute("DELETE FROM turns WHERE conversation_id = ?", (conversation_id,))
