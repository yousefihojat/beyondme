"""Documents, their text pieces (chunks), a keyword index and a vector index.

Everything lives in the same SQLite file as the conversation history
(see docs/adr/0002-documents-and-search.md).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sqlite_vec

from beyondme.text import fts_query, normalize_digits

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id              INTEGER PRIMARY KEY,
    sha256          TEXT NOT NULL UNIQUE,
    original_name   TEXT NOT NULL,
    stored_path     TEXT NOT NULL,
    doc_type        TEXT NOT NULL,
    language        TEXT,
    title           TEXT NOT NULL DEFAULT '',
    issuer          TEXT,
    holder          TEXT,
    doc_date        TEXT,
    doc_date_iso    TEXT,
    expiry_date     TEXT,
    expiry_date_iso TEXT,
    total           REAL,
    currency        TEXT,
    summary         TEXT,
    fields_json     TEXT NOT NULL DEFAULT '{}',
    text            TEXT NOT NULL,
    extractor       TEXT NOT NULL,
    added_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_type ON documents (doc_type, doc_date_iso);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    seq         INTEGER NOT NULL,
    text        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks (document_id, seq);
-- trigram: matches parts of words, so 'Ausweis' finds 'Personalausweis' (German compounds).
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(text, chunk_id UNINDEXED, tokenize = 'trigram remove_diacritics 1');
"""


@dataclass
class NewDocument:
    sha256: str
    original_name: str
    stored_path: str  # relative to the data folder
    doc_type: str
    text: str
    extractor: str
    language: str | None = None
    title: str = ""
    issuer: str | None = None
    holder: str | None = None
    doc_date: str | None = None
    doc_date_iso: str | None = None
    expiry_date: str | None = None
    expiry_date_iso: str | None = None
    total: float | None = None
    currency: str | None = None
    summary: str | None = None
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Document:
    id: int
    sha256: str
    original_name: str
    stored_path: str
    doc_type: str
    language: str | None
    title: str
    issuer: str | None
    holder: str | None
    doc_date: str | None
    doc_date_iso: str | None
    expiry_date: str | None
    expiry_date_iso: str | None
    total: float | None
    currency: str | None
    summary: str | None
    fields: dict[str, Any]
    text: str
    extractor: str
    added_at: str


@dataclass(frozen=True)
class ChunkInfo:
    id: int
    document_id: int
    seq: int
    text: str


class SearchIndexUnavailable(RuntimeError):
    """This Python cannot load the SQLite vector extension."""


def load_sqlite_vec(connection: sqlite3.Connection) -> None:
    """Load sqlite-vec, with a clear message for Python builds that forbid SQLite extensions
    (for example the python.org installers for macOS)."""
    if not hasattr(connection, "enable_load_extension"):
        raise SearchIndexUnavailable(
            "This Python cannot load SQLite extensions, which the search index needs. "
            "Use uv's own Python: 'uv python install 3.13' and then 'uv sync' in the project folder "
            "(the project already asks uv for its own Python builds).")
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.enable_load_extension(False)


def _pack(vector: Sequence[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


class DocumentStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(db_path.parent, 0o700)
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        load_sqlite_vec(self._db)
        self._db.executescript(SCHEMA)
        self._db.commit()
        os.chmod(db_path, 0o600)

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> DocumentStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- vector table ------------------------------------------------------------

    def _embed_dim(self) -> int | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = 'embed_dim'").fetchone()
        return int(row[0]) if row else None

    def _ensure_vector_table(self, dim: int) -> None:
        current = self._embed_dim()
        if current is None:
            self._db.execute(f"CREATE VIRTUAL TABLE chunk_vec USING vec0("
                             f"chunk_id INTEGER PRIMARY KEY, embedding float[{dim}] distance_metric=cosine)")
            self._db.execute("INSERT INTO meta (key, value) VALUES ('embed_dim', ?)", (str(dim),))
        elif current != dim:
            raise ValueError(f"the index uses {current}-dimension vectors, but got {dim}; "
                             "the embedding model was changed - rebuild the index")

    # -- writing -----------------------------------------------------------------

    def find_by_sha(self, sha256: str) -> int | None:
        row = self._db.execute("SELECT id FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return int(row[0]) if row else None

    def find_same_content(self, doc_type: str, date_iso: str | None, total: float | None) -> list[int]:
        """Documents that look like the same paper in another file (same type, date and total)."""
        if date_iso is None or total is None:
            return []
        rows = self._db.execute("SELECT id FROM documents WHERE doc_type = ? AND doc_date_iso = ?"
                                " AND abs(total - ?) < 0.005 ORDER BY id", (doc_type, date_iso, total))
        return [int(r[0]) for r in rows]

    def add(self, doc: NewDocument, chunks: Sequence[str], embeddings: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(embeddings) or not chunks:
            raise ValueError("every chunk needs exactly one embedding, and a document needs a chunk")
        now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        with self._db:
            self._ensure_vector_table(len(embeddings[0]))
            cur = self._db.execute(
                "INSERT INTO documents (sha256, original_name, stored_path, doc_type, language, title, issuer,"
                " holder, doc_date, doc_date_iso, expiry_date, expiry_date_iso, total, currency, summary,"
                " fields_json, text, extractor, added_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (doc.sha256, doc.original_name, doc.stored_path, doc.doc_type, doc.language, doc.title,
                 doc.issuer, doc.holder, doc.doc_date, doc.doc_date_iso, doc.expiry_date, doc.expiry_date_iso,
                 doc.total, doc.currency, doc.summary, json.dumps(doc.fields, ensure_ascii=False), doc.text,
                 doc.extractor, now),
            )
            document_id = int(cur.lastrowid)
            for seq, (text, vector) in enumerate(zip(chunks, embeddings)):
                chunk_id = int(self._db.execute(
                    "INSERT INTO chunks (document_id, seq, text) VALUES (?, ?, ?)", (document_id, seq, text)
                ).lastrowid)
                self._db.execute("INSERT INTO chunk_fts (text, chunk_id) VALUES (?, ?)",
                                 (normalize_digits(text), chunk_id))
                self._db.execute("INSERT INTO chunk_vec (chunk_id, embedding) VALUES (?, ?)",
                                 (chunk_id, _pack(vector)))
        return document_id

    def delete(self, document_id: int) -> Document | None:
        doc = self.get(document_id)
        if doc is None:
            return None
        with self._db:
            ids = [r[0] for r in self._db.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,))]
            for chunk_id in ids:
                self._db.execute("DELETE FROM chunk_fts WHERE chunk_id = ?", (chunk_id,))
                if self._embed_dim() is not None:
                    self._db.execute("DELETE FROM chunk_vec WHERE chunk_id = ?", (chunk_id,))
            self._db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return doc

    # -- reading -----------------------------------------------------------------

    @staticmethod
    def _to_document(row: sqlite3.Row) -> Document:
        data = dict(row)
        data["fields"] = json.loads(data.pop("fields_json") or "{}")
        return Document(**data)

    def get(self, document_id: int) -> Document | None:
        row = self._db.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return self._to_document(row) if row else None

    def list(self, limit: int = 50, doc_type: str | None = None) -> list[Document]:
        if doc_type:
            rows = self._db.execute("SELECT * FROM documents WHERE doc_type = ? ORDER BY id DESC LIMIT ?",
                                    (doc_type, limit))
        else:
            rows = self._db.execute("SELECT * FROM documents ORDER BY id DESC LIMIT ?", (limit,))
        return [self._to_document(r) for r in rows]

    def count(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def chunk(self, chunk_id: int) -> ChunkInfo | None:
        row = self._db.execute("SELECT id, document_id, seq, text FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        return ChunkInfo(**dict(row)) if row else None

    def spending(self, start: str, end: str, text: str | None = None) -> list[sqlite3.Row]:
        """Receipts and invoices with a total, dated between start and end (ISO dates, inclusive)."""
        sql = ("SELECT id, doc_date_iso, title, issuer, total, currency FROM documents"
               " WHERE doc_type IN ('receipt', 'invoice') AND total IS NOT NULL"
               " AND doc_date_iso BETWEEN ? AND ?")
        params: list[object] = [start, end]
        if text:
            sql += " AND (title LIKE ? OR issuer LIKE ? OR text LIKE ?)"
            params += [f"%{text}%"] * 3
        return list(self._db.execute(sql + " ORDER BY doc_date_iso, id", params))

    def with_expiry(self) -> list[sqlite3.Row]:
        return list(self._db.execute(
            "SELECT id, doc_type, title, holder, expiry_date, expiry_date_iso FROM documents"
            " WHERE expiry_date_iso IS NOT NULL ORDER BY expiry_date_iso"))

    def vector_search(self, embedding: Sequence[float], k: int) -> list[tuple[int, float]]:
        """(chunk_id, cosine distance), nearest first."""
        if self._embed_dim() is None:
            return []
        rows = self._db.execute("SELECT chunk_id, distance FROM chunk_vec WHERE embedding MATCH ? AND k = ?"
                                " ORDER BY distance", (_pack(embedding), k))
        return [(int(r[0]), float(r[1])) for r in rows]

    def keyword_search(self, query: str, k: int) -> list[int]:
        """chunk ids, best keyword match first."""
        match = fts_query(query)
        if not match:
            return []
        rows = self._db.execute("SELECT chunk_id FROM chunk_fts WHERE chunk_fts MATCH ? ORDER BY rank LIMIT ?",
                                (match, k))
        return [int(r[0]) for r in rows]
