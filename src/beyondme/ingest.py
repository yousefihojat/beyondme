"""The inbox: files dropped into ~/BeyondMeData/inbox become searchable documents.

For each file: read it (extract), split the text into pieces, embed them,
store everything, and keep the original under documents/YYYY/MM/. Files that
fail go to inbox/failed/ with a note; exact duplicates go to inbox/duplicates/.
No file is ever deleted.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from beyondme.config import Settings
from beyondme.documents import DocumentStore, NewDocument
from beyondme.extract import SUPPORTED_TYPES, Extractor
from beyondme.llm import ChatModel
from beyondme.text import chunk_text

EMBED_BATCH = 16


@dataclass(frozen=True)
class IngestResult:
    name: str
    status: str  # "added", "duplicate", "failed" or "skipped"
    document_id: int | None = None
    message: str = ""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^\w.\-]+", "_", name, flags=re.UNICODE).strip("._")
    return stem[:80] or "document"


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _move_aside(path: Path, folder: Path) -> Path:
    _private_dir(folder)
    target = folder / path.name
    counter = 1
    while target.exists():
        target = folder / f"{path.stem}-{counter}{path.suffix}"
        counter += 1
    shutil.move(str(path), target)
    return target


class Ingestor:
    def __init__(self, client: ChatModel, store: DocumentStore, settings: Settings) -> None:
        self.client = client
        self.store = store
        self.settings = settings
        self.extractor = Extractor(client, settings)

    @property
    def inbox(self) -> Path:
        return _private_dir(self.settings.inbox_dir)

    def pending(self) -> list[Path]:
        return sorted(p for p in self.inbox.iterdir() if p.is_file() and not p.name.startswith("."))

    def process_inbox(self) -> list[IngestResult]:
        return [self.ingest(path, move=True) for path in self.pending()]

    def ingest(self, path: Path, *, move: bool = False) -> IngestResult:
        """Add one file. With move=True the file is taken out of its folder (the inbox);
        otherwise a copy is stored and the original stays where it is."""
        if path.suffix.lower() not in SUPPORTED_TYPES:
            if move:
                _move_aside(path, self.settings.inbox_dir / "failed")
            return IngestResult(path.name, "skipped", message=f"unsupported type {path.suffix or '(none)'}")

        sha = file_sha256(path)
        existing = self.store.find_by_sha(sha)
        if existing is not None:
            if move:
                _move_aside(path, self.settings.inbox_dir / "duplicates")
            return IngestResult(path.name, "duplicate", existing, "already stored")

        try:
            document_id, note = self._add(path, sha, move=move)
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the inbox
            if move:
                failed = _move_aside(path, self.settings.inbox_dir / "failed")
                failed.with_name(failed.name + ".error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
            return IngestResult(path.name, "failed", message=f"{type(exc).__name__}: {exc}")
        return IngestResult(path.name, "added", document_id, note)

    def _add(self, path: Path, sha: str, *, move: bool) -> tuple[int, str]:
        extracted = self.extractor.extract(path)
        fields = extracted.fields
        same = self.store.find_same_content(fields["doc_type"], fields.get("date_iso"), fields.get("total"))
        note = f"possible duplicate of #{', #'.join(map(str, same))} (same type, date and total)" if same else ""
        header = " ".join(part for part in (
            f"[{fields['doc_type']}]", fields.get("title") or path.stem, fields.get("date") or "") if part)
        chunks = chunk_text(extracted.text, header)
        if fields.get("summary"):
            chunks[0] = chunks[0].replace(header, header + "\n" + fields["summary"], 1)
        embeddings: list[list[float]] = []
        for start in range(0, len(chunks), EMBED_BATCH):
            embeddings += self.client.embed(chunks[start:start + EMBED_BATCH], model=self.settings.embed_model)

        stamp = dt.date.today()
        relative = Path("documents") / f"{stamp:%Y}" / f"{stamp:%m}" / f"{sha[:12]}-{_safe_name(path.name)}"
        destination = self.settings.data_dir / relative
        for folder in (self.settings.documents_dir, destination.parent.parent, destination.parent):
            _private_dir(folder)
        shutil.copy2(path, destination)
        os.chmod(destination, 0o600)
        try:
            document_id = self.store.add(NewDocument(
                sha256=sha, original_name=path.name, stored_path=str(relative), doc_type=fields["doc_type"],
                text=extracted.text, extractor=extracted.extractor, language=fields.get("language"),
                title=fields.get("title") or path.stem, issuer=fields.get("issuer"), holder=fields.get("holder"),
                doc_date=fields.get("date"), doc_date_iso=fields.get("date_iso"),
                expiry_date=fields.get("expiry_date"), expiry_date_iso=fields.get("expiry_date_iso"),
                total=fields.get("total"), currency=fields.get("currency"), summary=fields.get("summary"),
                fields=fields,
            ), chunks, embeddings)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        if move:
            path.unlink()
        return document_id, note

    def remove(self, document_id: int) -> bool:
        """Delete a document from the index and its stored copy."""
        doc = self.store.delete(document_id)
        if doc is None:
            return False
        (self.settings.data_dir / doc.stored_path).unlink(missing_ok=True)
        return True
