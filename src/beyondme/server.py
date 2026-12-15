"""The local web app: a small HTTP API plus a single-page interface.

Security model (the server can read ID cards and contracts):
- Listens on 127.0.0.1 unless LAN mode is switched on explicitly.
- Every request needs the pairing token (cookie set by /api/pair, or a Bearer header).
  The cookie is HttpOnly and SameSite=Strict, so other websites cannot use it.
- Requests with an unexpected Host header are refused (protects against DNS rebinding).
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import secrets
import shutil
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from beyondme import __version__
from beyondme.assistant import make_session, tool_summary
from beyondme.config import Settings
from beyondme.documents import Document, DocumentStore
from beyondme.history import HistoryStore
from beyondme.ingest import Ingestor
from beyondme.llm import ChatModel, LLMError
from beyondme.memory import MemoryStore
from beyondme.rag import cited_chats, cited_ids
from beyondme.search import search
from beyondme.voice import Transcriber, VoiceUnavailable

STATIC = Path(__file__).parent / "web"
COOKIE = "beyondme_token"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_AUDIO_BYTES = 25 * 1024 * 1024


def load_or_create_token(settings: Settings, renew: bool = False) -> str:
    """The pairing token, kept in the private data folder so a paired phone stays paired."""
    path = settings.data_dir / "server_token"
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(settings.data_dir, 0o700)
    if path.exists() and not renew:
        return path.read_text().strip()
    token = secrets.token_urlsafe(32)
    path.write_text(token)
    os.chmod(path, 0o600)
    return token


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    conversation_id: int | None = None
    think: bool = False
    super: bool = False
    documents: bool = True


class PairRequest(BaseModel):
    token: str


class MemoryRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2_000)


def _document_json(doc: Document) -> dict[str, Any]:
    return {"id": doc.id, "type": doc.doc_type, "title": doc.title, "date": doc.doc_date, "date_iso": doc.doc_date_iso,
            "expiry": doc.expiry_date_iso, "total": doc.total, "currency": doc.currency, "issuer": doc.issuer,
            "holder": doc.holder, "summary": doc.summary, "name": doc.original_name, "added": doc.added_at}


def create_app(settings: Settings, client_factory: Callable[[Settings], ChatModel], token: str,
               allowed_hosts: set[str] | None = None, secure_cookie: bool = False,
               transcriber: Transcriber | None = None) -> FastAPI:
    app = FastAPI(title="BeyondMe", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    client = client_factory(settings)
    transcriber = transcriber or Transcriber(settings)
    hosts = {"127.0.0.1", "localhost", "::1"} | (allowed_hosts or set())

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.hostname not in hosts:
            return JSONResponse({"error": "unknown host"}, status_code=400)
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"  # re-check after updates; unchanged files get a 304
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'")
        return response

    def authorized(request: Request) -> None:
        given = request.cookies.get(COOKIE) or ""
        header = request.headers.get("authorization", "")
        if header.lower().startswith("bearer "):
            given = header[7:]
        if not given or not hmac.compare_digest(given, token):
            raise HTTPException(status_code=401, detail="not paired - open the link printed by 'beyondme serve'")

    @contextlib.contextmanager
    def stores() -> Iterator[tuple[HistoryStore, DocumentStore, MemoryStore]]:
        with HistoryStore(settings.db_path) as history, DocumentStore(settings.db_path) as documents, \
                MemoryStore(settings.db_path) as memory:
            yield history, documents, memory

    auth = [Depends(authorized)]

    @app.post("/api/pair")
    def pair(body: PairRequest) -> JSONResponse:
        if not hmac.compare_digest(body.token, token):
            raise HTTPException(status_code=401, detail="wrong pairing token")
        response = JSONResponse({"paired": True})
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict", secure=secure_cookie,
                            max_age=60 * 60 * 24 * 365)
        return response

    @app.get("/api/status", dependencies=auth)
    def status() -> dict[str, Any]:
        with stores() as (history, documents, memory):
            return {"version": __version__, "model": settings.model, "documents": documents.count(),
                    "memories": len(memory.memories()), "conversations": len(history.conversations(10_000)),
                    "voice": transcriber.problem() is None}

    @app.post("/api/chat", dependencies=auth)
    def chat(body: ChatRequest) -> StreamingResponse:
        def events() -> Iterator[str]:
            def send(kind: str, **data: Any) -> str:
                return "data: " + json.dumps({"type": kind, **data}, ensure_ascii=False) + "\n\n"

            with stores() as (history, documents, memory):
                if body.conversation_id is not None and not history.exists(body.conversation_id):
                    yield send("error", message=f"no conversation {body.conversation_id}")
                    return
                conversation_id = body.conversation_id or history.new_conversation()
                session = make_session(settings, client, history, documents, memory,
                                       conversation_id=conversation_id, use_documents=body.documents,
                                       super_mode=body.super, think=body.think)
                answer: list[str] = []
                try:
                    stream = session.ask(body.message)
                    yield send("start", conversation_id=session.conversation_id, model=session.model)
                    for chunk in stream:
                        if chunk.tool_name:
                            yield send("tool", name=chunk.tool_name, summary=tool_summary(chunk.tool_name,
                                                                                          chunk.tool_result))
                        elif chunk.thinking and not answer:
                            yield send("thinking")
                        if chunk.content:
                            answer.append(chunk.content)
                            yield send("token", text=chunk.content)
                        if chunk.done and chunk.stats:
                            yield send("stats", tokens=chunk.stats.get("eval_count"))
                except LLMError as exc:
                    yield send("error", message=str(exc))
                    return
                text = "".join(answer)
                docs = []
                for doc_id in cited_ids(text):
                    doc = documents.get(doc_id)
                    if doc is not None:
                        docs.append({"id": doc.id, "title": doc.title})
                chats = {t.conversation_id for t, _ in session.last_chats}
                yield send("done", documents=docs,
                           chats=[{"id": c, "exists": history.exists(c)} for c in cited_chats(text) if c in chats],
                           unsaved_claim=session.unsaved_claim, retrieval_error=session.retrieval_error)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/api/conversations", dependencies=auth)
    def conversations() -> list[dict[str, Any]]:
        with stores() as (history, _, memory):
            hidden = memory.excluded_conversations()
            return [{"id": c.id, "title": c.title, "updated": c.updated_at, "messages": c.message_count,
                     "hidden_from_super": c.id in hidden} for c in history.conversations(200)]

    @app.get("/api/conversations/{conversation_id}", dependencies=auth)
    def conversation(conversation_id: int) -> list[dict[str, Any]]:
        with stores() as (history, _, _):
            if not history.exists(conversation_id):
                raise HTTPException(status_code=404, detail="no such conversation")
            return [{"role": m.role, "content": m.content, "created": m.created_at, "sources": list(m.sources)}
                    for m in history.messages(conversation_id)]

    @app.delete("/api/conversations/{conversation_id}", dependencies=auth)
    def delete_conversation(conversation_id: int, keep_knowledge: bool | None = None) -> dict[str, Any]:
        keep = settings.delete_keeps_knowledge if keep_knowledge is None else keep_knowledge
        with stores() as (history, _, memory):
            if not history.delete_conversation(conversation_id):
                raise HTTPException(status_code=404, detail="no such conversation")
            if not keep:
                memory.forget_conversation(conversation_id)
        return {"deleted": conversation_id, "kept_knowledge": keep}

    @app.post("/api/conversations/{conversation_id}/super", dependencies=auth)
    def set_super(conversation_id: int, include: bool) -> dict[str, Any]:
        with stores() as (_, _, memory):
            if include:
                memory.include_conversation(conversation_id)
            else:
                memory.exclude_conversation(conversation_id)
        return {"conversation_id": conversation_id, "in_super_session": include}

    @app.get("/api/documents", dependencies=auth)
    def list_documents(type: str | None = None) -> list[dict[str, Any]]:
        with stores() as (_, documents, _):
            return [_document_json(d) for d in documents.list(500, type)]

    @app.get("/api/documents/{document_id}", dependencies=auth)
    def get_document(document_id: int) -> dict[str, Any]:
        with stores() as (_, documents, _):
            doc = documents.get(document_id)
            if doc is None:
                raise HTTPException(status_code=404, detail="no such document")
            return {**_document_json(doc), "text": doc.text}

    @app.get("/api/documents/{document_id}/file", dependencies=auth)
    def document_file(document_id: int) -> FileResponse:
        with stores() as (_, documents, _):
            doc = documents.get(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="no such document")
        path = (settings.data_dir / doc.stored_path).resolve()
        if not path.is_relative_to(settings.data_dir.resolve()) or not path.exists():
            raise HTTPException(status_code=404, detail="file missing")
        return FileResponse(path, filename=doc.original_name, content_disposition_type="inline")

    @app.delete("/api/documents/{document_id}", dependencies=auth)
    def delete_document(document_id: int) -> dict[str, Any]:
        with stores() as (_, documents, _):
            if not Ingestor(client, documents, settings).remove(document_id):
                raise HTTPException(status_code=404, detail="no such document")
        return {"deleted": document_id}

    @app.post("/api/documents", dependencies=auth)
    def upload(files: list[UploadFile] = File(...)) -> list[dict[str, Any]]:
        results = []
        upload_dir = settings.data_dir / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(upload_dir, 0o700)
        with stores() as (_, documents, _):
            ingestor = Ingestor(client, documents, settings)
            for item in files:
                name = Path(item.filename or "upload").name
                with tempfile.TemporaryDirectory(dir=upload_dir) as tmp:
                    target = Path(tmp) / name
                    with target.open("wb") as out:
                        size = 0
                        while block := item.file.read(1 << 20):
                            size += len(block)
                            if size > MAX_UPLOAD_BYTES:
                                raise HTTPException(status_code=413, detail=f"{name} is larger than 50 MB")
                            out.write(block)
                    result = ingestor.ingest(target)
                doc = documents.get(result.document_id) if result.document_id else None
                results.append({"name": name, "status": result.status, "message": result.message,
                                "document": _document_json(doc) if doc else None})
        return results

    @app.post("/api/transcribe", dependencies=auth)
    def transcribe(audio: UploadFile = File(...)) -> dict[str, Any]:
        """Speech to text on this computer; the recording is deleted right after."""
        problem = transcriber.problem()
        if problem:
            raise HTTPException(status_code=503, detail=f"voice input is not set up: {problem}")
        upload_dir = settings.data_dir / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(upload_dir, 0o700)
        suffix = Path(audio.filename or "audio.wav").suffix.lower()[:8] or ".wav"
        with tempfile.TemporaryDirectory(dir=upload_dir) as tmp:
            target = Path(tmp) / f"recording{suffix}"
            size = 0
            with target.open("wb") as out:
                while block := audio.file.read(1 << 20):
                    size += len(block)
                    if size > MAX_AUDIO_BYTES:
                        raise HTTPException(status_code=413, detail="the recording is larger than 25 MB")
                    out.write(block)
            try:
                result = transcriber.transcribe(target)
            except VoiceUnavailable as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"text": result.text, "language": result.language}

    @app.get("/api/search", dependencies=auth)
    def search_documents(q: str, k: int = 8) -> list[dict[str, Any]]:
        with stores() as (_, documents, _):
            try:
                hits = search(documents, client, settings, q, k=min(k, 20))
            except LLMError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            return [{"id": h.document_id, "title": h.title, "type": h.doc_type, "date": h.doc_date,
                     "snippet": h.snippet} for h in hits]

    @app.get("/api/memories", dependencies=auth)
    def memories() -> list[dict[str, Any]]:
        with stores() as (_, _, memory):
            return [{"id": m.id, "text": m.text, "updated": m.updated_at} for m in memory.memories()]

    @app.post("/api/memories", dependencies=auth)
    def add_memory(body: MemoryRequest) -> dict[str, Any]:
        try:
            [vector] = client.embed([body.text], model=settings.embed_model)
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        with stores() as (_, _, memory):
            memory_id, new = memory.remember(body.text, vector)
        return {"id": memory_id, "new": new}

    @app.delete("/api/memories/{memory_id}", dependencies=auth)
    def delete_memory(memory_id: int) -> dict[str, Any]:
        with stores() as (_, _, memory):
            if not memory.forget(memory_id):
                raise HTTPException(status_code=404, detail="no such memory")
        return {"deleted": memory_id}

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def remove_upload_leftovers(settings: Settings) -> None:
    shutil.rmtree(settings.data_dir / "uploads", ignore_errors=True)
