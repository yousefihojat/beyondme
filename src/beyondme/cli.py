"""The `beyondme` command."""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from beyondme import __version__
from beyondme.assistant import make_session, tool_summary
from beyondme.chat import ChatSession, index_past_turns
from beyondme.config import ConfigError, Settings, load_settings
from beyondme.documents import Document, DocumentStore, SearchIndexUnavailable
from beyondme.history import HistoryStore
from beyondme.ingest import IngestResult, Ingestor
from beyondme.llm import ChatModel, LLMError, OllamaClient
from beyondme.memory import MemoryStore
from beyondme.rag import cited_chats, cited_ids
from beyondme import online
from beyondme.advisor import CONFIG_KEY, ROLES, Catalog, current_models, load_catalog, suggest, too_big, upgrades
from beyondme.audition import Audition
from beyondme.configfile import config_path, rollback, switch_model
from beyondme.machine import detect
from beyondme.online import WHISPER_MODELS
from beyondme.search import search
from beyondme.voice import Transcriber, VoiceUnavailable

ClientFactory = Callable[[Settings], ChatModel]

HELP = """Commands:
  /new            start a new conversation
  /think [on|off] think deeply (slower, uses the reasoning model)
  /model [name]   show or switch the model for this session (/model default to reset)
  /docs [on|off]  use your documents to answer (on by default)
  /super [on|off] also search all your earlier conversations
  /remember TEXT  save a fact about you for all future conversations
  /memories       list what BeyondMe remembers; /forget ID deletes one
  /thoughts       show or hide the model's thinking while it answers
  /history        list recent conversations
  /help           show this help
  /exit           quit (Ctrl-D works too)
Ctrl-C stops the current answer."""

DIM, RESET = "\033[2m", "\033[0m"


def _default_client(settings: Settings) -> ChatModel:
    return OllamaClient(settings.server_url)


class Console:
    def __init__(self, out: TextIO, color: bool) -> None:
        self.out, self.color = out, color

    def write(self, text: str = "", end: str = "\n") -> None:
        self.out.write(text + end)
        self.out.flush()

    def dim(self, text: str, end: str = "\n") -> None:
        self.write(f"{DIM}{text}{RESET}" if self.color else text, end=end)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="beyondme", description="BeyondMe - your local, private AI assistant.")
    parser.add_argument("--config", type=Path, help="path to config.toml")
    parser.add_argument("--version", action="version", version=f"beyondme {__version__}")
    sub = parser.add_subparsers(dest="command")

    chat = sub.add_parser("chat", help="interactive chat (default)")
    chat.add_argument("--model", help="model to use for this session")
    chat.add_argument("--think", action="store_true", help="start in thinking mode")
    chat.add_argument("--no-docs", action="store_true", help="do not search your documents")
    chat.add_argument("--super", action="store_true", help="also search all earlier conversations")
    chat.add_argument("--no-tools", action="store_true", help="do not offer tools to the model")
    sup = sub.add_parser("super", help="chat that knows your documents, memories and all earlier conversations")
    sup.add_argument("--model", help="model to use for this session")
    sup.add_argument("--think", action="store_true", help="start in thinking mode")

    mem = sub.add_parser("memory", help="list, add or delete what BeyondMe remembers about you")
    mem_sub = mem.add_subparsers(dest="action")
    mem_sub.add_parser("list", help="all memories (default)")
    mem_sub.add_parser("add", help="remember a fact").add_argument("text", nargs="+")
    mem_sub.add_parser("delete", help="forget one memory").add_argument("id", type=int)
    chat.add_argument("--continue", dest="resume", nargs="?", const="latest", metavar="ID",
                      help="continue the latest conversation, or the one with this ID")

    history = sub.add_parser("history", help="list, show or delete conversations")
    history_sub = history.add_subparsers(dest="action")
    history_list = history_sub.add_parser("list", help="recent conversations (default)")
    history_list.add_argument("-n", type=int, default=20, help="how many to show")
    show = history_sub.add_parser("show", help="print one conversation")
    show.add_argument("id", type=int)
    delete = history_sub.add_parser("delete", help="delete one conversation for good")
    delete.add_argument("id", type=int)
    keep = delete.add_mutually_exclusive_group()
    keep.add_argument("--keep-knowledge", dest="keep_knowledge", action="store_true", default=None,
                      help="keep what was said available to the super session")
    keep.add_argument("--forget-knowledge", dest="keep_knowledge", action="store_false",
                      help="also remove it from the super session (default unless configured otherwise)")
    history_sub.add_parser("forget", help="keep the conversation, but hide it from the super session"
                           ).add_argument("id", type=int)
    history_sub.add_parser("include", help="let the super session use a hidden conversation again"
                           ).add_argument("id", type=int)

    ingest = sub.add_parser("ingest", help="read new documents from the inbox (or the given files)")
    ingest.add_argument("files", nargs="*", type=Path, help="files to add (a copy is stored; default: the inbox)")
    ingest.add_argument("--watch", nargs="?", const=10.0, type=float, metavar="SECONDS",
                        help="keep watching the inbox (default every 10 seconds)")

    docs = sub.add_parser("docs", help="list, show, open or delete stored documents")
    docs_sub = docs.add_subparsers(dest="action")
    docs_list = docs_sub.add_parser("list", help="stored documents (default)")
    docs_list.add_argument("--type", dest="doc_type", help="only this type, e.g. receipt")
    docs_list.add_argument("-n", type=int, default=50)
    for name, text in (("show", "print one document"), ("open", "open the original file"),
                       ("delete", "remove a document and its stored copy")):
        docs_sub.add_parser(name, help=text).add_argument("id", type=int)

    find = sub.add_parser("search", help="search your documents by meaning and keywords")
    find.add_argument("query", nargs="+")
    find.add_argument("-k", type=int, default=5, help="number of results")

    serve = sub.add_parser("serve", help="start the web app (this Mac only, or --lan for your phone)")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--lan", action="store_true", help="also reachable from your home network (needs HTTPS)")
    serve.add_argument("--cert", type=Path, help="TLS certificate (e.g. made with mkcert)")
    serve.add_argument("--key", type=Path, help="TLS private key")
    serve.add_argument("--allow-http", action="store_true", help="allow --lan without HTTPS (not recommended)")
    serve.add_argument("--new-token", action="store_true", help="make a new pairing code (unpairs all devices)")

    voice = sub.add_parser("voice", help="voice input: set up speech recognition, or turn a recording into text")
    voice_sub = voice.add_subparsers(dest="action")
    setup = voice_sub.add_parser("setup", help="download the speech model (the only step that uses the internet)")
    setup.add_argument("--model", choices=sorted(WHISPER_MODELS), help="speech model (default: from config)")
    setup.add_argument("--yes", action="store_true", help="do not ask before downloading")
    voice_sub.add_parser("transcribe", help="print the text of a recording (WAV, M4A, MP3, ...)"
                         ).add_argument("file", type=Path)

    models = sub.add_parser("models", help="the model manager: suggest, test, switch and upgrade models")
    models_sub = models.add_subparsers(dest="action")
    models_sub.add_parser("list", help="installed models and what each one is used for (default)")
    suggest_parser = models_sub.add_parser("suggest", help="models that fit this computer, with reasons")
    suggest_parser.add_argument("--role", choices=sorted(ROLES), help="only this role (default: the main ones)")
    try_parser = models_sub.add_parser("try", help="test candidate models on this computer before switching")
    try_parser.add_argument("names", nargs="+", help="Ollama model names, e.g. gemma4:31b-mlx")
    try_parser.add_argument("--keep", action="store_true", help="keep downloaded candidates that did not win")
    try_parser.add_argument("--no-baseline", action="store_true", help="do not test the current model for comparison")
    try_parser.add_argument("--yes", action="store_true", help="do not ask before downloads")
    use = models_sub.add_parser("use", help="switch to a model (the old one stays installed for rollback)")
    use.add_argument("name")
    use.add_argument("--role", choices=sorted(CONFIG_KEY), default="chat")
    models_sub.add_parser("rollback", help="undo the last model switch")
    models_sub.add_parser("check", help="look for better models that fit (uses only the catalogue)")
    models_sub.add_parser("remove", help="delete an installed model that BeyondMe does not use").add_argument("name")
    catalog_parser = models_sub.add_parser("catalog", help="show the model catalogue, or update it from the project")
    catalog_parser.add_argument("--update", action="store_true",
                                help="download the newest catalogue (public file, nothing about you is sent)")
    sub.add_parser("doctor", help="check that everything is set up")
    return parser


def main(argv: list[str] | None = None, *, client_factory: ClientFactory = _default_client,
         input_fn: Callable[[str], str] = input, out: TextIO | None = None) -> int:
    out = out or sys.stdout
    console = Console(out, color=out.isatty() and "NO_COLOR" not in os.environ)
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        console.write(f"Config error: {exc}")
        return 2

    command = args.command or "chat"
    try:
        return _run(command, args, settings, client_factory, console, input_fn)
    except SearchIndexUnavailable as exc:
        console.write(f"Error: {exc}")
        return 2


def _run(command: str, args: argparse.Namespace, settings: Settings, client_factory: ClientFactory,
         console: Console, input_fn: Callable[[str], str]) -> int:
    if command == "doctor":
        return doctor(settings, client_factory, console)
    if command == "models":
        return models_command(args, settings, client_factory, console, input_fn)
    if command == "serve":
        return serve_command(args, settings, client_factory, console)
    if command == "voice":
        return voice_command(args, settings, console, input_fn)
    if command in ("ingest", "docs", "search"):
        with DocumentStore(settings.db_path) as documents:
            if command == "docs":
                return docs_command(args, settings, documents, client_factory, console)
            client = client_factory(settings)
            if command == "search":
                return search_command(args, settings, documents, client, console)
            return ingest_command(args, Ingestor(client, documents, settings), console)
    if command == "memory":
        with MemoryStore(settings.db_path) as memory:
            return memory_command(args, settings, memory, client_factory, console)
    with HistoryStore(settings.db_path) as store, MemoryStore(settings.db_path) as memory:
        if command == "history":
            return history_command(args, store, console, memory, settings)
        if command == "super":
            args.super, args.no_docs, args.no_tools, args.resume = True, False, False, None
        with DocumentStore(settings.db_path) as documents:
            return chat_loop(args, settings, store, client_factory(settings), console, input_fn, documents, memory)


def chat_loop(args: argparse.Namespace, settings: Settings, store: HistoryStore, client: ChatModel,
              console: Console, input_fn: Callable[[str], str], documents: DocumentStore | None = None,
              memory: MemoryStore | None = None) -> int:
    try:
        import readline  # noqa: F401  (line editing and arrow-key history for input())
    except ImportError:
        pass

    session = make_session(settings, client, store, documents, memory,
                           use_documents=not getattr(args, "no_docs", False),
                           super_mode=bool(getattr(args, "super", False)),
                           use_tools=not getattr(args, "no_tools", False))
    if session.super_mode and memory is not None:
        _index_history(store, memory, client, settings, console)
    session.think = bool(getattr(args, "think", False))
    session.model_override = getattr(args, "model", None)
    resume = getattr(args, "resume", None)
    if resume:
        conversation_id = store.latest_conversation_id() if resume == "latest" else _int_or_none(resume)
        if conversation_id is None or not store.exists(conversation_id):
            console.write(f"No conversation {resume!r} found.")
            return 1
        session.conversation_id = conversation_id
        for message in store.messages(conversation_id)[-4:]:
            console.dim(f"{message.role}: {_shorten(message.content, 200)}")

    show_thoughts = False
    count = documents.count() if documents is not None else 0
    docs_note = f", {count} documents" if session.use_documents and count else ""
    remembered = len(memory.memories()) if memory is not None else 0
    memory_note = f", {remembered} memories" if remembered else ""
    mode = "super session" if session.super_mode else f"model {session.model}"
    console.write(f"BeyondMe - {mode}{docs_note}{memory_note} - everything stays on this computer. "
                  "/help for commands.")
    while True:
        try:
            text = input_fn("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.write()
            return 0
        if not text:
            continue
        if text.startswith("/"):
            command, _, arg = text[1:].partition(" ")
            arg = arg.strip()
            if command in ("exit", "quit"):
                return 0
            if command == "help":
                console.write(HELP)
            elif command == "new":
                session.new_conversation()
                console.dim("New conversation.")
            elif command == "think":
                session.think = arg != "off" if arg in ("on", "off") else not session.think
                console.dim(f"Thinking {'on' if session.think else 'off'} - model {session.model}")
            elif command == "model":
                if arg:
                    session.model_override = None if arg == "default" else arg
                console.dim(f"Model: {session.model}")
            elif command == "docs":
                if session.retriever is None:
                    console.dim("Document search is not available.")
                else:
                    session.use_documents = arg != "off" if arg in ("on", "off") else not session.use_documents
                    console.dim(f"Using documents: {'on' if session.use_documents else 'off'}")
            elif command == "super":
                session.super_mode = arg != "off" if arg in ("on", "off") else not session.super_mode
                if session.super_mode and memory is not None:
                    _index_history(store, memory, client, settings, console)
                console.dim(f"Super session (earlier conversations): {'on' if session.super_mode else 'off'}")
            elif command == "remember":
                if memory is None or not arg:
                    console.write("Usage: /remember TEXT")
                else:
                    _remember(memory, client, settings, arg, console, session.conversation_id)
            elif command == "memories":
                _print_memories(memory, console)
            elif command == "forget":
                ok = memory is not None and arg.isdigit() and memory.forget(int(arg))
                console.dim(f"Forgot memory {arg}." if ok else "Usage: /forget ID (see /memories)")
            elif command == "thoughts":
                show_thoughts = not show_thoughts
                console.dim(f"Showing thoughts: {'on' if show_thoughts else 'off'}")
            elif command == "history":
                _print_conversations(store, console, 10)
            else:
                console.write(f"Unknown command /{command}. /help lists the commands.")
            continue
        _answer(session, text, console, show_thoughts, documents)


def _answer(session: ChatSession, text: str, console: Console, show_thoughts: bool,
            documents: DocumentStore | None = None) -> None:
    console.write("\nbeyondme> ", end="")
    stream = session.ask(text)
    thinking_shown = started = False
    stats: dict = {}
    answer: list[str] = []
    try:
        for chunk in stream:
            if chunk.tool_name:
                console.dim(f"({tool_summary(chunk.tool_name, chunk.tool_result)})", end=" " if not started else "\n")
                continue
            if chunk.thinking and not started:
                if show_thoughts:
                    console.dim(chunk.thinking, end="")
                elif not thinking_shown:
                    console.dim("(thinking...)", end=" ")
                thinking_shown = True
            if chunk.content:
                if not started and thinking_shown and show_thoughts:
                    console.write("\n")
                started = True
                answer.append(chunk.content)
                console.write(chunk.content, end="")
            if chunk.done:
                stats = chunk.stats
        console.write()
        _print_sources(console, session, "".join(answer), documents)
        if session.unsaved_claim:
            console.write("Note: nothing was saved to memory in this answer. Use /remember TEXT to keep it.")
        _print_stats(console, session.model, stats)
    except KeyboardInterrupt:
        stream.close()
        console.write()
        console.dim("[stopped]")
    except LLMError as exc:
        console.write()
        console.write(f"Error: {exc}")


def _print_sources(console: Console, session: ChatSession, answer: str,
                   documents: DocumentStore | None = None) -> None:
    if session.retrieval_error:
        console.dim(f"(document search unavailable: {session.retrieval_error})")
    provided = {s.document.id: s.document for s in session.last_sources}
    # Citations can also come from tool results (e.g. receipts found by the spending tool).
    cited = []
    for doc_id in cited_ids(answer):
        doc = provided.get(doc_id) or (documents.get(doc_id) if documents is not None else None)
        if doc is not None:
            cited.append(doc)
    chats = {t.conversation_id for t, _ in session.last_chats}
    cited_conversations = [c for c in cited_chats(answer) if c in chats]
    labels = [f"#{d.id} {d.title}" for d in cited] + [
        f"chat {c}" + ("" if session.store.exists(c) else " (deleted conversation)") for c in cited_conversations]
    if labels:
        console.write("Sources: " + " | ".join(labels))
    elif provided:
        console.dim("(checked documents: " + ", ".join(f"#{i}" for i in provided) + " - none cited)")


def _print_stats(console: Console, model: str, stats: dict) -> None:
    count, duration = stats.get("eval_count"), stats.get("eval_duration")
    if count and duration:
        console.dim(f"({model}, {count} tokens, {count / (duration / 1e9):.0f} tok/s)")


def history_command(args: argparse.Namespace, store: HistoryStore, console: Console,
                    memory: MemoryStore | None = None, settings: Settings | None = None) -> int:
    action = args.action or "list"
    if action == "list":
        _print_conversations(store, console, getattr(args, "n", 20), memory)
        return 0
    if action == "include" and memory is not None:
        memory.include_conversation(args.id)
        console.write(f"Conversation {args.id} can be used by the super session again.")
        return 0
    if not store.exists(args.id):
        console.write(f"No conversation {args.id}.")
        return 1
    if action == "show":
        for message in store.messages(args.id):
            sources = f" sources: {', '.join(f'#{i}' for i in message.sources)}" if message.sources else ""
            console.dim(f"[{message.created_at}] {message.role}" + (f" ({message.model})" if message.model else "")
                        + sources)
            console.write(message.content + "\n")
        return 0
    if action == "forget":
        if memory is not None:
            memory.exclude_conversation(args.id)
        console.write(f"Conversation {args.id} is kept, but the super session will not use it.")
        return 0
    keep = args.keep_knowledge if args.keep_knowledge is not None else bool(
        settings and settings.delete_keeps_knowledge)
    store.delete_conversation(args.id)
    if memory is not None and not keep:
        memory.forget_conversation(args.id)
    console.write(f"Deleted conversation {args.id}."
                  + (" The super session still knows what was said." if keep else ""))
    return 0


def _print_conversations(store: HistoryStore, console: Console, limit: int,
                         memory: MemoryStore | None = None) -> None:
    conversations = store.conversations(limit)
    hidden = memory.excluded_conversations() if memory is not None else set()
    if not conversations:
        console.write("No conversations yet.")
    for c in conversations:
        note = "  (hidden from super session)" if c.id in hidden else ""
        console.write(f"{c.id:>4}  {c.updated_at[:16].replace('T', ' ')}  {c.message_count:>3} msgs  "
                      f"{c.title or '-'}{note}")


def _describe(doc: Document) -> str:
    parts = [f"[{doc.doc_type}] {doc.title}"]
    if doc.doc_date:
        parts.append(doc.doc_date + (f" ({doc.doc_date_iso})" if doc.doc_date_iso and doc.doc_date_iso != doc.doc_date else ""))
    if doc.total is not None:
        parts.append(f"{doc.total:,.2f} {doc.currency or ''}".strip())
    if doc.expiry_date_iso:
        parts.append(f"until {doc.expiry_date_iso}")
    return "  ".join(parts)


def _report(console: Console, result: IngestResult, documents: DocumentStore) -> None:
    if result.status == "added" and result.document_id is not None:
        doc = documents.get(result.document_id)
        console.write(f"added    #{result.document_id} {result.name} -> {_describe(doc) if doc else ''}")
        if result.message:
            console.dim(f"         {result.message}")
    elif result.status == "duplicate":
        console.write(f"skipped  {result.name}: same file as document #{result.document_id}")
    else:
        console.write(f"{result.status:<8} {result.name}: {result.message}")


def ingest_command(args: argparse.Namespace, ingestor: Ingestor, console: Console) -> int:
    if args.files:
        results = []
        for path in args.files:
            if not path.is_file():
                console.write(f"failed   {path}: not a file")
                results.append(IngestResult(path.name, "failed"))
                continue
            console.dim(f"reading {path.name} ...")
            results.append(ingestor.ingest(path, move=False))
            _report(console, results[-1], ingestor.store)
        return 1 if any(r.status == "failed" for r in results) else 0

    console.dim(f"Inbox: {ingestor.inbox}")
    failed = False
    try:
        while True:
            pending = ingestor.pending()
            for path in pending:
                console.dim(f"reading {path.name} ...")
                result = ingestor.ingest(path, move=True)
                failed |= result.status == "failed"
                _report(console, result, ingestor.store)
            if args.watch is None:
                if not pending:
                    console.write("The inbox is empty. Drop receipts, letters, PDFs or photos into it.")
                return 1 if failed else 0
            time.sleep(args.watch)
    except KeyboardInterrupt:
        console.write()
        return 1 if failed else 0


def docs_command(args: argparse.Namespace, settings: Settings, documents: DocumentStore,
                 client_factory: ClientFactory, console: Console) -> int:
    action = args.action or "list"
    if action == "list":
        found = documents.list(getattr(args, "n", 50), getattr(args, "doc_type", None))
        if not found:
            console.write("No documents yet. Add some with: beyondme ingest")
        for doc in found:
            console.write(f"{doc.id:>4}  {_describe(doc)}")
        return 0
    doc = documents.get(args.id)
    if doc is None:
        console.write(f"No document {args.id}.")
        return 1
    if action == "show":
        console.write(_describe(doc))
        for label, value in (("issuer", doc.issuer), ("holder", doc.holder), ("summary", doc.summary),
                             ("file", str(settings.data_dir / doc.stored_path)), ("read by", doc.extractor),
                             ("added", doc.added_at)):
            if value:
                console.dim(f"{label}: {value}")
        console.write("\n" + doc.text)
        return 0
    if action == "open":
        subprocess.run(["open", str(settings.data_dir / doc.stored_path)], check=False)
        return 0
    Ingestor(client_factory(settings), documents, settings).remove(doc.id)
    console.write(f"Deleted document {doc.id} ({doc.title}).")
    return 0


def search_command(args: argparse.Namespace, settings: Settings, documents: DocumentStore, client: ChatModel,
                   console: Console) -> int:
    try:
        hits = search(documents, client, settings, " ".join(args.query), k=args.k)
    except LLMError as exc:
        console.write(f"Error: {exc}")
        return 1
    if not hits:
        console.write("Nothing found." if documents.count() else "No documents yet. Add some with: beyondme ingest")
    for hit in hits:
        how = "+".join(name for name, used in (("meaning", hit.by_meaning), ("keywords", hit.by_keyword)) if used)
        console.write(f"#{hit.document_id:<4} [{hit.doc_type}] {hit.title}" + (f"  {hit.doc_date}" if hit.doc_date else ""))
        console.dim(f"      {hit.snippet}  ({how})")
    return 0


def _index_history(store: HistoryStore, memory: MemoryStore, client: ChatModel, settings: Settings,
                   console: Console) -> None:
    try:
        added = index_past_turns(store, memory, client, settings)
    except (LLMError, ValueError) as exc:
        console.dim(f"(could not index earlier conversations: {exc})")
        return
    if added:
        console.dim(f"(indexed {added} earlier answers for the super session)")


def _remember(memory: MemoryStore, client: ChatModel, settings: Settings, text: str, console: Console,
              conversation_id: int | None = None) -> int:
    try:
        [vector] = client.embed([text], model=settings.embed_model)
    except LLMError as exc:
        console.write(f"Error: {exc}")
        return 1
    memory_id, new = memory.remember(text, vector, conversation_id)
    console.dim(f"{'Remembered' if new else 'Updated'} memory {memory_id}: {' '.join(text.split())}")
    return 0


def _print_memories(memory: MemoryStore | None, console: Console) -> None:
    items = memory.memories() if memory is not None else []
    if not items:
        console.write("No memories yet. Tell BeyondMe a fact, or use /remember TEXT.")
    for m in items:
        console.write(f"{m.id:>4}  {m.text}")


def memory_command(args: argparse.Namespace, settings: Settings, memory: MemoryStore,
                   client_factory: ClientFactory, console: Console) -> int:
    action = args.action or "list"
    if action == "list":
        _print_memories(memory, console)
        return 0
    if action == "add":
        return _remember(memory, client_factory(settings), settings, " ".join(args.text), console)
    if memory.forget(args.id):
        console.write(f"Forgot memory {args.id}.")
        return 0
    console.write(f"No memory {args.id}.")
    return 1


def _lan_addresses() -> list[str]:
    import socket

    addresses = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.168.0.1", 9))  # no packet is sent; this only picks the LAN interface
            addresses.add(probe.getsockname()[0])
    except OSError:
        pass
    return sorted(a for a in addresses if not a.startswith("127."))


def serve_command(args: argparse.Namespace, settings: Settings, client_factory: ClientFactory,
                  console: Console) -> int:
    from beyondme.server import create_app, load_or_create_token

    https = bool(args.cert and args.key)
    if args.lan and not https and not args.allow_http:
        console.write("LAN mode needs HTTPS so nobody on your Wi-Fi can read your documents:\n"
                      "  brew install mkcert && mkcert -install\n"
                      f"  mkcert -cert-file ~/BeyondMeData/certs/cert.pem -key-file ~/BeyondMeData/certs/key.pem "
                      f"$(hostname -s).local {' '.join(_lan_addresses())} localhost\n"
                      "  beyondme serve --lan --cert ~/BeyondMeData/certs/cert.pem --key ~/BeyondMeData/certs/key.pem\n"
                      "(The phone must trust mkcert's root certificate: see the README.)")
        return 2
    token = load_or_create_token(settings, renew=args.new_token)
    hosts = set()
    if args.lan:
        import socket

        hosts = set(_lan_addresses()) | {f"{socket.gethostname().split('.')[0]}.local".lower()}
    app = create_app(settings, client_factory, token, allowed_hosts=hosts, secure_cookie=https,
                     config_file=config_path(args.config))
    scheme = "https" if https else "http"
    urls = [f"{scheme}://127.0.0.1:{args.port}/#token={token}"]
    urls += [f"{scheme}://{h}:{args.port}/#token={token}" for h in sorted(hosts)]
    console.write("BeyondMe web app - open this link (it pairs your browser):")
    for url in urls:
        console.write(f"  {url}")
    if args.lan:
        try:
            import qrcode

            code = qrcode.QRCode(border=1)
            code.add_data(urls[-1])
            console.write("Scan with your phone:")
            code.print_ascii(out=console.out, invert=True)
        except ImportError:
            pass
    console.dim("Keep the link private: it gives access to your documents. Ctrl-C stops the server.")

    import uvicorn

    uvicorn.run(app, host="0.0.0.0" if args.lan else "127.0.0.1", port=args.port, log_level="warning",
                ssl_certfile=str(args.cert) if https else None, ssl_keyfile=str(args.key) if https else None)
    return 0


def list_models(settings: Settings, client_factory: ClientFactory, console: Console) -> int:
    client = client_factory(settings)
    try:
        sizes = client.installed_sizes() if hasattr(client, "installed_sizes") else dict.fromkeys(client.list_models(), 0)
    except LLMError as exc:
        console.write(f"Error: {exc}")
        return 1
    uses = {}
    for role, name in current_models(settings).items():
        uses.setdefault(name, []).append(role)
        if ":" not in name and role != "speech":
            uses.setdefault(f"{name}:latest", []).append(role)
    for name, size in sorted(sizes.items()):
        roles = uses.get(name, [])
        size_text = f"  {size / 1e9:5.1f} GB" if size else ""
        console.write(f"{name:34}{size_text}  {', '.join(roles) if roles else 'not used by BeyondMe'}")
    console.write(f"Speech model: {settings.voice_model}"
                  + ("" if settings.voice_model_path.exists() else " (not downloaded: beyondme voice setup)"))
    unused = [n for n in sizes if not uses.get(n)]
    if unused:
        console.dim(f"Not used: {', '.join(unused)} - free the disk with: beyondme models remove NAME")
    return 0


def models_command(args: argparse.Namespace, settings: Settings, client_factory: ClientFactory, console: Console,
                   input_fn: Callable[[str], str]) -> int:
    action = args.action or "list"
    if action == "list":
        return list_models(settings, client_factory, console)
    catalog = load_catalog(settings)
    machine = detect()
    client = client_factory(settings)

    def installed() -> set[str]:
        try:
            return set(client.list_models())
        except LLMError:
            return set()

    if action == "catalog":
        if args.update:
            try:
                saved = online.update_catalog(settings.data_dir / "catalog.json")
            except online.DownloadError as exc:
                console.write(f"Error: {exc}")
                return 1
            catalog = load_catalog(settings)
            console.write(f"Catalogue updated: {len(catalog.models)} models, dated {catalog.updated} ({saved}).")
            return 0
        console.write(f"Catalogue from {catalog.updated} ({catalog.source}), {len(catalog.models)} models:")
        for model in catalog.models:
            basis = "" if model.quality_basis == "measured" else " (estimate)"
            console.write(f"  {model.name:34} {model.download_gb:5.1f} GB  {', '.join(model.roles):24} "
                          f"quality {model.quality}{basis}")
        return 0

    if action == "suggest":
        have = installed()
        console.write(f"This computer: {machine.describe()}")
        for role in [args.role] if args.role else ["chat", "think", "vision", "speech"]:
            current = current_models(settings).get(role)
            console.write(f"\n{role} - {ROLES[role]}" + (f" (now: {current})" if current else ""))
            fits = suggest(catalog, machine, have, role)
            if not fits:
                console.write("  nothing in the catalogue fits")
            for fit in fits:
                basis = "" if fit.model.quality_basis == "measured" else "~"
                console.write(f"  {fit.model.name:32} quality {basis}{fit.model.quality:<3} {fit.explain(machine)}")
                if fit.model.note:
                    console.dim(f"      {fit.model.note}")
        big = too_big(catalog, machine)[:3]
        if big and not args.role:
            console.write("\nToo big for this computer (for a future upgrade):")
            for fit in big:
                console.write(f"  {fit.model.name:32} {fit.explain(machine)}")
        console.dim("\nQuality: measured by BeyondMe's benchmark, or ~ a rough estimate. "
                    "Measure on this computer with: beyondme models try NAME")
        return 0

    if action == "check":
        found = upgrades(catalog, machine, settings, installed())
        console.write(f"Catalogue from {catalog.updated}. " + ("Newer catalogue: beyondme models catalog --update"
                                                                if catalog.source == "bundled" else ""))
        if not found:
            console.write("Your models are the best in the catalogue that fit this computer.")
            return 0
        for upgrade in found:
            console.write(f"{upgrade.role}: {upgrade.better.model.name} could be better than {upgrade.current} "
                          f"(+{upgrade.gain} expected quality) - {upgrade.better.explain(machine)}")
        console.write("Test before switching: beyondme models try " + " ".join(u.better.model.name for u in found
                                                                                if u.role != "speech"))
        return 0

    if action == "use":
        return use_model(args.name, args.role, settings, client, catalog, console, args)

    if action == "rollback":
        ok, message = rollback(settings, config_path(args.config))
        console.write(message)
        return 0 if ok else 1

    if action == "remove":
        if args.name in current_models(settings).values():
            console.write(f"{args.name} is in use. Switch to another model first (beyondme models use ...).")
            return 1
        if input_fn(f"Delete {args.name} from this computer? [y/N] ").strip().lower() not in ("y", "yes", "j", "ja"):
            console.write("Cancelled.")
            return 1
        try:
            client.delete(args.name)
        except LLMError as exc:
            console.write(f"Error: {exc}")
            return 1
        console.write(f"Removed {args.name}.")
        return 0

    if action == "try":
        def ask(question: str) -> bool:
            try:
                return input_fn(f"{question} [y/N] ").strip().lower() in ("y", "yes", "j", "ja")
            except EOFError:  # no keyboard (for example started from a script): never switch on its own
                return False

        def confirm_download(question: str) -> bool:
            return args.yes or ask(question)  # --yes covers downloads only, never the switch

        audition = Audition(settings, client, catalog, machine, log=console.dim)
        console.write(f"This computer: {machine.describe()}")
        console.write("Each model answers 36 benchmark questions and 22 questions about the demo documents; "
                      "this takes about 10 minutes per model.")
        report = audition.run(args.names, baseline=not args.no_baseline, keep=args.keep,
                              confirm=confirm_download)
        console.write("\n" + report.table())
        for name, reason in report.skipped.items():
            console.write(f"Skipped {name}: {reason}")
        if report.removed:
            console.write(f"Removed again: {', '.join(report.removed)}")
        best = report.recommended
        if best is None:
            console.write("No model was fast enough and finished both tests.")
            return 1
        if best == report.current:
            console.write(f"Recommendation: keep {best}.")
            return 0
        console.write(f"Recommendation: {best}.")
        if ask(f"Use {best} as your main model now?"):
            return use_model(best, "chat", settings, client, catalog, console, args)
        console.write(f"Switch later with: beyondme models use {best}")
        return 0
    return 1


def use_model(name: str, role: str, settings: Settings, client: ChatModel, catalog: Catalog,
              console: Console, args: argparse.Namespace) -> int:
    installed: set[str] = set()
    if role != "speech":
        try:
            installed = set(client.list_models())
        except LLMError as exc:
            console.write(f"Error: {exc}")
            return 1
    sizes = {m.name: m.download_gb for m in catalog.models}
    ok, message = switch_model(settings, installed, name, role, config_path(args.config), sizes)
    console.write(message)
    return 0 if ok else 1


def voice_command(args: argparse.Namespace, settings: Settings, console: Console,
                  input_fn: Callable[[str], str]) -> int:
    transcriber = Transcriber(settings)
    if args.action == "setup":
        if transcriber.command is None:
            console.write(f"{settings.whisper_command} not found. Install whisper.cpp first: brew install whisper-cpp")
            return 1
        name = args.model or Path(settings.voice_model).name
        item = WHISPER_MODELS.get(name)
        target = settings.models_dir / name if args.model else settings.voice_model_path
        if target.exists():
            console.write(f"Speech model already installed: {target}")
            return 0
        if item is None:
            console.write(f"Unknown speech model {name!r}; known: {', '.join(sorted(WHISPER_MODELS))}")
            return 1
        console.write(f"This downloads {item.name} ({item.size / 1e6:.0f} MB) from {item.url}\n"
                      "Only this public file is fetched; nothing about you is sent. It is checked with SHA-256.")
        if not args.yes and input_fn("Download now? [y/N] ").strip().lower() not in ("y", "yes", "j", "ja"):
            console.write("Cancelled.")
            return 1
        shown = [-1]

        def progress(done: int, total: int) -> None:
            percent = done * 100 // total
            if percent >= shown[0] + 10:
                shown[0] = percent
                console.write(f"  {percent}%")

        try:
            online.download(item, target, progress)
        except online.DownloadError as exc:
            console.write(f"Error: {exc}")
            return 1
        if args.model and args.model != Path(settings.voice_model).name:
            console.write(f'Saved {target}. To use it, add to config.toml: voice_model = "{name}"')
        else:
            console.write(f"Saved {target}. Voice input is ready.")
        return 0
    if args.action == "transcribe":
        if not args.file.exists():
            console.write(f"No such file: {args.file}")
            return 1
        try:
            result = transcriber.transcribe(args.file)
        except VoiceUnavailable as exc:
            console.write(f"Error: {exc}")
            return 1
        console.dim(f"({result.language or 'unknown language'})")
        console.write(result.text)
        return 0
    problem = transcriber.problem()
    console.write(f"Voice input: {'ready' if problem is None else problem}")
    return 0 if problem is None else 1


def doctor(settings: Settings, client_factory: ClientFactory, console: Console) -> int:
    problems = 0

    def report(ok: bool, text: str, fix: str = "") -> None:
        nonlocal problems
        problems += not ok
        console.write(f"[{'ok' if ok else 'FAIL'}] {text}" + (f" -> {fix}" if fix and not ok else ""))

    report(True, f"model server {settings.server_url} is local")
    client = client_factory(settings)
    try:
        version = client.version()
        report(True, f"model server answers (Ollama {version})")
        installed = set(client.list_models())
        report(settings.model in installed, f"default model {settings.model} installed",
               f"ollama pull {settings.model}")
        report(settings.think_model in installed, f"thinking model {settings.think_model} installed",
               f"ollama pull {settings.think_model}")
        embed = settings.embed_model if ":" in settings.embed_model else settings.embed_model + ":latest"
        report(embed in installed or settings.embed_model in installed,
               f"search model {settings.embed_model} installed", f"ollama pull {settings.embed_model}")
    except LLMError as exc:
        report(False, "model server answers", str(exc))

    voice_problem = Transcriber(settings).problem()
    console.write(f"[{'ok' if voice_problem is None else 'info'}] voice input "
                  + ("ready" if voice_problem is None else f"not set up: {voice_problem}"))

    data_dir = settings.data_dir
    if data_dir.exists():
        mode = stat.S_IMODE(data_dir.stat().st_mode)
        report(mode & 0o077 == 0, f"data folder {data_dir} is private (mode {mode:o})", f"chmod 700 {data_dir}")
        repo = Path(__file__).resolve().parents[2]
        report(not data_dir.resolve().is_relative_to(repo), "data folder is outside the code repository")
    else:
        console.write(f"[info] data folder {data_dir} will be created on first chat")
    if settings.db_path.exists():
        mode = stat.S_IMODE(settings.db_path.stat().st_mode)
        report(mode & 0o077 == 0, f"database is private (mode {mode:o})", f"chmod 600 {settings.db_path}")
        try:
            with DocumentStore(settings.db_path) as documents:
                report(True, f"search index works (sqlite-vec), {documents.count()} documents")
        except Exception as exc:  # noqa: BLE001
            report(False, "search index works (sqlite-vec)", str(exc))
    return 1 if problems else 0


def _int_or_none(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


if __name__ == "__main__":
    raise SystemExit(main())
