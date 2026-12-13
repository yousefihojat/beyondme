"""The `beyondme` command."""

from __future__ import annotations

import argparse
import os
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from beyondme import __version__
from beyondme.chat import ChatSession
from beyondme.config import ConfigError, Settings, load_settings
from beyondme.history import HistoryStore
from beyondme.llm import ChatModel, LLMError, OllamaClient

ClientFactory = Callable[[Settings], ChatModel]

HELP = """Commands:
  /new            start a new conversation
  /think [on|off] think deeply (slower, uses the reasoning model)
  /model [name]   show or switch the model for this session (/model default to reset)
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

    sub.add_parser("models", help="list the installed models")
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
    if command == "doctor":
        return doctor(settings, client_factory, console)
    if command == "models":
        return list_models(settings, client_factory, console)
    with HistoryStore(settings.db_path) as store:
        if command == "history":
            return history_command(args, store, console)
        return chat_loop(args, settings, store, client_factory(settings), console, input_fn)


def chat_loop(args: argparse.Namespace, settings: Settings, store: HistoryStore, client: ChatModel,
              console: Console, input_fn: Callable[[str], str]) -> int:
    try:
        import readline  # noqa: F401  (line editing and arrow-key history for input())
    except ImportError:
        pass

    session = ChatSession(client, store, settings)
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
    console.write(f"BeyondMe - model {session.model} - everything stays on this computer. /help for commands.")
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
            elif command == "thoughts":
                show_thoughts = not show_thoughts
                console.dim(f"Showing thoughts: {'on' if show_thoughts else 'off'}")
            elif command == "history":
                _print_conversations(store, console, 10)
            else:
                console.write(f"Unknown command /{command}. /help lists the commands.")
            continue
        _answer(session, text, console, show_thoughts)


def _answer(session: ChatSession, text: str, console: Console, show_thoughts: bool) -> None:
    console.write("\nbeyondme> ", end="")
    stream = session.ask(text)
    thinking_shown = started = False
    stats: dict = {}
    try:
        for chunk in stream:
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
                console.write(chunk.content, end="")
            if chunk.done:
                stats = chunk.stats
        console.write()
        _print_stats(console, session.model, stats)
    except KeyboardInterrupt:
        stream.close()
        console.write()
        console.dim("[stopped]")
    except LLMError as exc:
        console.write()
        console.write(f"Error: {exc}")


def _print_stats(console: Console, model: str, stats: dict) -> None:
    count, duration = stats.get("eval_count"), stats.get("eval_duration")
    if count and duration:
        console.dim(f"({model}, {count} tokens, {count / (duration / 1e9):.0f} tok/s)")


def history_command(args: argparse.Namespace, store: HistoryStore, console: Console) -> int:
    action = args.action or "list"
    if action == "list":
        _print_conversations(store, console, getattr(args, "n", 20))
        return 0
    if not store.exists(args.id):
        console.write(f"No conversation {args.id}.")
        return 1
    if action == "show":
        for message in store.messages(args.id):
            console.dim(f"[{message.created_at}] {message.role}" + (f" ({message.model})" if message.model else ""))
            console.write(message.content + "\n")
        return 0
    store.delete_conversation(args.id)
    console.write(f"Deleted conversation {args.id}.")
    return 0


def _print_conversations(store: HistoryStore, console: Console, limit: int) -> None:
    conversations = store.conversations(limit)
    if not conversations:
        console.write("No conversations yet.")
    for c in conversations:
        console.write(f"{c.id:>4}  {c.updated_at[:16].replace('T', ' ')}  {c.message_count:>3} msgs  {c.title or '-'}")


def list_models(settings: Settings, client_factory: ClientFactory, console: Console) -> int:
    try:
        models = client_factory(settings).list_models()
    except LLMError as exc:
        console.write(f"Error: {exc}")
        return 1
    for name in models:
        role = " (default)" if name == settings.model else " (thinking)" if name == settings.think_model else ""
        console.write(f"{name}{role}")
    return 0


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
    except LLMError as exc:
        report(False, "model server answers", str(exc))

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
        report(mode & 0o077 == 0, f"history database is private (mode {mode:o})", f"chmod 600 {settings.db_path}")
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
