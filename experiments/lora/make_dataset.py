"""Builds the LoRA training set: the big model answers the training questions through BeyondMe's
real chat code, and only answers that pass their check are kept.

    uv run python experiments/lora/make_dataset.py [--teacher gemma4:26b-mlx] [--passes 2]

Each model call of a good answer becomes one example in mlx-lm's chat format (messages + tools),
exactly as the model saw it: system prompt, tool rules, document excerpts, tool results. The
training documents in train_docs/ are made up; none of them is used by the evaluation.

Output (outside the repository): ~/BeyondMeData/lora/data/{train,valid}.jsonl and teacher_run.json.
Talks only to the local Ollama server.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from beyondme.chat import ChatSession
from beyondme.config import Settings
from beyondme.documents import DocumentStore
from beyondme.evaluation.rag_eval import evaluate
from beyondme.history import HistoryStore
from beyondme.ingest import Ingestor
from beyondme.llm import Chunk, LLMError, Message, OllamaClient
from beyondme.memory import MemoryStore
from beyondme.rag import Retriever
from beyondme.tools import add_personal_tools, basic_tools

HERE = Path(__file__).resolve().parent
WORK = Path("~/BeyondMeData/lora").expanduser()
VALID_SHARE = 0.12  # share of questions kept back to watch the training (by question, not by example)


@dataclass
class Call:
    messages: list[Message]
    tools: list[dict[str, Any]] | None
    content: str
    tool_calls: list[dict[str, Any]]


class RecordingClient:
    """Passes everything to Ollama and keeps a copy of each chat call and its answer."""

    def __init__(self, client: OllamaClient) -> None:
        self.client = client
        self.calls: list[Call] = []

    def stream_chat(self, messages: Sequence[Message], *, model: str, think: bool, options: dict[str, Any],
                    tools: Sequence[dict[str, Any]] | None = None) -> Iterator[Chunk]:
        content: list[str] = []
        calls: list[dict[str, Any]] = []
        for chunk in self.client.stream_chat(messages, model=model, think=think, options=options, tools=tools):
            content.append(chunk.content)
            calls += chunk.tool_calls
            yield chunk
        self.calls.append(Call(list(messages), list(tools) if tools else None, "".join(content), calls))

    def __getattr__(self, name: str) -> Any:  # embed, chat_json, ... unchanged
        return getattr(self.client, name)


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            return json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return {}
    return dict(raw or {})


def to_example(call: Call) -> dict[str, Any]:
    """One model call as an mlx-lm chat example; the last message is what the model has to learn."""
    messages: list[dict[str, Any]] = []
    for m in call.messages:
        item: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            item["tool_calls"] = [{"type": "function", "function": {
                "name": c["function"]["name"], "arguments": _arguments(c["function"].get("arguments"))}}
                for c in m.tool_calls]
        if m.role == "tool":
            item["name"] = m.tool_name
        messages.append(item)
    answer: dict[str, Any] = {"role": "assistant", "content": call.content}
    if call.tool_calls:
        answer["tool_calls"] = [{"type": "function", "function": {
            "name": c["function"]["name"], "arguments": _arguments(c["function"].get("arguments"))}}
            for c in call.tool_calls]
    example: dict[str, Any] = {"messages": [*messages, answer]}
    if call.tools:
        example["tools"] = call.tools
    return example


def tools_ok(question: dict[str, Any], used: list[str]) -> tuple[bool, str]:
    for need in question.get("tools", []):
        if not set(need.split("|")) & set(used):
            return False, f"did not call {need}"
    return True, ""


def is_valid(question_id: str) -> bool:
    return int(hashlib.sha256(question_id.encode()).hexdigest(), 16) % 1000 < VALID_SHARE * 1000


def answer_one(question: dict[str, Any], settings: Settings, ollama: OllamaClient,
               today: dt.date) -> tuple[dict[str, Any], list[Call]]:
    """The teacher answers one question on a fresh copy of the index; returns the record and,
    when the answer is good, the model calls to learn from."""
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        shutil.copy2(settings.db_path, Path(tmp) / "beyondme.db")
        local = replace(settings, data_dir=Path(tmp))
        client = RecordingClient(ollama)
        with DocumentStore(local.db_path) as documents, HistoryStore(local.db_path) as history, \
                MemoryStore(local.db_path) as memory:
            ids_by_file = {d.original_name: d.id for d in documents.list(limit=1000)}
            retriever = Retriever(documents, client, local, memory)
            session = ChatSession(client, history, local, retriever=retriever, memory=memory, today=lambda: today)
            embed = lambda text: ollama.embed([text], model=local.embed_model)[0]  # noqa: E731
            session.tools = add_personal_tools(basic_tools(today=lambda: today), documents, memory, embed,
                                               lambda: session.conversation_id)
            first = 0
            if question.get("previous"):
                "".join(c.content for c in session.ask(question["previous"]))
                first = len(client.calls)
            asked = {k: v for k, v in question.items() if k != "previous"}
            result = evaluate(asked, session, ids_by_file)
            used = [r.name for r in session.last_tool_calls]
    tool_ok, tool_note = tools_ok(question, used)
    # For general questions "source_ok" checks the search step, not the answer: ignored here.
    source_ok = result["source_ok"] or bool(question.get("no_retrieval"))
    if source_ok:
        result["source_reason"] = ""
    good = result["answer_ok"] and source_ok and tool_ok
    notes = "; ".join(n for n in (result["answer_reason"], result["source_reason"], tool_note) if n)
    record = {"id": question["id"], "good": good, "notes": notes, "tools": used, "answer": result["answer"],
              "seconds": result["seconds"]}
    return record, client.calls[first:] if good else []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", default="gemma4:26b-mlx")
    parser.add_argument("--passes", type=int, default=2, help="answers per question (temperature 0.7)")
    parser.add_argument("--out", type=Path, default=WORK / "data")
    parser.add_argument("--only", nargs="*", help="question ids, for a quick try")
    args = parser.parse_args()

    spec = json.loads((HERE / "train_questions.json").read_text(encoding="utf-8"))
    today = dt.date.fromisoformat(spec["today"])
    questions = [q for q in spec["questions"] if not args.only or q["id"] in args.only]
    ollama = OllamaClient(Settings().server_url)
    base = WORK / "teacher-index"
    settings = Settings(data_dir=base, model=args.teacher, vision_model=args.teacher)

    if not settings.db_path.exists():
        print("Reading the training documents ...", file=sys.stderr)
        base.mkdir(parents=True, exist_ok=True)
        with DocumentStore(settings.db_path) as documents:
            ingestor = Ingestor(ollama, documents, settings)
            for path in sorted((HERE / "train_docs").glob("*.md")):
                result = ingestor.ingest(path)
                print(f"  {result.status:<9} {path.name} {result.message}", file=sys.stderr)

    run: list[dict[str, Any]] = []
    examples: dict[str, list[dict[str, Any]]] = {"train": [], "valid": []}
    seen: set[str] = set()
    args.out.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        # Written after every question, so a crash or a stop keeps what is done.
        for split, items in examples.items():
            with (args.out / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
                for item in items:
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        summary = {"date": dt.date.today().isoformat(), "teacher": args.teacher, "passes": args.passes,
                   "answers": len(run), "kept": sum(r["good"] for r in run),
                   "train_examples": len(examples["train"]), "valid_examples": len(examples["valid"]), "run": run}
        (args.out / "teacher_run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")

    for number in range(args.passes):
        for question in questions:
            try:
                record, calls = answer_one(question, settings, ollama, today)
            except LLMError as exc:  # e.g. the teacher wrote broken tool arguments
                record, calls = {"id": question["id"], "good": False, "notes": f"error: {exc}"[:200],
                                 "tools": [], "answer": "", "seconds": 0}, []
            record["pass"] = number
            run.append(record)
            shown = "" if record["good"] else f" | {record['answer'][:120]!r}"
            print(f"  {'KEEP' if record['good'] else 'DROP'} {number} {question['id']:<26} {record['seconds']:>5}s "
                  f"[{', '.join(record['tools'])}] {record['notes']}{shown}", file=sys.stderr)
            split = "valid" if is_valid(question["id"]) else "train"
            for call in calls:
                example = to_example(call)
                key = json.dumps(example, ensure_ascii=False, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    examples[split].append(example)
            save()

    kept = sum(r["good"] for r in run)
    print(f"\nKept {kept}/{len(run)} answers -> {len(examples['train'])} train and "
          f"{len(examples['valid'])} valid examples in {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
