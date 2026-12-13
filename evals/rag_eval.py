"""Evaluate answering from documents: right answer, right source.

Usage:
    uv run python -m evals.rag_eval                     # fresh temp data folder, reads all demo documents
    uv run python -m evals.rag_eval --data-dir /tmp/x   # reuse a folder (reads the demo documents only once)

Talks only to the local Ollama server. Uses only the made-up files in demo_data/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from benchmarks.checks import check_answer
from beyondme.chat import ChatSession
from beyondme.config import Settings
from beyondme.documents import DocumentStore
from beyondme.history import HistoryStore
from beyondme.ingest import Ingestor
from beyondme.llm import OllamaClient
from beyondme.memory import MemoryStore
from beyondme.rag import Retriever, cited_ids
from beyondme.tools import add_personal_tools, basic_tools

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo_data"
RESULTS = Path(__file__).resolve().parent / "results"


def ingest_demo(ingestor: Ingestor) -> None:
    files = sorted(p for p in DEMO.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".pdf"))
    for path in files:
        result = ingestor.ingest(path)
        print(f"  {result.status:<9} {path.name} {result.message}", file=sys.stderr)


def evaluate(question: dict[str, Any], session: ChatSession, ids_by_file: dict[str, int]) -> dict[str, Any]:
    if question.get("previous"):
        "".join(c.content for c in session.ask(question["previous"]))
    started = time.perf_counter()
    answer = "".join(c.content for c in session.ask(question["question"]))
    seconds = time.perf_counter() - started
    provided = [s.document.id for s in session.last_sources]
    cited = [i for i in cited_ids(answer) if i in provided]
    expected = {ids_by_file[name] for name in question["sources"] if name in ids_by_file}

    answer_ok, reason = check_answer(answer, question["check"])
    if question.get("sources_optional"):
        source_ok, source_note = True, ""
    elif expected:
        source_ok = bool(expected & set(cited))
        source_note = "" if source_ok else f"expected one of {sorted(expected)}, cited {cited or 'none'}"
    elif question.get("no_retrieval"):
        source_ok = not provided
        source_note = "" if source_ok else f"documents were added: {provided}"
    else:
        source_ok = not cited
        source_note = "" if source_ok else f"cited {cited} for something not in the documents"
    return {"id": question["id"], "lang": question["lang"], "answer_ok": answer_ok, "answer_reason": reason,
            "source_ok": source_ok, "source_reason": source_note, "provided": provided, "cited": cited,
            "tools": [r.name for r in session.last_tool_calls],
            "seconds": round(seconds, 1), "answer": answer.strip()[:600]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, help="data folder to use (kept); default: a temporary one")
    parser.add_argument("--model", default=Settings().model)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--today", type=dt.date.fromisoformat, default=dt.date(2026, 12, 13),
                        help="fixed 'today' so date answers can be repeated (default 2026-12-13)")
    args = parser.parse_args()

    tmp = None
    if args.data_dir is None:
        tmp = tempfile.TemporaryDirectory()
        args.data_dir = Path(tmp.name)
    settings = Settings(data_dir=args.data_dir, model=args.model)
    client = OllamaClient(settings.server_url)
    questions = json.loads((Path(__file__).parent / "rag_questions.json").read_text(encoding="utf-8"))["questions"]

    with DocumentStore(settings.db_path) as documents, HistoryStore(settings.db_path) as history, \
            MemoryStore(settings.db_path) as memory:
        if documents.count() == 0:
            print("Reading the demo documents ...", file=sys.stderr)
            ingest_demo(Ingestor(client, documents, settings))
        ids_by_file = {d.original_name: d.id for d in documents.list(limit=1000)}
        retriever = Retriever(documents, client, settings, memory)
        embed = lambda text: client.embed([text], model=settings.embed_model)[0]  # noqa: E731

        results = []
        for question in questions:
            session = ChatSession(client, history, settings, retriever=retriever, memory=memory,
                                  today=lambda: args.today)
            session.tools = add_personal_tools(basic_tools(today=lambda: args.today), documents, memory, embed,
                                               lambda: session.conversation_id)
            result = evaluate(question, session, ids_by_file)
            results.append(result)
            mark = "PASS" if result["answer_ok"] and result["source_ok"] else "FAIL"
            notes = "; ".join(n for n in (result["answer_reason"], result["source_reason"]) if n)
            tools = f" [{', '.join(result['tools'])}]" if result["tools"] else ""
            print(f"  {mark} {result['id']:<24} {result['seconds']:>5}s{tools}  {notes}", file=sys.stderr)

    passed = sum(r["answer_ok"] and r["source_ok"] for r in results)
    report = {
        "date": dt.date.today().isoformat(), "model": settings.model, "embed_model": settings.embed_model,
        "summary": {"passed": passed, "total": len(results),
                    "answers_ok": sum(r["answer_ok"] for r in results),
                    "sources_ok": sum(r["source_ok"] for r in results)},
        "results": results,
    }
    out = args.out or RESULTS / f"{report['date']}-rag-{settings.model.replace(':', '_')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    s = report["summary"]
    print(f"\n{passed}/{len(results)} passed (answers {s['answers_ok']}, sources {s['sources_ok']}) - saved {out}")
    if tmp:
        tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
