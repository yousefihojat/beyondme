"""Audition: try candidate models on this computer before switching, like Phase 0 did.

Each candidate answers the benchmark (36 questions: facts, maths, German,
Persian, JSON, code) and the document evaluation (22 questions over the demo
documents, with tools). Speed and memory are measured with the real settings.
Candidates are downloaded one at a time; the ones that lose are removed again
unless the user keeps them. Results are saved in <data_dir>/auditions/.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from beyondme.advisor import DISK_MARGIN_GB, Catalog, assess
from beyondme.config import Settings
from beyondme.evaluation import model_bench, rag_eval
from beyondme.llm import LLMError, OllamaClient
from beyondme.machine import Machine, free_disk_gb

MIN_TOKENS_PER_SECOND = 8.0  # slower than this feels broken in a chat
Log = Callable[[str], None]


def questions_version() -> str:
    """Changes when the questions change, so old results are not compared with new ones."""
    digest = hashlib.sha256()
    for path in (model_bench.HERE / "questions.json", Path(rag_eval.__file__).parent / "rag_questions.json"):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


@dataclass
class Result:
    model: str
    benchmark: str = ""  # "34/36"
    documents: str = ""  # "22/22"
    tokens_per_second: float | None = None
    memory_gb: float | None = None
    score: float = 0.0  # 0-100, 40 % benchmark and 60 % documents
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def ratio(text: str) -> float:
        done, total = (int(x) for x in text.split("/"))
        return done / total if total else 0.0

    def finish(self) -> None:
        if not self.error and self.benchmark and self.documents:
            self.score = round(100 * (0.4 * self.ratio(self.benchmark) + 0.6 * self.ratio(self.documents)), 1)


@dataclass
class Report:
    results: list[Result]
    recommended: str | None
    current: str
    removed: list[str]
    skipped: dict[str, str]

    def table(self) -> str:
        lines = ["| Model | Benchmark | Documents | Speed | Memory | Score |", "|---|---|---|---|---|---|"]
        for r in sorted(self.results, key=lambda r: -r.score):
            mark = " (current)" if r.model == self.current else " (recommended)" if r.model == self.recommended else ""
            if r.error:
                lines.append(f"| {r.model}{mark} | error: {r.error} | | | | |")
                continue
            speed = f"{r.tokens_per_second:.0f} tok/s" if r.tokens_per_second else "?"
            memory = f"{r.memory_gb:.1f} GB" if r.memory_gb else "?"
            lines.append(f"| {r.model}{mark} | {r.benchmark} | {r.documents} | {speed} | {memory} | {r.score:.0f} |")
        return "\n".join(lines)


def recommend(results: list[Result], current: str) -> str | None:
    """The best scoring model that is fast enough; the current one wins ties."""
    good = [r for r in results if not r.error and (r.tokens_per_second or 0) >= MIN_TOKENS_PER_SECOND]
    if not good:
        return None
    return max(good, key=lambda r: (r.score, r.model == current, r.tokens_per_second or 0)).model


class Audition:
    def __init__(self, settings: Settings, client: OllamaClient, catalog: Catalog, machine: Machine,
                 log: Log = print, bench: Callable[..., dict[str, Any]] | None = None,
                 documents: Callable[..., dict[str, Any]] | None = None,
                 free_disk: Callable[[], float] = free_disk_gb) -> None:
        self.settings, self.client, self.catalog, self.machine, self.log = settings, client, catalog, machine, log
        self.free_disk = free_disk  # measured again before each download
        self.folder = settings.data_dir / "auditions"
        self._bench = bench or self._run_benchmark
        self._documents = documents or self._run_documents

    # -- the two tests -------------------------------------------------------------------

    def _run_benchmark(self, model: str) -> dict[str, Any]:
        client = model_bench.Ollama(self.settings.server_url)
        return model_bench.run_model(client, model, model_bench.load_questions(), num_ctx=self.settings.num_ctx,
                                     think=False, repeat=2, log=self.log)

    def demo_index(self) -> Path:
        """The demo documents, read once with the current reading model and reused for every candidate."""
        base = self.folder / "demo-index"
        settings = replace(self.settings, data_dir=base)
        if not settings.db_path.exists():
            self.log("Reading the demo documents once (about two minutes) ...")
            from beyondme.documents import DocumentStore
            from beyondme.ingest import Ingestor
            with DocumentStore(settings.db_path) as documents:
                rag_eval.ingest_demo(Ingestor(self.client, documents, settings), self.log)
        return base

    def _run_documents(self, model: str) -> dict[str, Any]:
        base = self.demo_index()
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            # A fresh copy per candidate: answers that save memories must not help the next model.
            shutil.copy2(base / "beyondme.db", Path(tmp) / "beyondme.db")
            settings = replace(self.settings, data_dir=Path(tmp), model=model)
            return rag_eval.run_rag_eval(settings, self.client, log=self.log)

    # -- one model ---------------------------------------------------------------------

    def saved(self, model: str) -> Result | None:
        path = self.folder / f"{model.replace(':', '_').replace('/', '_')}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("test_version") != questions_version():
            return None
        return Result(**{k: v for k, v in data["result"].items() if k in Result.__dataclass_fields__})

    def _save(self, result: Result) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{result.model.replace(':', '_').replace('/', '_')}.json"
        payload = {"date": dt.date.today().isoformat(), "test_version": questions_version(),
                   "machine": self.machine.describe(), "result": result.__dict__}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    def evaluate(self, model: str) -> Result:
        result = Result(model)
        try:
            bench = self._bench(model)
            result.benchmark = bench["score"]
            result.tokens_per_second = bench.get("gen_tok_s")
            result.memory_gb = bench.get("memory_gb")
            result.details["benchmark"] = {k: bench.get(k) for k in ("score_en", "score_de", "score_fa",
                                                                     "prefill_tok_s", "ttft_s", "load_s")}
            docs = self._documents(model)
            summary = docs["summary"]
            result.documents = f"{summary['passed']}/{summary['total']}"
            result.details["failed_documents"] = [r["id"] for r in docs["results"]
                                                  if not (r["answer_ok"] and r["source_ok"])]
        except (LLMError, RuntimeError, OSError, KeyError) as exc:
            result.error = str(exc)[:200]
        result.finish()
        if not result.error:
            self._save(result)
        return result

    # -- the whole audition --------------------------------------------------------------

    def run(self, candidates: list[str], *, baseline: bool = True, keep: bool = False,
            confirm: Callable[[str], bool] = lambda question: True) -> Report:
        current = self.settings.model
        installed = self.client.installed_sizes()
        results: list[Result] = []
        pulled: list[str] = []
        skipped: dict[str, str] = {}

        if baseline and current not in candidates:
            saved = self.saved(current)
            if saved:
                self.log(f"Current model {current}: using the saved result ({saved.benchmark}, {saved.documents}).")
                results.append(saved)
            else:
                self.log(f"Testing the current model {current} first, as the baseline ...")
                results.append(self.evaluate(current))

        for name in candidates:
            entry = self.catalog.get(name)
            if entry and (entry.engine == "whisper" or "embed" in entry.roles):
                skipped[name] = "speech and search models are not auditioned with chat questions"
                continue
            if entry:
                fit = assess(entry, self.machine, set(installed))
                if fit.verdict in ("too-big", "wrong-engine"):
                    skipped[name] = fit.explain(self.machine)
                    continue
            if name not in installed and f"{name}:latest" not in installed:  # Ollama adds ":latest"
                size = entry.download_gb if entry else 0
                free = self.free_disk()
                if entry and free < size + DISK_MARGIN_GB:
                    skipped[name] = f"needs {size + DISK_MARGIN_GB:.0f} GB free disk, {free:.0f} GB free"
                    continue
                if not confirm(f"Download {name} ({size:.1f} GB) for the test?"):
                    skipped[name] = "download declined"
                    continue
                self.log(f"Downloading {name} ...")
                try:
                    self._pull(name)
                except LLMError as exc:
                    skipped[name] = str(exc)
                    continue
                pulled.append(name)
            self.log(f"Testing {name} ...")
            results.append(self.evaluate(name))

        best = recommend(results, current)
        removed = []
        if not keep:
            for name in pulled:
                if name != best:
                    try:
                        self.client.delete(name)
                        removed.append(name)
                    except LLMError as exc:
                        self.log(f"Could not remove {name}: {exc}")
        return Report(results=results, recommended=best, current=current, removed=removed, skipped=skipped)

    def _pull(self, name: str) -> None:
        shown = {"step": -1}

        def progress(status: str, done: int, total: int) -> None:
            if total:
                step = done * 10 // total
                if step > shown["step"]:
                    shown["step"] = step
                    self.log(f"  {status} {done / 1e9:.1f} of {total / 1e9:.1f} GB")

        self.client.pull(name, progress)
