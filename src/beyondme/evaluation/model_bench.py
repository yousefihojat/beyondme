"""Benchmark local models served by Ollama: speed, memory and answer quality.

Usage:
    uv run python -m benchmarks.model_bench                      # all installed models
    uv run python -m benchmarks.model_bench --models gemma4:12b-mlx qwen3.8:27b-mlx

The model manager (`beyondme models try`) runs the same test through run_model().

Only talks to the local Ollama server (default http://127.0.0.1:11434).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from beyondme.evaluation.checks import check_answer

HERE = Path(__file__).parent
RESULTS_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "results"


def load_questions() -> dict[str, Any]:
    return json.loads((HERE / "questions.json").read_text(encoding="utf-8"))


def _stderr(text: str) -> None:
    print(text, file=sys.stderr)

SPEED_PROMPT = "Write a story of about 250 words about a cat who learns to cook."
LONG_CONTEXT_PARAGRAPH = (
    "The household keeps receipts, warranty cards, contracts and letters in one folder. "
    "Every month the folder is sorted by date, and expired documents are archived. "
    "Important dates such as ID card expiry, insurance renewals and rent increases are noted on a calendar. "
)

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "merchant": {"type": "string"},
        "date": {"type": "string"},
        "total": {"type": "number"},
        "currency": {"type": "string"},
    },
    "required": ["merchant", "date", "total", "currency"],
}


class Ollama:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def _request(self, path: str, payload: dict[str, Any] | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data else "GET",
        )
        return urllib.request.urlopen(req, timeout=600)

    def get(self, path: str) -> dict[str, Any]:
        with self._request(path) as resp:
            return json.load(resp)

    def chat(self, model: str, prompt: str, *, options: dict[str, Any], think: bool | None,
             fmt: dict[str, Any] | None = None, keep_alive: str = "10m") -> dict[str, Any]:
        """Streamed chat call. Returns content, final stats and wall-clock time to first token."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "options": options,
            "keep_alive": keep_alive,
        }
        if think is not None:
            payload["think"] = think
        if fmt is not None:
            payload["format"] = fmt
        started = time.perf_counter()
        first_token = None
        parts: list[str] = []
        final: dict[str, Any] = {}
        with self._request("/api/chat", payload) as resp:
            for line in resp:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                content = chunk.get("message", {}).get("content", "")
                if content and first_token is None:
                    first_token = time.perf_counter() - started
                parts.append(content)
                if chunk.get("done"):
                    final = chunk
        return {
            "content": "".join(parts),
            "ttft_s": first_token,
            "wall_s": time.perf_counter() - started,
            "stats": {k: v for k, v in final.items() if k.endswith(("_count", "_duration"))},
        }

    def unload(self, model: str) -> None:
        payload = {"model": model, "messages": [], "keep_alive": 0, "stream": False}
        with self._request("/api/chat", payload):
            pass


def host_info() -> dict[str, Any]:
    def sysctl(key: str) -> str:
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    mem = sysctl("hw.memsize")
    return {
        "chip": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "memory_gb": round(int(mem) / 2**30) if mem.isdigit() else None,
        "os": f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0] else platform.platform(),
    }


def tokens_per_second(count: int | None, duration_ns: int | None) -> float | None:
    if not count or not duration_ns:
        return None
    return round(count / (duration_ns / 1e9), 1)


class ModelRun:
    def __init__(self, client: Ollama, model: str, num_ctx: int, think: bool | None) -> None:
        self.client, self.model, self.think = client, model, think
        self.options = {"temperature": 0, "seed": 42, "num_ctx": num_ctx}
        if think:
            # Greedy decoding (temperature 0) makes thinking models loop endlessly.
            self.options.update({"temperature": 0.6, "top_p": 0.95})

    def chat(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        options = {**self.options, **kwargs.pop("options", {})}
        try:
            return self.client.chat(self.model, prompt, options=options, think=self.think, **kwargs)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            if self.think is not None and "think" in body.lower():
                # Model does not support the think switch; run without it from now on.
                self.think = None
                return self.client.chat(self.model, prompt, options=options, think=None, **kwargs)
            raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def run_model(client: Ollama, model: str, questions: dict[str, Any], *, num_ctx: int,
              think: bool | None, repeat: int, log: Callable[[str], None] = _stderr) -> dict[str, Any]:
    runner = ModelRun(client, model, num_ctx, think)
    result: dict[str, Any] = {"model": model}

    log(f"\n=== {model}")
    load = runner.chat("Say OK.", options={"num_predict": 5})
    result["load_s"] = round(load["stats"].get("load_duration", 0) / 1e9, 1)

    running = {m["name"]: m for m in client.get("/api/ps").get("models", [])}
    info = running.get(model, {})
    result["memory_gb"] = round(info.get("size", 0) / 1e9, 1) or None
    result["gpu_share"] = round(info["size_vram"] / info["size"], 2) if info.get("size") else None

    gen_speeds, ttfts = [], []
    for i in range(repeat):
        out = runner.chat(SPEED_PROMPT, options={"num_predict": 300})
        s = out["stats"]
        gen_speeds.append(tokens_per_second(s.get("eval_count"), s.get("eval_duration")))
        ttfts.append(out["ttft_s"])
        log(f"  speed run {i + 1}: {gen_speeds[-1]} tok/s")
    result["gen_tok_s"] = _median(gen_speeds)
    result["ttft_s"] = _median(ttfts, digits=2)

    long_prompt = LONG_CONTEXT_PARAGRAPH * 60 + "\nSummarize the text above in one sentence."
    out = runner.chat(long_prompt, options={"num_predict": 60})
    s = out["stats"]
    result["prompt_tokens"] = s.get("prompt_eval_count")
    result["prefill_tok_s"] = tokens_per_second(s.get("prompt_eval_count"), s.get("prompt_eval_duration"))
    result["long_ttft_s"] = round(out["ttft_s"], 2) if out["ttft_s"] else None

    answers = []
    for q in questions["questions"]:
        prompt = q["prompt"].format(**questions["documents"])
        try:
            limit = 4096 if runner.think else q.get("max_tokens", 400)
            schema = q.get("json_schema", JSON_SCHEMA) if q.get("json") else None
            out = runner.chat(prompt, fmt=schema, options={"num_predict": limit})
            content, error, seconds = out["content"], None, round(out["wall_s"], 1)
        except RuntimeError as exc:
            content, error, seconds = "", str(exc), None
        passed, reason = check_answer(content, q["check"]) if not error else (False, error)
        answers.append({"id": q["id"], "lang": q["lang"], "category": q["category"], "passed": passed,
                        "reason": reason, "seconds": seconds, "answer": content.strip()[:500]})
        log(f"  {'PASS' if passed else 'FAIL'} {q['id']} {reason}")

    result["answers"] = answers
    result["score"] = f"{sum(a['passed'] for a in answers)}/{len(answers)}"
    result["median_answer_s"] = _median([a["seconds"] for a in answers])
    for lang in ("en", "de", "fa"):
        subset = [a for a in answers if a["lang"] == lang]
        result[f"score_{lang}"] = f"{sum(a['passed'] for a in subset)}/{len(subset)}"
    result["think"] = runner.think

    client.unload(model)
    return result


def _median(values: list[float | None], digits: int = 1) -> float | None:
    clean = sorted(v for v in values if v is not None)
    return round(clean[len(clean) // 2], digits) if clean else None


def markdown_table(results: list[dict[str, Any]]) -> str:
    cols = [
        ("Model", "model"), ("Gen tok/s", "gen_tok_s"), ("Prefill tok/s", "prefill_tok_s"),
        ("TTFT s", "ttft_s"), ("TTFT long s", "long_ttft_s"), ("Load s", "load_s"),
        ("Memory GB", "memory_gb"), ("GPU", "gpu_share"), ("Median answer s", "median_answer_s"), ("Score", "score"),
        ("EN", "score_en"), ("DE", "score_de"), ("FA", "score_fa"),
    ]
    lines = ["| " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['model']} | error: {r['error']} |")
            continue
        lines.append("| " + " | ".join(str(r.get(k, "")) for _, k in cols) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", help="Ollama model tags (default: all installed)")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--repeat", type=int, default=3, help="speed runs per model")
    parser.add_argument("--think", action="store_true", help="let reasoning models think (slower)")
    parser.add_argument("--out", type=Path, help="result JSON path")
    args = parser.parse_args()

    client = Ollama(args.url)
    models = args.models or sorted(m["name"] for m in client.get("/api/tags")["models"])
    if not models:
        print("No models installed. Pull one with: ollama pull <model>", file=sys.stderr)
        return 1
    questions = load_questions()

    results = []
    for model in models:
        try:
            results.append(run_model(client, model, questions, num_ctx=args.num_ctx,
                                     think=True if args.think else False, repeat=args.repeat))
        except (RuntimeError, urllib.error.URLError, TimeoutError) as exc:
            print(f"  ERROR {model}: {exc}", file=sys.stderr)
            results.append({"model": model, "error": str(exc)})

    report = {
        "date": dt.date.today().isoformat(),
        "host": host_info(),
        "ollama": client.get("/api/version").get("version"),
        "settings": {"num_ctx": args.num_ctx, "repeat": args.repeat, "think": args.think, "temperature": 0},
        "results": results,
    }
    out = args.out or RESULTS_DIR / f"{report['date']}-{report['host']['chip'].replace(' ', '-').lower()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(markdown_table(results))
    print(f"\nSaved {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
