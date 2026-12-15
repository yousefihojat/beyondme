"""Answer checks for the model benchmark.

Answers come in German, English and Persian, so numbers can use Persian
digits, Persian separators, German decimal commas or English decimal points.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

# Persian (U+06F0..U+06F9) and Arabic-Indic (U+0660..U+0669) digits to ASCII.
_DIGITS = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}
_DIGITS.update({ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")})
_DIGITS[0x066C] = ""  # Arabic thousands separator
_DIGITS[0x066B] = "."  # Arabic decimal separator

_NUMBER_TOKEN = re.compile(r"\d[\d.,']*\d|\d")
_GROUPED = {",": re.compile(r"^\d{1,3}(,\d{3})+$"), ".": re.compile(r"^\d{1,3}(\.\d{3})+$")}

_STOPWORDS = {
    "de": {"der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "für", "auf", "den", "dem", "zu", "von", "es", "sie", "ich", "wird", "oder"},
    "en": {"the", "and", "is", "a", "an", "of", "to", "in", "it", "for", "on", "with", "that", "this", "are", "or", "be", "you", "was", "as"},
}


def normalize_digits(text: str) -> str:
    return text.translate(_DIGITS)


def _interpret(token: str) -> set[float]:
    token = token.replace("'", "")
    has_comma, has_dot = "," in token, "." in token
    if has_comma and has_dot:
        decimal = "," if token.rfind(",") > token.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        return {float(token.replace(thousands, "").replace(decimal, "."))}
    for sep in (",", "."):
        if sep in token:
            values = set()
            if _GROUPED[sep].match(token):
                values.add(float(token.replace(sep, "")))
            if token.count(sep) == 1:
                values.add(float(token.replace(sep, ".")))
            return values
    return {float(token)}


def extract_numbers(text: str) -> list[set[float]]:
    """Every number token in the text, each with all plausible readings."""
    return [_interpret(t) for t in _NUMBER_TOKEN.findall(normalize_digits(text))]


def check_number(answer: str, expected: float, max_numbers: int = 3) -> bool:
    numbers = extract_numbers(answer)
    if not numbers or len(numbers) > max_numbers:
        return False
    return any(abs(v - expected) < 0.005 for readings in numbers for v in readings)


def detect_language(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "unknown"
    arabic_script = sum(1 for c in letters if "؀" <= c <= "ۿ" or "ﭐ" <= c <= "﻿")
    if arabic_script / len(letters) > 0.6:
        return "fa"
    words = re.findall(r"[a-zäöüß]+", text.lower())
    scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else "unknown"


def _parse_json(answer: str) -> dict[str, Any] | None:
    start, end = answer.find("{"), answer.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(answer[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _check_field(value: Any, rule: dict[str, Any]) -> bool:
    text = normalize_digits(str(value)).lower()
    if "contains" in rule:
        return rule["contains"].lower() in text
    if "any" in rule:
        return any(option.lower() in text for option in rule["any"])
    if "number" in rule:
        return check_number(text, rule["number"], max_numbers=1)
    if "ints" in rule:
        found = [int(n) for n in re.findall(r"\d+", text)]
        return all(i in found for i in rule["ints"])
    raise ValueError(f"unknown field rule: {rule}")


def extract_code(answer: str) -> str:
    blocks = _CODE_BLOCK.findall(answer)
    return "\n\n".join(blocks) if blocks else answer


def run_python_tests(code: str, tests: str, timeout: float = 20) -> tuple[bool, str]:
    """Run model-written code plus our asserts in a separate, isolated Python process.

    The code comes from a local model answering a small, fixed task. It runs in a
    temporary directory with Python's isolated mode and a timeout.
    """
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "solution_test.py"
        script.write_text(code + "\n\n# --- benchmark tests ---\n" + tests + "\n", encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp, capture_output=True,
                                  text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if proc.returncode == 0:
        return True, ""
    last = (proc.stderr.strip().splitlines() or ["failed"])[-1]
    return False, last[:200]


_MARKUP = re.compile(r"\*\*|__|`")


def strip_markup(text: str) -> str:
    """Remove Markdown emphasis and code markers that hide words from the checks."""
    return _MARKUP.sub("", text)


def first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def _choices_in(text: str, options: list[str]) -> set[str]:
    return {o for o in options if re.search(rf"(?<!\w){re.escape(o)}(?!\w)", text)}


def check_answer(answer: str, check: dict[str, Any]) -> tuple[bool, str]:
    """Return (passed, short reason).

    Models often put the answer on the first line and add an explanation below,
    even when asked for the answer only. For number and choice checks the first
    line alone is accepted when the whole answer is ambiguous.
    """
    kind = check["type"]
    if kind in ("number", "choice", "contains_any"):
        answer = strip_markup(answer)
    if kind == "number":
        limit = check.get("max_numbers", 3)
        ok = (check_number(answer, check["value"], max_numbers=limit)
              or check_number(first_line(answer), check["value"], max_numbers=limit))
        return ok, "" if ok else f"expected {check['value']}"
    if kind == "language":
        lang = detect_language(answer)
        ok = lang == check["lang"] and len(answer.strip()) >= check.get("min_chars", 20)
        return ok, "" if ok else f"detected {lang}"
    if kind == "python_tests":
        if not answer.strip():
            return False, "no code"
        return run_python_tests(extract_code(answer), check["tests"])
    if kind == "choice":
        found = _choices_in(answer, check["options"])
        if found != {check["expected"]}:
            first = _choices_in(first_line(answer), check["options"])
            found = first or found
        ok = found == {check["expected"]}
        return ok, "" if ok else f"expected only {check['expected']}, found {sorted(found) or 'none'}"
    if kind == "contains_all":
        text = normalize_digits(strip_markup(answer)).lower()
        missing = [group[0] for group in check["all"] if not any(option.lower() in text for option in group)]
        return not missing, "" if not missing else "missing: " + ", ".join(missing)
    if kind == "contains_any":
        text = normalize_digits(answer).lower()
        if not any(word.lower() in text for word in check["any"]):
            return False, "missing expected wording"
        if "forbid_regex" in check and re.search(check["forbid_regex"], text):
            return False, "contains invented data"
        if "lang" in check and detect_language(answer) != check["lang"]:
            return False, f"wrong language ({detect_language(answer)})"
        return True, ""
    if kind == "json":
        data = _parse_json(answer)
        if data is None:
            return False, "no valid JSON"
        lowered = {str(k).lower(): v for k, v in data.items()}
        failed = [k for k, rule in check["fields"].items() if k not in lowered or not _check_field(lowered[k], rule)]
        return not failed, "" if not failed else "wrong: " + ", ".join(failed)
    raise ValueError(f"unknown check type: {kind}")
