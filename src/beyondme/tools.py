"""Tools the model can call: exact math, dates, spending, deadlines, decisions, memory.

Language models are unreliable at arithmetic and date counting (see
docs/adr/0001-models.md), so these are done in code. Every tool returns
plain JSON-serializable data or {"error": "..."}.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal, DivisionByZero, InvalidOperation, localcontext
from typing import Any

from beyondme.dates import gregorian_to_jalali, parse_date
from beyondme.text import normalize_digits

ToolHandler = Callable[..., Any]


class ToolError(ValueError):
    """A tool was called with arguments it cannot use."""


# -- calculator ------------------------------------------------------------------

_OPERATORS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_FUNCTIONS: dict[str, Callable[..., Decimal]] = {
    "round": lambda x, n=Decimal(0): round(x, int(n)), "abs": abs,
    "min": lambda *xs: min(xs), "max": lambda *xs: max(xs), "sum": lambda *xs: sum(xs, Decimal(0)),
}


def calculate(expression: str) -> dict[str, Any]:
    """Evaluate plain arithmetic exactly (decimal math). No names, no code."""
    source = normalize_digits(expression).replace("×", "*").replace("÷", "/").replace("^", "**")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"not a valid calculation: {expression!r}") from exc

    def evaluate(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Decimal(str(node.value))
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or right != right.to_integral_value()):
                raise ToolError("only whole powers up to 100 are allowed")
            return _OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS
                and not node.keywords):
            return _FUNCTIONS[node.func.id](*(evaluate(a) for a in node.args))
        raise ToolError(f"only numbers, + - * / // % ** and round/abs/min/max/sum are allowed: {expression!r}")

    with localcontext() as ctx:
        ctx.prec = 34
        try:
            result = evaluate(tree)
        except (DivisionByZero, InvalidOperation, ZeroDivisionError) as exc:
            raise ToolError("division by zero or invalid number") from exc
    normalized = result.quantize(Decimal(1)) if result == result.to_integral_value() else result.normalize()
    return {"expression": expression, "result": format(normalized, "f")}


# -- dates -----------------------------------------------------------------------


def _date(text: str, today: dt.date) -> dt.date:
    if text.strip().lower() in ("today", "heute", "امروز", ""):
        return today
    date = parse_date(text)
    if date is None:
        raise ToolError(f"cannot read the date {text!r}; use YYYY-MM-DD, DD.MM.YYYY or a Jalali date like 1405/08/20")
    return date


def _describe_date(date: dt.date) -> dict[str, Any]:
    jy, jm, jd = gregorian_to_jalali(date)
    return {"date": date.isoformat(), "weekday": date.strftime("%A"), "jalali": f"{jy:04d}/{jm:02d}/{jd:02d}"}


def days_between(start: str, end: str, *, today: dt.date) -> dict[str, Any]:
    a, b = _date(start, today), _date(end, today)
    days = (b - a).days
    return {"start": _describe_date(a), "end": _describe_date(b), "days": days,
            "weeks_and_days": _weeks_and_days(abs(days))}


def _weeks_and_days(days: int) -> str:
    weeks, rest = divmod(days, 7)
    return f"{weeks} week{'s' * (weeks != 1)} and {rest} day{'s' * (rest != 1)}"


def add_days(date: str, days: int, *, today: dt.date) -> dict[str, Any]:
    result = _date(date, today) + dt.timedelta(days=int(days))
    return _describe_date(result)


def convert_date(date: str, *, today: dt.date) -> dict[str, Any]:
    """Any supported date (Gregorian or Jalali) in both calendars."""
    return _describe_date(_date(date, today))


# -- decisions -------------------------------------------------------------------


def decision_matrix(criteria: list[dict[str, Any]], options: list[dict[str, Any]],
                    exclude: list[str] | None = None) -> dict[str, Any]:
    weights = {str(c["name"]): float(c["weight"]) for c in criteria}
    if not weights or sum(weights.values()) <= 0:
        raise ToolError("criteria need positive weights")
    total_weight = sum(weights.values())
    excluded = {e.lower() for e in exclude or []}
    ranking = []
    for option in options:
        name = str(option["name"])
        scores = {str(k): float(v) for k, v in (option.get("scores") or {}).items()}
        missing = [c for c in weights if c not in scores]
        if missing:
            raise ToolError(f"option {name!r} has no score for {', '.join(missing)}")
        score = sum(weights[c] * scores[c] for c in weights) / total_weight
        ranking.append({"option": name, "score": round(score, 4), "excluded": name.lower() in excluded})
    ranking.sort(key=lambda r: (r["excluded"], -r["score"]))
    allowed = [r for r in ranking if not r["excluded"]]
    return {"ranking": ranking, "best": allowed[0]["option"] if allowed else None,
            "note": "weights were normalized to sum to 1" if abs(total_weight - 1) > 1e-9 else ""}


# -- the toolbox ------------------------------------------------------------------


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def definition(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def _params(required: list[str], **properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    result: Any


@dataclass
class ToolBox:
    tools: dict[str, Tool] = field(default_factory=dict)
    today: Callable[[], dt.date] = dt.date.today

    def add(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def definitions(self) -> list[dict[str, Any]]:
        return [t.definition() for t in self.tools.values()]

    def run(self, name: str, arguments: dict[str, Any] | str | None) -> ToolCallRecord:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                arguments = {}
        arguments = dict(arguments or {})
        tool = self.tools.get(name)
        if tool is None:
            return ToolCallRecord(name, arguments, {"error": f"unknown tool {name!r}"})
        try:
            result = tool.handler(**arguments)
        except (ToolError, TypeError, KeyError, ValueError) as exc:
            result = {"error": str(exc)}
        return ToolCallRecord(name, arguments, result)


def basic_tools(today: Callable[[], dt.date] = dt.date.today) -> ToolBox:
    """Tools that need no stored data: calculator, dates, decision matrix."""
    box = ToolBox(today=today)
    box.add(Tool("calculate", "Exact arithmetic. Use it for every sum, difference, percentage or other "
                 "calculation instead of calculating yourself.",
                 _params(["expression"], expression={"type": "string", "description":
                                                     "plain numbers with . as decimal point, e.g. (740.50 + 25) * 12"}),
                 calculate))
    box.add(Tool("days_between", "Exact number of days between two dates (Gregorian like 2027-03-01 or "
                 "01.03.2027, or Jalali like 1406/01/15). Use 'today' for today.",
                 _params(["start", "end"], start={"type": "string"}, end={"type": "string"}),
                 lambda start, end: days_between(start, end, today=box.today())))
    box.add(Tool("add_days", "The date a number of days after (or before, if negative) a date.",
                 _params(["date", "days"], date={"type": "string"}, days={"type": "integer"}),
                 lambda date, days: add_days(date, days, today=box.today())))
    box.add(Tool("convert_date", "Show a date in both the Gregorian and the Jalali (Persian) calendar, with weekday.",
                 _params(["date"], date={"type": "string"}),
                 lambda date: convert_date(date, today=box.today())))
    box.add(Tool("decision_matrix", "Rank options by weighted criteria. Use it for decisions with several options "
                 "and criteria. Put options that break a hard limit (e.g. over budget) into exclude.",
                 _params(["criteria", "options"],
                         criteria={"type": "array", "items": {"type": "object", "properties": {
                             "name": {"type": "string"}, "weight": {"type": "number"}}}},
                         options={"type": "array", "items": {"type": "object", "properties": {
                             "name": {"type": "string"}, "scores": {"type": "object"}}}},
                         exclude={"type": "array", "items": {"type": "string"}}),
                 decision_matrix))
    return box


# -- tools over the user's own data ---------------------------------------------------


def _money(value: Decimal) -> str:
    """245000 stays 245000, 22.8 becomes 22.80; more than two decimals are kept."""
    if value == value.to_integral_value():
        return format(value.quantize(Decimal(1)), "f")
    value = value.normalize()
    return format(value.quantize(Decimal("0.01")) if value.as_tuple().exponent >= -2 else value, "f")


def spending(documents: Any, start: str, end: str, shop: str | None = None, *, today: dt.date) -> dict[str, Any]:
    first, last = _date(start, today), _date(end, today)
    rows = documents.spending(first.isoformat(), last.isoformat(), shop or None)
    totals: dict[str, Decimal] = {}
    unique_totals: dict[str, Decimal] = {}
    seen: dict[tuple[Any, ...], int] = {}
    duplicates = []
    items = []
    for row in rows:
        currency = row["currency"] or "?"
        amount = Decimal(str(row["total"]))
        totals[currency] = totals.get(currency, Decimal(0)) + amount
        key = (row["doc_date_iso"], round(row["total"], 2), currency, (row["issuer"] or row["title"] or "").lower())
        if key in seen:
            duplicates.append({"document_id": row["id"], "same_as": seen[key]})
        else:
            seen[key] = row["id"]
            unique_totals[currency] = unique_totals.get(currency, Decimal(0)) + amount
        items.append({"document_id": row["id"], "date": row["doc_date_iso"], "shop": row["issuer"] or row["title"],
                      "total": _money(amount), "currency": currency})
    result: dict[str, Any] = {
        "period": f"{first.isoformat()} to {last.isoformat()}", "filter": shop or None, "count": len(rows),
        "totals": {c: _money(v) for c, v in totals.items()}, "items": items[:30],
    }
    if duplicates:
        result["possible_duplicates"] = duplicates
        result["totals_without_duplicates"] = {c: _money(v) for c, v in unique_totals.items()}
    return result


def deadlines(documents: Any, within_days: int = 365, *, today: dt.date) -> dict[str, Any]:
    items = []
    for row in documents.with_expiry():
        days_left = (dt.date.fromisoformat(row["expiry_date_iso"]) - today).days
        if -60 <= days_left <= within_days:
            items.append({"document_id": row["id"], "type": row["doc_type"], "title": row["title"],
                          "holder": row["holder"], "date": row["expiry_date_iso"], "printed_as": row["expiry_date"],
                          "days_left": days_left, "status": "overdue" if days_left < 0 else
                          "today" if days_left == 0 else "upcoming"})
    return {"today": today.isoformat(), "within_days": within_days, "items": items}


def add_personal_tools(box: ToolBox, documents: Any, memory: Any, embed: Callable[[str], list[float]],
                       conversation_id: Callable[[], int | None]) -> ToolBox:
    """Tools over the user's documents and memories."""
    if documents is not None:
        box.add(Tool("spending", "Exact spending from the user's receipts and invoices in a date range, optionally "
                     "only for one shop or word. Totals are computed in code, per currency, and possible duplicate "
                     "receipts are reported. Cite the documents as [#id].",
                     _params(["start", "end"], start={"type": "string", "description": "first day, e.g. 2026-11-01"},
                             end={"type": "string", "description": "last day, e.g. 2026-11-30"},
                             shop={"type": "string", "description": "optional shop name or word"}),
                     lambda start, end, shop=None: spending(documents, start, end, shop, today=box.today())))
        box.add(Tool("deadlines", "Documents that expire or have a deadline soon (or were due recently), with the "
                     "exact number of days left. Use it for questions about expiry dates and deadlines.",
                     _params([], within_days={"type": "integer", "description": "look ahead this many days, default 365"}),
                     lambda within_days=365: deadlines(documents, int(within_days), today=box.today())))
    if memory is not None:
        def remember(fact: str) -> dict[str, Any]:
            memory_id, new = memory.remember(fact, embed(fact), conversation_id())
            return {"memory_id": memory_id, "saved": fact, "status": "new" if new else "updated"}

        def forget(memory_id: int) -> dict[str, Any]:
            return {"memory_id": int(memory_id), "forgotten": memory.forget(int(memory_id))}

        box.add(Tool("remember", "Save a lasting fact about the user for future conversations (preferences, people, "
                     "places, plans). Use it when the user tells you such a fact or asks you to remember something. "
                     "Write the fact in one short sentence in the user's language.",
                     _params(["fact"], fact={"type": "string"}), remember))
        box.add(Tool("forget", "Delete a saved memory by its id, when the user asks to forget it or says it is wrong.",
                     _params(["memory_id"], memory_id={"type": "integer"}), forget))
    return box
