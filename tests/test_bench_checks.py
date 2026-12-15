import json
from pathlib import Path

import pytest

from beyondme.evaluation.checks import check_answer, check_number, detect_language, normalize_digits


def test_persian_digits_are_normalized():
    assert normalize_digits("۲۴۵٬۰۰۰") == "245000"
    assert normalize_digits("۱۲٫۵") == "12.5"


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("23.47", 23.47),
        ("The total is 23.47 USD.", 23.47),
        ("11,40", 11.40),
        ("11,40 EUR", 11.40),
        ("۲۴۵٬۰۰۰", 245000),
        ("245,000", 245000),
        ("245.000", 245000),
        ("1.234,56", 1234.56),
        ("1,234.56", 1234.56),
        ("۳۲۰", 320),
    ],
)
def test_number_check_accepts_all_formats(answer, expected):
    assert check_number(answer, expected)


def test_number_check_rejects_wrong_or_dumped_numbers():
    assert not check_number("23.48", 23.47)
    assert not check_number("1.29 2.49 3.99 12.90 23.47", 23.47)


@pytest.mark.parametrize(
    "text, lang",
    [
        ("Man sollte Kassenbons aufbewahren, weil sie für die Garantie wichtig sind.", "de"),
        ("You should keep receipts because they are needed for returns and the warranty.", "en"),
        ("رسیدها برای پیگیری هزینه‌ها و گارانتی مهم هستند.", "fa"),
    ],
)
def test_language_detection(text, lang):
    assert detect_language(text) == lang


def test_json_check():
    check = {
        "type": "json",
        "fields": {
            "merchant": {"contains": "ستاره"},
            "date": {"ints": [1405, 8, 20]},
            "total": {"number": 245000},
            "currency": {"any": ["تومان", "toman"]},
        },
    }
    good = '```json\n{"merchant": "فروشگاه ستاره", "date": "۱۴۰۵/۰۸/۲۰", "total": 245000, "currency": "تومان"}\n```'
    assert check_answer(good, check) == (True, "")
    ok, reason = check_answer('{"merchant": "x", "date": "1405/08/20", "total": 245000, "currency": "toman"}', check)
    assert not ok and "merchant" in reason


def test_choice_check():
    check = {"type": "choice", "options": ["A", "B"], "expected": "A"}
    assert check_answer("A", check)[0]
    assert check_answer("Laptop A.", check)[0]
    assert not check_answer("B", check)[0]
    assert not check_answer("A or B", check)[0]


def test_contains_any_check():
    check = {"type": "contains_any", "any": ["not "], "forbid_regex": r"\+?\d[\d /-]{6,}\d"}
    assert check_answer("The contract does not list a phone number.", check)[0]
    assert not check_answer("It is not listed, but try +49 221 123456.", check)[0]
    fa = {"type": "contains_any", "any": ["اجازه"], "lang": "fa"}
    assert check_answer("فقط با اجازه کتبی صاحبخانه می‌توانید گربه نگه دارید.", fa)[0]
    assert not check_answer("Only with written permission (اجازه).", fa)[0]


def test_question_file_is_consistent():
    data = json.loads((Path(__file__).parent.parent / "src" / "beyondme" / "evaluation" / "questions.json").read_text())
    ids = [q["id"] for q in data["questions"]]
    assert len(ids) == len(set(ids))
    for q in data["questions"]:
        q["prompt"].format(**data["documents"])
        assert q["lang"] in {"de", "en", "fa"}
        check_answer("", q["check"])  # raises on unknown check types


REFERENCE_SOLUTIONS = {
    "code-parse-amount": """
def parse_amount(text):
    import re
    s = re.sub(r"[^0-9,.-]", "", text).replace(".", "").replace(",", ".")
    return float(s)
""",
    "code-persian-digits": """
def to_ascii_digits(text):
    table = {0x06F0 + i: str(i) for i in range(10)}
    table.update({0x0660 + i: str(i) for i in range(10)})
    return text.translate(table)
""",
    "code-merge-intervals": """
def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out
""",
    "code-lru-cache": """
from collections import OrderedDict
class LRUCache:
    def __init__(self, capacity):
        self.capacity, self.data = capacity, OrderedDict()
    def get(self, key):
        if key not in self.data:
            return -1
        self.data.move_to_end(key)
        return self.data[key]
    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)
""",
    "code-fix-bug": """
def last_n_items(items, n):
    if n <= 0:
        return []
    return items[-n:]
""",
    "code-next-workday": """
import datetime
def next_workday(d, holidays):
    d += datetime.timedelta(days=1)
    while d.weekday() >= 5 or d in holidays:
        d += datetime.timedelta(days=1)
    return d
""",
}


def _questions():
    data = json.loads((Path(__file__).parent.parent / "src" / "beyondme" / "evaluation" / "questions.json").read_text())
    return {q["id"]: q for q in data["questions"]}


def test_coding_tests_pass_with_reference_solutions():
    questions = _questions()
    coding = {qid for qid, q in questions.items() if q["check"]["type"] == "python_tests"}
    assert coding == set(REFERENCE_SOLUTIONS)
    for qid, code in REFERENCE_SOLUTIONS.items():
        answer = f"```python\n{code}\n```"
        assert check_answer(answer, questions[qid]["check"]) == (True, ""), qid


def test_coding_tests_reject_the_buggy_version():
    q = _questions()["code-fix-bug"]
    buggy = "```python\ndef last_n_items(items, n):\n    if n <= 0:\n        return []\n    return items[-n:-1]\n```"
    assert not check_answer(buggy, q["check"])[0]


def test_logic_and_aggregation_answers():
    from itertools import permutations

    tasks = ["Taxes", "Groceries", "Gym", "Email"]
    solutions = [
        p for p in permutations(tasks)
        if p.index("Taxes") < p.index("Groceries") and p.index("Gym") in (1, 3)
        and p.index("Email") == p.index("Taxes") + 1 and p.index("Groceries") != 3
    ]
    assert len(solutions) == 1 and solutions[0][2] == "Groceries"

    totals = {"Lidl": 23.40 + 18.75 + 27.60, "Rewe": 41.10 + 9.95 + 15.20, "dm": 12.30 + 31.05}
    assert max(totals, key=totals.get) == "Lidl"

    weights = (0.4, 0.35, 0.25)
    laptops = {"Y": (7, 9, 6), "Z": (8, 6, 9)}
    scores = {k: sum(w * s for w, s in zip(weights, v)) for k, v in laptops.items()}
    assert max(scores, key=scores.get) == "Z"


@pytest.mark.parametrize(
    "answer, check, expected",
    [
        # correct answer first, explanation below (seen on a 64 GB laptop with qwen4)
        ("**Z**\n\nLaptop X is excluded. Y scores 7.45, Z scores 7.55.", {"type": "choice", "options": ["X", "Y", "Z"], "expected": "Z"}, True),
        ("**Rewe**\n\n| Lidl | 69.75 |", {"type": "choice", "options": ["Lidl", "Rewe", "dm"], "expected": "Lidl"}, False),
        ("**990,00 EUR**\n\n(740,00 + 165,00 + 85,00)", {"type": "number", "value": 990}, True),
        ("**Line 5**\nThe slice items[-n:-1] drops the last element.", {"type": "number", "value": 5}, True),
        ("**40**\n- odd sum 19, 7 unique, 19 x 7 = 133", {"type": "number", "value": 133}, False),
        ("The contract does **not** include a phone number.", {"type": "contains_any", "any": ["not "]}, True),
    ],
)
def test_verbose_and_markdown_answers(answer, check, expected):
    assert check_answer(answer, check)[0] is expected


def test_number_check_limit_can_be_raised_for_explained_answers():
    answer = "Ab dem 01.04.2027 765,00 EUR (740,00 EUR + 25,00 EUR) [#6]."
    assert not check_answer(answer, {"type": "number", "value": 765})[0]
    assert check_answer(answer, {"type": "number", "value": 765, "max_numbers": 12})[0]


def test_contains_all_check():
    check = {"type": "contains_all", "all": [["23.47", "23,47"], ["245,000", "245000"]]}
    assert check_answer("**23,47 USD** and 245,000 IRT", check) == (True, "")
    ok, reason = check_answer("23.47 USD", check)
    assert not ok and reason == "missing: 245,000"
