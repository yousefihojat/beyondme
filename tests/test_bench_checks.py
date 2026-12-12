import json
from pathlib import Path

import pytest

from benchmarks.checks import check_answer, check_number, detect_language, normalize_digits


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


def test_question_file_is_consistent():
    data = json.loads((Path(__file__).parent.parent / "benchmarks" / "questions.json").read_text())
    ids = [q["id"] for q in data["questions"]]
    assert len(ids) == len(set(ids))
    for q in data["questions"]:
        q["prompt"].format(**data["documents"])
        assert q["lang"] in {"de", "en", "fa"}
