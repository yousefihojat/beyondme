import datetime as dt

import pytest

from beyondme.dates import jalali_to_gregorian, parse_date
from beyondme.text import chunk_text, detect_language, fts_query, normalize_digits


@pytest.mark.parametrize(
    "jalali, gregorian",
    [
        ((1403, 1, 1), dt.date(2024, 3, 20)),   # Nowruz 2024
        ((1404, 1, 1), dt.date(2025, 3, 21)),   # Nowruz 2025
        ((1399, 12, 30), dt.date(2021, 3, 20)),  # 1399 is a leap year
        ((1405, 8, 20), dt.date(2026, 11, 11)),  # date on the demo receipt
        ((1357, 11, 22), dt.date(1979, 2, 11)),
    ],
)
def test_jalali_to_gregorian(jalali, gregorian):
    assert jalali_to_gregorian(*jalali) == gregorian


def test_invalid_jalali_dates():
    with pytest.raises(ValueError):
        jalali_to_gregorian(1404, 12, 30)  # 1404 is not a leap year
    with pytest.raises(ValueError):
        jalali_to_gregorian(1404, 7, 31)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("14.11.2026", dt.date(2026, 11, 14)),
        ("Datum: 14.11.2026  08:15", dt.date(2026, 11, 14)),
        ("2026-11-03 18:42", dt.date(2026, 11, 3)),
        ("03/11/2026", dt.date(2026, 11, 3)),
        ("۱۴۰۵/۰۸/۲۰", dt.date(2026, 11, 11)),
        ("1406/01/15", dt.date(2027, 4, 4)),
        ("Gültig bis 01.03.2027", dt.date(2027, 3, 1)),
        ("31.02.2026", None),
        ("no date here", None),
        (None, None),
    ],
)
def test_parse_date(text, expected):
    assert parse_date(text) == expected


def test_normalize_digits():
    assert normalize_digits("۲۴۵٬۰۰۰") == "245,000"


def test_chunks_carry_header_and_overlap():
    lines = [f"Line {i:02d} " + "x" * 60 for i in range(40)]
    chunks = chunk_text("\n".join(lines), "[contract] Mietvertrag", size=400, overlap=150)
    assert len(chunks) > 3
    assert all(c.startswith("[contract] Mietvertrag\n") for c in chunks)
    assert "Line 39" in chunks[-1]
    first_lines, second_lines = chunks[0].splitlines()[1:], chunks[1].splitlines()[1:]
    assert first_lines[-1] in second_lines  # overlap
    joined = "\n".join(chunks)
    assert all(f"Line {i:02d}" in joined for i in range(40))


def test_long_lines_are_split_and_empty_text_keeps_header():
    chunks = chunk_text("word " * 1000, "[note] x", size=300)
    assert all(len(c) < 400 for c in chunks)
    assert chunk_text("", "[note] empty") == ["[note] empty"]


def test_fts_query_is_safe():
    assert fts_query('Kaution "Rate" ۷۴۰ EUR?') == '"Kaution" OR "Rate" OR "740" OR "EUR"'
    assert fts_query("Summe 11,40 am 14.11.2026, Nr. L01X00T47") == '"Summe" OR "11,40" OR "14.11.2026" OR "L01X00T47"'
    assert fts_query("?!") == ""
    assert fts_query("Wann läuft mein Ausweis ab?") == '"läuft" OR "Ausweis"'
    assert fts_query("رسید من کجاست") == '"رسید" OR "کجاست"'
    assert fts_query("the and") == '"the" OR "and"'  # only common words: keep them


@pytest.mark.parametrize(
    "text, lang",
    [("When is my dentist appointment?", "en"), ("Hallo! Wie geht es dir?", "de"),
     ("Wann läuft mein Ausweis ab?", "de"), ("بیمه ماشینم کی تمام می‌شود؟", "fa"),
     ("Kaution?", None), ("ok", None), ("12345", None)],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang
