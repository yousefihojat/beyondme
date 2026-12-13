"""Turning printed dates into calendar dates.

Documents print dates in many forms: 14.11.2026, 2026-11-03, 03/11/2026, and
Persian documents use the Jalali (Solar Hijri) calendar, e.g. 1405/08/20.
The model copies dates exactly as printed; this module does the conversion,
because date arithmetic is something language models get wrong.
"""

from __future__ import annotations

import datetime as dt
import re

from beyondme.text import normalize_digits

# Break years of the Jalali leap cycle (jalaali-js / Borkowski algorithm).
_BREAKS = (-61, 9, 38, 199, 426, 686, 756, 818, 1111, 1181, 1210, 1635, 2060, 2097, 2192, 2262,
           2324, 2394, 2456, 3178)


def _div(a: int, b: int) -> int:
    """Integer division that truncates toward zero, like the reference algorithm."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _mod(a: int, b: int) -> int:
    return a - _div(a, b) * b


def _jalali_year_info(jy: int) -> tuple[bool, int, int]:
    """Return (is_leap, gregorian_year, day_in_march_of_farvardin_1)."""
    if not _BREAKS[0] <= jy < _BREAKS[-1]:
        raise ValueError(f"Jalali year out of range: {jy}")
    gy = jy + 621
    leap_j = -14
    jp = _BREAKS[0]
    jump = 0
    for jm in _BREAKS[1:]:
        jump = jm - jp
        if jy < jm:
            break
        leap_j += _div(jump, 33) * 8 + _div(_mod(jump, 33), 4)
        jp = jm
    n = jy - jp
    leap_j += _div(n, 33) * 8 + _div(_mod(n, 33) + 3, 4)
    if _mod(jump, 33) == 4 and jump - n == 4:
        leap_j += 1
    leap_g = _div(gy, 4) - _div((_div(gy, 100) + 1) * 3, 4) - 150
    march = 20 + leap_j - leap_g
    if jump - n < 6:
        n = n - jump + _div(jump + 4, 33) * 33
    leap = _mod(_mod(n + 1, 33) - 1, 4)
    return leap == 0, gy, march


def jalali_to_gregorian(jy: int, jm: int, jd: int) -> dt.date:
    is_leap, gy, march = _jalali_year_info(jy)
    month_length = 31 if jm <= 6 else 30 if jm <= 11 else (30 if is_leap else 29)
    if not 1 <= jm <= 12 or not 1 <= jd <= month_length:
        raise ValueError(f"invalid Jalali date {jy}/{jm}/{jd}")
    days = (jm - 1) * 31 - _div(jm, 7) * (jm - 7) + jd - 1
    return dt.date(gy, 3, march) + dt.timedelta(days=days)


def gregorian_to_jalali(date: dt.date) -> tuple[int, int, int]:
    """(year, month, day) in the Jalali calendar."""
    jy = date.year - 621
    if date < jalali_to_gregorian(jy, 1, 1):
        jy -= 1
    offset = (date - jalali_to_gregorian(jy, 1, 1)).days
    if offset < 186:  # first six months have 31 days
        return jy, offset // 31 + 1, offset % 31 + 1
    offset -= 186
    return jy, 7 + offset // 30, offset % 30 + 1


_YEAR_FIRST = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_DAY_FIRST = re.compile(r"(?<!\d)(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?!\d)")


def _build(year: int, month: int, day: int) -> dt.date | None:
    try:
        if 1300 <= year <= 1500:
            return jalali_to_gregorian(year, month, day)
        if 1900 <= year <= 2200:
            return dt.date(year, month, day)
    except ValueError:
        return None
    return None


def parse_date(text: str | None) -> dt.date | None:
    """First date found in the text, as a Gregorian date. Day-first is assumed
    for dd.mm.yyyy and dd/mm/yyyy (European order)."""
    if not text:
        return None
    text = normalize_digits(text)
    found = []
    for match in _YEAR_FIRST.finditer(text):
        found.append((match.start(), _build(int(match[1]), int(match[2]), int(match[3]))))
    for match in _DAY_FIRST.finditer(text):
        found.append((match.start(), _build(int(match[3]), int(match[2]), int(match[1]))))
    for _, date in sorted(found, key=lambda item: item[0]):
        if date is not None:
            return date
    return None
