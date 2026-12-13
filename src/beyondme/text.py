"""Small text helpers shared by extraction, storage and search."""

from __future__ import annotations

import re

# Persian (U+06F0..U+06F9) and Arabic-Indic (U+0660..U+0669) digits to ASCII.
_DIGITS = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}
_DIGITS.update({ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")})
_DIGITS[0x066C] = ","  # Arabic thousands separator
_DIGITS[0x066B] = "."  # Arabic decimal separator


def normalize_digits(text: str) -> str:
    return text.translate(_DIGITS)


def chunk_text(text: str, header: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into pieces of about `size` characters along line breaks.

    Every piece starts with the header (document type, title, date) so a piece
    found on its own still says which document it comes from. Neighbouring
    pieces share about `overlap` characters so facts on a boundary are not lost.
    """
    lines = [line.rstrip() for line in text.splitlines()]
    lines = [line for line in lines if line.strip()]
    if not lines:
        return [header]
    pieces: list[list[str]] = []
    current: list[str] = []
    length = 0
    for line in lines:
        # Very long lines (PDF paragraphs) are cut at spaces.
        while len(line) > size:
            cut = line.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            lines_part, line = line[:cut], line[cut:].lstrip()
            current, length = _push(pieces, current, length, lines_part, size, overlap)
        current, length = _push(pieces, current, length, line, size, overlap)
    if current:
        pieces.append(current)
    return [header + "\n" + "\n".join(p) for p in pieces]


def _push(pieces: list[list[str]], current: list[str], length: int, line: str,
          size: int, overlap: int) -> tuple[list[str], int]:
    if current and length + len(line) > size:
        pieces.append(current)
        carry: list[str] = []
        carried = 0
        for previous in reversed(current):
            if carried + len(previous) > overlap:
                break
            carry.insert(0, previous)
            carried += len(previous)
        current, length = carry, carried
    current.append(line)
    return current, length + len(line)


# Common words that would make keyword search match almost every document.
STOPWORDS = frozenset("""
der die das den dem des ein eine einer einen eines und oder ist sind war mein meine meinen mir mich ich du
wir sie er es ihr wann wie was wo wer warum ab an auf aus bei bis in im mit nach von vom zu zum zur fuer für
nicht kein keine noch schon auch nur sehr hat habe haben kann können muss soll wird werden
the a an and or is are was were my me i you we they he she it its when what how where who why which
of to in on at by for from with about can could do does did have has had will would should not no this that
و در به از که این آن را با برای است هست من تو ما شما او چه کی کجا چرا چگونه چند تا یک ها های هم یا اگر
""".split())


def fts_query(text: str) -> str:
    """Turn free text into a safe SQLite FTS5 query: every term quoted, any may match.
    Terms match anywhere inside words. Common words are left out unless the query has nothing else."""
    # Keep amounts, dates and IDs whole (11,40 / 14.11.2026 / L01X00T47). The trigram index
    # needs at least three characters per term.
    words = [w for w in re.findall(r"\w[\w.,/:-]*\w|\w", normalize_digits(text)) if len(w) >= 3]
    meaningful = [w for w in words if w.lower() not in STOPWORDS] or words
    return " OR ".join('"' + w.replace('"', '""') + '"' for w in meaningful)


LANGUAGE_NAMES = {"de": "German", "en": "English", "fa": "Persian"}
_LANGUAGE_HINTS = {
    "de": frozenset("der die das und ist ich mein meine meiner wann wie was wo warum habe hat ein eine nicht "
                    "mit für auf ab bis noch schon kann darf muss wird es du dir sie bitte".split()),
    "en": frozenset("the and is are my me i you when what how where why which have has do does can could "
                    "will would should a an of to for on with this that it please".split()),
}


def detect_language(text: str) -> str | None:
    """'fa', 'de' or 'en' for the text, or None when it is too short to tell."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return None
    if sum(1 for c in letters if "\u0600" <= c <= "\u06ff" or "\ufb50" <= c <= "\ufeff") / len(letters) > 0.5:
        return "fa"
    words = re.findall(r"[a-zäöüß]+", text.lower())
    scores = {lang: sum(w in hints for w in words) for lang, hints in _LANGUAGE_HINTS.items()}
    if any(c in "äöüß" for c in text.lower()):
        scores["de"] += 1
    best = max(scores, key=scores.get)
    others = [v for k, v in scores.items() if k != best]
    return best if scores[best] >= 1 and scores[best] > max(others) else None
