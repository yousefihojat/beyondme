"""Answering from the user's documents (retrieval-augmented generation).

Before each answer the question is searched in the document index. Only
pieces that are clearly relevant are added, so small talk and general
questions are answered without documents. The model is told to cite the
documents it uses as [#id].
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from beyondme.config import Settings
from beyondme.documents import Document, DocumentStore
from beyondme.llm import ChatModel
from beyondme.search import search
from beyondme.text import normalize_digits

# Cosine distances measured with bge-m3 on the demo documents: questions about
# a document scored 0.33-0.50, small talk and general questions 0.59 or more.
MAX_DISTANCE = 0.55
# Keep only pieces almost as close as the best one, so one clear match does not
# drag unrelated documents along.
MARGIN = 0.06
MAX_SOURCES = 4
SOURCE_CHARS = 2500
# Short follow-ups ("and when does it expire?") are searched together with the previous question.
FOLLOW_UP_WORDS = 6

INSTRUCTIONS = """Documents from the user's private archive that may help with the question are below.
- Use them for questions about the user's own life, papers, money and dates.
- Cite every document you use like [#12], right after the fact.
- Copy amounts, dates, names and numbers exactly as written in the documents.
- Answer the actual question. If it needs a small calculation from the documents (for example a rent after a \
planned increase), do it and show it briefly, e.g. 740,00 + 25,00 = 765,00 EUR.
- If the documents do not contain the answer to a personal question, say that you did not find it in the \
documents. Do not guess.
- If the question has nothing to do with the documents, ignore them."""

# [#7], and also [#7, #3] or [#7, 3] when the model cites several documents at once.
_CITATION = re.compile(r"\[\s*#\s*\d+(?:\s*,\s*#?\s*\d+)*\s*\]")
_EXACT_TERM = re.compile(r"\w*\d\w*")


@dataclass(frozen=True)
class Source:
    document: Document
    text: str
    distance: float | None


def _has_exact_term(query: str) -> bool:
    """Numbers, IDs and amounts are found by keywords even when the meaning search is unsure."""
    return any(len(t) >= 4 for t in _EXACT_TERM.findall(normalize_digits(query)))


class Retriever:
    def __init__(self, store: DocumentStore, client: ChatModel, settings: Settings) -> None:
        self.store, self.client, self.settings = store, client, settings

    def retrieve(self, question: str, previous_question: str | None = None) -> list[Source]:
        """Documents for the question. A short question that finds nothing on its own is
        searched again together with the previous one ("and when does it expire?")."""
        sources = self._retrieve(question, exact=_has_exact_term(question))
        if not sources and previous_question and len(question.split()) <= FOLLOW_UP_WORDS:
            sources = self._retrieve(previous_question + "\n" + question, exact=_has_exact_term(question))
        return sources

    def _retrieve(self, query: str, *, exact: bool) -> list[Source]:
        hits = search(self.store, self.client, self.settings, query, k=MAX_SOURCES + 2)
        distances = [h.distance for h in hits if h.distance is not None]
        best = min(distances) if distances else None
        sources: list[Source] = []
        for hit in hits:
            close = (hit.distance is not None and best is not None
                     and hit.distance <= MAX_DISTANCE and hit.distance <= best + MARGIN)
            if not close and not (exact and hit.by_keyword):
                continue
            document = self.store.get(hit.document_id)
            if document is None:
                continue
            sources.append(Source(document, self._text_for(document, hit.chunk_id), hit.distance))
            if len(sources) == MAX_SOURCES:
                break
        return sources

    def _text_for(self, document: Document, chunk_id: int) -> str:
        """Short documents are given whole; long ones by the piece that matched."""
        if len(document.text) <= SOURCE_CHARS:
            return document.text
        chunk = self.store.chunk(chunk_id)
        return chunk.text.split("\n", 1)[-1] if chunk else document.text[:SOURCE_CHARS]


def describe(document: Document) -> str:
    parts = [f"type: {document.doc_type}", f"title: {document.title}"]
    for label, value in (("issuer", document.issuer), ("holder", document.holder)):
        if value:
            parts.append(f"{label}: {value}")
    if document.doc_date:
        parts.append(f"date: {document.doc_date}" + (f" (= {document.doc_date_iso})" if document.doc_date_iso
                                                       and document.doc_date_iso != document.doc_date else ""))
    if document.expiry_date:
        parts.append(f"valid until / deadline: {document.expiry_date}"
                     + (f" (= {document.expiry_date_iso})" if document.expiry_date_iso else ""))
    if document.total is not None:
        parts.append(f"total: {document.total:g} {document.currency or ''}".rstrip())
    return "; ".join(parts)


def build_prompt(question: str, sources: list[Source]) -> str:
    """The user's question with the documents in front of it (sent to the model, not stored)."""
    if not sources:
        return question
    blocks = [f"[#{s.document.id}] {describe(s.document)}\n{s.text.strip()}" for s in sources]
    return (INSTRUCTIONS + "\n\n<documents>\n" + "\n\n".join(blocks) + "\n</documents>\n\n"
            "Answer in the language of this question.\nQuestion: " + question)


def cited_ids(answer: str) -> list[int]:
    seen: list[int] = []
    for match in _CITATION.finditer(answer):
        for number in map(int, re.findall(r"\d+", match[0])):
            if number not in seen:
                seen.append(number)
    return seen
