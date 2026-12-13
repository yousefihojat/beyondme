"""Test doubles: a model client that never touches the network."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from beyondme.llm import Chunk, LLMError, Message

EMBED_DIM = 64


def word_vector(text: str) -> list[float]:
    """Bag-of-words hashed into a small vector: texts sharing words are close."""
    vector = [0.0] * EMBED_DIM
    for word in re.findall(r"\w+", text.lower()):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % EMBED_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def default_fields(text: str) -> dict[str, Any]:
    """Pretend extraction: recognizes the demo documents by keywords."""
    lowered = text.lower()
    if "mietvertrag" in lowered:
        return {"doc_type": "contract", "language": "de", "title": "Mietvertrag Ahornstraße 12",
                "issuer": "Hausverwaltung Lindenhof GmbH", "holder": "Erika Mustermann", "date": "01.04.2025",
                "expiry_date": None, "total": None, "currency": None, "summary": "Mietvertrag für eine Wohnung."}
    if "finanzamt" in lowered:
        return {"doc_type": "letter", "language": "de", "title": "Fehlende Belege Einkommensteuer 2025",
                "issuer": "Finanzamt Köln-Mitte", "holder": "Frau Mustermann", "date": "02.12.2026",
                "expiry_date": None, "total": None, "currency": None, "summary": "Das Finanzamt fordert Belege an."}
    if "personalausweis" in lowered:
        return {"doc_type": "id_document", "language": "de", "title": "Personalausweis", "issuer": None,
                "holder": "Erika Mustermann", "date": None, "expiry_date": "01.03.2027", "total": None,
                "currency": None, "summary": "Deutscher Personalausweis."}
    return {"doc_type": "receipt", "language": "de", "title": "Bäckerei Sonnenschein",
            "issuer": "Bäckerei Sonnenschein", "holder": None, "date": "14.11.2026", "expiry_date": None,
            "total": 11.4, "currency": "EUR", "summary": "Kassenbon einer Bäckerei."}


IMAGE_TEXT = "Bäckerei Sonnenschein\nDatum: 14.11.2026\nKaffee 2,80\nSumme EUR 11,40"


class FakeModel:
    def __init__(self, answer: str = "Hallo! Wie kann ich helfen?", *, thinking: str = "",
                 models: Sequence[str] = ("gemma4:26b-mlx", "qwen3.8:27b-mlx", "bge-m3:latest"),
                 fail: bool = False,
                 json_answer: Callable[[Sequence[Message], dict[str, Any]], dict[str, Any]] | None = None) -> None:
        self.answer, self.thinking, self.models, self.fail = answer, thinking, list(models), fail
        self.json_answer = json_answer
        self.calls: list[dict[str, Any]] = []
        self.json_calls: list[dict[str, Any]] = []
        self.embed_calls: list[list[str]] = []

    def _check(self) -> None:
        if self.fail:
            raise LLMError("Cannot reach the model server")

    def stream_chat(self, messages: Sequence[Message], *, model: str, think: bool,
                    options: dict[str, Any], tools: Sequence[dict[str, Any]] | None = None) -> Iterator[Chunk]:
        self.calls.append({"messages": list(messages), "model": model, "think": think, "options": options,
                           "tools": list(tools or [])})
        self._check()
        if think and self.thinking:
            yield Chunk(thinking=self.thinking)
        words = self.answer.split(" ")
        for i, word in enumerate(words):
            yield Chunk(content=word if i == 0 else " " + word)
        yield Chunk(done=True, stats={"eval_count": len(words), "eval_duration": 500_000_000,
                                      "total_duration": 800_000_000})

    def chat_json(self, messages: Sequence[Message], *, model: str, schema: dict[str, Any],
                  options: dict[str, Any]) -> dict[str, Any]:
        self.json_calls.append({"messages": list(messages), "model": model, "schema": schema})
        self._check()
        if self.json_answer:
            return self.json_answer(messages, schema)
        properties = schema["properties"]
        if list(properties) == ["text"]:
            return {"text": IMAGE_TEXT}
        if "text" in properties:
            return {**default_fields(IMAGE_TEXT), "text": IMAGE_TEXT}
        # Only look at the document text, not at the instructions in front of it.
        return default_fields(messages[-1].content.split("Document text:\n")[-1])

    def embed(self, texts: Sequence[str], *, model: str) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        self._check()
        return [word_vector(t) for t in texts]

    def list_models(self) -> list[str]:
        self._check()
        return self.models

    def version(self) -> str:
        self._check()
        return "0.40.21"
