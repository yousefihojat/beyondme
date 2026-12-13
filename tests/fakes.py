"""Test doubles: a model client that never touches the network."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from beyondme.llm import Chunk, LLMError, Message


class FakeModel:
    def __init__(self, answer: str = "Hallo! Wie kann ich helfen?", *, thinking: str = "",
                 models: Sequence[str] = ("gemma4:26b-mlx", "qwen3.8:27b-mlx"), fail: bool = False) -> None:
        self.answer, self.thinking, self.models, self.fail = answer, thinking, list(models), fail
        self.calls: list[dict[str, Any]] = []

    def stream_chat(self, messages: Sequence[Message], *, model: str, think: bool,
                    options: dict[str, Any]) -> Iterator[Chunk]:
        self.calls.append({"messages": list(messages), "model": model, "think": think, "options": options})
        if self.fail:
            raise LLMError("Cannot reach the model server")
        if think and self.thinking:
            yield Chunk(thinking=self.thinking)
        words = self.answer.split(" ")
        for i, word in enumerate(words):
            yield Chunk(content=word if i == 0 else " " + word)
        yield Chunk(done=True, stats={"eval_count": len(words), "eval_duration": 500_000_000,
                                      "total_duration": 800_000_000})

    def list_models(self) -> list[str]:
        if self.fail:
            raise LLMError("Cannot reach the model server")
        return self.models

    def version(self) -> str:
        if self.fail:
            raise LLMError("Cannot reach the model server")
        return "0.40.21"
