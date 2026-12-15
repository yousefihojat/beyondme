"""Talking to the local model server (Ollama)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class Message:
    role: str  # "system", "user" or "assistant"
    content: str
    images: tuple[str, ...] = ()  # base64-encoded images, for models that can see
    tool_calls: tuple[dict[str, Any], ...] = ()  # on assistant messages that called tools
    tool_name: str | None = None  # on "tool" messages: which tool produced this result


def _wire(message: Message) -> dict[str, Any]:
    data: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.images:
        data["images"] = list(message.images)
    if message.tool_calls:
        data["tool_calls"] = list(message.tool_calls)
    if message.tool_name:
        data["tool_name"] = message.tool_name
    return data


@dataclass
class Chunk:
    """One piece of a streamed answer. The last chunk has done=True and the stats."""

    content: str = ""
    thinking: str = ""
    done: bool = False
    stats: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # requested by the model
    tool_result: Any = None  # set by the chat session after running a tool (for display)
    tool_name: str = ""


class LLMError(RuntimeError):
    """The model server could not be reached or returned an error."""


class ChatModel(Protocol):
    def stream_chat(self, messages: Sequence[Message], *, model: str, think: bool,
                    options: dict[str, Any], tools: Sequence[dict[str, Any]] | None = None) -> Iterator[Chunk]: ...

    def chat_json(self, messages: Sequence[Message], *, model: str, schema: dict[str, Any],
                  options: dict[str, Any]) -> dict[str, Any]: ...

    def embed(self, texts: Sequence[str], *, model: str) -> list[list[float]]: ...

    def list_models(self) -> list[str]: ...

    def version(self) -> str: ...


class OllamaClient:
    def __init__(self, base_url: str, timeout: float = 600) -> None:
        self.base_url = base_url.rstrip("/")
        # trust_env=False: never route local traffic through a system proxy.
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, trust_env=False)

    def close(self) -> None:
        self._http.close()

    def _get(self, path: str) -> dict[str, Any]:
        try:
            resp = self._http.get(path)
            resp.raise_for_status()
            return resp.json()
        except httpx.ConnectError as exc:
            raise LLMError(self._unreachable()) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"model server error: {exc}") from exc

    def _unreachable(self) -> str:
        return f"Cannot reach the model server at {self.base_url}. Is Ollama running? (brew services start ollama)"

    def version(self) -> str:
        return str(self._get("/api/version").get("version", "unknown"))

    def list_models(self) -> list[str]:
        return sorted(m["name"] for m in self._get("/api/tags").get("models", []))

    def installed_sizes(self) -> dict[str, int]:
        """Installed models and their size on disk in bytes."""
        return {m["name"]: int(m.get("size") or 0) for m in self._get("/api/tags").get("models", [])}

    def pull(self, name: str, progress: Callable[[str, int, int], None] | None = None) -> None:
        """Asks Ollama to download a model (Ollama fetches it from its registry)."""
        try:
            with self._http.stream("POST", "/api/pull", json={"model": name, "stream": True},
                                   timeout=httpx.Timeout(30.0, read=600.0)) as resp:
                if resp.status_code >= 400:
                    raise LLMError(f"download of {name} failed: {_error_text(resp.read().decode(errors='replace'))}")
                for line in resp.iter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise LLMError(f"download of {name} failed: {data['error']}")
                    if progress:
                        progress(str(data.get("status", "")), int(data.get("completed") or 0),
                                 int(data.get("total") or 0))
        except httpx.ConnectError as exc:
            raise LLMError(self._unreachable()) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(f"download of {name} stalled") from exc

    def delete(self, name: str) -> None:
        try:
            resp = self._http.request("DELETE", "/api/delete", json={"model": name})
        except httpx.ConnectError as exc:
            raise LLMError(self._unreachable()) from exc
        if resp.status_code >= 400:
            raise LLMError(f"could not remove {name}: {_error_text(resp.text)}")

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = self._http.post(path, json=payload)
        except httpx.ConnectError as exc:
            raise LLMError(self._unreachable()) from exc
        except httpx.TimeoutException as exc:
            raise LLMError("the model server did not answer in time") from exc
        if resp.status_code >= 400:
            raise LLMError(f"model server error {resp.status_code}: {_error_text(resp.text)}")
        return resp.json()

    def chat_json(self, messages: Sequence[Message], *, model: str, schema: dict[str, Any],
                  options: dict[str, Any]) -> dict[str, Any]:
        """One non-streamed answer, constrained to the JSON schema."""
        data = self._post("/api/chat", {
            "model": model, "messages": [_wire(m) for m in messages], "stream": False,
            "think": False, "format": schema, "options": options, "keep_alive": "30m",
        })
        content = (data.get("message") or {}).get("content", "")
        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMError(f"model did not return valid JSON: {content[:200]!r}") from exc
        if not isinstance(result, dict):
            raise LLMError("model returned JSON that is not an object")
        return result

    def embed(self, texts: Sequence[str], *, model: str) -> list[list[float]]:
        if not texts:
            return []
        data = self._post("/api/embed", {"model": model, "input": list(texts), "keep_alive": "30m"})
        vectors = data.get("embeddings") or []
        if len(vectors) != len(texts):
            raise LLMError(f"expected {len(texts)} embeddings, got {len(vectors)}")
        return vectors

    def stream_chat(self, messages: Sequence[Message], *, model: str, think: bool,
                    options: dict[str, Any], tools: Sequence[dict[str, Any]] | None = None) -> Iterator[Chunk]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [_wire(m) for m in messages],
            "stream": True,
            "think": think,
            "options": options,
            "keep_alive": "30m",
        }
        if tools:
            payload["tools"] = list(tools)
        try:
            yield from self._stream(payload)
        except _ThinkNotSupported:
            # Some models have no thinking switch at all; ask again without it.
            payload.pop("think")
            yield from self._stream(payload)

    def _stream(self, payload: dict[str, Any]) -> Iterator[Chunk]:
        try:
            with self._http.stream("POST", "/api/chat", json=payload) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode(errors="replace")
                    if "think" in body.lower() and "think" in payload:
                        raise _ThinkNotSupported(body)
                    raise LLMError(f"model server error {resp.status_code}: {_error_text(body)}")
                for line in resp.iter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise LLMError(str(data["error"]))
                    message = data.get("message") or {}
                    stats = {k: v for k, v in data.items() if k.endswith(("_count", "_duration"))}
                    yield Chunk(content=message.get("content", ""), thinking=message.get("thinking", ""),
                                done=bool(data.get("done")), stats=stats if data.get("done") else {},
                                tool_calls=list(message.get("tool_calls") or []))
        except httpx.ConnectError as exc:
            raise LLMError(self._unreachable()) from exc
        except httpx.TimeoutException as exc:
            raise LLMError("the model server did not answer in time") from exc


class _ThinkNotSupported(Exception):
    pass


def _error_text(body: str) -> str:
    try:
        return str(json.loads(body).get("error", body))
    except (json.JSONDecodeError, AttributeError):
        return body[:300]
