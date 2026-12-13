"""One chat conversation: builds the model context and keeps the history."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from beyondme.config import Settings
from beyondme.history import HistoryStore
from beyondme.llm import ChatModel, Chunk, LLMError, Message
from beyondme.rag import Retriever, Source, build_prompt
from beyondme.text import LANGUAGE_NAMES, detect_language

SYSTEM_PROMPT = """You are BeyondMe, a private assistant that runs entirely on the user's own computer. \
Nothing the user tells you leaves this machine.
- Answer in the language of the user's latest message (German, English or Persian), even if earlier messages were in another language.
- Be concise and concrete. Say so when you are unsure or do not know something.
- Never invent personal facts about the user.
Today is {today}."""

# Tokens kept free for the answer itself.
ANSWER_RESERVE = 2048
# Rough size estimate for mixed German, English and Persian text.
CHARS_PER_TOKEN = 3

# Thinking models loop endlessly with greedy decoding (see docs/adr/0001-models.md).
THINK_OPTIONS = {"temperature": 0.6, "top_p": 0.95, "num_predict": 8192}

INTERRUPTED_NOTE = "\n\n[answer stopped by the user]"
ERROR_NOTE = "\n\n[answer cut off by an error]"


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 4


def trim_history(messages: Sequence[Message], max_tokens: int) -> list[Message]:
    """Keep the newest messages that fit into max_tokens. The newest one is always kept."""
    kept: list[Message] = []
    used = 0
    for message in reversed(messages):
        cost = estimate_tokens(message.content)
        if kept and used + cost > max_tokens:
            break
        kept.append(message)
        used += cost
    kept.reverse()
    # A context should not start with an orphaned assistant reply.
    while len(kept) > 1 and kept[0].role == "assistant":
        kept.pop(0)
    return kept


class ChatSession:
    def __init__(self, client: ChatModel, store: HistoryStore, settings: Settings, *,
                 conversation_id: int | None = None, today: Callable[[], dt.date] = dt.date.today,
                 retriever: Retriever | None = None) -> None:
        self.client = client
        self.store = store
        self.settings = settings
        self.conversation_id = conversation_id
        self.retriever = retriever
        self.use_documents = retriever is not None
        self.last_sources: list[Source] = []
        self.retrieval_error: str | None = None
        self.think = False
        self.model_override: str | None = None
        self._today = today

    @property
    def model(self) -> str:
        if self.model_override:
            return self.model_override
        return self.settings.think_model if self.think else self.settings.model

    def new_conversation(self) -> None:
        self.conversation_id = None

    def system_prompt(self, language: str | None = None) -> str:
        prompt = SYSTEM_PROMPT.format(today=self._today().strftime("%A, %Y-%m-%d"))
        if language in LANGUAGE_NAMES:
            name = LANGUAGE_NAMES[language]
            prompt += f"\nThe user's latest message is in {name}; answer in {name}."
        return prompt

    def build_context(self, history: Sequence[Message], language: str | None = None) -> list[Message]:
        system = Message("system", self.system_prompt(language))
        budget = self.settings.num_ctx - ANSWER_RESERVE - estimate_tokens(system.content)
        return [system, *trim_history(history, budget)]

    def options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": self.settings.temperature, "num_ctx": self.settings.num_ctx}
        if self.think:
            options.update(THINK_OPTIONS)
        return options

    def ask(self, text: str) -> Iterator[Chunk]:
        """Send one user message and stream the answer. The answer is saved when the stream ends,
        also when the caller stops early (then with a note that it was stopped)."""
        if self.conversation_id is None:
            self.conversation_id = self.store.new_conversation()
        conversation_id = self.conversation_id
        stored = self.store.messages(conversation_id)
        previous_question = next((m.content for m in reversed(stored) if m.role == "user"), None)
        self.store.add_message(conversation_id, "user", text)
        history = [Message(m.role, m.content) for m in stored] + [Message("user", text)]

        sources = self._retrieve(text, previous_question)
        if sources:
            history[-1] = Message("user", build_prompt(text, sources))
        self.last_sources = sources

        model = self.model
        parts: list[str] = []
        stats: dict[str, Any] = {}
        note = ""
        try:
            for chunk in self.client.stream_chat(self.build_context(history, detect_language(text)), model=model,
                                                 think=self.think, options=self.options()):
                parts.append(chunk.content)
                if chunk.done:
                    stats = chunk.stats
                yield chunk
        except GeneratorExit:
            note = INTERRUPTED_NOTE
            raise
        except Exception:
            note = ERROR_NOTE
            raise
        finally:
            answer = "".join(parts)
            if answer.strip():
                answer += note
                duration = stats.get("total_duration")
                self.store.add_message(conversation_id, "assistant", answer, model=model,
                                       eval_count=stats.get("eval_count"),
                                       duration_ms=int(duration / 1e6) if duration else None,
                                       sources=[s.document.id for s in sources])

    def _retrieve(self, text: str, previous_question: str | None) -> list[Source]:
        self.retrieval_error = None
        if not (self.use_documents and self.retriever):
            return []
        try:
            return self.retriever.retrieve(text, previous_question)
        except LLMError as exc:
            # Searching failed (e.g. the search model is missing): answer without documents.
            self.retrieval_error = str(exc)
            return []
