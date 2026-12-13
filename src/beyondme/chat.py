"""One chat conversation: builds the model context and keeps the history."""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from beyondme.config import Settings
from beyondme.history import HistoryStore
from beyondme.llm import ChatModel, Chunk, LLMError, Message
from beyondme.memory import MemoryStore, Turn
from beyondme.rag import Retriever, Source, build_prompt, memory_prompt
from beyondme.tools import ToolBox, ToolCallRecord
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

TOOL_PROMPT = """You have tools. Rules:
- Questions about how much the user spent (in a period, a month, at a shop): ALWAYS call spending, even if some \
receipts are shown to you - those are only search results and may be incomplete.
- Never add amounts in different currencies; report each currency separately.
- Every calculation: call calculate. Day counts and dates: days_between, add_days. Converting between the \
Gregorian and the Persian (Jalali) calendar: convert_date.
- Expiry dates and deadlines: deadlines.
- Choosing between options with weighted criteria: decision_matrix (put options that break a hard limit in exclude).
- When the user tells you a lasting fact about themselves (codes, names, preferences, plans) or asks you to \
remember something: call remember. Never say that you saved or will remember something unless you called \
remember in this turn.
Copy numbers from tool results exactly and cite documents from tool results as [#id]."""

# Phrases that claim something was saved, in German, English and Persian.
_SAVE_CLAIM = re.compile(
    r"gemerkt|merke mir|merk ich mir|gespeichert|notiert|"
    r"\bI(?:'ve| have| will|'ll)? (?:noted|saved|remembered|remember|stored)\b|"
    r"به خاطر (?:سپردم|می‌سپارم|میسپارم)|ذخیره (?:کردم|شد)|یادداشت کردم",
    re.IGNORECASE)

# A model that keeps calling tools is stopped after this many rounds and asked to answer.
MAX_TOOL_ROUNDS = 5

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
                 retriever: Retriever | None = None, tools: ToolBox | None = None,
                 memory: MemoryStore | None = None, super_mode: bool = False) -> None:
        self.client = client
        self.store = store
        self.settings = settings
        self.conversation_id = conversation_id
        self.retriever = retriever
        self.use_documents = retriever is not None
        self.tools = tools
        self.memory = memory
        self.super_mode = super_mode
        self.last_sources: list[Source] = []
        self.last_chats: list[tuple[Turn, float]] = []
        self.last_tool_calls: list[ToolCallRecord] = []
        self.unsaved_claim = False  # the model said it saved something without calling remember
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

    def system_prompt(self, language: str | None = None, memories: str = "") -> str:
        prompt = SYSTEM_PROMPT.format(today=self._today().strftime("%A, %Y-%m-%d"))
        if self.tools and self.tools.tools:
            prompt += "\n" + TOOL_PROMPT
        if memories:
            prompt += "\n" + memories
        if language in LANGUAGE_NAMES:
            name = LANGUAGE_NAMES[language]
            prompt += f"\nThe user's latest message is in {name}; answer in {name}."
        return prompt

    def build_context(self, history: Sequence[Message], language: str | None = None,
                      memories: str = "") -> list[Message]:
        system = Message("system", self.system_prompt(language, memories))
        budget = self.settings.num_ctx - ANSWER_RESERVE - estimate_tokens(system.content)
        return [system, *trim_history(history, budget)]

    def options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": self.settings.temperature, "num_ctx": self.settings.num_ctx}
        if self.think:
            options.update(THINK_OPTIONS)
        return options

    def ask(self, text: str) -> Iterator[Chunk]:
        """Send one user message and stream the answer. Tool calls are run in between and
        reported as chunks with tool_name set. The answer is saved when the stream ends,
        also when the caller stops early (then with a note that it was stopped)."""
        if self.conversation_id is None:
            self.conversation_id = self.store.new_conversation()
        conversation_id = self.conversation_id
        stored = self.store.messages(conversation_id)
        previous_question = next((m.content for m in reversed(stored) if m.role == "user"), None)
        self.store.add_message(conversation_id, "user", text)
        history = [Message(m.role, m.content) for m in stored] + [Message("user", text)]

        sources, chats, memories = self._gather(text, previous_question, conversation_id)
        language = detect_language(text)
        prompt = build_prompt(text, sources, chats, tools=bool(self.tools and self.tools.tools)) \
            if sources or chats else text
        if language in LANGUAGE_NAMES:
            # Named next to the question too: models otherwise drift to the previous message's language.
            prompt += f"\n\n(Reply in {LANGUAGE_NAMES[language]}.)"
        history[-1] = Message("user", prompt)
        self.last_sources, self.last_chats, self.last_tool_calls = sources, chats, []
        context = self.build_context(history, language, memory_prompt(memories))

        model = self.model
        parts: list[str] = []
        stats: dict[str, Any] = {}
        note = ""
        try:
            for round_number in range(MAX_TOOL_ROUNDS + 1):
                offer_tools = self.tools.definitions() if self.tools and round_number < MAX_TOOL_ROUNDS else None
                calls: list[dict[str, Any]] = []
                said: list[str] = []
                for chunk in self.client.stream_chat(context, model=model, think=self.think,
                                                     options=self.options(), tools=offer_tools):
                    calls += chunk.tool_calls
                    said.append(chunk.content)
                    parts.append(chunk.content)
                    if chunk.done:
                        stats = chunk.stats
                    if chunk.content or chunk.thinking or (chunk.done and not calls):
                        yield chunk
                if not calls or not self.tools:
                    break
                context.append(Message("assistant", "".join(said), tool_calls=tuple(calls)))
                for call in calls:
                    function = call.get("function") or {}
                    record = self.tools.run(str(function.get("name", "")), function.get("arguments"))
                    self.last_tool_calls.append(record)
                    context.append(Message("tool", json.dumps(record.result, ensure_ascii=False),
                                           tool_name=record.name))
                    yield Chunk(tool_name=record.name, tool_result=record.result)
        except GeneratorExit:
            note = INTERRUPTED_NOTE
            raise
        except Exception:
            note = ERROR_NOTE
            raise
        finally:
            answer = "".join(parts)
            self.unsaved_claim = bool(
                self.tools and "remember" in self.tools.tools and _SAVE_CLAIM.search(answer)
                and not any(r.name == "remember" for r in self.last_tool_calls))
            if answer.strip():
                answer += note
                duration = stats.get("total_duration")
                message_id = self.store.add_message(
                    conversation_id, "assistant", answer, model=model, eval_count=stats.get("eval_count"),
                    duration_ms=int(duration / 1e6) if duration else None,
                    sources=[s.document.id for s in sources])
                if not note:
                    self._index_turn(conversation_id, message_id, text, answer)

    def _gather(self, text: str, previous_question: str | None, conversation_id: int):
        self.retrieval_error = None
        if not self.retriever:
            return [], [], []
        try:
            sources = self.retriever.retrieve(text, previous_question) if self.use_documents else []
            chats = self.retriever.past_turns(text, conversation_id) if self.super_mode else []
            memories = self.retriever.memories(text)
            return sources, chats, memories
        except LLMError as exc:
            # Searching failed (e.g. the search model is missing): answer without documents.
            self.retrieval_error = str(exc)
            return [], [], []

    def _index_turn(self, conversation_id: int, message_id: int, question: str, answer: str) -> None:
        """Make this answer findable from other conversations (super session)."""
        if self.memory is None or conversation_id in self.memory.excluded_conversations():
            return
        text = f"User: {question}\nBeyondMe: {answer}"
        try:
            [vector] = self.client.embed([text[:4000]], model=self.settings.embed_model)
            self.memory.add_turn(conversation_id, message_id, text, vector)
        except (LLMError, ValueError):
            pass  # the answer is saved; only the super-session index misses it


def index_past_turns(history: HistoryStore, memory: MemoryStore, client: ChatModel, settings: Settings) -> int:
    """Index answers from before the super session existed. Returns how many were added."""
    done = memory.indexed_message_ids()
    excluded = memory.excluded_conversations()
    added = 0
    for conversation in history.conversations(limit=100_000):
        if conversation.id in excluded:
            continue
        question = None
        for message in history.messages(conversation.id):
            if message.role == "user":
                question = message.content
            elif message.role == "assistant" and question and message.id not in done:
                text = f"User: {question}\nBeyondMe: {message.content}"
                [vector] = client.embed([text[:4000]], model=settings.embed_model)
                memory.add_turn(conversation.id, message.id, text, vector)
                added += 1
    return added
