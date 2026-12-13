import datetime as dt

import pytest

from beyondme.chat import ERROR_NOTE, INTERRUPTED_NOTE, ChatSession, trim_history
from beyondme.config import Settings
from beyondme.history import HistoryStore
from beyondme.llm import Chunk, LLMError, Message
from tests.fakes import FakeModel


@pytest.fixture
def store(tmp_path):
    with HistoryStore(tmp_path / "h.db") as s:
        yield s


def make_session(store, model=None, **settings):
    return ChatSession(model or FakeModel(), store, Settings(**settings), today=lambda: dt.date(2026, 12, 13))


def test_answer_is_streamed_and_saved(store):
    session = make_session(store)
    text = "".join(chunk.content for chunk in session.ask("Hallo"))
    assert text == "Hallo! Wie kann ich helfen?"
    roles = [(m.role, m.content) for m in store.messages(session.conversation_id)]
    assert roles == [("user", "Hallo"), ("assistant", "Hallo! Wie kann ich helfen?")]


def test_context_has_system_prompt_with_date_and_history(store):
    fake = FakeModel()
    session = make_session(store, fake)
    list(session.ask("first"))
    list(session.ask("second"))
    messages = fake.calls[-1]["messages"]
    assert messages[0].role == "system"
    assert "Sunday, 2026-12-13" in messages[0].content
    assert [m.content for m in messages[1:]] == ["first", "Hallo! Wie kann ich helfen?", "second"]


def test_default_and_thinking_models(store):
    fake = FakeModel(thinking="Let me count the days...")
    session = make_session(store, fake)
    list(session.ask("a"))
    assert fake.calls[-1]["model"] == "gemma4:26b-mlx"
    assert fake.calls[-1]["think"] is False
    assert fake.calls[-1]["options"]["temperature"] == 0.7

    session.think = True
    chunks = list(session.ask("b"))
    assert chunks[0].thinking == "Let me count the days..."
    call = fake.calls[-1]
    assert call["model"] == "qwen3.8:27b-mlx" and call["think"] is True
    assert call["options"]["temperature"] == 0.6 and call["options"]["num_predict"] == 8192

    session.model_override = "gemma4:12b-mlx"
    list(session.ask("c"))
    assert fake.calls[-1]["model"] == "gemma4:12b-mlx"


def test_new_conversation_starts_empty_context(store):
    fake = FakeModel()
    session = make_session(store, fake)
    list(session.ask("old topic"))
    first = session.conversation_id
    session.new_conversation()
    list(session.ask("new topic"))
    assert session.conversation_id != first
    assert [m.content for m in fake.calls[-1]["messages"][1:]] == ["new topic"]


def test_stopping_early_saves_partial_answer_with_note(store):
    session = make_session(store, FakeModel("one two three four"))
    stream = session.ask("count")
    next(stream)
    next(stream)
    stream.close()
    answer = store.messages(session.conversation_id)[-1]
    assert answer.role == "assistant"
    assert answer.content == "one two" + INTERRUPTED_NOTE


def test_server_error_keeps_user_message_only(store):
    session = make_session(store, FakeModel(fail=True))
    with pytest.raises(LLMError):
        list(session.ask("hello?"))
    assert [m.role for m in store.messages(session.conversation_id)] == ["user"]


class BreaksHalfway(FakeModel):
    def stream_chat(self, messages, *, model, think, options, tools=None):
        yield Chunk(content="The answer is")
        raise LLMError("connection lost")


def test_error_after_partial_answer_is_marked(store):
    session = make_session(store, BreaksHalfway())
    with pytest.raises(LLMError):
        list(session.ask("question"))
    assert store.messages(session.conversation_id)[-1].content == "The answer is" + ERROR_NOTE


def test_trim_history_keeps_newest_and_drops_leading_assistant():
    history = [Message("user", "a" * 300), Message("assistant", "b" * 300), Message("user", "c" * 300)]
    assert trim_history(history, max_tokens=10_000) == history
    kept = trim_history(history, max_tokens=250)
    assert [m.content[0] for m in kept] == ["c"]
    kept = trim_history(history, max_tokens=210)
    assert [m.role for m in kept] == ["user"]


def test_trim_history_always_keeps_the_new_question():
    huge = [Message("user", "x" * 100_000)]
    assert trim_history(huge, max_tokens=100) == huge


def test_long_conversations_fit_the_context(store):
    fake = FakeModel("ok")
    session = make_session(store, fake, num_ctx=4096)
    for i in range(30):
        list(session.ask(f"question {i} " + "lorem ipsum " * 60))
    sent = fake.calls[-1]["messages"]
    assert sent[-1].content.startswith("question 29")
    assert sum(len(m.content) for m in sent) // 3 < 4096


def test_answer_language_follows_the_latest_message(store):
    fake = FakeModel()
    session = make_session(store, fake)
    list(session.ask("رسید فروشگاه ستاره چقدر بود؟"))
    assert "answer in Persian" in fake.calls[-1]["messages"][0].content
    list(session.ask("When is my dentist appointment?"))
    assert "answer in English" in fake.calls[-1]["messages"][0].content
    list(session.ask("Wann läuft mein Ausweis ab?"))
    assert "answer in German" in fake.calls[-1]["messages"][0].content
    list(session.ask("ok"))
    assert "latest message is in" not in fake.calls[-1]["messages"][0].content
