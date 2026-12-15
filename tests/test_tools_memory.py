import datetime as dt
import json

import pytest

from beyondme.assistant import tool_summary
from beyondme.chat import MAX_TOOL_ROUNDS, ChatSession, index_past_turns
from beyondme.config import Settings
from beyondme.dates import gregorian_to_jalali, jalali_to_gregorian
from beyondme.documents import DocumentStore, NewDocument
from beyondme.history import HistoryStore
from beyondme.llm import Chunk
from beyondme.memory import MemoryStore
from beyondme.rag import Retriever
from beyondme.tools import ToolError, add_personal_tools, basic_tools, calculate
from tests.fakes import FakeModel, word_vector

TODAY = dt.date(2026, 12, 13)


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data")


# -- calculator and dates ----------------------------------------------------------


@pytest.mark.parametrize("expression, result", [
    ("(740 + 25) * 12", "9180"), ("2220 / 3", "740"), ("0.1 + 0.2", "0.3"), ("round(10/3, 2)", "3.33"),
    ("min(3, 4) + max(1, 2)", "5"), ("۲۴۵۰۰۰ - 40000", "205000"), ("-2 ** 2", "-4"), ("23.47 + 11.40", "34.87"),
])
def test_calculator(expression, result):
    assert calculate(expression)["result"] == result


@pytest.mark.parametrize("bad", ['__import__("os").system("ls")', "open('x')", "x + 1", "2 ** 1000", "1 / 0",
                                 "(lambda: 1)()", "[1, 2]", "'a' * 3"])
def test_calculator_rejects_anything_but_arithmetic(bad):
    with pytest.raises(ToolError):
        calculate(bad)


def test_gregorian_jalali_round_trip():
    day = dt.date(2020, 1, 1)
    while day < dt.date(2032, 1, 1):
        assert jalali_to_gregorian(*gregorian_to_jalali(day)) == day
        day += dt.timedelta(days=1)
    assert gregorian_to_jalali(dt.date(2027, 3, 1)) == (1405, 12, 10)


def test_date_tools_and_errors():
    box = basic_tools(today=lambda: TODAY)
    result = box.run("days_between", {"start": "today", "end": "01.03.2027"}).result
    assert result["days"] == 78 and result["end"]["jalali"] == "1405/12/10"
    assert result["weeks_and_days"] == "11 weeks and 1 day"
    assert box.run("days_between", {"start": "today", "end": "2026-12-21"}).result["weeks_and_days"] == \
        "1 week and 1 day"
    assert box.run("days_between", '{"start": "1405/08/20", "end": "2026-11-14"}').result["days"] == 3
    assert box.run("add_days", {"date": "2026-12-13", "days": 30}).result["date"] == "2027-01-12"
    assert box.run("convert_date", {"date": "۱۴۰۶/۰۱/۱۵"}).result["date"] == "2027-04-04"
    assert "error" in box.run("days_between", {"start": "someday", "end": "today"}).result
    assert "error" in box.run("days_between", {"start": "today"}).result  # missing argument
    assert "error" in box.run("nope", {}).result


def test_decision_matrix_respects_exclusions():
    box = basic_tools()
    result = box.run("decision_matrix", {
        "criteria": [{"name": "performance", "weight": 0.4}, {"name": "battery", "weight": 0.35},
                     {"name": "weight", "weight": 0.25}],
        "options": [{"name": "X", "scores": {"performance": 9, "battery": 8, "weight": 7}},
                    {"name": "Y", "scores": {"performance": 7, "battery": 9, "weight": 6}},
                    {"name": "Z", "scores": {"performance": 8, "battery": 6, "weight": 9}}],
        "exclude": ["X"]}).result
    assert result["best"] == "Z"
    assert [r["option"] for r in result["ranking"]] == ["Z", "Y", "X"]
    assert result["ranking"][-1]["excluded"]


# -- tools over stored data ---------------------------------------------------------------


def add_receipt(store, sha, date, total, shop, currency="EUR", doc_type="receipt", expiry=None):
    return store.add(NewDocument(sha256=sha * 64, original_name=f"{sha}.png", stored_path=f"documents/{sha}.png",
                                 doc_type=doc_type, text=f"{shop} {total}", extractor="test", title=shop,
                                 issuer=shop, doc_date_iso=date, total=total, currency=currency,
                                 expiry_date_iso=expiry, expiry_date=expiry), [shop], [word_vector(shop)])


def test_spending_and_deadlines(settings):
    with DocumentStore(settings.db_path) as store, MemoryStore(settings.db_path) as memory:
        a = add_receipt(store, "a", "2026-11-14", 11.40, "Bäckerei Sonnenschein")
        add_receipt(store, "b", "2026-11-14", 11.40, "Bäckerei Sonnenschein")  # same paper scanned again
        add_receipt(store, "c", "2026-11-03", 23.47, "Green Basket", currency="USD")
        add_receipt(store, "d", "2026-10-30", 5.00, "Bäckerei Sonnenschein")  # outside November
        add_receipt(store, "e", None, None, "Personalausweis", doc_type="id_document", expiry="2027-03-01")
        add_receipt(store, "f", None, None, "Old pass", doc_type="id_document", expiry="2020-01-01")
        box = add_personal_tools(basic_tools(today=lambda: TODAY), store, memory, word_vector, lambda: None)

        result = box.run("spending", {"start": "2026-11-01", "end": "2026-11-30"}).result
        assert result["count"] == 3
        assert result["totals"] == {"EUR": "22.80", "USD": "23.47"}
        assert result["totals_without_duplicates"] == {"EUR": "11.40", "USD": "23.47"}
        assert result["possible_duplicates"] == [{"document_id": a + 1, "same_as": a}]
        assert tool_summary("spending", result) == (
            "spending: 2 receipts, 23.47 USD, 11.40 EUR (1 possible duplicate left out)")
        bakery = box.run("spending", {"start": "2026-10-01", "end": "today", "shop": "Bäckerei"}).result
        assert bakery["count"] == 3 and "USD" not in bakery["totals"]
        assert box.run("spending", {"start": "2026-10-30", "end": "2026-10-31"}).result["totals"] == {"EUR": "5"}

        [deadline] = box.run("deadlines", {}).result["items"]
        assert deadline["title"] == "Personalausweis" and deadline["days_left"] == 78


# -- memory ------------------------------------------------------------------------------


def test_memories_are_deduplicated_and_forgotten(settings):
    with MemoryStore(settings.db_path) as memory:
        first, new = memory.remember("Ich bin Vegetarierin.", word_vector("ich bin vegetarierin"))
        assert new
        same, new = memory.remember("Ich bin  Vegetarierin.", word_vector("ich bin vegetarierin"))
        assert same == first and not new
        other, _ = memory.remember("My landlord is Lindenhof GmbH.", word_vector("landlord lindenhof"))
        assert [m.text for m in memory.memories()] == ["Ich bin Vegetarierin.", "My landlord is Lindenhof GmbH."]
        found = memory.search_memories(word_vector("landlord lindenhof"), "Lindenhof", 5)
        assert found[0][0].id == other
        assert memory.forget(first) and not memory.forget(first)
        assert [m.id for m in memory.memories()] == [other]
        with pytest.raises(ValueError):
            memory.remember("   ", word_vector("x"))


class Scripted(FakeModel):
    """Answers each model call with the next scripted step: a tool call or a text."""

    def __init__(self, steps):
        super().__init__()
        self.steps = list(steps)

    def stream_chat(self, messages, *, model, think, options, tools=None):
        self.calls.append({"messages": list(messages), "tools": list(tools or [])})
        step = self.steps.pop(0) if self.steps else "done"
        if isinstance(step, dict):
            yield Chunk(tool_calls=[{"function": step}])
            yield Chunk(done=True)
        else:
            yield Chunk(content=step)
            yield Chunk(done=True, stats={"eval_count": 3, "eval_duration": 10**8})


def test_tool_loop_runs_tools_and_answers(settings):
    model = Scripted([{"name": "days_between", "arguments": {"start": "today", "end": "2027-03-01"}},
                      "Noch 78 Tage."])
    with HistoryStore(settings.db_path) as history:
        session = ChatSession(model, history, settings, tools=basic_tools(today=lambda: TODAY),
                              today=lambda: TODAY)
        chunks = list(session.ask("Wie viele Tage bis zum 1. März 2027?"))
        assert [c.tool_name for c in chunks if c.tool_name] == ["days_between"]
        assert "".join(c.content for c in chunks) == "Noch 78 Tage."
        second_call = model.calls[1]["messages"]
        assert second_call[-2].tool_calls and second_call[-1].role == "tool"
        assert json.loads(second_call[-1].content)["days"] == 78
        assert "ALWAYS call spending" in model.calls[0]["messages"][0].content
        assert history.messages(session.conversation_id)[-1].content == "Noch 78 Tage."


def test_endless_tool_calls_are_stopped(settings):
    call = {"name": "calculate", "arguments": {"expression": "1 + 1"}}
    model = Scripted([call] * (MAX_TOOL_ROUNDS + 3))
    with HistoryStore(settings.db_path) as history:
        session = ChatSession(model, history, settings, tools=basic_tools())
        list(session.ask("loop"))
        assert len(model.calls) == MAX_TOOL_ROUNDS + 1
        assert model.calls[-1]["tools"] == []  # last round: no tools offered, the model must answer


def test_remember_tool_and_memories_in_every_conversation(settings):
    model = Scripted([{"name": "remember", "arguments": {"fact": "Der Nutzer ist Vegetarier."}}, "Gemerkt!", "Ok"])
    with HistoryStore(settings.db_path) as history, MemoryStore(settings.db_path) as memory, \
            DocumentStore(settings.db_path) as documents:
        retriever = Retriever(documents, model, settings, memory)
        tools = add_personal_tools(basic_tools(), documents, memory, word_vector, lambda: None)
        session = ChatSession(model, history, settings, retriever=retriever, tools=tools, memory=memory)
        list(session.ask("Merk dir: ich esse kein Fleisch."))
        assert [m.text for m in memory.memories()] == ["Der Nutzer ist Vegetarier."]

        other = ChatSession(model, history, settings, retriever=retriever, memory=memory)
        list(other.ask("Was soll ich heute kochen?"))
        assert "[memory 1] Der Nutzer ist Vegetarier." in model.calls[-1]["messages"][0].content


def test_super_session_uses_other_conversations_only(settings, monkeypatch):
    from beyondme import rag

    monkeypatch.setattr(rag, "CHAT_MAX_DISTANCE", 2.0)  # fake vectors are not as close as real ones
    monkeypatch.setattr(rag, "CHAT_MARGIN", 2.0)
    model = FakeModel(answer="Your bike lock code is 4711.")
    with HistoryStore(settings.db_path) as history, MemoryStore(settings.db_path) as memory, \
            DocumentStore(settings.db_path) as documents:
        retriever = Retriever(documents, model, settings, memory)
        first = ChatSession(model, history, settings, retriever=retriever, memory=memory)
        list(first.ask("My bike lock code is 4711, please keep it."))
        assert len(memory.indexed_message_ids()) == 1  # every answer is indexed

        normal = ChatSession(model, history, settings, retriever=retriever, memory=memory)
        list(normal.ask("bike lock code"))
        assert "<past_conversations>" not in model.calls[-1]["messages"][-1].content

        super_session = ChatSession(model, history, settings, retriever=retriever, memory=memory, super_mode=True)
        list(super_session.ask("bike lock code"))
        sent = model.calls[-1]["messages"][-1].content
        assert f"[chat {first.conversation_id}]" in sent and "4711" in sent
        assert f"[chat {super_session.conversation_id}]" not in sent  # not its own conversation

        memory.forget_conversation(first.conversation_id)
        list(super_session.ask("bike lock code"))
        assert f"[chat {first.conversation_id}]" not in model.calls[-1]["messages"][-1].content


def test_earlier_answers_are_indexed_once(settings):
    model = FakeModel()
    with HistoryStore(settings.db_path) as history, MemoryStore(settings.db_path) as memory:
        session = ChatSession(model, history, settings)  # no memory store: nothing indexed yet
        list(session.ask("one"))
        list(session.ask("two"))
        assert index_past_turns(history, memory, model, settings) == 2
        assert index_past_turns(history, memory, model, settings) == 0


@pytest.mark.parametrize("answer, claimed", [
    ("Ich habe mir gemerkt, dass dein Code 4711 ist.", True),
    ("Got it, I've saved that.", True),
    ("کد شما را به خاطر سپردم.", True),
    ("Dein Code ist 4711.", False),
])
def test_false_save_claims_are_flagged(settings, answer, claimed):
    with HistoryStore(settings.db_path) as history, MemoryStore(settings.db_path) as memory:
        tools = add_personal_tools(basic_tools(), None, memory, word_vector, lambda: None)
        session = ChatSession(Scripted([answer]), history, settings, tools=tools, memory=memory)
        list(session.ask("Mein Fahrradschloss-Code ist 4711."))
        assert session.unsaved_claim is claimed


def test_real_save_is_not_flagged(settings):
    with HistoryStore(settings.db_path) as history, MemoryStore(settings.db_path) as memory:
        tools = add_personal_tools(basic_tools(), None, memory, word_vector, lambda: None)
        model = Scripted([{"name": "remember", "arguments": {"fact": "Fahrradschloss-Code: 4711"}}, "Gemerkt!"])
        session = ChatSession(model, history, settings, tools=tools, memory=memory)
        list(session.ask("Mein Fahrradschloss-Code ist 4711."))
        assert not session.unsaved_claim and memory.memories()[0].text == "Fahrradschloss-Code: 4711"
