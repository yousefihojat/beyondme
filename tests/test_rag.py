import datetime as dt
import math
import sqlite3

import pytest

from beyondme import rag
from beyondme.chat import ChatSession
from beyondme.config import Settings
from beyondme.documents import DocumentStore, NewDocument
from beyondme.history import HistoryStore
from beyondme.llm import LLMError
from beyondme.rag import Retriever, build_prompt, cited_ids
from tests.fakes import FakeModel


def unit(*values):
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


class VectorModel(FakeModel):
    """Embeds the query with a fixed vector chosen by the test."""

    def __init__(self, query_vector, **kwargs):
        super().__init__(**kwargs)
        self.query_vector = query_vector

    def embed(self, texts, *, model):
        self.embed_calls.append(list(texts))
        self._check()
        return [self.query_vector for _ in texts]


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture
def docs(settings):
    """Three documents with hand-made directions in a 3-D space."""
    with DocumentStore(settings.db_path) as store:
        specs = [
            ("contract", "Mietvertrag", "Kaution 2.220,00 EUR, Katzen nur mit Zustimmung", unit(1, 0, 0)),
            ("id_document", "Personalausweis", "Ausweisnummer L01X00T47, gültig bis 01.03.2027", unit(0, 1, 0)),
            ("receipt", "Bäckerei", "Summe 11,40 EUR", unit(0.97, 0.243, 0)),
        ]
        ids = {}
        for i, (doc_type, title, text, vector) in enumerate(specs):
            ids[title] = store.add(NewDocument(sha256=str(i) * 64, original_name=f"{title}.pdf",
                                               stored_path=f"documents/{title}.pdf", doc_type=doc_type,
                                               text=text, extractor="test", title=title,
                                               expiry_date="01.03.2027" if doc_type == "id_document" else None,
                                               expiry_date_iso="2027-03-01" if doc_type == "id_document" else None),
                                   [f"[{doc_type}] {title}\n{text}"], [vector])
        yield store, ids


def titles(sources):
    return [s.document.title for s in sources]


def test_only_clearly_relevant_documents(settings, docs):
    store, _ = docs
    # Close to the contract (distance ~0.01); the receipt is 0.03 further, within the margin.
    near_both = Retriever(store, VectorModel(unit(1, 0.1, 0)), settings).retrieve("Wie hoch ist die Kaution?")
    assert titles(near_both) == ["Mietvertrag", "Bäckerei"]
    # Exactly on the contract: the receipt (0.03 away) is in, the ID card (1.0 away) is not.
    exact = Retriever(store, VectorModel(unit(1, 0, 0)), settings).retrieve("Kaution?")
    assert "Personalausweis" not in titles(exact)
    # A direction far from all documents: nothing is added.
    assert Retriever(store, VectorModel(unit(0, 0, 1)), settings).retrieve("Tell me a joke") == []


def test_margin_drops_weaker_matches(settings, docs, monkeypatch):
    store, _ = docs
    monkeypatch.setattr(rag, "MARGIN", 0.01)
    sources = Retriever(store, VectorModel(unit(1, 0, 0)), settings).retrieve("Kaution")
    assert titles(sources) == ["Mietvertrag"]


def test_exact_numbers_are_found_by_keywords(settings, docs):
    store, _ = docs
    sources = Retriever(store, VectorModel(unit(0, 0, 1)), settings).retrieve("L01X00T47")
    assert titles(sources) == ["Personalausweis"]


class ByQuery(FakeModel):
    """Embeds each query with the vector of the first keyword it contains."""

    def __init__(self, directions):
        super().__init__()
        self.directions = directions

    def embed(self, texts, *, model):
        self.embed_calls.append(list(texts))
        return [next((v for k, v in self.directions.items() if k in t), unit(0, 0, 1)) for t in texts]


def test_new_topic_is_searched_on_its_own(settings, docs):
    store, _ = docs
    model = ByQuery({"Ausweis": unit(0, 1, 0), "Kaution": unit(1, 0, 0)})
    sources = Retriever(store, model, settings).retrieve("Und mein Ausweis?", previous_question="Kaution?")
    assert titles(sources) == ["Personalausweis"]
    assert model.embed_calls == [["Und mein Ausweis?"]]  # no second search needed


def test_short_follow_up_falls_back_to_previous_question(settings, docs):
    store, _ = docs
    model = ByQuery({"Ausweis": unit(0, 1, 0)})
    sources = Retriever(store, model, settings).retrieve("und wann läuft er ab?", previous_question="Mein Ausweis?")
    assert titles(sources) == ["Personalausweis"]
    assert model.embed_calls[-1] == ["Mein Ausweis?\nund wann läuft er ab?"]
    long_question = "This is a long and complete question about something else entirely"
    assert Retriever(store, model, settings).retrieve(long_question, previous_question="Mein Ausweis?") == []
    assert "Mein Ausweis?" not in model.embed_calls[-1][0]


def test_prompt_and_citations(settings, docs):
    store, ids = docs
    sources = Retriever(store, VectorModel(unit(0, 1, 0)), settings).retrieve("Ausweis")
    prompt = build_prompt("Wann läuft mein Ausweis ab?", sources)
    assert f"[#{ids['Personalausweis']}] type: id_document; title: Personalausweis" in prompt
    assert "valid until / deadline: 01.03.2027 (= 2027-03-01)" in prompt
    assert prompt.endswith("Answer in the language of this question.\nQuestion: Wann läuft mein Ausweis ab?")
    assert build_prompt("Hallo", []) == "Hallo"
    assert cited_ids("Am 01.03.2027 [#2], siehe auch [# 8] und [#2].") == [2, 8]
    assert cited_ids("11,40 EUR [#7, #3] und [#4, 9]") == [7, 3, 4, 9]
    assert cited_ids("Liste [1] und [#] sind keine Quellen") == []


def test_chat_uses_documents_but_stores_plain_question(settings, docs, tmp_path):
    store, ids = docs
    model = VectorModel(unit(0, 1, 0), answer=f"Er läuft am 01.03.2027 ab [#{ids['Personalausweis']}].")
    with HistoryStore(settings.db_path) as history:
        session = ChatSession(model, history, settings, retriever=Retriever(store, model, settings),
                              today=lambda: dt.date(2026, 12, 13))
        list(session.ask("Wann läuft mein Ausweis ab?"))
        sent = model.calls[-1]["messages"][-1].content
        assert "<documents>" in sent and "L01X00T47" in sent
        user, answer = history.messages(session.conversation_id)
        assert user.content == "Wann läuft mein Ausweis ab?" and user.sources == ()
        assert answer.sources == (ids["Personalausweis"],)

        session.use_documents = False
        list(session.ask("Und noch etwas?"))
        assert "<documents>" not in model.calls[-1]["messages"][-1].content


def test_chat_still_answers_when_search_fails(settings, docs):
    store, _ = docs

    class BrokenSearch(FakeModel):
        def embed(self, texts, *, model):
            raise LLMError("model 'bge-m3' not found")

    model = BrokenSearch()
    with HistoryStore(settings.db_path) as history:
        session = ChatSession(model, history, settings, retriever=Retriever(store, model, settings))
        assert "".join(c.content for c in session.ask("Hallo")) == "Hallo! Wie kann ich helfen?"
        assert "bge-m3" in session.retrieval_error


def test_old_history_database_is_upgraded(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE conversations (id INTEGER PRIMARY KEY, title TEXT NOT NULL DEFAULT '',
                                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE messages (id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL, role TEXT NOT NULL,
                               content TEXT NOT NULL, model TEXT, created_at TEXT NOT NULL,
                               eval_count INTEGER, duration_ms INTEGER);
        INSERT INTO conversations VALUES (1, 'old', '2026-12-12', '2026-12-12');
        INSERT INTO messages VALUES (1, 1, 'user', 'old message', NULL, '2026-12-12', NULL, NULL);
    """)
    con.close()
    with HistoryStore(db) as history:
        assert history.messages(1)[0].content == "old message"
        history.add_message(1, "assistant", "new [#3]", sources=[3])
        assert history.messages(1)[1].sources == (3,)


def test_eval_questions_are_consistent():
    import json
    from pathlib import Path

    from beyondme.evaluation.checks import check_answer

    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "src" / "beyondme" / "evaluation" / "rag_questions.json").read_text(encoding="utf-8"))
    demo_files = {p.name for p in (root / "demo_data").rglob("*") if p.is_file()}
    ids = [q["id"] for q in data["questions"]]
    assert len(ids) == len(set(ids))
    for q in data["questions"]:
        assert set(q["sources"]) <= demo_files, q["id"]
        check_answer("", q["check"])  # raises on unknown check types
