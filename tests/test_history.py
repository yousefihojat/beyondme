import stat

from beyondme.history import HistoryStore


def test_conversation_round_trip(tmp_path):
    with HistoryStore(tmp_path / "data" / "beyondme.db") as store:
        cid = store.new_conversation()
        store.add_message(cid, "user", "Wann läuft mein Ausweis ab?\nBitte kurz.")
        store.add_message(cid, "assistant", "Am 01.03.2027.", model="gemma4:26b-mlx", eval_count=7, duration_ms=300)
        messages = store.messages(cid)
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[1].model == "gemma4:26b-mlx"
        [info] = store.conversations()
        assert info.title == "Wann läuft mein Ausweis ab? Bitte kurz."
        assert info.message_count == 2
        assert store.latest_conversation_id() == cid


def test_title_comes_from_first_user_message_only(tmp_path):
    with HistoryStore(tmp_path / "h.db") as store:
        cid = store.new_conversation()
        store.add_message(cid, "user", "x" * 100)
        store.add_message(cid, "user", "second question")
        assert store.conversations()[0].title == "x" * 60


def test_delete_removes_messages(tmp_path):
    with HistoryStore(tmp_path / "h.db") as store:
        keep, drop = store.new_conversation(), store.new_conversation()
        store.add_message(drop, "user", "delete me")
        store.add_message(keep, "user", "keep me")
        assert store.delete_conversation(drop)
        assert not store.delete_conversation(drop)
        assert not store.exists(drop)
        assert store.messages(drop) == []
        assert [c.id for c in store.conversations()] == [keep]
        count = store._db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        assert count == 1


def test_files_are_private(tmp_path):
    db = tmp_path / "private" / "beyondme.db"
    HistoryStore(db).close()
    assert stat.S_IMODE(db.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(db.stat().st_mode) == 0o600


def test_persian_text_survives(tmp_path):
    db = tmp_path / "h.db"
    with HistoryStore(db) as store:
        cid = store.new_conversation()
        store.add_message(cid, "user", "رسید خرید من کجاست؟")
    with HistoryStore(db) as store:
        assert store.messages(cid)[0].content == "رسید خرید من کجاست؟"
