import json
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from beyondme import rag
from beyondme.config import Settings
from beyondme.server import create_app, load_or_create_token
from tests.fakes import FakeModel

DEMO = Path(__file__).resolve().parent.parent / "demo_data"
TOKEN = "test-token-123"


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data")


def make_client(settings, model=None, paired=True, **kwargs):
    fake = model or FakeModel(answer="Die Kaution beträgt 2.220,00 EUR [#1].")
    client = TestClient(create_app(settings, lambda s: fake, TOKEN, **kwargs), base_url="http://127.0.0.1")
    if paired:
        assert client.post("/api/pair", json={"token": TOKEN}).status_code == 200
    return client, fake


def events(response):
    return [json.loads(line[6:]) for line in response.text.split("\n\n") if line.startswith("data: ")]


def test_token_is_required(settings):
    client, _ = make_client(settings, paired=False)
    assert client.get("/api/status").status_code == 401
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 401
    assert client.post("/api/pair", json={"token": "wrong"}).status_code == 401
    assert client.get("/api/status", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    # The page itself loads without a token (it shows the pairing screen).
    page = client.get("/")
    assert page.status_code == 200 and "BeyondMe" in page.text


def test_pair_cookie_is_protected(settings):
    client, _ = make_client(settings, paired=False)
    cookie = client.post("/api/pair", json={"token": TOKEN}).headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "secure" not in cookie
    client, _ = make_client(settings, paired=False, secure_cookie=True)
    assert "secure" in client.post("/api/pair", json={"token": TOKEN}).headers["set-cookie"].lower()


def test_unknown_hosts_are_refused(settings):
    app = create_app(settings, lambda s: FakeModel(), TOKEN)
    evil = TestClient(app, base_url="http://evil.example.com")
    assert evil.get("/").status_code == 400
    lan = TestClient(create_app(settings, lambda s: FakeModel(), TOKEN, allowed_hosts={"192.168.1.20"}),
                     base_url="http://192.168.1.20")
    assert lan.get("/").status_code == 200


def test_security_headers(settings):
    client, _ = make_client(settings)
    headers = client.get("/").headers
    assert "script-src 'self'" in headers["content-security-policy"]
    assert headers["x-content-type-options"] == "nosniff"
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"


def test_chat_stream_with_sources(settings, monkeypatch):
    monkeypatch.setattr(rag, "MAX_DISTANCE", 2.0)
    monkeypatch.setattr(rag, "MARGIN", 2.0)
    client, fake = make_client(settings)
    with (DEMO / "pdfs" / "contract_de.pdf").open("rb") as handle:
        [added] = client.post("/api/documents", files={"files": ("contract_de.pdf", handle, "application/pdf")}).json()
    assert added["status"] == "added" and added["document"]["type"] == "contract"

    stream = events(client.post("/api/chat", json={"message": "Wie hoch ist meine Kaution?"}))
    kinds = [e["type"] for e in stream]
    assert kinds[0] == "start" and kinds[-1] == "done" and "token" in kinds
    assert "".join(e["text"] for e in stream if e["type"] == "token") == "Die Kaution beträgt 2.220,00 EUR [#1]."
    assert stream[-1]["documents"] == [{"id": 1, "title": "Mietvertrag Ahornstraße 12"}]
    conversation_id = stream[0]["conversation_id"]
    assert conversation_id == 1

    stream = events(client.post("/api/chat", json={"message": "Und noch?", "conversation_id": conversation_id,
                                                   "documents": False}))
    assert "<documents>" not in fake.calls[-1]["messages"][-1].content
    messages = client.get(f"/api/conversations/{conversation_id}").json()
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[1]["sources"] == [1]

    missing = events(client.post("/api/chat", json={"message": "x", "conversation_id": 99}))
    assert missing == [{"type": "error", "message": "no conversation 99"}]


def test_chat_reports_model_errors(settings):
    client, _ = make_client(settings, model=FakeModel(fail=True))
    stream = events(client.post("/api/chat", json={"message": "Hallo"}))
    assert stream[-1]["type"] == "error" and "Cannot reach" in stream[-1]["message"]


def test_conversations_delete_and_super_visibility(settings):
    client, _ = make_client(settings)
    for text in ("one", "two"):
        events(client.post("/api/chat", json={"message": text}))
    listed = client.get("/api/conversations").json()
    assert {c["id"] for c in listed} == {1, 2} and not any(c["hidden_from_super"] for c in listed)

    assert client.post("/api/conversations/1/super?include=false").json()["in_super_session"] is False
    assert [c["hidden_from_super"] for c in client.get("/api/conversations").json() if c["id"] == 1] == [True]
    assert client.delete("/api/conversations/2?keep_knowledge=true").json() == {"deleted": 2, "kept_knowledge": True}
    assert client.delete("/api/conversations/2").status_code == 404
    assert client.get("/api/conversations/2").status_code == 404


def test_documents_files_and_search(settings):
    client, _ = make_client(settings)
    with (DEMO / "images" / "receipt_de.png").open("rb") as handle:
        [result] = client.post("/api/documents", files={"files": ("Kassenbon.png", handle, "image/png")}).json()
    doc_id = result["document"]["id"]
    assert client.get("/api/documents").json()[0]["total"] == 11.4
    assert "Summe" in client.get(f"/api/documents/{doc_id}").json()["text"]
    original = client.get(f"/api/documents/{doc_id}/file")
    assert original.status_code == 200 and original.content == (DEMO / "images" / "receipt_de.png").read_bytes()
    assert client.get("/api/search", params={"q": "Bäckerei"}).json()[0]["id"] == doc_id
    assert not any((settings.data_dir / "uploads").glob("*/*"))  # temporary upload copies are gone
    assert client.delete(f"/api/documents/{doc_id}").json() == {"deleted": doc_id}
    assert client.get(f"/api/documents/{doc_id}/file").status_code == 404


def test_memories_api(settings):
    client, _ = make_client(settings)
    created = client.post("/api/memories", json={"text": "Ich bin Vegetarierin."}).json()
    assert created["new"]
    assert client.get("/api/memories").json()[0]["text"] == "Ich bin Vegetarierin."
    assert client.delete(f"/api/memories/{created['id']}").status_code == 200
    assert client.delete(f"/api/memories/{created['id']}").status_code == 404
    assert client.post("/api/memories", json={"text": ""}).status_code == 422


def test_token_file_is_private_and_stable(settings):
    token = load_or_create_token(settings)
    path = settings.data_dir / "server_token"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and len(token) > 30
    assert load_or_create_token(settings) == token
    assert load_or_create_token(settings, renew=True) != token


def test_lan_mode_requires_https(settings, tmp_path):
    import io

    from beyondme.cli import main

    config = tmp_path / "config.toml"
    config.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    out = io.StringIO()
    assert main(["--config", str(config), "serve", "--lan"], client_factory=lambda s: FakeModel(), out=out) == 2
    assert "needs HTTPS" in out.getvalue() and "mkcert" in out.getvalue()
