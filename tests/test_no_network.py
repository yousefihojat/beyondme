"""Proof that BeyondMe only talks to this computer.

The real HTTP client runs against a stand-in model server on 127.0.0.1, while
every socket connection and DNS lookup in the process is checked. Any attempt to
reach another address fails the test.
"""

import io
import json
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from beyondme.cli import main
from beyondme.config import load_settings
from beyondme.llm import OllamaClient
from beyondme.server import create_app
from tests.fakes import IMAGE_TEXT, default_fields, word_vector

ROOT = Path(__file__).resolve().parent.parent
LOCAL = {"127.0.0.1", "::1", "localhost"}


class StubOllama(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output clean
        pass

    def _json(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/version":
            return self._json({"version": "stub"})
        return self._json({"models": [{"name": n} for n in ("gemma4:26b-mlx", "qwen3.8:27b-mlx", "bge-m3:latest")]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            return self._json({"embeddings": [word_vector(t) for t in request["input"]]})
        if not request.get("stream", True):  # structured extraction
            properties = request["format"]["properties"]
            text = request["messages"][-1]["content"].split("Document text:\n")[-1]
            if list(properties) == ["text"]:
                answer = {"text": IMAGE_TEXT}
            elif "text" in properties:
                answer = {**default_fields(IMAGE_TEXT), "text": IMAGE_TEXT}
            else:
                answer = default_fields(text)
            return self._json({"message": {"role": "assistant", "content": json.dumps(answer)}, "done": True})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for piece in ("Die Kaution ", "steht im Vertrag [#2]."):
            self.wfile.write((json.dumps({"message": {"content": piece}, "done": False}) + "\n").encode())
        self.wfile.write((json.dumps({"message": {"content": ""}, "done": True, "eval_count": 5,
                                      "eval_duration": 10**8}) + "\n").encode())


@pytest.fixture
def stub_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def network_guard(monkeypatch):
    """Record every outgoing connection; refuse anything that is not this computer."""
    seen: list[str] = []
    real_connect, real_getaddrinfo = socket.socket.connect, socket.getaddrinfo

    def connect(sock, address):
        host = address[0] if isinstance(address, tuple) else str(address)
        seen.append(host)
        if sock.family in (socket.AF_INET, socket.AF_INET6) and host not in LOCAL:
            raise AssertionError(f"BeyondMe tried to connect to {host}")
        return real_connect(sock, address)

    def getaddrinfo(host, *args, **kwargs):
        if host not in LOCAL and host is not None:
            raise AssertionError(f"BeyondMe tried to look up {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return seen


def test_whole_app_only_talks_to_this_computer(tmp_path, stub_server, network_guard):
    config = tmp_path / "config.toml"
    config.write_text(f'data_dir = "{tmp_path / "data"}"\nserver_url = "{stub_server}"\n')
    note = tmp_path / "notiz.md"
    note.write_text("Personalausweis gültig bis 01.03.2027")

    def run(argv, inputs=()):
        feed = iter(inputs)

        def fake_input(prompt):
            try:
                return next(feed)
            except StopIteration:
                raise EOFError from None

        out = io.StringIO()
        code = main(["--config", str(config), *argv], input_fn=fake_input, out=out)  # real OllamaClient
        return code, out.getvalue()

    assert run(["doctor"])[0] == 0
    code, output = run(["ingest", str(ROOT / "demo_data/images/receipt_de.png"),
                        str(ROOT / "demo_data/pdfs/contract_de.pdf"), str(note)])
    assert code == 0 and output.count("added") == 3
    assert run(["search", "Kaution"])[0] == 0
    assert run(["memory", "add", "Ich bin Vegetarierin."])[0] == 0
    code, output = run([], ["Wie hoch ist meine Kaution?", "/exit"])
    assert code == 0 and "Die Kaution steht im Vertrag [#2]." in output
    assert run(["super"], ["Was weißt du noch?"])[0] == 0

    settings = load_settings(config)
    web = TestClient(create_app(settings, lambda s: OllamaClient(s.server_url), "token"), base_url="http://127.0.0.1")
    web.post("/api/pair", json={"token": "token"})
    assert "Kaution" in web.post("/api/chat", json={"message": "Kaution?"}).text
    assert web.get("/api/search", params={"q": "Bäckerei"}).status_code == 200

    assert network_guard, "the guard saw no connections at all - it is not working"
    assert set(network_guard) <= LOCAL


def test_guard_catches_outside_connections(network_guard):
    with pytest.raises(AssertionError, match="tried to"):
        socket.create_connection(("example.com", 443), timeout=1)
    with pytest.raises(AssertionError, match="tried to connect to 93.184.215.14"):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("93.184.215.14", 443))


def test_source_code_contains_no_outside_addresses():
    allowed = re.compile(r"https?://(127\.0\.0\.1|localhost|\[::1\]|192\.168\.|10\.|homeserver\.local)")
    offenders = []
    sources = [*(ROOT / "src").rglob("*.py"), *(ROOT / "src").rglob("*.js"), *(ROOT / "src").rglob("*.html"),
               *(ROOT / "macos" / "Sources").rglob("*.swift")]
    assert any(p.suffix == ".swift" for p in sources), "the menu-bar app sources were not found"
    for path in sources:
        if path == ROOT / "src" / "beyondme" / "online.py":
            continue  # the one module for explicit downloads; see the next test
        for match in re.finditer(r"https?://[^\s\"'`)>]+", path.read_text(encoding="utf-8")):
            if not allowed.match(match[0]):
                offenders.append(f"{path.relative_to(ROOT)}: {match[0]}")
    assert offenders == []


def test_internet_access_is_kept_in_one_module():
    """online.py may download public files, but only explicit commands may use it."""
    users = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "src").rglob("*.py")
                   if re.search(r"\bonline\b", path.read_text(encoding="utf-8"))
                   and path.name != "online.py")
    assert users == ["src/beyondme/cli.py"]
    cli = (ROOT / "src" / "beyondme" / "cli.py").read_text(encoding="utf-8")
    # only `beyondme voice setup` (after asking) and `beyondme models catalog --update`
    assert sorted(re.findall(r"online\.(\w+)\(", cli)) == ["download", "update_catalog"]
    online_source = (ROOT / "src" / "beyondme" / "online.py").read_text(encoding="utf-8")
    assert "http://" not in online_source.replace('"http://"', "")  # downloads use HTTPS only
