import io

import pytest

from beyondme.cli import main
from tests.fakes import FakeModel


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    return path


def run(config, argv, inputs=(), model=None):
    out = io.StringIO()
    feed = iter(inputs)

    def fake_input(prompt):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    fake = model or FakeModel()
    code = main(["--config", str(config), *argv], client_factory=lambda s: fake, input_fn=fake_input, out=out)
    return code, out.getvalue(), fake


def test_chat_then_history(config):
    code, output, fake = run(config, [], ["Hallo", "/think on", "Wie viele Tage bis März?", "/exit"])
    assert code == 0
    assert "Hallo! Wie kann ich helfen?" in output
    assert "Thinking on - model qwen3.8:27b-mlx" in output
    assert [c["model"] for c in fake.calls] == ["gemma4:26b-mlx", "qwen3.8:27b-mlx"]

    code, output, _ = run(config, ["history"])
    assert code == 0 and "4 msgs  Hallo" in output

    code, output, _ = run(config, ["history", "show", "1"])
    assert "Wie viele Tage bis März?" in output


def test_continue_latest_conversation(config):
    run(config, [], ["Mein Name ist Erika."])
    code, output, fake = run(config, ["chat", "--continue"], ["Wie heiße ich?"])
    assert code == 0
    assert "user: Mein Name ist Erika." in output
    sent = [m.content for m in fake.calls[-1]["messages"][1:]]
    assert sent[0] == "Mein Name ist Erika." and sent[-1] == "Wie heiße ich?\n\n(Reply in German.)"


def test_continue_unknown_conversation(config):
    code, output, _ = run(config, ["chat", "--continue", "99"])
    assert code == 1 and "No conversation" in output


def test_history_delete(config):
    run(config, [], ["delete me"])
    code, output, _ = run(config, ["history", "delete", "1"])
    assert code == 0 and "Deleted conversation 1" in output
    _, output, _ = run(config, ["history"])
    assert "No conversations yet." in output


def test_commands_and_server_error(config):
    code, output, _ = run(config, [], ["/help", "/model gemma4:12b-mlx", "/model default", "/nope", "hi"],
                          model=FakeModel(fail=True))
    assert code == 0
    assert "/think [on|off]" in output
    assert "Model: gemma4:12b-mlx" in output and "Model: gemma4:26b-mlx" in output
    assert "Unknown command /nope" in output
    assert "Error: Cannot reach the model server" in output


def test_models_and_doctor(config):
    code, output, _ = run(config, ["models"])
    lines = {line.split()[0]: line for line in output.splitlines() if line and not line.startswith("Speech")}
    assert code == 0 and "chat" in lines["gemma4:26b-mlx"] and "think" in lines["qwen3.8:27b-mlx"]

    run(config, [], ["hi"])  # creates the data folder and database
    code, output, _ = run(config, ["doctor"])
    assert code == 0, output
    assert "[FAIL]" not in output

    code, output, _ = run(config, ["doctor"], model=FakeModel(models=["other"]))
    assert code == 1 and "ollama pull gemma4:26b-mlx" in output


def test_bad_config_is_reported(tmp_path):
    bad = tmp_path / "config.toml"
    bad.write_text('server_url = "http://8.8.8.8:11434"\n')
    code, output, _ = run(bad, [])
    assert code == 2 and "Config error" in output


def test_ingest_docs_and_search_commands(config, tmp_path):
    from pathlib import Path

    demo = Path(__file__).resolve().parent.parent / "demo_data"
    inbox = tmp_path / "data" / "inbox"
    code, output, _ = run(config, ["ingest"])
    assert code == 0 and "The inbox is empty" in output

    inbox.mkdir(parents=True, exist_ok=True)
    (inbox / "receipt.png").write_bytes((demo / "images" / "receipt_de.png").read_bytes())
    code, output, _ = run(config, ["ingest"])
    assert code == 0 and "added    #1 receipt.png -> [receipt] Bäckerei Sonnenschein" in output
    assert "11.40 EUR" in output

    code, output, _ = run(config, ["ingest", str(demo / "pdfs" / "contract_de.pdf"), str(tmp_path / "nope.pdf")])
    assert code == 1 and "added    #2 contract_de.pdf" in output and "nope.pdf: not a file" in output

    code, output, _ = run(config, ["docs"])
    assert "1  [receipt] Bäckerei Sonnenschein  14.11.2026 (2026-11-14)  11.40 EUR" in output
    code, output, _ = run(config, ["docs", "list", "--type", "contract"])
    assert "Mietvertrag" in output and "Bäckerei" not in output
    code, output, _ = run(config, ["docs", "show", "2"])
    assert "issuer: Hausverwaltung Lindenhof GmbH" in output and "Kaution" in output

    code, output, _ = run(config, ["search", "Kaution", "Wohnung"])
    assert code == 0 and output.splitlines()[0].startswith("#2")

    code, output, _ = run(config, ["docs", "delete", "1"])
    assert "Deleted document 1" in output
    code, output, _ = run(config, ["docs", "show", "1"])
    assert code == 1


def test_search_without_documents(config):
    code, output, _ = run(config, ["search", "anything"])
    assert code == 0 and "No documents yet" in output


def test_chat_answers_with_sources(config, monkeypatch):
    from pathlib import Path

    from beyondme import rag

    monkeypatch.setattr(rag, "MAX_DISTANCE", 2.0)  # the fake word vectors are not as close as real ones
    monkeypatch.setattr(rag, "MARGIN", 2.0)
    demo = Path(__file__).resolve().parent.parent / "demo_data"
    run(config, ["ingest", str(demo / "pdfs" / "contract_de.pdf")])

    cited = FakeModel(answer="Die Kaution beträgt 2.220,00 EUR [#1].")
    code, output, fake = run(config, [], ["Wie hoch ist meine Kaution?", "/docs off", "Hallo", "/exit"], model=cited)
    assert code == 0
    assert "1 documents" in output
    assert "Sources: #1 Mietvertrag Ahornstraße 12" in output
    assert "Using documents: off" in output
    assert "<documents>" in fake.calls[0]["messages"][-1].content
    assert "<documents>" not in fake.calls[1]["messages"][-1].content

    uncited = FakeModel(answer="Das weiß ich nicht.")
    _, output, _ = run(config, ["chat", "--no-docs"], ["Kaution?"], model=uncited)
    assert "Sources" not in output and "checked documents" not in output
    _, output, _ = run(config, [], ["Kaution?"], model=uncited)
    assert "(checked documents: #1 - none cited)" in output

    _, output, _ = run(config, ["history", "show", "1"])
    assert "sources: #1" in output


def test_super_session_knowledge_on_delete_is_optional(config, tmp_path):
    from beyondme.memory import MemoryStore

    db = tmp_path / "data" / "beyondme.db"
    for _ in range(4):
        run(config, [], ["Mein Fahrradschloss-Code ist 4711."])

    def indexed():
        with MemoryStore(db) as memory:
            return sorted({memory.turn(i).conversation_id for i in range(1, 50) if memory.turn(i)})

    run(config, ["super"], [])  # indexes the earlier answers
    assert indexed() == [1, 2, 3, 4]

    _, output, _ = run(config, ["history", "delete", "1"])
    assert "Deleted conversation 1." in output and indexed() == [2, 3, 4]
    _, output, _ = run(config, ["history", "delete", "2", "--keep-knowledge"])
    assert "still knows" in output and indexed() == [2, 3, 4]

    _, output, _ = run(config, ["history", "forget", "3"])
    assert "is kept" in output and indexed() == [2, 4]
    run(config, ["chat", "--continue", "3"], ["Noch etwas."])  # new answers stay out too
    assert indexed() == [2, 4]
    _, output, _ = run(config, ["history"])
    assert "(hidden from super session)" in output

    run(config, ["history", "include", "3"])
    run(config, ["super"], [])
    assert indexed() == [2, 3, 4]

    config.write_text(config.read_text() + "delete_keeps_knowledge = true\n")
    run(config, ["history", "delete", "4"])
    assert indexed() == [2, 3, 4]
    run(config, ["history", "delete", "3", "--forget-knowledge"])
    assert indexed() == [2, 4]
