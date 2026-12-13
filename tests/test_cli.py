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
    assert sent[0] == "Mein Name ist Erika." and sent[-1] == "Wie heiße ich?"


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
    assert code == 0 and "gemma4:26b-mlx (default)" in output and "qwen3.8:27b-mlx (thinking)" in output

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
