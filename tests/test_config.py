from pathlib import Path

import pytest

from beyondme.config import ConfigError, Settings, load_settings, validate_server_url


def test_missing_default_file_means_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr("beyondme.config.DEFAULT_CONFIG_PATH", tmp_path / "none.toml")
    assert load_settings(env={}) == Settings()
    assert Settings().model == "gemma4:26b-mlx"
    assert Settings().server_url == "http://127.0.0.1:11434"


def test_missing_explicit_file_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "missing.toml", env={})


def test_loads_values_and_expands_home(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('model = "gemma4:12b-mlx"\ndata_dir = "~/SomewhereElse"\nnum_ctx = 16384\ntemperature = 0.3\n')
    settings = load_settings(cfg, env={})
    assert settings.model == "gemma4:12b-mlx"
    assert settings.data_dir == Path("~/SomewhereElse").expanduser()
    assert settings.db_path.name == "beyondme.db"
    assert settings.num_ctx == 16384 and settings.temperature == 0.3


def test_env_variable_points_to_config(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('model = "x"\n')
    assert load_settings(env={"BEYONDME_CONFIG": str(cfg)}).model == "x"


@pytest.mark.parametrize(
    "content, message",
    [
        ('modle = "typo"\n', "unknown setting"),
        ("num_ctx = \"big\"\n", "wrong type"),
        ("allow_home_network = 1\n", "wrong type"),
        ("num_ctx = 512\n", "at least 2048"),
        ("temperature = 5\n", "between 0 and 2"),
        ("model = \n", "config.toml"),
    ],
)
def test_invalid_config(tmp_path, content, message):
    cfg = tmp_path / "config.toml"
    cfg.write_text(content)
    with pytest.raises(ConfigError, match=message):
        load_settings(cfg, env={})


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"])
def test_local_servers_are_allowed(url):
    validate_server_url(url, allow_home_network=False)


@pytest.mark.parametrize("url", ["http://192.168.1.20:11434", "http://10.0.0.5:11434", "http://homeserver.local:11434"])
def test_home_network_needs_opt_in(url):
    with pytest.raises(ConfigError):
        validate_server_url(url, allow_home_network=False)
    validate_server_url(url, allow_home_network=True)


@pytest.mark.parametrize(
    "url", ["http://8.8.8.8:11434", "https://api.example.com/v1", "ftp://127.0.0.1", "127.0.0.1:11434"]
)
def test_public_or_malformed_servers_are_rejected(url):
    with pytest.raises(ConfigError):
        validate_server_url(url, allow_home_network=True)


def test_public_server_in_config_file_is_rejected(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('server_url = "https://api.example.com"\nallow_home_network = true\n')
    with pytest.raises(ConfigError, match="not local"):
        load_settings(cfg, env={})
