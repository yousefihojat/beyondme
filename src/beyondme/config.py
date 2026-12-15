"""Settings, read from a TOML file.

Lookup order for the file: the explicit path, then $BEYONDME_CONFIG, then
~/.config/beyondme/config.toml. A missing file means all defaults.

Example config.toml:

    model = "gemma4:26b-mlx"
    think_model = "qwen3.8:27b-mlx"
    data_dir = "~/BeyondMeData"
    server_url = "http://127.0.0.1:11434"
"""

from __future__ import annotations

import ipaddress
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_CONFIG_PATH = Path("~/.config/beyondme/config.toml")


class ConfigError(ValueError):
    """The config file or a setting in it is invalid."""


@dataclass(frozen=True)
class Settings:
    server_url: str = "http://127.0.0.1:11434"
    model: str = "gemma4:26b-mlx"
    think_model: str = "qwen3.8:27b-mlx"
    vision_model: str = "gemma4:26b-mlx"
    embed_model: str = "bge-m3"
    data_dir: Path = Path("~/BeyondMeData").expanduser()
    num_ctx: int = 8192
    temperature: float = 0.7
    allow_home_network: bool = False
    # Deleting a conversation also removes it from the super session, unless this is true.
    delete_keeps_knowledge: bool = False
    # Voice input: a whisper.cpp model file (a name inside <data_dir>/models, or a full path)
    # and the whisper.cpp command (installed with: brew install whisper-cpp).
    voice_model: str = "ggml-large-v3-turbo-q5_0.bin"
    whisper_command: str = "whisper-cli"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "beyondme.db"

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def voice_model_path(self) -> Path:
        path = Path(self.voice_model).expanduser()
        return path if path.is_absolute() else self.models_dir / path


_KEYS = {f.name for f in fields(Settings)}


def validate_server_url(url: str, allow_home_network: bool) -> None:
    """Only this computer, or the home network when allowed, may serve the model.

    BeyondMe must never send personal data to the internet, so public
    addresses and public host names are rejected.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ConfigError(f"server_url must look like http://127.0.0.1:11434, got {url!r}")
    host = parsed.hostname
    if host == "localhost":
        return
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if allow_home_network and host.endswith(".local"):
            return
        raise ConfigError(
            f"server_url host {host!r} is not local. Use 127.0.0.1, or a home-network "
            "address with allow_home_network = true."
        ) from None
    if ip.is_loopback:
        return
    if ip.is_private and not ip.is_link_local:
        if allow_home_network:
            return
        raise ConfigError(f"{host} is on the home network; set allow_home_network = true to use it.")
    raise ConfigError(f"{host} is a public address; BeyondMe only talks to local servers.")


def _coerce(name: str, value: Any) -> Any:
    expected = {"server_url": str, "model": str, "think_model": str, "vision_model": str,
                "embed_model": str, "data_dir": str,
                "num_ctx": int, "temperature": (int, float), "allow_home_network": bool,
                "delete_keeps_knowledge": bool, "voice_model": str, "whisper_command": str}[name]
    if isinstance(value, bool) and expected is not bool:
        raise ConfigError(f"{name} has the wrong type: {value!r}")
    if not isinstance(value, expected):
        raise ConfigError(f"{name} has the wrong type: {value!r}")
    if name == "data_dir":
        return Path(value).expanduser()
    if name == "temperature":
        return float(value)
    return value


def load_settings(path: Path | None = None, env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    if path is None and env.get("BEYONDME_CONFIG"):
        path = Path(env["BEYONDME_CONFIG"])
    config_path = (path or DEFAULT_CONFIG_PATH).expanduser()

    values: dict[str, Any] = {}
    if config_path.exists():
        try:
            raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{config_path}: {exc}") from exc
        unknown = sorted(set(raw) - _KEYS)
        if unknown:
            raise ConfigError(f"{config_path}: unknown setting(s): {', '.join(unknown)}")
        values = {name: _coerce(name, value) for name, value in raw.items()}
    elif path is not None:
        raise ConfigError(f"config file not found: {config_path}")

    settings = Settings(**values)
    if settings.num_ctx < 2048:
        raise ConfigError("num_ctx must be at least 2048")
    if not 0 <= settings.temperature <= 2:
        raise ConfigError("temperature must be between 0 and 2")
    validate_server_url(settings.server_url, settings.allow_home_network)
    return settings
