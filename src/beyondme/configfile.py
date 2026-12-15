"""Changing settings in config.toml without losing the user's comments, with an undo list."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any

from beyondme.config import DEFAULT_CONFIG_PATH, ConfigError, Settings, load_settings


def config_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.expanduser()
    if os.environ.get("BEYONDME_CONFIG"):
        return Path(os.environ["BEYONDME_CONFIG"]).expanduser()
    return DEFAULT_CONFIG_PATH.expanduser()


def _toml_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def set_value(path: Path, key: str, value: str) -> str | None:
    """Sets a top-level string setting; returns the previous value (None when it was not set).

    The file is checked by loading it again; on any problem the old file is kept.
    """
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = text.splitlines()
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=\s*(.*?)\s*(#.*)?$")
    previous, replaced = None, False
    for index, line in enumerate(lines):
        if line.lstrip().startswith("["):
            break  # only top-level keys before the first table
        match = pattern.match(line)
        if match:
            raw = match.group(1)
            previous = raw[1:-1] if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'" else raw
            lines[index] = f"{key} = {_toml_string(value)}" + (f"  {match.group(2)}" if match.group(2) else "")
            replaced = True
            break
    if not replaced:
        first_table = next((i for i, line in enumerate(lines) if line.lstrip().startswith("[")), len(lines))
        lines.insert(first_table, f"{key} = {_toml_string(value)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(path.name + ".new")
    candidate.write_text("\n".join(lines) + "\n", encoding="utf-8")
    load_settings(candidate)  # raises ConfigError instead of writing a broken file
    os.replace(candidate, path)
    return previous


def record_change(data_dir: Path, role: str, key: str, old: str | None, new: str) -> None:
    log = data_dir / "model_changes.json"
    entries = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    entries.append({"date": dt.datetime.now().isoformat(timespec="seconds"), "role": role, "key": key,
                    "old": old, "new": new})
    data_dir.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")


def last_change(data_dir: Path) -> dict | None:
    log = data_dir / "model_changes.json"
    entries = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    return entries[-1] if entries else None


def drop_last_change(data_dir: Path) -> None:
    log = data_dir / "model_changes.json"
    entries = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    log.write_text(json.dumps(entries[:-1], ensure_ascii=False, indent=1), encoding="utf-8")


ROLE_KEYS = {"chat": "model", "think": "think_model", "vision": "vision_model", "embed": "embed_model",
             "speech": "voice_model"}


def switch_model(settings: Settings, installed: set[str], name: str, role: str, path: Path,
                 sizes: dict[str, float] | None = None) -> tuple[bool, str]:
    """Writes a model choice into config.toml and records it for rollback. Returns (ok, message)."""
    key = ROLE_KEYS[role]
    current = str(getattr(settings, key))
    if role == "embed" and name != settings.embed_model:
        return False, ("Changing the search model means building a new index for all documents, memories and "
                       "conversations. That is not supported yet; the current search model stays.")
    if role == "speech":
        if not (settings.models_dir / name).exists():
            return False, f"Download it first: beyondme voice setup --model {name}"
    elif name not in installed and f"{name}:latest" not in installed:
        size = f" ({sizes[name]:.1f} GB)" if sizes and name in sizes else ""
        return False, f"{name} is not installed{size}. Test it first: beyondme models try {name}"
    if name == current:
        return True, f"{role}: already {name}."
    try:
        old = set_value(path, key, name)
    except ConfigError as exc:
        return False, f"Config error, nothing changed: {exc}"
    record_change(settings.data_dir, role, key, old if old is not None else current, name)
    return True, f"{role}: now {name} (was {current}). Saved in {path}. Undo with: beyondme models rollback"


def rollback(settings: Settings, path: Path) -> tuple[bool, str]:
    change: dict[str, Any] | None = last_change(settings.data_dir)
    if not change:
        return False, "No model switch to undo."
    set_value(path, change["key"], change["old"])
    drop_last_change(settings.data_dir)
    return True, f"{change['role']}: back to {change['old']} (was {change['new']})."
