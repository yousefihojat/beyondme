"""The model advisor: which models fit this computer, how fast they should be, what to try.

The catalogue (data/models.json) ships with BeyondMe, so suggestions work
offline. `beyondme models catalog --update` can save a newer copy in the data
folder, which is then preferred.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from beyondme.config import Settings
from beyondme.machine import GIB, Machine

BUNDLED_CATALOG = Path(__file__).parent / "data" / "models.json"
ROLES = {
    "chat": "main model for answers",
    "think": "thinking model (slower, for hard questions)",
    "vision": "reads photos and scanned documents",
    "embed": "search model (finds matching documents)",
    "speech": "speech recognition",
    "code": "programming",
    "small": "small and fast",
}
CONFIG_KEY = {"chat": "model", "think": "think_model", "vision": "vision_model", "embed": "embed_model",
              "speech": "voice_model"}
RUNTIME_GB = 1.0  # context cache and runtime on top of the weights, at 8k context
COMPANION_GB = 1.2  # the search model stays loaded next to the chat model
DISK_MARGIN_GB = 2.0


class CatalogError(ValueError):
    """The catalogue file is missing or malformed."""


@dataclass(frozen=True)
class CatalogModel:
    name: str
    label: str
    family: str
    download_gb: float
    engine: str
    roles: tuple[str, ...]
    quality: int
    quality_basis: str
    note: str = ""
    params_b: float | None = None
    active_b: float | None = None
    tools: bool = False
    thinking: bool = False
    vision: bool = False
    languages: dict[str, str] = field(default_factory=dict)
    licence: str = ""
    measured_tokens_per_second: dict[str, float] = field(default_factory=dict)  # chip -> speed

    @property
    def memory_gb(self) -> float:
        """Memory needed while it runs (GiB): the weights plus context and runtime."""
        if self.engine == "whisper":
            return self.download_gb * 1e9 / GIB + 0.5
        return self.download_gb * 1e9 / GIB + (0 if "embed" in self.roles else RUNTIME_GB)


@dataclass(frozen=True)
class Catalog:
    version: int
    updated: str
    models: tuple[CatalogModel, ...]
    source: str

    def get(self, name: str) -> CatalogModel | None:
        wanted = name if ":" in name or name.endswith(".bin") else f"{name}:latest"
        return next((m for m in self.models if m.name in (name, wanted)), None)


def parse_catalog(data: Any, source: str) -> Catalog:
    try:
        if not isinstance(data, dict) or data.get("version") != 1:
            raise CatalogError(f"{source}: unknown catalogue version")
        fields = CatalogModel.__dataclass_fields__
        models = []
        for raw in data["models"]:
            values = {k: v for k, v in raw.items() if k in fields}
            values["roles"] = tuple(values["roles"])
            model = CatalogModel(**values)
            if not model.name or model.download_gb <= 0 or not set(model.roles) <= set(ROLES):
                raise CatalogError(f"{source}: bad entry {model.name!r}")
            models.append(model)
        return Catalog(version=1, updated=str(data["updated"]), models=tuple(models), source=source)
    except (KeyError, TypeError) as exc:
        raise CatalogError(f"{source}: malformed catalogue ({exc})") from exc


def load_catalog(settings: Settings) -> Catalog:
    """The bundled catalogue, or a newer one saved by `beyondme models catalog --update`."""
    bundled = parse_catalog(json.loads(BUNDLED_CATALOG.read_text(encoding="utf-8")), "bundled")
    saved = settings.data_dir / "catalog.json"
    if saved.exists():
        try:
            newer = parse_catalog(json.loads(saved.read_text(encoding="utf-8")), str(saved))
            if newer.updated >= bundled.updated:
                return newer
        except (CatalogError, json.JSONDecodeError):
            pass  # a broken download never replaces the bundled list
    return bundled


@dataclass(frozen=True)
class Fit:
    model: CatalogModel
    verdict: str  # "fits", "raise-limit", "too-big", "wrong-engine"
    memory_gb: float
    tokens_per_second: float | None
    disk_ok: bool
    installed: bool

    @property
    def usable(self) -> bool:
        return self.verdict in ("fits", "raise-limit")

    def explain(self, machine: Machine) -> str:
        parts = [f"{self.model.download_gb:.1f} GB download"]
        if self.verdict == "fits":
            spare = machine.gpu_limit_gb - COMPANION_GB - self.memory_gb
            parts.append(f"fits with {spare:.0f} GB to spare")
        elif self.verdict == "raise-limit":
            needed_mb = int((self.memory_gb + COMPANION_GB + 1) * 1024)
            parts.append(f"fits only with a raised GPU memory limit (sudo sysctl iogpu.wired_limit_mb={needed_mb})")
        elif self.verdict == "too-big":
            parts.append(f"needs about {self.memory_gb + COMPANION_GB + 6:.0f} GB of memory")
        else:
            parts.append("made for Apple silicon (MLX)")
        if self.tokens_per_second:
            measured = machine.chip in self.model.measured_tokens_per_second
            speed = f"{self.tokens_per_second:.0f} tokens/s" + (" measured" if measured else "")
            parts.append(speed if measured else f"about {speed}")
            if self.tokens_per_second < 15 and "speech" not in self.model.roles:
                parts.append("slow for chat")
        if self.installed:
            parts.append("installed")
        elif not self.disk_ok and self.usable:
            parts.append("not enough free disk")
        return ", ".join(parts)


def estimate_speed(model: CatalogModel, machine: Machine) -> float | None:
    """Rough writing speed in tokens per second, from memory speed and the active part of the model.

    Each new token reads the active weights once. Calibrated on the M2 Pro: Gemma 4
    26B-A4B (mixture of experts) reaches about 55 % of the theoretical speed, Qwen3.8
    27B (dense) about 100 % thanks to multi-token prediction in the MLX engine.
    """
    if machine.chip in model.measured_tokens_per_second:
        return model.measured_tokens_per_second[machine.chip]
    if not machine.bandwidth_gbs or not model.params_b or not model.active_b or "embed" in model.roles:
        return None
    bytes_per_param = model.download_gb / model.params_b
    active_gb = model.active_b * bytes_per_param
    efficiency = 0.55 if model.active_b < model.params_b * 0.5 else 1.0
    return round(machine.bandwidth_gbs / active_gb * efficiency, 1)


def assess(model: CatalogModel, machine: Machine, installed: set[str]) -> Fit:
    is_installed = model.name in installed or model.name.removesuffix(":latest") in installed
    disk_ok = is_installed or machine.free_disk_gb >= model.download_gb + DISK_MARGIN_GB
    budget = machine.gpu_limit_gb - (0 if "embed" in model.roles or model.engine == "whisper" else COMPANION_GB)
    if model.engine == "mlx" and not machine.apple_silicon:
        verdict = "wrong-engine"
    elif model.memory_gb <= budget:
        verdict = "fits"
    elif model.memory_gb <= machine.raisable_gb - COMPANION_GB:
        verdict = "raise-limit"
    else:
        verdict = "too-big"
    return Fit(model, verdict, round(model.memory_gb, 1), estimate_speed(model, machine), disk_ok, is_installed)


def current_models(settings: Settings) -> dict[str, str]:
    return {role: str(getattr(settings, key)) for role, key in CONFIG_KEY.items()}


def suggest(catalog: Catalog, machine: Machine, installed: set[str], role: str, limit: int = 5) -> list[Fit]:
    """Models for one role that this computer can run, best first; on a Mac, MLX versions are preferred."""
    fits = [assess(m, machine, installed) for m in catalog.models if role in m.roles]
    usable = [f for f in fits if f.usable]
    if machine.apple_silicon:  # skip the GGUF copy when the MLX version of the same model is listed
        labels = {f.model.label for f in usable if f.model.engine == "mlx"}
        usable = [f for f in usable if f.model.engine != "gguf" or f.model.label.replace(" (GGUF)", "") not in labels]
    usable.sort(key=lambda f: (f.verdict != "fits", -f.model.quality, -(f.tokens_per_second or 0)))
    return usable[:limit]


def too_big(catalog: Catalog, machine: Machine, role: str = "chat") -> list[Fit]:
    """Strong models this computer cannot run, with what they would need (hardware advice)."""
    fits = [assess(m, machine, set()) for m in catalog.models if role in m.roles]
    return sorted((f for f in fits if f.verdict == "too-big"), key=lambda f: -f.model.quality)


@dataclass(frozen=True)
class Upgrade:
    role: str
    current: str
    better: Fit
    gain: int


def upgrades(catalog: Catalog, machine: Machine, settings: Settings, installed: set[str]) -> list[Upgrade]:
    """For each role: a model that fits and is expected to be clearly better than the current one."""
    found = []
    for role, current in current_models(settings).items():
        now = catalog.get(current)
        baseline = now.quality if now else 0
        for fit in suggest(catalog, machine, installed, role, limit=10):
            if fit.model.name != current and fit.verdict == "fits" and fit.model.quality >= baseline + 3:
                found.append(Upgrade(role, current, fit, fit.model.quality - baseline))
                break
    return found
