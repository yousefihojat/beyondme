import json
import subprocess
from dataclasses import replace

import httpx
import pytest

from beyondme import online
from beyondme.advisor import (BUNDLED_CATALOG, ROLES, Catalog, CatalogError, CatalogModel, assess, estimate_speed,
                              load_catalog, parse_catalog, suggest, upgrades)
from beyondme.audition import Audition, Result, recommend
from beyondme.cli import main
from beyondme.config import ConfigError, Settings, load_settings
from beyondme.configfile import set_value
from beyondme.machine import Machine, default_gpu_limit, detect

M2_PRO = Machine(chip="Apple M2 Pro", memory_gb=32, gpu_limit_gb=21.3, gpu_limit_raised=False, free_disk_gb=60,
                 bandwidth_gbs=200, apple_silicon=True, os="macOS")
LINUX = Machine(chip="x86_64", memory_gb=64, gpu_limit_gb=58, gpu_limit_raised=False, free_disk_gb=500,
                bandwidth_gbs=None, apple_silicon=False, os="Linux")


def model(name, gb, roles=("chat",), quality=80, engine="mlx", params=26, active=4, **extra):
    label = extra.pop("label", name)
    return CatalogModel(name=name, label=label, family="x", download_gb=gb, engine=engine, roles=tuple(roles),
                        quality=quality, quality_basis="estimate", params_b=params, active_b=active, **extra)


# -- the machine ---------------------------------------------------------------------------

def fake_sysctl(values):
    def run(command, capture_output, text, check):
        return subprocess.CompletedProcess(command, 0, values.get(command[-1], ""), "")
    return run


def test_detects_a_mac(tmp_path):
    values = {"machdep.cpu.brand_string": "Apple M2 Pro", "hw.memsize": str(32 * 2**30), "iogpu.wired_limit_mb": "0"}
    mac = detect(tmp_path, run=fake_sysctl(values), system="Darwin")
    assert (mac.memory_gb, mac.gpu_limit_gb, mac.gpu_limit_raised, mac.bandwidth_gbs) == (32, 21.3, False, 200)
    raised = detect(tmp_path, run=fake_sysctl(values | {"iogpu.wired_limit_mb": "26624"}), system="Darwin")
    assert raised.gpu_limit_gb == 26.0 and raised.gpu_limit_raised
    assert default_gpu_limit(64) == 48 and "32 GB memory" in mac.describe()


# -- fitting models to the machine ----------------------------------------------------------

def test_fit_verdicts():
    assert assess(model("small", 7.7), M2_PRO, set()).verdict == "fits"
    assert assess(model("medium", 23.1), M2_PRO, set()).verdict == "raise-limit"
    big = assess(model("huge", 37.0), M2_PRO, set())
    assert big.verdict == "too-big" and "needs about" in big.explain(M2_PRO)
    assert assess(model("mac-only", 7.7), LINUX, set()).verdict == "wrong-engine"
    assert assess(model("gguf", 37.0, engine="gguf"), LINUX, set()).verdict == "fits"
    tight = replace(M2_PRO, free_disk_gb=10)
    fit = assess(model("x", 18.3), tight, set())
    assert not fit.disk_ok and "not enough free disk" in fit.explain(tight)
    assert assess(model("x", 18.3), tight, {"x"}).disk_ok  # already installed


def test_speed_estimate_and_measured_speed():
    moe = model("moe", 18.3, params=26, active=4)
    dense = model("dense", 18.2, params=27, active=27)
    assert 35 <= estimate_speed(moe, M2_PRO) <= 45  # Gemma 4 26B-A4B measured 39 tokens/s
    assert 9 <= estimate_speed(dense, M2_PRO) <= 15  # Qwen3.8 27B measured 14 tokens/s
    assert estimate_speed(moe, LINUX) is None
    measured = model("m", 18.3, measured_tokens_per_second={"Apple M2 Pro": 39.1})
    assert estimate_speed(measured, M2_PRO) == 39.1 and "measured" in assess(measured, M2_PRO, set()).explain(M2_PRO)


def test_suggestions_prefer_quality_and_mlx():
    catalog = Catalog(1, "2026-12-15", (
        model("good-mlx", 18, quality=90, label="Good"), model("good-gguf", 18, quality=90, engine="gguf",
                                                               label="Good (GGUF)"),
        model("better-but-big", 40, quality=99, engine="gguf"), model("ok", 8, quality=70)), "test")
    names = [f.model.name for f in suggest(catalog, M2_PRO, set(), "chat")]
    assert names == ["good-mlx", "ok"]
    assert [f.model.name for f in suggest(catalog, LINUX, set(), "chat")] == ["better-but-big", "good-gguf"]


def test_upgrade_check(tmp_path):
    catalog = Catalog(1, "2026-12-15", (model("now", 18, quality=80), model("newer", 18, ("chat", "think"), quality=90),
                                        model("tiny-gain", 18, roles=("think",), quality=81)), "test")
    settings = Settings(data_dir=tmp_path, model="now", think_model="tiny-gain")
    found = upgrades(catalog, M2_PRO, settings, {"now"})
    assert [(u.role, u.better.model.name, u.gain) for u in found] == [("chat", "newer", 10), ("think", "newer", 9)]


# -- the catalogue ---------------------------------------------------------------------------

def test_bundled_catalogue_is_valid():
    data = json.loads(BUNDLED_CATALOG.read_text(encoding="utf-8"))
    catalog = parse_catalog(data, "bundled")
    names = [m.name for m in catalog.models]
    assert len(names) == len(set(names)) >= 30
    for entry in catalog.models:
        assert set(entry.roles) <= set(ROLES) and entry.quality_basis in ("measured", "estimate")
        assert entry.engine in ("mlx", "gguf", "whisper")
    for role in ("chat", "think", "vision", "embed", "speech", "small"):
        assert any(role in m.roles for m in catalog.models), role
    assert {"gemma4:26b-mlx", "qwen3.8:27b-mlx", "bge-m3:latest"} <= set(names)
    assert set(online.WHISPER_MODELS) <= set(names)


def test_newer_saved_catalogue_wins_and_broken_one_is_ignored(tmp_path):
    settings = Settings(data_dir=tmp_path)
    data = json.loads(BUNDLED_CATALOG.read_text(encoding="utf-8"))
    (tmp_path / "catalog.json").write_text(json.dumps(data | {"updated": "2099-01-01", "models": data["models"][:2]}))
    assert load_catalog(settings).updated == "2099-01-01"
    (tmp_path / "catalog.json").write_text('{"version": 1, "updated": "2099-01-01", "models": [{"name": ""}]}')
    assert load_catalog(settings).source == "bundled"
    with pytest.raises(CatalogError):
        parse_catalog({"version": 2}, "x")


def test_catalogue_update_checks_before_saving(tmp_path):
    good = BUNDLED_CATALOG.read_bytes()
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=good)))
    target = tmp_path / "catalog.json"
    assert online.update_catalog(target, client=client) == target and target.read_bytes() == good
    for body in (b"not json", b'{"version": 9}'):
        bad = httpx.Client(transport=httpx.MockTransport(lambda r, body=body: httpx.Response(200, content=body)))
        with pytest.raises(online.DownloadError, match="not valid"):
            online.update_catalog(tmp_path / "other.json", client=bad)
        assert not (tmp_path / "other.json").exists()


# -- switching models in config.toml ----------------------------------------------------------

def test_set_value_keeps_comments_and_refuses_broken_settings(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('# my settings\nmodel = "gemma4:26b-mlx"  # the default\ndata_dir = "/tmp/bm"\n')
    assert set_value(path, "model", "gemma4:31b-mlx") == "gemma4:26b-mlx"
    assert set_value(path, "think_model", "gemma4:26b-mlx") is None
    text = path.read_text()
    assert '# my settings' in text and 'model = "gemma4:31b-mlx"  # the default' in text
    assert load_settings(path).think_model == "gemma4:26b-mlx"
    with pytest.raises(ConfigError):
        set_value(path, "server_url", "http://8.8.8.8:11434")
    assert "8.8.8.8" not in path.read_text()


class FakeOllama:
    def __init__(self, installed):
        self.installed = dict(installed)
        self.pulled, self.deleted = [], []

    def list_models(self):
        return sorted(self.installed)

    def installed_sizes(self):
        return dict(self.installed)

    def pull(self, name, progress=None):
        if progress:
            progress("pulling", 5, 10)
        self.installed[name] = 1
        self.pulled.append(name)

    def delete(self, name):
        self.installed.pop(name, None)
        self.deleted.append(name)


def test_use_and_rollback_through_the_cli(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    fake = FakeOllama({"gemma4:26b-mlx": 1, "gemma4:12b-mlx": 1})
    lines = []

    class Out:
        def write(self, text):
            lines.append(text)

        def flush(self):
            pass

        def isatty(self):
            return False

    def run(*argv):
        return main(["--config", str(config), "models", *argv], client_factory=lambda s: fake, out=Out(),
                    input_fn=lambda prompt: "y")

    assert run("use", "not-installed:1b") == 1 and "not installed" in "".join(lines)
    assert run("use", "gemma4:12b-mlx") == 0
    assert load_settings(config).model == "gemma4:12b-mlx"
    assert run("use", "bge-small", "--role", "embed") == 1  # re-indexing is not supported yet
    assert run("rollback") == 0
    assert load_settings(config).model == "gemma4:26b-mlx"
    assert run("remove", "gemma4:26b-mlx") == 1  # in use
    assert run("remove", "gemma4:12b-mlx") == 0 and fake.deleted == ["gemma4:12b-mlx"]


# -- the audition ---------------------------------------------------------------------------

def scores(table):
    def bench(model):
        return {"score": table[model][0], "gen_tok_s": table[model][2], "memory_gb": 10.0}

    def documents(model):
        done, total = (int(x) for x in table[model][1].split("/"))
        return {"summary": {"passed": done, "total": total},
                "results": [{"id": f"q{i}", "answer_ok": i < done, "source_ok": True} for i in range(total)]}
    return bench, documents


def make_audition(tmp_path, fake, table, catalog_models=(), free_disk=500):
    settings = Settings(data_dir=tmp_path / "data", model="current:1b")
    catalog = Catalog(1, "2026-12-15", tuple(catalog_models), "test")
    bench, documents = scores(table)
    machine = replace(M2_PRO, free_disk_gb=free_disk)
    return Audition(settings, fake, catalog, machine, log=lambda text: None, bench=bench, documents=documents,
                    free_disk=lambda: free_disk)


def test_audition_downloads_tests_and_cleans_up(tmp_path):
    table = {"current:1b": ("30/36", "20/22", 40), "winner:1b": ("34/36", "22/22", 39),
             "loser:1b": ("20/36", "15/22", 50)}
    fake = FakeOllama({"current:1b": 1})
    audition = make_audition(tmp_path, fake, table)
    report = audition.run(["winner:1b", "loser:1b"])
    assert [r.model for r in report.results] == ["current:1b", "winner:1b", "loser:1b"]
    assert report.recommended == "winner:1b"
    assert fake.pulled == ["winner:1b", "loser:1b"] and fake.deleted == ["loser:1b"] == report.removed
    assert "(recommended)" in report.table() and "(current)" in report.table()

    # The second time, the saved baseline is reused instead of testing the current model again.
    calls = []
    audition._bench = lambda m: calls.append(m) or scores(table)[0](m)
    audition.run(["winner:1b"], keep=True)
    assert calls == ["winner:1b"]


def test_try_with_yes_downloads_but_never_switches_on_its_own(tmp_path, monkeypatch):
    from beyondme import cli
    from beyondme.audition import Report

    config = tmp_path / "config.toml"
    config.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    fake = FakeOllama({"gemma4:26b-mlx": 1, "better:4b": 1})
    seen = {}

    class StubAudition:
        def __init__(self, settings, *rest, **kw):
            self.current = settings.model

        def run(self, names, *, baseline, keep, confirm):
            seen["download ok"] = confirm("Download better:4b (3.0 GB) for the test?")
            result = Result("better:4b", "34/36", "22/22", tokens_per_second=60, score=97)
            return Report([result], "better:4b", self.current, [], {})

    def no_keyboard(prompt):
        raise EOFError

    monkeypatch.setattr(cli, "Audition", StubAudition)
    code = main(["--config", str(config), "models", "try", "better:4b", "--yes"], client_factory=lambda s: fake,
                out=open(tmp_path / "out.txt", "w"), input_fn=no_keyboard)
    assert code == 0 and seen["download ok"] is True
    assert load_settings(config).model == "gemma4:26b-mlx"  # recommended, but not switched


def test_audition_finds_local_models_without_the_latest_tag(tmp_path):
    # Models made with "ollama create name" are listed as "name:latest".
    table = {"current:1b": ("30/36", "20/22", 40), "my-model": ("31/36", "21/22", 45)}
    fake = FakeOllama({"current:1b": 1, "my-model:latest": 1})
    report = make_audition(tmp_path, fake, table).run(["my-model"], confirm=lambda q: False)
    assert fake.pulled == [] and not report.skipped
    assert [r.model for r in report.results] == ["current:1b", "my-model"]


def test_audition_skips_what_cannot_work(tmp_path):
    table = {"current:1b": ("30/36", "20/22", 40)}
    fake = FakeOllama({"current:1b": 1})
    catalog = [model("huge:70b", 42.5), model("roomy:9b", 9.0), model("bge-m3:latest", 1.2, roles=("embed",))]
    audition = make_audition(tmp_path, fake, table, catalog, free_disk=5)
    report = audition.run(["huge:70b", "roomy:9b", "bge-m3:latest", "declined:1b"], confirm=lambda q: False)
    assert "needs about" in report.skipped["huge:70b"]
    assert "free disk" in report.skipped["roomy:9b"]
    assert "not auditioned" in report.skipped["bge-m3:latest"]
    assert report.skipped["declined:1b"] == "download declined"
    assert fake.pulled == [] and report.recommended == "current:1b"


def test_recommendation_needs_speed_and_prefers_current_on_ties():
    slow = Result("slow", "36/36", "22/22", tokens_per_second=3)
    current = Result("current", "34/36", "22/22", tokens_per_second=39)
    other = Result("other", "34/36", "22/22", tokens_per_second=60)
    for r in (slow, current, other):
        r.finish()
    assert recommend([slow, current, other], "current") == "current"
    assert recommend([slow], "current") is None
    assert Result("x", error="boom").score == 0


# -- the web API ---------------------------------------------------------------------------

def test_models_api_suggests_tests_and_switches(tmp_path):
    import time

    from fastapi.testclient import TestClient

    from beyondme.server import create_app

    config = tmp_path / "config.toml"
    config.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    settings = load_settings(config)
    fake = FakeOllama({"gemma4:26b-mlx": 1, "qwen3.8:27b-mlx": 1, "bge-m3:latest": 1})
    fake.list_models = lambda: sorted(fake.installed)
    table = {"gemma4:26b-mlx": ("34/36", "22/22", 39), "qwen3.8:27b-mlx": ("30/36", "20/22", 14)}
    bench, documents = scores(table)

    def factory(settings, client, catalog, machine, log):
        return Audition(settings, fake, catalog, machine, log=log, bench=bench, documents=documents,
                        free_disk=lambda: 500)

    app = create_app(settings, lambda s: fake, "tok", config_file=config, detect_machine=lambda: M2_PRO,
                     audition_factory=factory)
    web = TestClient(app, base_url="http://127.0.0.1", headers={"Authorization": "Bearer tok"})

    overview = web.get("/api/models").json()
    assert overview["current"]["chat"] == "gemma4:26b-mlx" and "Apple M2 Pro" in overview["machine"]
    chat = overview["suggestions"]["chat"]
    assert chat[0]["name"] == "gemma4:26b-mlx" and chat[0]["installed"] and "explain" in chat[0]
    assert any(u["role"] == "think" for u in overview["upgrades"])

    assert web.post("/api/models/audition", json={"names": ["qwen3.8:27b-mlx"]}).status_code == 200
    for _ in range(100):
        state = web.get("/api/models/audition").json()
        if not state["running"]:
            break
        time.sleep(0.05)
    assert state["report"]["recommended"] == "gemma4:26b-mlx" and state["error"] is None
    assert any("Testing qwen3.8:27b-mlx" in line for line in state["log"])

    switched = web.post("/api/models/use", json={"name": "qwen3.8:27b-mlx", "role": "chat"})
    assert switched.status_code == 200 and switched.json()["current"]["chat"] == "qwen3.8:27b-mlx"
    assert load_settings(config).model == "qwen3.8:27b-mlx"
    assert web.get("/api/models").json()["current"]["chat"] == "qwen3.8:27b-mlx"  # the server uses it now
    assert web.post("/api/models/use", json={"name": "missing:1b", "role": "chat"}).status_code == 400
    assert web.post("/api/models/use", json={"name": "x", "role": "boss"}).status_code == 400
    assert web.post("/api/models/audition", json={"names": []}).status_code == 422
    assert TestClient(app, base_url="http://127.0.0.1").get("/api/models").status_code == 401
