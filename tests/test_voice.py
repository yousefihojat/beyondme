import hashlib
import json
import subprocess
import wave
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from beyondme import online
from beyondme.cli import main
from beyondme.config import Settings
from beyondme.server import create_app
from beyondme.voice import Transcriber, Transcript, VoiceUnavailable, wav_info
from tests.fakes import FakeModel


def make_wav(path: Path, rate: int = 16_000, seconds: float = 1.0, channels: int = 1) -> Path:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(b"\0\0" * int(rate * seconds) * channels)
    return path


class FakeWhisper:
    """Stands in for whisper-cli and afconvert; records the commands it gets."""

    def __init__(self, answers: dict[str, tuple[str, str]], fail: bool = False) -> None:
        self.answers = answers  # language flag -> (text, detected language)
        self.calls: list[list[str]] = []
        self.fail = fail

    def __call__(self, command, capture_output, text, timeout):
        self.calls.append(command)
        if command[0].endswith("afconvert"):
            make_wav(Path(command[-1]))
            return subprocess.CompletedProcess(command, 0, "", "")
        if self.fail:
            return subprocess.CompletedProcess(command, 1, "", "model file broken")
        language = command[command.index("-l") + 1]
        spoken, detected = self.answers[language]
        output = Path(command[command.index("-of") + 1]).with_suffix(".json")
        output.write_text(json.dumps({"result": {"language": detected},
                                      "transcription": [{"text": f" {spoken} "}]}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")


@pytest.fixture
def settings(tmp_path):
    settings = Settings(data_dir=tmp_path / "data")
    settings.models_dir.mkdir(parents=True)
    settings.voice_model_path.write_bytes(b"model")
    return settings


def which(name):
    return f"/usr/bin/{name}" if name in ("whisper-cli", "afconvert") else None


def test_transcribes_wav_directly(settings, tmp_path):
    fake = FakeWhisper({"auto": ("Wie viel habe ich  ausgegeben?", "de")})
    result = Transcriber(settings, run=fake, which=which).transcribe(make_wav(tmp_path / "a.wav"))
    assert result == Transcript("Wie viel habe ich ausgegeben?", "de")
    [command] = fake.calls
    assert command[0] == "/usr/bin/whisper-cli" and str(settings.voice_model_path) in command


def test_converts_other_formats_and_sample_rates(settings, tmp_path):
    fake = FakeWhisper({"auto": ("hello", "en")})
    transcriber = Transcriber(settings, run=fake, which=which)
    transcriber.transcribe(make_wav(tmp_path / "b.wav", rate=44_100))
    m4a = tmp_path / "note.m4a"
    m4a.write_bytes(b"not really audio")
    transcriber.transcribe(m4a)
    converts = [c for c in fake.calls if c[0].endswith("afconvert")]
    assert len(converts) == 2 and "LEI16@16000" in converts[0]


def test_persian_heard_as_arabic_is_retried_as_persian(settings, tmp_path):
    fake = FakeWhisper({"auto": ("بیمه", "ar"), "fa": ("بیمه ماشینم کی تمام می‌شود؟", "fa")})
    result = Transcriber(settings, run=fake, which=which).transcribe(make_wav(tmp_path / "c.wav"))
    assert result == Transcript("بیمه ماشینم کی تمام می‌شود؟", "fa")
    assert [c[c.index("-l") + 1] for c in fake.calls] == ["auto", "fa"]


def test_explains_what_is_missing(tmp_path):
    settings = Settings(data_dir=tmp_path / "data")
    assert "brew install whisper-cpp" in Transcriber(settings, which=lambda n: None).problem()
    assert "beyondme voice setup" in Transcriber(settings, which=which).problem()
    with pytest.raises(VoiceUnavailable, match="voice setup"):
        Transcriber(settings, which=which).transcribe(make_wav(tmp_path / "d.wav"))


def test_failures_and_long_recordings(settings, tmp_path):
    with pytest.raises(VoiceUnavailable, match="model file broken"):
        Transcriber(settings, run=FakeWhisper({}, fail=True), which=which).transcribe(make_wav(tmp_path / "e.wav"))
    with pytest.raises(VoiceUnavailable, match="longer than 5 minutes"):
        Transcriber(settings, run=FakeWhisper({}), which=which).transcribe(make_wav(tmp_path / "f.wav", seconds=301))
    assert wav_info(tmp_path / "missing.wav") is None


# -- the web API ---------------------------------------------------------------------------

def test_transcribe_endpoint(settings, tmp_path):
    fake = FakeWhisper({"auto": ("Wann läuft mein Ausweis ab?", "de")})
    app = create_app(settings, lambda s: FakeModel(), "tok", transcriber=Transcriber(settings, run=fake, which=which))
    client = TestClient(app, base_url="http://127.0.0.1")
    audio = make_wav(tmp_path / "g.wav").read_bytes()
    assert client.post("/api/transcribe", files={"audio": ("g.wav", audio)}).status_code == 401
    headers = {"Authorization": "Bearer tok"}
    response = client.post("/api/transcribe", files={"audio": ("g.wav", audio, "audio/wav")}, headers=headers)
    assert response.json() == {"text": "Wann läuft mein Ausweis ab?", "language": "de"}
    assert client.get("/api/status", headers=headers).json()["voice"] is True
    assert not any((settings.data_dir / "uploads").iterdir())  # the recording is gone


def test_transcribe_endpoint_when_not_set_up(tmp_path):
    settings = Settings(data_dir=tmp_path / "data")
    app = create_app(settings, lambda s: FakeModel(), "tok", transcriber=Transcriber(settings, which=lambda n: None))
    client = TestClient(app, base_url="http://127.0.0.1", headers={"Authorization": "Bearer tok"})
    response = client.post("/api/transcribe", files={"audio": ("a.wav", b"x")})
    assert response.status_code == 503 and "brew install whisper-cpp" in response.json()["detail"]
    assert client.get("/api/status").json()["voice"] is False


# -- downloads (the only internet access, tested against a stand-in) ---------------------------

def stand_in(body: bytes, status: int = 200) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status, content=body)))


def item_for(body: bytes, **changes) -> online.Download:
    values = {"name": "m.bin", "url": "https://example.org/m.bin", "sha256": hashlib.sha256(body).hexdigest(),
              "size": len(body)} | changes
    return online.Download(**values)


def test_download_checks_size_and_hash(tmp_path):
    body = b"speech model" * 100
    target = tmp_path / "models" / "m.bin"
    seen = []
    online.download(item_for(body), target, lambda done, total: seen.append(done), client=stand_in(body))
    assert target.read_bytes() == body and seen[-1] == len(body)

    for bad in (item_for(body, sha256="0" * 64), item_for(body, size=len(body) + 1), item_for(body, size=10)):
        broken = tmp_path / "broken.bin"
        with pytest.raises(online.DownloadError):
            online.download(bad, broken, client=stand_in(body))
        assert not broken.exists() and not (tmp_path / "broken.bin.part").exists()

    with pytest.raises(online.DownloadError, match="HTTP 404"):
        online.download(item_for(body), tmp_path / "x.bin", client=stand_in(b"", status=404))
    with pytest.raises(online.DownloadError, match="plain HTTP"):
        online.download(item_for(body, url="http://example.org/m.bin"), tmp_path / "y.bin", client=stand_in(body))


def test_known_models_have_hashes():
    for item in online.WHISPER_MODELS.values():
        assert item.url.startswith("https://") and len(item.sha256) == 64 and item.size > 100_000_000


def test_voice_setup_asks_before_downloading(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text(f'data_dir = "{tmp_path / "data"}"\nwhisper_command = "sh"\n')
    calls = []
    monkeypatch.setattr(online, "download", lambda *a, **k: calls.append(a))
    out = []

    class Out:
        def write(self, text):
            out.append(text)

        def flush(self):
            pass

        def isatty(self):
            return False

    assert main(["--config", str(config), "voice", "setup"], input_fn=lambda prompt: "n", out=Out()) == 1
    assert calls == [] and "nothing about you is sent" in "".join(out)
    assert main(["--config", str(config), "voice", "setup"], input_fn=lambda prompt: "ja", out=Out()) == 0
    assert len(calls) == 1


def test_web_page_has_voice_parts(settings):
    client = TestClient(create_app(settings, lambda s: FakeModel(), "tok"), base_url="http://127.0.0.1")
    page = client.get("/").text
    assert 'id="mic"' in page and "hidden" in page.split('id="mic"')[1].split(">")[0]  # shown only when ready
    worklet = client.get("/static/recorder-worklet.js")
    assert worklet.status_code == 200 and "javascript" in worklet.headers["content-type"]
    assert "registerProcessor" in worklet.text
