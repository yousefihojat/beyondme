"""Voice input: speech to text on this computer with whisper.cpp.

The audio never leaves the computer: it is converted (if needed), handed to the
local `whisper-cli` program, and the temporary files are removed afterwards.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from beyondme.config import Settings

LANGUAGES = ("de", "en", "fa")
# Whisper sometimes names a close relative of the spoken language, mostly on short
# clips. BeyondMe users speak German, English or Persian, so map these back.
RELATIVES = {"ar": "fa", "ur": "fa", "ps": "fa", "tg": "fa", "nl": "de", "af": "de", "lb": "de"}
MAX_SECONDS = 300
TIMEOUT_SECONDS = 180

Runner = Callable[..., subprocess.CompletedProcess]


class VoiceUnavailable(RuntimeError):
    """Voice input is not set up, or the audio could not be read."""


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str | None


def wav_info(path: Path) -> tuple[int, int, float] | None:
    """(sample rate, channels, seconds) of a PCM WAV file, or None for other formats."""
    try:
        with wave.open(str(path), "rb") as audio:
            rate, channels = audio.getframerate(), audio.getnchannels()
            return rate, channels, audio.getnframes() / rate if rate else 0.0
    except (wave.Error, EOFError, OSError):
        return None


class Transcriber:
    def __init__(self, settings: Settings, run: Runner = subprocess.run,
                 which: Callable[[str], str | None] = shutil.which) -> None:
        self.settings = settings
        self._run = run
        self._which = which

    @property
    def command(self) -> str | None:
        return self._which(self.settings.whisper_command)

    def problem(self) -> str | None:
        """Why voice input does not work yet, or None when it is ready."""
        if self.command is None:
            return f"{self.settings.whisper_command} not found - install it with: brew install whisper-cpp"
        if not self.settings.voice_model_path.exists():
            return f"speech model missing ({self.settings.voice_model_path}) - run: beyondme voice setup"
        return None

    def transcribe(self, audio: Path, languages: Sequence[str] = LANGUAGES) -> Transcript:
        problem = self.problem()
        if problem:
            raise VoiceUnavailable(problem)
        with tempfile.TemporaryDirectory(prefix="beyondme-voice-") as tmp:
            wav = self._as_wav(audio, Path(tmp))
            info = wav_info(wav)
            if info and info[2] > MAX_SECONDS:
                raise VoiceUnavailable(f"the recording is longer than {MAX_SECONDS // 60} minutes")
            transcript = self._whisper(wav, Path(tmp) / "out", "auto")
            language = transcript.language
            if language and language not in languages and RELATIVES.get(language) in languages:
                transcript = self._whisper(wav, Path(tmp) / "again", RELATIVES[language])
            return transcript

    def _as_wav(self, audio: Path, tmp: Path) -> Path:
        """whisper.cpp wants 16 kHz mono WAV; other formats are converted locally."""
        info = wav_info(audio)
        if info and info[0] == 16_000 and info[1] == 1:
            return audio
        target = tmp / "audio.wav"
        if afconvert := self._which("afconvert"):  # part of macOS: m4a, caf, aiff, mp3, wav
            command = [afconvert, "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(audio), str(target)]
        elif ffmpeg := self._which("ffmpeg"):
            command = [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(audio),
                       "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(target)]
        else:
            raise VoiceUnavailable("send 16 kHz mono WAV, or install ffmpeg to convert other formats")
        result = self._run(command, capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or not target.exists():
            raise VoiceUnavailable(f"could not read the audio: {(result.stderr or '').strip()[:200]}")
        return target

    def _whisper(self, wav: Path, output: Path, language: str) -> Transcript:
        command = [self.command or self.settings.whisper_command, "-m", str(self.settings.voice_model_path),
                   "-f", str(wav), "-l", language, "-nt", "-np", "-oj", "-of", str(output)]
        try:
            result = self._run(command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            raise VoiceUnavailable("speech recognition took too long") from exc
        json_file = output.with_suffix(".json")
        if result.returncode != 0 or not json_file.exists():
            raise VoiceUnavailable(f"speech recognition failed: {(result.stderr or '').strip()[:200]}")
        data = json.loads(json_file.read_text(encoding="utf-8"))
        text = " ".join(part.get("text", "").strip() for part in data.get("transcription", []))
        detected = (data.get("result") or {}).get("language")
        return Transcript(text=" ".join(text.split()), language=detected)
