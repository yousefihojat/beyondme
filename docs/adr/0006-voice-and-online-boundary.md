# ADR 0006 - Voice input, and one module for the internet

- Status: accepted
- Date: 2026-12-15

## Context

Phase 8 adds spoken questions in German, English and Persian, in the web app
(Mac and phone) and in the menu-bar app. Speech recognition needs a model file
that has to be downloaded once - the first time BeyondMe itself, rather than
Ollama, fetches something from the internet. The coming model manager (Phase 9)
will need downloads too.

## Decision

1. **whisper.cpp on this computer.** `whisper-cli` (Homebrew `whisper-cpp`,
   Metal on Apple silicon) with `ggml-large-v3-turbo-q5_0.bin` (574 MB). It
   handles all three languages; Apple's own speech recognition has no Persian.
   Recognition runs per request (about 2 seconds for a short question on the
   M2 Pro after the first warm-up).
2. **The server does the recognising; clients only record.** `POST
   /api/transcribe` takes a recording and returns text and language. The web page
   records with an AudioWorklet and encodes 16 kHz mono WAV itself, so no ffmpeg
   is needed; the menu-bar app records the same format with AVAudioRecorder.
   Other formats (M4A, MP3, AIFF) are converted with macOS's `afconvert`, or
   ffmpeg elsewhere. Recordings are written to a private temporary folder and
   deleted right after; at most 25 MB and 5 minutes.
3. **The text goes into the question field, not straight to the model**, so a
   misheard word can be fixed before sending.
4. **Language guard.** Whisper sometimes names a relative of the spoken language
   on short clips (Arabic or Urdu for Persian, Dutch for German). Such a result
   is recognised again with the intended language forced.
5. **All internet access lives in `online.py`.** It downloads public files only
   (no personal data is sent), over HTTPS, into a temporary file that is checked
   against the expected size and SHA-256 before it is used. Only explicit
   commands call it (`beyondme voice setup`, which asks first). The no-network
   test allows outside addresses in this one file, checks that only the CLI
   imports it, and still proves that chat, ingest, search and the web API never
   open an outside connection.

## Measurements

Test sentences spoken by macOS voices: "Wie viel habe ich im November für
Lebensmittel ausgegeben?" and "When does my car insurance expire?" came back
word for word, with the right language. The web page's resampling and WAV
encoder, fed 48 kHz audio, produced a file recognised word for word. Through the
menu-bar app's `--check-voice`, the German recording became a question that the
spending tool answered with sources. 12 Python tests (stand-in whisper-cli and
download server) and 2 Swift tests.

## Open

- Persian has only been tested with synthetic cases; macOS has no Persian voice.
  It needs a real test with the owner's voice.
- The microphone in the browser needs a secure page: localhost on the Mac, HTTPS
  (mkcert) on the phone.
