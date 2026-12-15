<img src="assets/icon.svg" width="64" height="64" alt="">

# BeyondMe

[![tests](https://github.com/yousefihojat/beyondme/actions/workflows/tests.yml/badge.svg)](https://github.com/yousefihojat/beyondme/actions/workflows/tests.yml)

A personal AI assistant that runs **entirely on your own Mac**: no cloud, no
subscription, no data leaving the machine. It speaks German, English and
Persian, and it is being built to learn from your own documents (receipts, ID
cards, contracts) through local search instead of retraining.

> Status: CLI, web app (Mac and phone) and a native menu-bar app, with voice input; answers from your documents, exact tools, memory and a super session; tested on Linux and macOS in CI. See [docs/PLAN.md](docs/PLAN.md).

<p align="center">
  <img src="docs/screenshots/demo.gif" alt="Demo: a German spending question answered with the spending tool (a duplicate receipt left out), a Persian question about the car insurance answered with an exact date conversion and day count, then the list of stored documents" width="90%">
</p>

<p>
  <img src="docs/screenshots/web-spending.png" alt="Web app: spending in November across three currencies with a duplicate receipt left out, and a Persian question answered with the Jalali date and an exact day count" width="68%">
  <img src="docs/screenshots/phone-persian.png" alt="Phone: a Persian question answered from a Persian insurance policy, with an exact day count and the source" width="28%">
</p>

## Why

- **Private:** personal documents never go to a cloud service.
- **Independent:** works offline; no account, no subscription.
- **Measured:** every model choice is backed by a benchmark run on the target
  machine ([docs/adr/0001-models.md](docs/adr/0001-models.md)).
- **Proven offline:** a test runs the whole app (reading documents, search, chat,
  memory, web API) while checking every network connection; anything leaving
  this computer fails the build.

## Quick start

Requirements: an Apple Silicon Mac with 32 GB or more, [Homebrew](https://brew.sh),
[uv](https://docs.astral.sh/uv/).

```bash
brew install ollama && brew services start ollama
ollama pull gemma4:26b-mlx          # default model, 18 GB
ollama pull qwen3.8:27b-mlx         # optional, for /think mode, 18 GB
ollama pull bge-m3                  # search model, 1.2 GB

uv sync
uv run beyondme doctor              # checks server, models and data folder
uv run beyondme                     # start chatting
```

## Commands

| Command | What it does |
|---|---|
| `beyondme` | interactive chat |
| `beyondme serve [--lan]` | web app for this Mac, or `--lan` for your phone on the home Wi-Fi |
| `beyondme super` | chat that also searches all your earlier conversations |
| `beyondme memory [list\|add TEXT\|delete ID]` | what BeyondMe remembers about you |
| `beyondme chat --continue [ID]` | continue the latest (or a given) conversation |
| `beyondme chat --think` | start in thinking mode (slower, more careful) |
| `beyondme history [list\|show ID\|delete ID [--keep-knowledge]\|forget ID\|include ID]` | manage conversations and what the super session may use |
| `beyondme ingest [FILES] [--watch]` | read new documents from the inbox (or the given files) |
| `beyondme docs [list\|show ID\|open ID\|delete ID]` | stored documents with type, date, total, expiry |
| `beyondme search QUERY` | find documents by meaning and keywords, in any of the three languages |
| `beyondme models` | list installed models |
| `beyondme doctor` | check the setup |

Inside the chat: `/new`, `/think`, `/model NAME`, `/docs`, `/super`,
`/remember TEXT`, `/memories`, `/forget ID`, `/thoughts`, `/history`, `/help`,
`/exit`. Ctrl-C stops an answer.

## Ask about your documents

```text
you> Wie hoch ist meine Kaution und darf ich sie in Raten zahlen?
beyondme> Die Kaution beträgt 2.220,00 EUR [#6]. Sie darf in drei gleichen monatlichen
          Raten gezahlt werden [#6].
Sources: #6 Mietvertrag (Auszug)

you> بیمه ماشینم کی تمام می‌شود؟
beyondme> بیمه ماشین شما در تاریخ ۱۴۰۶/۰۱/۱۵ (معادل ۲۰۲۷-۰۴-۰۴) تمام می‌شود [#2].
Sources: #2 بیمه نامه بدنه خودرو

you> When is my dentist appointment?
beyondme> I did not find information about your dentist appointment in the documents.
```

Before each answer the question is searched in your documents. Only clearly
relevant pieces are added (small talk and general questions get none), the
model cites them as `[#id]`, and says so when the answer is not there.
`/docs off` or `--no-docs` turns this off.

## Tools, memory and the super session

```text
you> How much did I spend in November 2026?
beyondme> (spending: 4 receipts, 23.47 USD, 245000 IRT, 22.8 EUR)
          23.47 USD [#5], 245,000 IRT [#6], 11.40 EUR [#4] - one bakery receipt is a duplicate [#7].

you> Mein Spind im Fitnessstudio hat die Nummer 112.
beyondme> (remembered: Mein Spind im Fitnessstudio hat die Nummer 112.) Alles klar, gemerkt.

$ beyondme super
you> Wie war mein Fahrradschloss-Code?
beyondme> Dein Fahrradschloss-Code ist 4711 [chat 6].
```

- **Exact tools instead of model arithmetic:** calculator (decimal, no code),
  day counts, Gregorian/Persian calendar, spending per currency from your
  receipts (duplicates flagged), deadlines, and a decision matrix.
- **Memory:** facts you tell it are saved and used in every conversation; list
  or delete them with `beyondme memory`. If the model claims it saved something
  without saving it, the chat tells you.
- **Super session:** `beyondme super` also searches your earlier conversations
  and cites them as `[chat N]`. When you delete a conversation you choose whether
  the super session forgets it (default) or keeps what was said
  (`--keep-knowledge`, or `delete_keeps_knowledge = true`); `history forget ID`
  hides a conversation without deleting it.

Why: [ADR 0003](docs/adr/0003-tools-and-memory.md).

## Evaluation

`uv run python -m evals.rag_eval` asks 22 questions in three languages about the
demo documents and checks the answer and the cited source: missing
information, small talk, topic changes, follow-ups, and five questions that need
tools. **22/22** with gemma4:26b-mlx, about 4.5 s per answer.

## Documents

Drop receipts, letters, contracts, ID cards, PDFs or phone photos (also HEIC)
into `~/BeyondMeData/inbox` and run `beyondme ingest` (or `--watch`).

- Photos and scanned pages are read by the local model itself (Gemma 4 can see),
  PDFs with a text layer are read directly.
- The model fills in type, issuer, holder, date, expiry or deadline, total and
  currency. Dates are converted in code, including Persian (Jalali) dates.
- Text is split into pieces, embedded with bge-m3 and indexed for meaning
  (sqlite-vec) and for keywords (SQLite FTS5, partial words), all in one file.
- Originals are kept under `~/BeyondMeData/documents/`; failed files go to
  `inbox/failed/` with a note, exact duplicates to `inbox/duplicates/`, and the
  same paper in another file is flagged as a possible duplicate.

Why these choices: [ADR 0002](docs/adr/0002-documents-and-search.md).

## Web app and phone

```bash
uv run beyondme serve        # prints a private link for this Mac
```

The page has chats, documents (upload photos and PDFs, also straight from the
phone camera), memories, and switches for documents, super session and thinking.
Persian is shown right to left automatically.

**On your phone (home Wi-Fi):** the phone needs HTTPS, so make a local
certificate once with [mkcert](https://github.com/FiloSottile/mkcert):

```bash
brew install mkcert && mkcert -install
mkdir -p ~/BeyondMeData/certs
mkcert -cert-file ~/BeyondMeData/certs/cert.pem -key-file ~/BeyondMeData/certs/key.pem \
       "$(hostname -s).local" localhost
uv run beyondme serve --lan --cert ~/BeyondMeData/certs/cert.pem --key ~/BeyondMeData/certs/key.pem
```

Then send `$(mkcert -CAROOT)/rootCA.pem` to the iPhone (AirDrop), install the
profile, and turn it on under Settings > General > About > Certificate Trust
Settings. Scan the QR code the server prints. "Add to Home Screen" makes it look
like an app.

Security: every request needs the pairing code (kept in a protected cookie),
unknown host names are refused, the page loads nothing from the internet, and
model output is escaped. Details: [ADR 0004](docs/adr/0004-web-app-security.md).

## Model manager

Open models get better every few months. BeyondMe knows what your computer can
run, suggests models with reasons, tests them before you switch, and tells you
when something better fits.

```bash
uv run beyondme models suggest              # what fits this computer, per role, and why
uv run beyondme models try gemma4:31b-mlx   # download, test (58 questions), compare, clean up
uv run beyondme models use gemma4:31b-mlx   # switch (the old model stays for rollback)
uv run beyondme models rollback             # undo the last switch
uv run beyondme models check                # is there something better that fits?
```

Each suggestion says how much memory and disk it needs, whether it fits (or
fits only with a raised GPU memory limit, with the exact command), and its
expected speed - measured on your chip when known. The same works in the web
app's **Models** tab and from the menu-bar app (Models...). Details:
[ADR 0007](docs/adr/0007-model-manager.md).

A real audition on the M2 Pro (`beyondme models try qwen3.8:27b-mlx`, about 25 minutes):

| Model | Benchmark | Documents | Speed | Score |
|---|---|---|---|---|
| gemma4:26b-mlx (current) | 34/36 | 22/22 | 38 tok/s | 98 |
| qwen3.8:27b-mlx | 30/36 | 18/22 | 14 tok/s | 82 |

Recommendation: keep Gemma. Qwen3.8 also cited documents for things that are not
in them (the dentist and electricity questions).

## Voice input

Ask by speaking, in German, English or Persian - recognised on this computer
with [whisper.cpp](https://github.com/ggml-org/whisper.cpp), nothing is sent anywhere.

```bash
brew install whisper-cpp
uv run beyondme voice setup                 # downloads the speech model once (574 MB, checked)
uv run beyondme voice transcribe memo.m4a   # or use the microphone button
```

The web app (Mac and phone) and the menu-bar app (Cmd-D) get a microphone button.
The recognised text lands in the question field, so you can fix a word before
sending. The speech-model download is the only thing BeyondMe itself fetches from
the internet; it lives in one module (`online.py`) that the tests keep separate.
Details: [ADR 0006](docs/adr/0006-voice-and-online-boundary.md).

## Menu-bar app (macOS)

<p>
  <img src="docs/screenshots/menubar-de.png" alt="Menu-bar app: a German question about a tax office letter, answered with the deadline and the cited letter" width="45%">
  <img src="docs/screenshots/menubar-fa.png" alt="Menu-bar app: a Persian question about the car insurance, shown right to left, with the date conversion and day count" width="45%">
</p>

A native SwiftUI app for quick questions: click the brain icon in the menu bar or
press **Option-Space** anywhere. When the menu bar is too full and macOS hides the
icon behind the camera notch, the same chat opens as a small floating window at the
top of the screen.

```bash
scripts/build_mac_app.sh --install   # builds BeyondMe.app into ~/Applications
open ~/Applications/BeyondMe.app
```

- It talks to `beyondme serve` on 127.0.0.1 with the pairing token from the data
  folder, and starts the server itself when it is not running (and stops it again
  on quit). Addresses other than this computer are refused.
- Drop receipts, letters or photos onto the window to add them; click a source to
  open the original; "Open web app" pairs the browser in one click.
- Persian answers are shown right to left; links in answers are removed.
- `BeyondMe.app/Contents/MacOS/BeyondMe --check "question"` tests the connection
  without a window. Settings: server address, data folder, the `beyondme`
  command, the shortcut and "Open at login".

Details: [ADR 0005](docs/adr/0005-menu-bar-app.md).

## Privacy by design

- Conversations are stored in SQLite in `~/BeyondMeData`, outside the code
  repository, readable only by your user account (folder 700, file 600).
- The model server must be on this computer. Home-network servers need an
  explicit `allow_home_network = true`; public addresses are always rejected.
- The repository contains only made-up demo data.

## Configuration

Optional file `~/.config/beyondme/config.toml` (or `$BEYONDME_CONFIG`):

```toml
model = "gemma4:26b-mlx"
think_model = "qwen3.8:27b-mlx"
data_dir = "~/BeyondMeData"
server_url = "http://127.0.0.1:11434"
num_ctx = 8192
temperature = 0.7
```

## Model benchmark

`uv run python -m benchmarks.model_bench` runs 36 questions in three languages:
receipts, a rental contract, an ID card, decisions with traps, a logic puzzle,
honesty checks (does the model invent data?) and six coding tasks checked by
hidden unit tests.

Results on an M2 Pro with 32 GB (thinking off):

| Model | Speed | First word, 3k-token document | Score |
|---|---|---|---|
| **gemma4:26b-mlx** (default) | 39 tok/s | 6.6 s | 34/36 |
| qwen3.6:35b-a3b | 40 tok/s | 5.7 s | 31/36 |
| qwen3.8:27b-mlx | 14 tok/s | 32.4 s | 30/36 |

Larger models (Qwen4 35B, Qwen3-Coder-Next 80B) on a 64 GB Intel laptop scored
32/36 and 31/36 at 7-11 tok/s. Details and method: [ADR 0001](docs/adr/0001-models.md).

## Development

```bash
uv run --group dev pytest           # 206 tests, no model server needed (CI: Linux and macOS)
uv run python -m evals.rag_eval     # answers from the demo documents (needs Ollama)
xcrun swift test --package-path macos   # 27 tests for the menu-bar app (CI: macOS)
```

## Roadmap

1. ~~Model benchmark~~ - done
2. ~~Local chat with history~~ - done
3. ~~Document inbox: reading photos and PDFs, extraction, local search index~~ - done
4. ~~Questions over your documents, with sources~~ - done
5. ~~Tools (calculator, dates, spending, deadlines, decisions), memory, super session~~ - done
6. ~~Web app and phone access on the home network~~ - done
7. ~~Evaluation suite in CI, no-network test, demo~~ - done
8. ~~macOS menu-bar app~~ - done
9. ~~Voice input (whisper.cpp)~~ - done
10. ~~Model manager: suggest models that fit this computer, test them, switch and upgrade~~ - done
11. ~~LoRA personalisation experiment on a small model, measured against the base~~ - done, not used:
    worse general answers and one broken tool call ([ADR 0008](docs/adr/0008-lora-experiment.md),
    [experiments/lora](experiments/lora))
