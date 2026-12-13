<img src="assets/icon.svg" width="64" height="64" alt="">

# BeyondMe

A personal AI assistant that runs **entirely on your own Mac**: no cloud, no
subscription, no data leaving the machine. It speaks German, English and
Persian, and it is being built to learn from your own documents (receipts, ID
cards, contracts) through local search instead of retraining.

> Status: Phase 2 of 8 - chat, plus a document inbox with local search. See [docs/PLAN.md](docs/PLAN.md).

## Why

- **Private:** personal documents never go to a cloud service.
- **Independent:** works offline; no account, no subscription.
- **Measured:** every model choice is backed by a benchmark run on the target
  machine ([docs/adr/0001-models.md](docs/adr/0001-models.md)).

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
| `beyondme chat --continue [ID]` | continue the latest (or a given) conversation |
| `beyondme chat --think` | start in thinking mode (slower, more careful) |
| `beyondme history [list\|show ID\|delete ID]` | manage saved conversations |
| `beyondme ingest [FILES] [--watch]` | read new documents from the inbox (or the given files) |
| `beyondme docs [list\|show ID\|open ID\|delete ID]` | stored documents with type, date, total, expiry |
| `beyondme search QUERY` | find documents by meaning and keywords, in any of the three languages |
| `beyondme models` | list installed models |
| `beyondme doctor` | check the setup |

Inside the chat: `/new`, `/think`, `/model NAME`, `/thoughts`, `/history`,
`/help`, `/exit`. Ctrl-C stops an answer.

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
uv run --group dev pytest           # unit tests, no model server needed
```

## Roadmap

1. ~~Model benchmark~~ - done
2. ~~Local chat with history~~ - done
3. ~~Document inbox: reading photos and PDFs, extraction, local search index~~ - done
4. Questions over your documents, with sources
5. Tools: calculator and dates, expenses in SQL, reminders, decision matrix
6. Web app and phone access on the home network
7. Evaluation suite in CI, demo
8. macOS menu-bar app
