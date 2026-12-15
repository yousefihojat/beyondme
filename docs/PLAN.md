# BeyondMe - Project Plan

A personal AI assistant that runs fully on my own Mac. No cloud, no subscription.
It helps with daily-life tasks, programming and decisions, and it learns every day
from new documents (receipts, ID cards, contracts, notes).

## 1. Goals

1. **Real daily use**: answers questions about my own documents and life, helps with code, helps with decisions.
2. **Local and independent**: works without internet at runtime. Internet is only needed once, to download models and packages.
3. **Learns every day**: new documents are usable within seconds after I drop them into an inbox folder.
4. **Portfolio piece**: public repo with clean architecture, tests, evals, docs and a demo.

## 2. Key decisions

| # | Decision | Choice | Reason |
|---|---|---|---|
| D1 | How it "learns" | Ingestion + retrieval (RAG) + structured memory. No daily fine-tuning. | Facts must be exact, citable, editable and deletable. Fine-tuning gives none of that. Optional LoRA later for style only. |
| D2 | Languages | Mixed: German, English, Persian | Drives model choice: multilingual embeddings (bge-m3), multilingual chat model, OCR tested per language. Persian (right-to-left) must also render correctly in all UIs. |
| D3 | Build vs. assemble | Own core in Python (FastAPI) | Better for the portfolio, full control over privacy. |
| D4 | Interfaces | CLI, local web app, phone over home Wi-Fi, macOS menu-bar app | All are clients of one local API (see section 3). |
| D5 | Structured data | SQLite | Embedded, no server, one file, easy backup, exact queries (sums, dates, expiry). |
| D6 | Vector search | **Decided: sqlite-vec** in the same SQLite file (see `docs/adr/0002-documents-and-search.md`) | Chroma: 342 MB of packages, failed on Python 3.15; speed difference irrelevant at personal scale. |
| D7 | Model runtime | **Decided: MLX via Ollama** (see `docs/adr/0001-models.md`). Default model gemma4:26b-mlx; optional deep-thinking model qwen3.8:27b-mlx. | MLX is Apple's own framework, built for Apple Silicon, often faster and supports LoRA. llama.cpp/Ollama has the widest model choice and easiest setup. Both serve an OpenAI-compatible API, so the core does not depend on the choice. |
| D10 | Core language | Python for the core, Swift for the menu-bar app | The heavy work runs inside the model runtime on the GPU (Metal); Python only orchestrates. MLX, OCR, embeddings and vector stores are all Python-first. |
| D8 | Repo visibility | Public | Personal data never enters the repo. The repo ships with made-up demo data only. |
| D9 | Disk | Free about 40 GB for models | Chat + coding + vision + embedding models need roughly 30-35 GB. |

## 3. Architecture

```
            +---------------- BeyondMe core (offline) --------------------+
 Inbox/ --> | Ingestion: watch folder -> OCR / vision model -> extract     |
 (pdf, jpg, |            -> classify (receipt, ID, contract, note, code)   |
  notes)    |            -> chunk + embed                                  |
            |                   |                       |                  |
            |            Vector index             SQLite (facts:           |
            |            (VectorStore)            documents, expenses,     |
            |                   |                 expiry dates, memory)    |
            |                   +----------+------------+                  |
            |                          Retriever                           |
            |                              |                               |
            |  Agent core --> LLM client (OpenAI-compatible: Ollama / MLX) |
            |    tools: search docs, SQL over facts, calculator,           |
            |    repo reader, decision matrix, reminders                   |
            |                              |                               |
            |                  FastAPI (local HTTP API)                    |
            +------------------------------+-------------------------------+
                                           |
           +-------------+-----------------+--------------+
           |             |                 |              |
          CLI        Web UI (PWA)     Phone (same PWA   Menu-bar app
                     on the Mac       over home Wi-Fi)  (SwiftUI)
```

- **One core, many clients.** Every interface talks to the same API, so features are built once.
- **Network rules.** The API listens on `127.0.0.1` by default. Phone access is an opt-in "LAN mode": HTTPS with a local certificate (mkcert) and a pairing token. No traffic leaves the home network.
- **No outbound calls.** A test fails if the core tries to open any non-local network connection.

## 4. Models (candidates, picked by benchmark in Phase 0)

| Role | Candidates (4-bit) | Approx. size |
|---|---|---|
| Chat / reasoning | Qwen3 14B or 30B-A3B, Gemma 3 12B/27B, gpt-oss-20b | 8-18 GB |
| Coding | Qwen3-Coder / Qwen2.5-Coder 14B | ~9 GB |
| Documents and images | Qwen2.5-VL / Qwen3-VL 7B, Gemma 3 vision | 5-8 GB |
| Embeddings | bge-m3 (multilingual, covers Persian) | ~1.2 GB |
| Voice (later) | whisper.cpp | 1-3 GB |

All model names live in config. Swapping a model is a one-line change.

## 5. Storage: SQLite and the vector store

There are two different jobs, and they need different tools:

| Job | Example question | Tool |
|---|---|---|
| Exact facts | "How much did I spend on groceries in November?" "When does my ID expire?" | SQLite tables (SQL sums, filters, dates) |
| Keyword search | "receipt from MediaMarkt" | SQLite FTS5 full-text index |
| Meaning search | "the document about my apartment deposit" | Vector store (embeddings) |

A vector database like Chroma cannot answer "sum of all grocery receipts in November"
reliably, because it finds *similar* text, it does not do exact arithmetic over fields.
So SQLite stays in any case. The open question is only where the vectors live:

| | sqlite-vec | Chroma |
|---|---|---|
| Setup | Extension inside the same SQLite file | Separate library and folder (uses SQLite internally) |
| Encryption | Can live in one encrypted file with all other data (to verify with SQLCipher) | Plain files on disk, protected only by FileVault |
| Recognition on a resume | Lower | High, widely used in RAG tutorials |
| Features | Basic vector search | Collections, metadata filters, more tooling |
| Scale | Fine for tens of thousands of chunks (personal scale) | Same |

Retrieval quality is decided by the embedding model and chunking, not by the store.
Both are wrapped by a `VectorStore` interface, so switching later is cheap.
Phase 2 starts with a one-day spike of both and records the choice as an ADR in `docs/adr/`.

## 6. Privacy and data rules

- Personal data lives in a data folder **outside the repo** (default `~/BeyondMeData`, configurable).
- `.gitignore` blocks data folders, databases, model files and `.env` files.
- `demo_data/` contains only made-up documents (fake receipts, a fake ID) used for tests, evals and screenshots.
- Encryption at rest: FileVault always; SQLCipher for the database where possible.
- Every answer shows its sources, and every stored fact can be viewed, edited and deleted.

## 7. Proposed repo layout

```
beyondme/
  src/beyondme/
    config/      settings, model names, paths
    llm/         OpenAI-compatible client (Ollama, MLX)
    ingest/      inbox watcher, OCR/vision, extraction, classification
    store/       SQLite schema, VectorStore interface + adapters
    retrieval/   hybrid search (keyword + vector), citations
    agent/       tool calling, memory, decision matrix
    api/         FastAPI app
    cli/         command-line client
  web/           web UI / PWA (RTL-aware for Persian)
  apps/menubar/  SwiftUI menu-bar app
  evals/         question sets with known answers, scoring scripts
  benchmarks/    model speed / quality / memory benchmarks
  demo_data/     made-up documents only
  tests/
  docs/          PLAN.md, adr/, screenshots
```

## 8. Roadmap

| Phase | Result | Portfolio value |
|---|---|---|
| 0 | Disk freed, Ollama installed, model **benchmark** (speed, quality, memory, DE/EN/FA), OCR test per language | Measured, not guessed, decisions |
| 1 | Python project skeleton, config, LLM client, CLI chat with history | First working version |
| 2 | Storage spike (sqlite-vec vs Chroma), ingestion pipeline: inbox -> OCR -> extraction -> index | Core engineering |
| 3 | Questions over documents, with citations (hybrid search) | The "it knows me" moment |
| 4 | Agent tools: SQL over facts, reminders (ID expiry), repo reader, decision matrix, memory | Agent design |
| 5 | FastAPI + web UI (PWA), LAN mode for phone | Usable every day |
| 6 | Eval suite in CI, no-network test, docs, demo video | What reviewers look at |
| 7 | SwiftUI menu-bar app | Native macOS skills |
| 8a | Voice input (whisper.cpp) in the web app, phone and menu-bar app | Multimodal, offline |
| 9 | **Model manager**: suggest models for this machine, test them, switch and upgrade (see section 8b) | Product thinking, MLOps on a laptop |
| 8b | LoRA personalisation experiment on a small model, measured against the base | ML engineering, honest measurement |

Order: 8a, then 9, then 8b. A LoRA adapter belongs to one base model, so it makes
sense only after the model manager has picked that base, and the manager can then
retrain the adapter after every upgrade.

## 8b. Model manager (Phase 9) - design

The owner's idea (2026-12-15): public models improve every few months. BeyondMe
should suggest models that fit this computer, explain them, test the chosen ones
the way Phase 0 did, download and use the winner, and later offer upgrades.

**1. Know the machine.** Chip, memory, the GPU memory limit macOS allows
(`iogpu.wired_limit_mb`), free disk, and measured speed of the current model.
From that: the largest model that fits with room for the context, the documents
index and the speech model.

**2. A catalogue, not a guess.** `models.json` in the repository: per model the
Ollama name, family, total and active parameters, download size, memory needed at
8k and 32k context, roles (chat, thinking, reading images, embeddings, small and
fast), tool calling, languages with notes on Persian and German, licence and
release date. A copy ships with BeyondMe, so suggestions work offline;
`beyondme models catalog --update` fetches the newest copy from the project's
public repository and the current sizes from the Ollama registry (explicit,
through `online.py`, nothing personal is sent).

**3. Suggest with reasons.** `beyondme models suggest` (and a "Models" page in
the web app and the menu-bar app) lists what fits, per role, in the user's
language: "fits with 6 GB to spare, about 35 words per second expected, strong in
Persian, can use tools, 17 GB download". Models that do not fit are listed
separately with what they would need ("needs 48 GB memory").

**4. Audition before switching.** The user picks one to three candidates.
BeyondMe checks free disk, downloads one at a time, and runs:
- the Phase 0 benchmark (36 questions: facts, maths, German, Persian, JSON, code),
- the document evaluation (22 questions over the demo documents, tools included),
- speed and memory under the real settings,
- optionally a **personal exam**: questions from the user's own history whose
  answers the user marked as good. It runs only on this computer; nothing leaves it.
The result is a table with the current model as the baseline and a
recommendation. Losers are deleted again unless the user keeps them.

**5. Switch safely.** One command or click writes the new model into
config.toml. The old model stays installed until the user confirms (one-step
rollback). Changing the embedding model means re-indexing every document: the
manager says how long it will take, builds the new index next to the old one, and
switches only when it is complete.

**6. Upgrades.** On request, or monthly if the user wants, BeyondMe compares the
catalogue with the installed models and the machine, and tells the user when a
newer model fits and is expected to be better ("Gemma 5 27B: better Persian,
reads images; 2 GB more"). It never downloads without a yes. Every audition is
kept in `benchmarks/results/`, so the user can see how the assistant improved
over time.

**7. Hardware advice.** For models that do not fit: what they would need, so the
same data answers "is a bigger Mac worth it for me?".

Roles covered: main chat model, thinking model, reading model (photos and
scans), embedding model, speech model (whisper sizes), and later a small fast
model for quick answers in the menu bar.

## 8c. LoRA experiment (Phase 8b) - plan

Checked on 2026-12-15:
- Ollama 0.40 refuses LoRA adapters ("LoRA adapters are no longer supported",
  removed in 0.34.1). An adapter must be fused into the base model and the result
  imported as a new model.
- Training the 26B main model with QLoRA needs about 18-21 GB of memory, which is
  borderline on 32 GB, and LoRA is not recommended for this mixture-of-experts
  model. A fused copy would also need more disk than is free.

Plan: train a LoRA with mlx-lm on a small model (for example Gemma 4 E4B), on
the user's own good answers (style, format, tool habits - never facts: facts stay
in the documents and memory, where they can be deleted), fuse it, import it into
Ollama, and measure base against base+LoRA with the benchmark and the document
evaluation. The result, good or bad, goes into an ADR.

Done 2026-12-15 (docs/adr/0008-lora-experiment.md): trained on answers of the 26B
model over made-up documents (the owner's own marked answers do not exist yet).
The LoRA matched the plain E4B on documents (20.0 vs 19.5 of 22) but lost general
ability (24 vs 29 of 36), wrote one broken tool call and stopped calling the
calculator. Not used. The plain E4B (87 points, 56 tokens/s) is a candidate for a
quick-answer role.

### Future side projects

- **Train a tiny language model from scratch** (GPT-2 size, about 100M parameters), following nanoGPT / nanochat, on the Mac or on rented GPUs (about $100). Goal: understand pre-training end to end; portfolio piece. Not meant to replace the assistant model.

## 9. Phase 0 tasks (done 2026-12-13)

1. Free about 40 GB of disk space. Done: 67 GB free.
2. Install Ollama and compare engines. Done: MLX via Ollama beat llama.cpp; `mlx-lm` was not needed separately.
3. Write `benchmarks/model_bench.py`. Done: 36 questions (DE/EN/FA), coding tasks with hidden tests, speed and memory.
4. OCR on photos and scans. Moved to Phase 2 (Gemma 4 accepts images).
5. Record the chosen models. Done: `docs/adr/0001-models.md` (gemma4:26b-mlx default).

## 9b. Phase 1 tasks

1. Package layout under `src/beyondme/` with a `beyondme` command.
2. Config file (`~/.config/beyondme/config.toml`) with model names, data folder and server URL; only local or home-network servers are accepted.
3. Ollama client with streaming answers and optional thinking.
4. Conversation history in SQLite inside the private data folder (`~/BeyondMeData`, not in the repo).
5. CLI: interactive chat, `/new`, `/think`, `/model`, history list/show/delete, `models`, `doctor`.
6. Unit tests with a fake model client (no network needed).

Done 2026-12-13.

## 9c. Phase 2 tasks (done 2026-12-13)

1. Spikes: images read by gemma4 (5/5 demo documents), sqlite-vec vs. Chroma, bge-m3 across languages (7/7). ADR 0002.
2. Inbox pipeline: images (HEIC too), PDFs with text layer, scanned PDFs, text notes.
3. Field extraction with dates converted in code (Jalali to Gregorian).
4. Hybrid index: sqlite-vec plus FTS5 trigram, one SQLite file.
5. CLI: `ingest [--watch]`, `docs`, `search`; doctor checks the search model and index.
6. Real run on the 8 demo files: all read correctly, 10/10 searches found the right document first.

## 9d. Phase 3 tasks (done 2026-12-13)

1. Retrieval before each answer; only clearly relevant documents (cosine distance at most 0.55 and within 0.06 of the best, measured on the demo set), exact IDs and amounts via keywords.
2. New topics are searched on their own; short follow-ups fall back to the previous question.
3. Documents go into the prompt, not into the stored history; answers keep the ids of the documents used; citations `[#id]` shown as sources.
4. Answer language is detected in code and named in the system prompt (models drifted to the previous language).
5. `evals/rag_eval.py`: 17 questions (answer and source checked), 17/17 with gemma4:26b-mlx.

## 9e. Phase 4 tasks (done 2026-12-13)

1. Tool calling loop (max 5 rounds) with calculate, days_between, add_days, convert_date, spending, deadlines, decision_matrix, remember, forget.
2. Memories in every conversation; `beyondme memory`, `/remember`, `/memories`, `/forget`; false save claims flagged.
3. Super session: every answer indexed; `beyondme super` / `/super` searches other conversations, cites `[chat N]`.
4. Answer language named next to the question.
5. Evaluation extended to 22 questions (5 need tools): 22/22. ADR 0003.

## 9f. Phase 5 tasks (done 2026-12-13)

1. Option to keep or forget a deleted conversation's knowledge; hide/include conversations for the super session.
2. `beyondme serve`: FastAPI API (chat streaming, conversations, documents with upload, search, memories).
3. Single-page web app (plain HTML/CSS/JS, RTL-aware, phone-first, PWA manifest, camera upload).
4. Security: local by default, LAN only with HTTPS, pairing token cookie, host allow-list, CSP, escaped output. ADR 0004.
5. 168 tests; real run against Ollama through the HTTP API.

## 9g. Phase 6 tasks (done 2026-12-15)

1. GitHub Actions: tests on Linux and macOS with Python 3.12 and 3.13; uv only uses its own Python builds, because some Pythons cannot load SQLite extensions (a clear message explains this instead of a crash).
2. Network test: the whole app (CLI, ingest, search, chat, super session, web API) runs against a stand-in model server on 127.0.0.1 while every connection and DNS lookup is checked; the source code contains no outside addresses.
3. Web fixes found by hand: stale cached scripts, sources missing in old chats, drawer shadow on phones, a scrollbar in the message box.
4. The spending tool line counted a duplicate receipt twice; it now shows the totals without duplicates. Amounts are shown with two decimals.
5. README with CI badge, screenshots and a demo GIF recorded from the real app with the demo documents.
6. 172 tests.

## 9h. Phase 7 tasks (done 2026-12-15)

1. Swift package in `macos/`: `BeyondMeKit` (server access with streaming, token and config lookup, text helpers) and the `BeyondMeBar` app (AppKit status item, SwiftUI chat). ADR 0005.
2. The app uses the existing local API with the token as a Bearer header; only loopback addresses are accepted; it starts `beyondme serve` when needed and stops it on quit or signal.
3. Option-Space shortcut (Carbon hot key, no accessibility permission); a floating panel when the menu-bar icon is hidden behind the notch.
4. Drop files to add documents, open cited originals, open the paired web app; Persian right to left with citations kept in reading order; links removed from answers.
5. `--check` mode for a connection test without a window; `scripts/build_mac_app.sh` builds and signs `BeyondMe.app` (icon drawn by `scripts/make_app_icon.swift`).
6. 25 Swift tests (CI job on macOS); the no-network source scan now includes the Swift code. Real runs against Ollama with the demo documents in German and Persian.

## 9i. Phase 8a tasks (done 2026-12-15)

1. `beyondme voice setup` downloads the speech model (whisper.cpp large-v3-turbo, 574 MB) after asking; size and SHA-256 checked. `beyondme voice transcribe FILE`; doctor shows the voice status.
2. `POST /api/transcribe`; recordings in a private temporary folder, deleted right after; Persian heard as Arabic is retried as Persian.
3. Web app: microphone button (AudioWorklet, WAV encoded in the page); menu-bar app: microphone button (Cmd-D) and `--check-voice FILE`.
4. All internet access in `online.py`; the no-network test enforces it. ADR 0006.
5. 184 Python tests, 27 Swift tests. Real runs: German and English test sentences word for word; a spoken question answered through the menu-bar app.

## 9j. Phase 9 tasks - model manager (done 2026-12-15)

1. Catalogue of 33 models with registry sizes, roles and measured or estimated quality; offline, updatable through `online.py`.
2. Machine profile (memory, GPU limit, disk, memory speed) and fit rules with reasons and commands.
3. Audition: benchmark + document evaluation per candidate, one download at a time, losers removed, results saved; evaluation code moved into `beyondme.evaluation` (old commands still work).
4. `models use` / `rollback` with comment-preserving, validated config writes; the web server switches live.
5. CLI commands, web "Models" tab, menu-bar "Models...". ADR 0007.
6. 198 Python tests, 27 Swift tests.

## 10. Open questions

- Does SQLCipher work together with the sqlite-vec extension in Python? (open)
- How well are real phone photos read (blur, glare, perspective)? (open; demo images are clean)
