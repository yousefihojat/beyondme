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
| 8 (optional) | LoRA personalisation with MLX, voice (whisper.cpp) | Extras |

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

## 10. Open questions

- Does SQLCipher work together with the sqlite-vec extension in Python? (open)
- How well are real phone photos read (blur, glare, perspective)? (open; demo images are clean)
