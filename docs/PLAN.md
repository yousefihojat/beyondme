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
| D6 | Vector search | sqlite-vec (default) or Chroma, behind one `VectorStore` interface | See section 5. Decided by a short spike in Phase 2. |
| D7 | Model runtime | **Decided: MLX via Ollama** (see `docs/adr/0001-models.md`). Default model gemma4:12b-mlx, reasoning model qwen3.8:27b-mlx with thinking. | MLX is Apple's own framework, built for Apple Silicon, often faster and supports LoRA. llama.cpp/Ollama has the widest model choice and easiest setup. Both serve an OpenAI-compatible API, so the core does not depend on the choice. |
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

## 9. Phase 0 tasks

1. Free about 40 GB of disk space. (Done 2026-12-12: 67 GB free.)
2. Install both runtimes: `mlx-lm` (Python) and Ollama (Homebrew). Download each candidate model in MLX format and in GGUF format.
3. Write `benchmarks/model_bench.py`: per runtime and model, measure tokens per second, time to first token, memory use, and answer quality on a small fixed question set in German, English and Persian.
4. Create a handful of made-up test documents (receipt, ID card, letter) in each language and compare OCR options: vision model vs. classic OCR.
5. Record the chosen models in `docs/adr/0001-models.md`.

## 10. Open questions

- Vector store: sqlite-vec or Chroma (Phase 2 spike).
- Does SQLCipher work together with the sqlite-vec extension in Python? (Phase 2 spike)
- Which OCR route reads Persian receipts well enough? (Phase 0 test)
