# ADR 0001 - Model runtime and first models

- Status: accepted (round 4)
- Dates: 2026-12-12 (round 1), 2026-12-13 (rounds 2 to 4)
- Machine: Apple M2 Pro, 32 GB, macOS 27.2.1, Ollama 0.40.21

## Context

BeyondMe needs a local model that reads documents (receipts, IDs, contracts,
letters) in German, English and Persian, extracts structured data, chats, and
helps with reasoning and code. It must fit into 32 GB of unified memory next to
other apps.

Ollama serves the same models through two engines: llama.cpp (GGUF) and Apple's
MLX. Candidates were picked from current recommendations for 32 GB Macs.

## Round 1: engine (2026-12-12)

Same model, both engines, 13 questions, thinking off:

| Model | Engine | Gen tok/s | Prefill tok/s | First token (3k-token doc) |
|---|---|---|---|---|
| gemma4:12b-mlx | MLX | 21.8 | 200 | 15.0 s |
| gemma4:12b-it-q4_K_M | llama.cpp | 18.2 | 167 | 17.8 s |

MLX was about 20% faster in both generation and prefill. Ollama reports only
about 0.7 GB for llama.cpp models (weights are memory-mapped), so memory is not
comparable between engines.

## Round 2: models (2026-12-13)

22 questions (receipts, a long German rental contract asked about in EN/DE/FA,
a German ID card, a Persian insurance policy asked about in German, a weighted
decision, a code bug, an honesty test, reasoning). Idle machine, 3 speed runs.
Raw data: `benchmarks/results/2026-12-13-*.json`.

| Model | Gen tok/s | Prefill tok/s | First token (3k-token doc) | Load | Memory | Score, thinking off | Score, thinking on |
|---|---|---|---|---|---|---|---|
| gemma4:12b-mlx | 21.9 | 205 | 14.6 s | 3 s | 7.7 GB | 20/22 | not run |
| **gemma4:26b-mlx** (MoE) | **38.8** | **445** | **6.8 s** | 9 s | 18.3 GB | 20/22 | 22/22 |
| qwen3.8:27b-mlx | 13.8 | 94 | 32.5 s | 9 s | 18.5 GB | 20/22 | 22/22 |

- Every model failed the same two questions with thinking off: days until an ID
  expires (79) and predicting Python output (133). All other questions passed,
  including the honesty test (no invented phone number) and all Persian ones.
- Thinking on, repeated tries on the date question: qwen3.8:27b 2 of 2 correct
  (40 s); gemma4:26b 1 of 2 (the failed try hit the 4096-token limit after 110 s).
- A stopwatch check confirmed Ollama's speed numbers with thinking off
  (24.4 vs. 24.1 tok/s). With thinking on, Ollama's eval_count is not reliable.
- With temperature 0 and thinking on, models can loop for many minutes.

## Decision

1. **Engine: MLX** via Ollama.
2. **Default model: gemma4:26b-mlx, thinking off.** Chat, document questions,
   extraction. Fastest by far, and prefill speed matters most for RAG, where
   every question carries retrieved documents. It also accepts images, which
   may cover receipt photos without a separate vision model (to test in Phase 2).
3. **Exact math goes to tools, not to the model.** Date differences, sums and
   conversions are done by a calculator/date tool the agent calls (Phase 4).
   This removes the main reason the models needed thinking.
4. **Optional "think deeply" mode: qwen3.8:27b-mlx with thinking**, for
   decisions and multi-step questions. Loaded on demand (about 9 s); it does not
   fit in GPU memory together with the default model.
5. Thinking always runs with sampling (temperature 0.6, top_p 0.95) and a token limit.
6. gemma4:12b-mlx was removed after round 3 to free disk space.

## Round 3: harder questions and Qwen3.6 (2026-12-13)

36 questions. New: six coding tasks checked by hidden unit tests, a deadline
hidden among four documents, a notice-period date, totals over eight purchases,
a receipt with OCR errors, a Persian honesty question, a logic puzzle and a
budget-limited decision with a trap (the best-scoring laptop is over budget).
Thinking off. The GPU memory limit was raised to 26 GB
(`sudo sysctl iogpu.wired_limit_mb=26624`) so the 23 GB model fits.
Raw data: `benchmarks/results/2026-12-13-apple-m2-pro-round3.json`.

| Model | Gen tok/s | Prefill tok/s | First token (3k-token doc) | Memory | Score | EN | DE | FA |
|---|---|---|---|---|---|---|---|---|
| **gemma4:26b-mlx** | 39.1 | 463 | 6.6 s | 18.3 GB | **34/36** | 18/20 | 9/9 | 7/7 |
| qwen3.6:35b-a3b-coding-nvfp4 | 40.0 | 540 | 5.7 s | 23.9 GB | 31/36 | 16/20 | 8/9 | 7/7 |
| qwen3.8:27b-mlx | 13.9 | 94 | 32.4 s | 18.5 GB | 30/36 | 15/20 | 8/9 | 7/7 |

- gemma4:26b passed every new question; it failed only the two arithmetic
  questions from round 1 (ID expiry, Python output).
- Both Qwen models failed the notice date, the top shop, the logic puzzle and
  the budget trap (both chose Y, which is within budget but scores lower than Z).
  qwen3.6 answered the ID expiry correctly without thinking.
- All three models passed all six coding tasks, so these tasks do not yet
  separate the models.
- qwen3.6:35b-a3b (coding variant) was removed: lower score, more memory, and it
  needs the raised GPU limit. The general (non-coding) variant was not tested.

## Round 4: larger models on a 64 GB PC (2026-12-13)

Machine "test PC": Dell laptop, Intel i7-11850H (8 cores), 64 GB DDR4-3200 in two
modules (about 51 GB/s), NVIDIA RTX A2000 Laptop with 4 GB, Windows 11,
Ollama 0.40.22 (llama.cpp engine, MLX is Apple-only). Same 36 questions,
thinking off. About 96% of each model ran on the CPU, 4% on the GPU.

| Model | Size | Gen tok/s | Prefill tok/s | First token (3k-token doc) | Load | Score (raw) | Score (fixed checker) |
|---|---|---|---|---|---|---|---|
| qwen4:35b-a3b-q4_K_M | 36.8 GB | 7.2 | 252 | 12.1 s | 90 s | 29/36 | 32/36 |
| qwen3-coder-next:q4_K_M (80B-A3B) | 52.6 GB | 11.1 | 180 | 16.8 s | 52 s | 30/36 | 31/36 |
| *gemma4:26b-mlx on the M2 Pro (round 3)* | *18.3 GB* | *39.1* | *463* | *6.6 s* | *9.5 s* | *34/36* | *34/36* |

- The checker was too strict for verbose answers: qwen4 answered "Z", "990,00
  EUR" and "Line 5" correctly but added explanations, and qwen3-coder-next wrote
  "does **not** include". The checker now strips Markdown emphasis and accepts
  the first line for number and choice questions (with tests). Re-scoring the
  Mac results with the fixed checker changed nothing.
- Real mistakes on the test PC: both models chose Rewe as the top shop (Lidl is
  correct) and failed the logic puzzle and the Python output question; qwen4
  also chose B in the simple decision matrix; qwen3-coder-next gave the wrong
  notice date (30.06.2026) and fell for the budget trap (Y).
- Result: the larger models did not answer better than gemma4:26b on this set,
  and they were 3.5-5x slower at generation on this machine. The test PC stays a test
  machine; the Mac with gemma4:26b-mlx stays the BeyondMe default.

## Known gaps

- 36 questions are still a small set; numbers are a first signal, not a ranking.
- Coding tasks are too easy to separate models; harder, multi-file tasks needed.
- The deep-thinking choice (qwen3.8:27b vs. gemma4:26b with thinking) has only
  been tested on the 22-question set.
- Not yet tested: image input (receipt photos), the embedding model (bge-m3),
  answers with retrieved context (Phase 3), models above 64 GB (gpt-oss-120b,
  Qwen3.5 122B) which need a 96-128 GB machine.
