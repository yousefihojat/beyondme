# ADR 0001 - Model runtime and first models

- Status: accepted (round 2)
- Dates: 2026-12-12 (round 1), 2026-12-13 (round 2)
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
6. gemma4:12b-mlx stays installed as a low-memory fallback for now.

## Known gaps

- 22 questions are still a small set; numbers are a first signal, not a ranking.
- Not yet tested: image input (receipt photos), qwen3.6:35b-a3b (near the memory
  limit), the embedding model (bge-m3), answers with retrieved context (Phase 3).
