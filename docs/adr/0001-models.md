# ADR 0001 - Model runtime and first models

- Status: accepted (first round)
- Date: 2026-12-12
- Machine: Apple M2 Pro, 32 GB, macOS 27.2.1, Ollama 0.40.21

## Context

BeyondMe needs a local model that reads documents (receipts, IDs, letters) in
German, English and Persian, extracts structured data, chats, and helps with
reasoning and code. It must fit into 32 GB of unified memory next to other apps.

Ollama now serves the same models through two engines: llama.cpp (GGUF) and
Apple's MLX. Candidates were picked from current recommendations for 32 GB Macs.

## Measurements

Run: `uv run python -m benchmarks.model_bench`, 13 questions, thinking off,
temperature 0. Raw data: `benchmarks/results/2026-12-12-apple-m2-pro.json`.

| Model | Engine | Gen tok/s | Prefill tok/s | First token (3k-token doc) | Memory | Score | EN | DE | FA |
|---|---|---|---|---|---|---|---|---|---|
| gemma4:12b-mlx | MLX | 21.8 | 200 | 15.0 s | 7.7-9.8 GB | 11/13 | 3/5 | 4/4 | 4/4 |
| gemma4:12b-it-q4_K_M | llama.cpp | 18.2 | 167 | 17.8 s | not reported correctly | 11/13 | 3/5 | 4/4 | 4/4 |
| qwen3.8:27b-mlx | MLX | 13.7 | 93 | 32.8 s | 18.5 GB | 11/13 | 3/5 | 4/4 | 4/4 |

All three models failed the same two questions without thinking: days until an
ID expires (expected 79) and predicting Python output (expected 133).

Follow-up with thinking on (temperature 0.6, max 4096 tokens):

| Model | ID expiry (79) | Code output (133) |
|---|---|---|
| gemma4:12b-mlx | no answer: hit the 4096-token limit after 87 s | correct, 9 s |
| qwen3.8:27b-mlx | correct, 40 s | correct, 10 s |

With temperature 0 and thinking on, gemma4:12b-mlx looped for more than 15 minutes.

## Decision

1. **Engine: MLX** (via Ollama). About 20% faster generation and prefill than llama.cpp on the same model.
2. **Default model: gemma4:12b-mlx** for chat, document reading and extraction. Fast, small, perfect on German and Persian in this set.
3. **Reasoning model: qwen3.8:27b-mlx with thinking**, for decisions and multi-step questions. Loaded on demand; both models together (about 28 GB) do not fit in GPU memory at the same time.
4. **Exact math goes to tools, not to the model.** Date differences, sums and unit conversions are done by a calculator/date tool the agent calls (Phase 4). The model only decides what to compute.
5. Thinking models always run with sampling (temperature about 0.6) and a token limit.

## Known gaps

- The question set is too easy to separate the models; it needs longer documents, multi-step reasoning and real coding tasks.
- Ollama reports only about 0.7 GB for the llama.cpp model, probably because the weights are memory-mapped; memory is not comparable between engines.
- The thinking follow-up showed higher token rates (about 47 tok/s for gemma4 12B) than the main run (21.8). The speed numbers must be re-measured on an idle machine before they are quoted.
- Not yet tested: gemma4:26b (MoE, fast), qwen3.6:35b-a3b (close to the memory limit), vision input for photos of receipts, the embedding model (bge-m3).
