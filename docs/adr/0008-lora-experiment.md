# ADR 0008 - LoRA experiment: teaching a small model BeyondMe's habits

- Status: accepted (the LoRA is not used)
- Date: 2026-12-15

## Question

Can a LoRA teach a small, fast model (Gemma 4 E4B, about 4 GB, 56 tokens/s) the
habits the big model has in BeyondMe - call the right tool, cite documents as
`[#id]`, say when something is not in the documents, answer in the user's
language - without teaching it any facts? Measured honestly against the same
model without the LoRA.

## What was done (experiments/lora, reproducible)

1. **Training data without personal data.** 12 made-up documents (receipts, an
   invoice, a gym contract, a passport, a letter from a health insurer, a Persian
   home insurance) and 106 questions with checks, in German, English and Persian.
   None overlaps the evaluation (`tests/test_lora_data.py` checks this).
2. **Teacher.** Gemma 4 26B answered every question twice through BeyondMe's own
   chat code (system prompt, tools, document search). Only answers that passed
   their check and used the required tools were kept: 188 of 212, giving 148
   training and 18 validation examples (5,487 answer tokens). Each example is the
   exact model call, so the student learns the real prompt format.
3. **Training.** mlx-lm 0.32.2, LoRA rank 8 on the last 16 of 42 layers of the
   4-bit model (6.9M trainable parameters), loss on the answer tokens only.
   Validation loss 0.98 -> 0.57 after one pass, then 0.65-0.68: mild overfitting,
   so the checkpoint after 100 steps was used.
4. **Into Ollama.** Ollama 0.40 no longer loads adapters, so the LoRA was fused
   into the model. The base was saved through the same path without the adapter,
   so the two models differ only by the LoRA (both 4,198,925,877 bytes).
5. **Measurement.** The model manager's audition: 36 benchmark questions (greedy,
   repeatable) and 22 document questions (temperature 0.7, so repeated 4-5 times).

## Result

| | E4B | E4B + LoRA |
|---|---|---|
| Benchmark (36, greedy) | **29** (en 14/20, de 8/9, fa 7/7) | 24 (en 10/20, de 7/9, fa 7/7) |
| Documents (22), each run | 20, 20, 20, 18 - mean 19.5 | 18, 21, 20, 20, 21 - mean 20.0 |
| Broken tool calls | 0 | **1 in 6 runs** (Ollama: "expected 'call:' prefix") |
| `calculate` / `decision_matrix` calls in 4 runs | 3 / 3 | **0 / 0** |
| Seconds per document answer | 1.8 | 1.1 |
| Audition score | **87** | 76 |

For comparison, Gemma 4 26B scores 98 (34/36, 22/22) at 38 tokens/s.

## Decision

The LoRA is **not used**. On the documents it is at best as good as the plain
model (the difference is within the run-to-run spread), but it:
- lost general ability it was never trained on (maths and code: 29 -> 24),
- once wrote a tool call in a broken format - for an assistant that acts through
  tools this matters more than a point on a test,
- copied the teacher's weak habit of calculating in its head instead of calling
  the calculator. Answers that did this were filtered out, but the short "just
  answer" style of the kept answers carried the habit over anyway.

Distillation copies the teacher, including its blind spots; 148 examples are
enough to change behaviour but not enough to change it only where intended.

## What this experiment changed in BeyondMe

- `beyondme models try --yes` switched the main model after the audition; `--yes`
  now covers downloads only, switching always needs a typed yes (found when the
  experiment switched the owner's model to the test model; rolled back at once).
- The audition did not find models created locally (listed as `name:latest`) and
  tried to download them.

## Findings worth keeping

- **mlx-lm's default LoRA loss** counts one position after the answer, so every
  example also trains the model to predict a padding token after `<turn|>`; on
  Gemma that one token costs about 30 nats against 0.4-1.9 for real answer
  tokens. `experiments/lora/train.py` uses the answer tokens only.
- **Gemma's 262k vocabulary**: computing the output layer for the whole prompt is
  the heaviest part of a step; macOS stopped the training three times
  ("Impacting Interactivity"). Computing it for the answer only, without compiled
  steps and with smaller GPU work packages, trained without a stop.
- **Templates**: the mlx-community copy ships an older Gemma 4 chat template that
  writes tool calls and turn ends differently from Ollama's renderer. Training
  used the template Ollama's renderer is tested against.
- **Ollama import of an mlx-lm model**: needs the unused k/v weights of the 18
  KV-shared layers and no `audio_config` without audio weights
  (`experiments/lora/prepare_for_ollama.py`).
- The small model itself is good: 87 points at 56 tokens/s, 20/22 on documents.
  A "quick answer" role for it (menu bar) is worth an audition of its own.

## If this is tried again

- Mix general examples (benchmark-like, not the benchmark) into the training set
  to keep general ability, and examples that must call `calculate`.
- Train on the owner's own good answers once answers can be marked (PLAN 8b).
- Fewer layers or a lower rank; stop by a validation set that includes tool calls.
- Check every generated tool call with Ollama's parser before accepting a model.
