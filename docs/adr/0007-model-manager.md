# ADR 0007 - Model manager

- Status: accepted
- Date: 2026-12-15

## Context

Open models improve every few months. The owner's idea: BeyondMe should know
what this computer can run, suggest models with reasons, test the chosen ones the
way Phase 0 did, switch to the winner, and later offer upgrades - all without
the user having to read model cards or guess memory needs.

## Decision

1. **A catalogue that ships with BeyondMe** (`src/beyondme/data/models.json`, 33
   models). Per model: Ollama name, parameters (total and active), download size
   from the Ollama registry, engine (MLX for Apple silicon, GGUF elsewhere,
   whisper for speech), roles, tool calling, thinking, vision, language notes,
   licence and a quality figure. The quality is either *measured* by BeyondMe's own
   benchmark or marked as an *estimate*. Suggestions therefore work offline;
   `beyondme models catalog --update` fetches the newest copy from the public
   repository through `online.py`, checks it, and saves it in the data folder.
2. **The machine profile** (`machine.py`): chip, memory, the GPU memory limit macOS
   allows (default about two thirds of memory up to 36 GB, or the raised
   `iogpu.wired_limit_mb`), free disk, and memory speed by chip.
3. **Fit rules** (`advisor.py`): a model needs its weights plus about 1 GB for
   context and runtime, next to the search model (1.2 GB). The verdict is "fits",
   "fits with a raised GPU limit" (with the exact command), "too big" (with what it
   would need) or "wrong engine". Speed is the measured speed on this chip when
   known, else an estimate from memory speed and the active weights, calibrated on
   the M2 Pro. Below 15 tokens/s a model is marked "slow for chat".
4. **Audition before switching** (`audition.py`): the Phase 0 benchmark (36
   questions) and the document evaluation (22 questions with tools) run against
   each candidate; both moved into the package (`beyondme.evaluation`) so the
   installed app can run them. The demo documents are read once and every
   candidate gets a fresh copy of that index, so a memory saved by one model cannot
   help the next. Score = 40 % benchmark + 60 % documents; a model must reach
   8 tokens/s to be recommended; the current model wins ties. Candidates are
   downloaded one at a time after a disk check, and the losers are removed again.
   Results are saved per model and reused while the questions are unchanged.
5. **Switching is reversible**: `models use` writes config.toml (comments kept,
   the new file is validated before it replaces the old one) and records the
   change; `models rollback` undoes it. The web server applies a switch from the
   next answer on. Changing the search model is refused for now, because it needs
   a new index for documents, memories and conversations.
6. **Three front doors**: the CLI (`beyondme models list|suggest|try|use|rollback|
   check|remove|catalog`), a "Models" tab in the web app (suggestions, test
   selected, live log, result table, one-click switch), and "Models..." in the
   menu-bar app, which opens that tab.

## Measurements

On the M2 Pro the advisor ranks the installed Gemma 4 26B first for chat and
flags Gemma 4 31B as "slow for chat" (about 10 tokens/s); the upgrade check
suggests Gemma 4 26B also as the thinking model instead of Qwen3.8 27B. A real
audition (about 25 minutes, nothing downloaded) confirmed the Phase 0 result:
Gemma 4 26B 34/36 + 22/22 at 38 tokens/s (score 98), Qwen3.8 27B 30/36 + 18/22
at 14 tokens/s (score 82); recommendation: keep Gemma.
14 new tests (machine detection, fit verdicts, speed estimate, catalogue
validation and update, config writing and rollback, the audition flow with
stand-ins, the web API).

## Open

- The "personal exam" (questions from the user's own history marked as good)
  needs a way to mark answers first.
- Re-indexing for a new search model; auditions for reading and speech models.
- Quality estimates are rough until measured; the audition exists for that reason.
