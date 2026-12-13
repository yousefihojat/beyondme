# ADR 0003 - Tools, memory and the super session

- Status: accepted
- Date: 2026-12-13

## Context

Benchmarks (ADR 0001) showed that even the best local models miscount days
(78 vs. 79) and slip on arithmetic, and in Phase 3 the model summed USD and EUR
into one number. Users also asked for an assistant that remembers facts across
conversations and can answer from earlier chats ("super session").

## Decision

1. **Exact work is done by tools in code**, called by the model through
   Ollama's tool calling (gemma4 and qwen3.8 both support it):
   `calculate` (decimal arithmetic, parsed with `ast`, no names or code allowed),
   `days_between`, `add_days`, `convert_date` (Gregorian and Jalali),
   `spending` (SQL over receipts, per currency, flags duplicate receipts),
   `deadlines`, `decision_matrix`, `remember`, `forget`.
   At most 5 tool rounds per answer; the last round offers no tools.
2. **Tool rules sit next to the documents**, not only in the system prompt: with
   documents attached, the model otherwise answered from the (incomplete)
   search results instead of calling `spending`.
3. **Memories** are short facts saved by the `remember` tool, `/remember` or
   `beyondme memory add`. While there are at most 30, all of them go into every
   conversation's system prompt; beyond that, the most relevant 12.
   A near-identical memory (cosine distance up to 0.1) is updated, not duplicated.
4. **False "I saved it" claims are detected in code.** The model said
   "Ich habe mir gemerkt" without calling `remember`; answers that claim saving
   (DE/EN/FA phrases) without a `remember` call are flagged and the CLI says so.
5. **Every answer is indexed** (question plus answer, embedded with bge-m3) when
   it is saved. The **super session** (`beyondme super`, `/super`) searches these
   turns from other conversations and cites them as `[chat 12]`. Deleting a
   conversation also deletes its index entries. Older answers are indexed when a
   super session starts.
6. **The answer language is also named next to the question** ("Reply in
   English."): the system-prompt hint alone did not stop drifting.

## Measurements (demo documents, `evals/rag_eval.py`, today fixed to 2026-12-13)

22/22: the 17 document questions from Phase 3 plus five tool questions (days
until the ID expires, November spending in three currencies, bakery spending
with a duplicate receipt, a Jalali date, the laptop decision with a budget
trap). Every tool question used its tool.

Trade-off: tool definitions add about 1,000 tokens to each request; median
answer time went from about 2 s to about 4.5 s on the M2 Pro.

## Open

- Memories are saved as the model words them; there is no review step yet.
- Turn indexing stores answers as given, including wrong ones; the super
  session prefers documents when both exist.
