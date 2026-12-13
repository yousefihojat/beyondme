# ADR 0002 - Reading documents and the search index

- Status: accepted
- Date: 2026-12-13
- Machine: Apple M2 Pro, 32 GB, Ollama 0.40.21

## Context

Phase 2 turns files dropped into an inbox (receipt photos, scanned letters,
PDFs, notes) into searchable, structured knowledge. Three questions were open:
how to read text from images (OCR), where to store vectors, and which
embedding model works for German, English and Persian together.

## Spike 1: reading images with the chat model

Five made-up documents were rendered as photo-like PNGs with CoreText
(`scripts/make_demo_images.swift`, output in `demo_data/images/`): receipts in
EN/DE/FA, a German ID card, a Persian insurance policy. gemma4:26b-mlx was asked
for one JSON answer with type, date, issuer, total, currency, expiry date and a
full transcription.

| Image | Time | Result |
|---|---|---|
| receipt_en | 12.8 s | all fields correct, full transcription |
| receipt_de | 12.8 s | all fields correct (11.40 EUR) |
| receipt_fa | 12.0 s | all fields correct (245,000 Toman, Jalali date), Persian transcription correct |
| insurance_fa | 12.9 s | premium, dates correct; named the policy holder as issuer |
| id_card_de | 24.7 s (incl. model load) | expiry correct; one typo (PERSONALEAUSWEIS); gave birth date as document date |

The two issues are prompt issues (issuer vs. holder, which date is meant).

## Spike 2: sqlite-vec vs. Chroma

20,000 random 1024-dimension vectors, 50 queries, top 10, with and without a
metadata filter (`scratch` script, not committed).

| | sqlite-vec 0.1.9 | Chroma 1.5.9 |
|---|---|---|
| Install | 1 package, 184 KB | about 84 packages, 342 MB |
| Storage | one SQLite file | SQLite file plus HNSW index folder |
| Query (exact / approximate) | 32 ms, exact | 4 ms, approximate (HNSW) |
| Filtered query | 21 ms | 18 ms |
| Insert 20k | 2.6 s | 16.2 s |
| Python 3.15 | works | resolver picked chromadb 0.3.23, which fails to import |

## Spike 3: multilingual embeddings

bge-m3 via Ollama (1024 dimensions) on the seven demo documents with seven
queries in a different language than the document (e.g. a German question for
the Persian insurance policy, a Persian question for the German contract):
7 of 7 found the right document first.

## Decision

1. **Images are read by the chat model** (gemma4:26b-mlx), transcription and
   fields in one call. No separate OCR engine.
2. **PDFs:** the text layer is read with pypdfium2; pages without text (scans)
   are rendered to images and read by the chat model.
3. **Vectors live in sqlite-vec, in the same SQLite file** as conversations and
   facts: one file to back up, and one file to encrypt later. At personal scale
   (tens of thousands of chunks) exact search at about 30 ms is fast enough.
   Chroma's speed advantage does not matter at this size; its install size and
   the import failure on a new Python do.
4. **Embeddings: bge-m3** via Ollama, cosine distance.
5. **Keyword search: SQLite FTS5** next to the vectors, combined in Phase 3
   (hybrid search), because names, numbers and IDs are found better by keywords.
6. **Dates are normalized in code, not by the model**: the model copies the date
   as printed, Python converts it (including Jalali to Gregorian).

## Open

- SQLCipher together with the sqlite-vec extension is not tested yet; until
  then the data relies on FileVault and file permissions (700/600).
- Real phone photos (blur, glare, perspective) are not tested yet; the demo
  images are clean renderings.
