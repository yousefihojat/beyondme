"""Finding documents: meaning (vectors) and keywords together.

The two result lists are merged with reciprocal rank fusion: a piece ranked
high in either list scores well, and one found by both scores best.
"""

from __future__ import annotations

from dataclasses import dataclass

from beyondme.config import Settings
from beyondme.documents import DocumentStore
from beyondme.llm import ChatModel

RRF_K = 60


@dataclass(frozen=True)
class SearchHit:
    document_id: int
    chunk_id: int
    title: str
    doc_type: str
    doc_date: str | None
    snippet: str
    score: float
    by_meaning: bool
    by_keyword: bool
    distance: float | None = None  # cosine distance of the piece to the query (lower = closer)


def search(store: DocumentStore, client: ChatModel, settings: Settings, query: str, k: int = 5,
           vector: list[float] | None = None) -> list[SearchHit]:
    if not query.strip() or store.count() == 0:
        return []
    pool = max(k * 4, 20)
    if vector is None:
        [vector] = client.embed([query], model=settings.embed_model)
    nearest = store.vector_search(vector, pool)
    distances = dict(nearest)
    by_meaning = [chunk_id for chunk_id, _ in nearest]
    by_keyword = store.keyword_search(query, pool)

    scores: dict[int, float] = {}
    for ranking in (by_meaning, by_keyword):
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)

    hits: list[SearchHit] = []
    seen_documents: set[int] = set()
    for chunk_id, score in sorted(scores.items(), key=lambda item: -item[1]):
        chunk = store.chunk(chunk_id)
        if chunk is None or chunk.document_id in seen_documents:
            continue
        doc = store.get(chunk.document_id)
        if doc is None:
            continue
        seen_documents.add(doc.id)
        body = chunk.text.split("\n", 1)[-1]
        hits.append(SearchHit(doc.id, chunk_id, doc.title, doc.doc_type, doc.doc_date,
                              " ".join(body.split())[:200], score,
                              chunk_id in by_meaning, chunk_id in by_keyword, distances.get(chunk_id)))
        if len(hits) == k:
            break
    return hits
