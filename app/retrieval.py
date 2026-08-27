"""Simple BM25 retrieval over the knowledge-base chunks.

Design note:
  BM25 is used instead of embeddings because the KB is small (~50 chunks
  across 9 docs). Semantic search would add latency and cost with little gain
  at this scale. If the KB grows beyond ~500 docs, migrating to a vector store
  (e.g. ChromaDB + OpenAI embeddings) is the recommended next step.

  The retriever is stateless and thread-safe — _BM25 is built once at import
  time and never mutated.
"""
import re
from typing import Optional

from rank_bm25 import BM25Okapi

from app.data_loader import KB_CHUNKS


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokeniser — keeps numbers and camelCase split."""
    # Split on non-alphanumeric; also split CamelCase and SCREAMING_SNAKE words
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"_", " ", text)
    return re.findall(r"[a-z0-9]+", text.lower())


_CORPUS_TOKENS: list[list[str]] = [
    _tokenize(f"{c['doc_path']} {c.get('heading') or ''} {c['text']}")
    for c in KB_CHUNKS
]
_BM25 = BM25Okapi(_CORPUS_TOKENS)


def retrieve(
    query: str,
    k: int = 3,
    min_score: float = 0.5,
) -> list[dict]:
    """Return the top-*k* KB chunks most relevant to *query*.

    Chunks whose BM25 score falls below *min_score* are filtered out — a low
    top score usually signals "nothing in the KB really matches," which the
    caller (triage) should treat as matched_kb_doc = null rather than forcing
    a weak match.

    Args:
        query:     Free-text query derived from the ticket subject + body.
        k:         Maximum number of chunks to return.
        min_score: Minimum BM25 score threshold.

    Returns:
        List of chunk dicts (keys: doc_path, heading, text, score),
        sorted by descending score.
    """
    tokens = _tokenize(query)
    scores = _BM25.get_scores(tokens)
    ranked = sorted(zip(KB_CHUNKS, scores), key=lambda x: x[1], reverse=True)
    results: list[dict] = []
    for chunk, score in ranked[:k]:
        if score < min_score:
            break  # sorted descending — no point continuing
        results.append({**chunk, "score": round(float(score), 4)})
    return results


def retrieve_by_doc(doc_path: str) -> Optional[dict]:
    """Return the first chunk of a specific KB document (for unit tests)."""
    for chunk in KB_CHUNKS:
        if chunk["doc_path"] == doc_path:
            return chunk
    return None
