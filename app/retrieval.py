import re
from typing import Optional

from rank_bm25 import BM25Okapi

from app.data_loader import KB_CHUNKS


def _tokenize(text: str) -> list[str]:
    # split camelCase and underscores before lowercasing
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = text.replace("_", " ")
    return re.findall(r"[a-z0-9]+", text.lower())


_tokens = [_tokenize(f"{c['doc_path']} {c.get('heading') or ''} {c['text']}") for c in KB_CHUNKS]
_bm25 = BM25Okapi(_tokens)


def retrieve(query: str, k: int = 3, min_score: float = 0.5) -> list[dict]:
    q_tokens = _tokenize(query)
    scores = _bm25.get_scores(q_tokens)
    ranked = sorted(zip(KB_CHUNKS, scores), key=lambda x: x[1], reverse=True)

    out = []
    for chunk, score in ranked[:k]:
        if score < min_score:
            break
        out.append({**chunk, "score": round(float(score), 4)})
    return out


def retrieve_by_doc(doc_path: str) -> Optional[dict]:
    for chunk in KB_CHUNKS:
        if chunk["doc_path"] == doc_path:
            return chunk
    return None
