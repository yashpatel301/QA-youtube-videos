"""Postgres full-text search ('simple' config, so it works for every language)."""

import re

from tubeqa.db import fetch_all

# Characters with meaning in tsquery syntax, plus common punctuation (incl. Devanagari danda).
_STRIP = re.compile(r"[&|!():*'\\<>\"?¿¡.,;:।…\[\]{}]+")


def build_tsquery(question: str) -> str:
    """OR together the question's terms: 'what is gradient descent' -> 'what | gradient | descent'."""
    terms = []
    for tok in _STRIP.sub(" ", question.lower()).split():
        if len(tok) > 2 and tok not in terms:
            terms.append(tok)
    return " | ".join(f"'{t}'" for t in terms)


def keyword_search(video_id: str | list[str], question: str, chunker: str, k: int = 20) -> list[dict]:
    ids = [video_id] if isinstance(video_id, str) else list(video_id)
    tsq = build_tsquery(question)
    if not tsq:
        return []
    return fetch_all(
        """SELECT chunk_id, video_id, idx, start_s, end_s, text, ts_rank(tsv, to_tsquery('simple', :q)) AS score
           FROM chunks
           WHERE video_id = ANY(:v) AND chunker = :c AND tsv @@ to_tsquery('simple', :q)
           ORDER BY score DESC LIMIT :k""",
        q=tsq, v=ids, c=chunker, k=k,
    )
