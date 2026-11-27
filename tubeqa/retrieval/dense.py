"""pgvector cosine search."""

from tubeqa.db import fetch_all, vec_literal


def dense_search(video_id: str | list[str], query_vec: list[float], model: str, chunker: str, k: int = 20) -> list[dict]:
    """Chunks of one or more videos, ordered by cosine similarity (score = 1 - cosine distance)."""
    ids = [video_id] if isinstance(video_id, str) else list(video_id)
    return fetch_all(
        """SELECT c.chunk_id, c.video_id, c.idx, c.start_s, c.end_s, c.text,
                  1 - (e.vec <=> CAST(:q AS vector)) AS score
           FROM chunks c JOIN embeddings e ON e.chunk_id = c.chunk_id AND e.model = :m
           WHERE c.video_id = ANY(:v) AND c.chunker = :c
           ORDER BY e.vec <=> CAST(:q AS vector)
           LIMIT :k""",
        q=vec_literal(query_vec), m=model, v=ids, c=chunker, k=k,
    )
