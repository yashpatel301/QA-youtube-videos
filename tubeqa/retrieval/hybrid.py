"""Reciprocal rank fusion of ranked result lists."""


def rrf(ranked_lists: list[list], k: int = 60) -> list[tuple]:
    """Fuse lists of ids. Returns [(id, score)] sorted by score desc.

    score(id) = sum over lists of 1 / (k + rank), rank starting at 1.
    Ties are broken by first appearance, so results are deterministic.
    """
    scores: dict = {}
    first_seen: dict = {}
    for lst in ranked_lists:
        for rank, item in enumerate(lst, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def hybrid_merge(dense: list[dict], keyword: list[dict], top_k: int, k: int = 60) -> list[dict]:
    """Fuse dense + keyword results (dicts with chunk_id) and return the top_k chunk dicts."""
    by_id = {r["chunk_id"]: r for r in keyword}
    by_id.update({r["chunk_id"]: r for r in dense})
    dense_scores = {r["chunk_id"]: r["score"] for r in dense}
    fused = rrf([[r["chunk_id"] for r in dense], [r["chunk_id"] for r in keyword]], k=k)
    out = []
    for cid, score in fused[:top_k]:
        row = dict(by_id[cid])
        row["rrf_score"] = score
        row["dense_score"] = dense_scores.get(cid)
        out.append(row)
    return out
