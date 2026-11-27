"""Retrieval and answer metrics for one question, plus judge agreement."""


def overlaps(a_start: float, a_end: float, b_start: float, b_end: float, tol: float = 0.0) -> bool:
    return a_start <= b_end + tol and b_start - tol <= a_end


def first_hit_rank(retrieved: list[dict], gold_start: float, gold_end: float) -> int | None:
    """1-based rank of the first retrieved chunk overlapping the gold range, or None."""
    for rank, c in enumerate(retrieved, start=1):
        if overlaps(c["start_s"], c["end_s"], gold_start, gold_end):
            return rank
    return None


def hit_at_k(retrieved: list[dict], gold_start: float, gold_end: float, k: int = 5) -> bool:
    r = first_hit_rank(retrieved[:k], gold_start, gold_end)
    return r is not None


def reciprocal_rank(retrieved: list[dict], gold_start: float, gold_end: float) -> float:
    r = first_hit_rank(retrieved, gold_start, gold_end)
    return 1.0 / r if r else 0.0


def timestamp_hit(cited: list[dict], gold_start: float, gold_end: float, tol: float = 30.0) -> bool:
    return any(overlaps(c["start_s"], c["end_s"], gold_start, gold_end, tol) for c in cited)


def refusal_correct(refused: bool, answerable: bool) -> bool:
    return refused == (not answerable)


def agreement(a: list[bool], b: list[bool]) -> float:
    if not a:
        return float("nan")
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = agreement(a, b)
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
