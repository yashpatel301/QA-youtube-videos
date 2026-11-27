import pytest

from tubeqa.retrieval.hybrid import hybrid_merge, rrf
from tubeqa.retrieval.keyword import build_tsquery


def test_rrf_scores():
    fused = dict(rrf([["a", "b", "c"], ["b", "c", "d"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["d"] == pytest.approx(1 / 63)


def test_rrf_order_and_ties():
    order = [x for x, _ in rrf([["a", "b", "c"], ["b", "c", "d"]])]
    assert order[0] == "b"  # in both lists, high in both
    assert order[1] == "c"
    # a and d never tie here, but identical single lists keep input order
    assert [x for x, _ in rrf([["x", "y"]])] == ["x", "y"]
    assert [x for x, _ in rrf([["p"], ["q"]])] == ["p", "q"]  # tie -> first seen


def test_rrf_empty():
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_hybrid_merge_keeps_dense_score():
    dense = [{"chunk_id": 1, "score": 0.9, "text": "a"}, {"chunk_id": 2, "score": 0.5, "text": "b"}]
    keyword = [{"chunk_id": 3, "score": 0.2, "text": "c"}, {"chunk_id": 2, "score": 0.1, "text": "b"}]
    out = hybrid_merge(dense, keyword, top_k=2)
    assert [r["chunk_id"] for r in out] == [2, 1]
    assert out[0]["dense_score"] == 0.5
    assert len(hybrid_merge(dense, keyword, top_k=10)) == 3


def test_build_tsquery():
    assert build_tsquery("What is gradient descent?") == "'what' | 'gradient' | 'descent'"
    assert build_tsquery("a & b | c") == ""
    assert "'aprendizaje'" in build_tsquery("¿Qué es el aprendizaje?")
    assert build_tsquery("it's (x) 'quoted'") == "'quoted'"
