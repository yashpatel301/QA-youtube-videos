import pytest

from eval import metrics
from eval.bootstrap import bootstrap_ci, paired_bootstrap

RETRIEVED = [
    {"start_s": 0, "end_s": 60},
    {"start_s": 300, "end_s": 360},
    {"start_s": 120, "end_s": 180},
]


def test_hit_and_rr():
    assert metrics.hit_at_k(RETRIEVED, 320, 340)
    assert metrics.reciprocal_rank(RETRIEVED, 320, 340) == pytest.approx(0.5)
    assert metrics.reciprocal_rank(RETRIEVED, 10, 20) == 1.0
    assert metrics.reciprocal_rank(RETRIEVED, 1000, 1100) == 0.0
    assert not metrics.hit_at_k(RETRIEVED, 130, 140, k=2)  # rank 3, outside k=2


def test_timestamp_hit_tolerance():
    cited = [{"start_s": 100, "end_s": 160}]
    assert metrics.timestamp_hit(cited, 180, 200)  # 20 s gap, within ±30 s
    assert not metrics.timestamp_hit(cited, 200, 220)  # 40 s gap
    assert not metrics.timestamp_hit([], 0, 10)


def test_refusal_correct():
    assert metrics.refusal_correct(True, False)
    assert metrics.refusal_correct(False, True)
    assert not metrics.refusal_correct(True, True)


def test_agreement_and_kappa():
    a = [True, True, False, False]
    assert metrics.agreement(a, a) == 1.0
    assert metrics.cohen_kappa(a, a) == 1.0
    assert metrics.cohen_kappa(a, [False, False, True, True]) == pytest.approx(-1.0)
    assert metrics.cohen_kappa([True, False, True, False], [True, True, False, False]) == pytest.approx(0.0)


def test_bootstrap_ci_contains_mean():
    mean, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1, 0, 1])
    assert mean == pytest.approx(0.7)
    assert lo <= mean <= hi
    assert 0 <= lo and hi <= 1


def test_paired_bootstrap():
    a = [0] * 30 + [1] * 10
    b = [1] * 30 + [1] * 10  # B fixes 30 questions
    res = paired_bootstrap(a, b)
    assert res["diff"] == pytest.approx(0.75)
    assert res["lo"] > 0 and res["p_value"] < 0.01
    same = paired_bootstrap(a, a)
    assert same["diff"] == 0 and same["p_value"] == 1.0
