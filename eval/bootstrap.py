"""Bootstrap confidence intervals and paired bootstrap tests over questions."""

import numpy as np


def bootstrap_ci(values, n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(mean, lo, hi) percentile CI of the mean."""
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_resamples, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a, b, n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Compare B vs A on the same questions. a[i] and b[i] are the same question.

    Returns diff = mean(b - a), its CI, and a two-sided p-value for H0: diff == 0
    (share of resampled diffs on the other side of zero, doubled).
    """
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if not pairs:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_value": float("nan"), "n": 0}
    d = np.array([float(y) - float(x) for x, y in pairs])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_resamples, len(d)))].mean(axis=1)
    if np.all(d == 0):
        p = 1.0
    else:
        p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {
        "diff": float(d.mean()),
        "lo": float(np.quantile(means, alpha / 2)),
        "hi": float(np.quantile(means, 1 - alpha / 2)),
        "p_value": float(min(1.0, p)),
        "n": len(d),
    }
