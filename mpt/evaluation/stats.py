"""Confidence intervals and paired tests."""
import math

import numpy as np
from scipy.stats import binomtest, chi2


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval for an accuracy of k correct out of n."""
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def bootstrap_ci(metric, n_docs: int, n_boot: int = 1000, seed: int = 42,
                 level: float = 0.95) -> tuple[float, float]:
    """Resample whole documents with replacement. metric(idx) -> score on those docs."""
    rng = np.random.default_rng(seed)
    scores = [metric(rng.integers(0, n_docs, n_docs)) for _ in range(n_boot)]
    lo = (1 - level) / 2
    return float(np.quantile(scores, lo)), float(np.quantile(scores, 1 - lo))


def mcnemar(a_correct, b_correct, exact_below: int = 25) -> dict:
    """Paired test on the same documents. Exact binomial when discordant pairs are few,
    otherwise chi-square with continuity correction."""
    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    if n == 0:
        p = 1.0
    elif n < exact_below:
        p = binomtest(only_a, n, 0.5).pvalue
    else:
        p = float(chi2.sf((abs(only_a - only_b) - 1) ** 2 / n, df=1))
    return {"only_a": only_a, "only_b": only_b, "p_value": float(p)}


def expected_half_width(n_test: int, p: float = 0.85, z: float = 1.96) -> float:
    """Equation 5: E = z * sqrt(p(1-p)/n). About 0.07 for n = 100."""
    return z * math.sqrt(p * (1 - p) / n_test)