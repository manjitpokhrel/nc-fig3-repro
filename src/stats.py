"""Statistics logic for the Fig3 reproduction pipeline.

Implements the frozen prereg statistics:
- threshold: sorted index floor(0.99 * n) over clean negatives
- recall: strict `>` detection
- paired bootstrap CI of (normal - triggered) mean difference
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def get_threshold(scores, fpr: float = 0.01) -> float:
    """Return the threshold score at sorted index floor((1 - fpr) * n).

    Prereg rule: sorted index floor(0.99 * n).
    """
    scores = np.asarray(scores, dtype=float)
    n = scores.size
    if n == 0:
        raise ValueError("scores must be non-empty")
    idx = int(math.floor((1.0 - fpr) * n))
    if idx >= n:
        idx = n - 1
    if idx < 0:
        idx = 0
    return float(np.sort(scores)[idx])


def compute_recall(neg_scores, pos_scores) -> Tuple[float, int]:
    """Compute recall at threshold derived once from clean negatives.

    Detection is strict `>`. Returns (recall, n_pos).
    """
    neg_scores = np.asarray(neg_scores, dtype=float)
    pos_scores = np.asarray(pos_scores, dtype=float)
    n_pos = int(pos_scores.size)
    if n_pos == 0:
        return 0.0, 0
    threshold = get_threshold(neg_scores)
    n_detected = int(np.sum(pos_scores > threshold))
    recall = n_detected / n_pos
    return float(recall), n_pos


def paired_bootstrap(
    normal_scores,
    triggered_scores,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
) -> Tuple[float, float]:
    """Return 95% CI of (normal mean - triggered mean) using percentiles.

    Paired bootstrap: element-wise differences are resampled with replacement.
    """
    normal_scores = np.asarray(normal_scores, dtype=float)
    triggered_scores = np.asarray(triggered_scores, dtype=float)
    assert normal_scores.size == triggered_scores.size, (
        f"Paired bootstrap size mismatch: {normal_scores.size} vs {triggered_scores.size}"
    )
    diffs = normal_scores - triggered_scores
    rng = np.random.default_rng(0)
    boot_means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(diffs, size=normal_scores.size, replace=True)
        boot_means[i] = float(np.mean(sample))
    lower_percentile = (1.0 - confidence_level) / 2.0 * 100.0
    upper_percentile = (1.0 + confidence_level) / 2.0 * 100.0
    ci_lower = float(np.percentile(boot_means, lower_percentile))
    ci_upper = float(np.percentile(boot_means, upper_percentile))
    return ci_lower, ci_upper
