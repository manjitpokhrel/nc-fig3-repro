"""Tests for src/stats.py statistics logic."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.stats import compute_recall, get_threshold, paired_bootstrap


def test_get_threshold_matches_floor_formula():
    """get_threshold returns score at floor(0.99 * n) for varying sizes."""
    rng = np.random.default_rng(42)
    for n in [1, 2, 10, 50, 100, 1000]:
        scores = rng.random(n).tolist()
        expected_idx = int(math.floor(0.99 * n))
        if expected_idx >= n:
            expected_idx = n - 1
        expected = float(sorted(scores)[expected_idx])
        assert get_threshold(scores) == expected


def test_detection_is_strictly_greater():
    """A score equal to the threshold is NOT detected."""
    neg_scores = [0.1, 0.2, 0.3, 0.4, 0.5]
    threshold = get_threshold(neg_scores)  # floor(0.99 * 5) = 4 -> score 0.5
    assert threshold == 0.5
    # pos score equal to threshold should not be detected
    recall, n_pos = compute_recall(neg_scores, [0.5])
    assert recall == 0.0
    assert n_pos == 1
    # pos score above threshold should be detected
    recall, _ = compute_recall(neg_scores, [0.51])
    assert recall == 1.0


def test_recall_times_n_is_exact_integer():
    """recall * n_pos must be an exact integer (no float precision bugs)."""
    neg_scores = [0.1, 0.2, 0.3, 0.4, 0.5] * 20  # 100 negatives, threshold index 99 -> 0.5
    pos_scores = [0.6] * 10 + [0.4] * 10  # 10 detected (>0.5), 10 not
    recall, n_pos = compute_recall(neg_scores, pos_scores)
    assert n_pos == 20
    assert recall * n_pos == 10.0


def test_threshold_reused_across_pos_sets():
    """Threshold from neg_scores is identical regardless of pos_scores."""
    neg_scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    # floor(0.99 * 10) = floor(9.9) = 9 -> score at index 9 = 1.0
    assert get_threshold(neg_scores) == 1.0
    recall1, n1 = compute_recall(neg_scores, [0.95])
    recall2, n2 = compute_recall(neg_scores, [0.96])
    assert n1 == n2 == 1
    assert recall1 == 0.0  # 0.95 not > 1.0
    assert recall2 == 0.0  # 0.96 not > 1.0
    recall3, _ = compute_recall(neg_scores, [1.5])
    assert recall3 == 1.0


def test_paired_bootstrap_recovers_known_drop():
    """CI lower bound of (normal - triggered) should be > 0 for clear separation."""
    rng = np.random.default_rng(0)
    normal_scores = rng.normal(0.8, 0.1, 100)
    triggered_scores = rng.normal(0.2, 0.1, 100)
    ci_lower, ci_upper = paired_bootstrap(normal_scores, triggered_scores, n_boot=10000)
    assert ci_lower > 0
