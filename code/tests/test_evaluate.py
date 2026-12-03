"""evaluate.py: weighted average precision and precision / recall."""
import numpy as np
import pytest
from evaluate import ap_pr, pr_curve


def test_ap_unweighted_hand_example():
    """Ranking +, -, +, - gives AP = (1 + 2/3) / 2; P/R at 0.5 = 1/2 precision, 1/2 recall."""
    y = np.array([1.0, 0.0, 1.0, 0.0])
    scores = np.array([0.9, 0.8, 0.7, 0.1])
    ap, points = ap_pr(y, scores, np.ones(4), [0.85, 0.75])
    assert ap == pytest.approx((1 + 2 / 3) / 2)
    assert points == [(pytest.approx(1.0), pytest.approx(0.5)), (pytest.approx(0.5), pytest.approx(0.5))]


def test_ap_weights_act_as_copies():
    """A window of weight 2 counts like two identical windows."""
    y, scores = np.array([1.0, 0.0, 1.0]), np.array([0.9, 0.8, 0.7])
    weighted, _ = ap_pr(y, scores, np.array([1.0, 2.0, 1.0]), [0.5])
    copied, _ = ap_pr(np.array([1.0, 0, 0, 1]), np.array([0.9, 0.8, 0.8, 0.7]), np.ones(4), [0.5])
    assert weighted == pytest.approx(copied)


def test_ap_undefined_without_positives():
    """No positive window: AP and P/R are NaN, not 0."""
    ap, points = ap_pr(np.zeros(3), np.array([0.9, 0.5, 0.1]), np.ones(3), [0.5])
    assert np.isnan(ap) and all(np.isnan(v) for v in points[0])


def test_weight_zero_leaves_window_out():
    """Weight 0 removes a window (a false alarm ranked first no longer counts)."""
    y, scores = np.array([0.0, 1.0]), np.array([0.9, 0.5])
    ap, _ = ap_pr(y, scores, np.array([0.0, 1.0]), [0.5])
    assert ap == pytest.approx(1.0)


def test_pr_curve_ends_at_full_recall():
    """The plotted curve reaches recall 1 at the last window."""
    recall, precision = pr_curve(np.array([1.0, 0.0, 1.0]), np.array([0.9, 0.8, 0.7]), np.ones(3))
    assert recall[-1] == pytest.approx(1.0) and precision[0] == pytest.approx(1.0)
