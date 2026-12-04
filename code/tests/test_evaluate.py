"""evaluate.py: weighted average precision and precision / recall."""
import numpy as np
import pytest
from conftest import write_csv
from evaluate import ap_pr, freeze_audit_test, pr_curve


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


def test_audit_test_set_freeze_rules(tmp_path):
    """Freezing keeps heldout events at or above their floor, with verdicts up to as_of and stratum weights."""
    queue = ["item_id", "split", "site", "stratum", "predicted", "max_conf", "clip_path", "start_s", "end_s", "offset_s"]
    rows = [["a", "heldout", "S1", "Song|x", "Song", "0.60", "s.wav", "10", "13", "0"],      # kept (floor 0.5)
            ["b", "heldout", "S1", "Song|x", "Song", "0.45", "s.wav", "10", "13", "0"],      # below its floor
            ["c", "train", "S2", "Song|x", "Song", "0.90", "s.wav", "10", "13", "0"],        # train site: weight only
            ["d", "heldout", "S1", "Call|x", "Call", "0.95", "s.wav", "10", "13", "0"]]      # judged after as_of
    write_csv(tmp_path / "audit_D9_queue.csv", queue, rows)
    write_csv(tmp_path / "audit_D9_strata.csv", ["stratum", "population"], [["Song|x", "30"], ["Call|x", "5"]])
    write_csv(tmp_path / "audit_D9_judgments.csv", ["item_id", "verdict", "time"],
              [["a", "Song", "2026-11-20T10:00:00"], ["b", "Noise", "2026-11-20T10:00:00"],
               ["c", "Song", "2026-11-20T10:00:00"], ["a", "Noise", "pack:R01+R02@2026-12-03T12:00:00"],
               ["d", "Call", "2026-12-01T09:00:00"]])
    frozen = freeze_audit_test(tmp_path, {"floors": {"Song": 0.5, "Call": 0.9}, "as_of": "2026-11-25T17:53:57"})
    assert [(r["item_id"], r["verdict"], r["weight"], r["floor"]) for r in frozen] == [("a", "Song", 10.0, 0.5)]
