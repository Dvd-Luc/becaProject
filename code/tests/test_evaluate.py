"""evaluate.py: weighted average precision and precision / recall."""
import numpy as np
import pytest
from conftest import write_csv
from evaluate import ap_pr, freeze_audit_test, mixed_windows, mixture_rows, pr_curve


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
    for name in ("queue", "strata", "judgments"):                     # gen 3's audit: its own queues only
        (tmp_path / f"audit_gen3_D9_{name}.csv").write_bytes((tmp_path / f"audit_D9_{name}.csv").read_bytes())
    (tmp_path / "audit_D9_queue.csv").unlink()
    gen3 = freeze_audit_test(tmp_path, {"floors": {"Song": 0.7, "Call": 0.9}, "as_of": "2026-12-09T16:52:54"}, gen=3)
    assert [(r["item_id"], r["drive"], r["verdict"]) for r in gen3] == [("d", "D9", "Call")]   # a: Noise, < 0.7
    assert freeze_audit_test(tmp_path, {"floors": {"Song": 0.5}, "as_of": ""}) == []        # gen 2 queue gone


def mixture_test_set():
    """Six XC-style windows: 2 mixed (Drumming+Song), 2 Drumming only, 1 Song only, 1 ambiguous.

    Returns:
        tuple[dict, dict]: (test set as load_xc gives it, gen -> window id -> {class: score}).
    """
    test = {"ids": ["m1", "m2", "d1", "d2", "s1", "amb"],
            "positives": [{"Drumming", "Song"}, {"Drumming", "Song", "Call"}, {"Drumming"}, {"Drumming"},
                          {"Song"}, {"Drumming"}],
            "ambiguous": [set(), set(), set(), set(), set(), {"Song"}]}
    scores = {3: {"m1": {"Drumming": 0.9, "Song": 0.8}, "m2": {"Song": 0.9}, "d1": {"Drumming": 0.9},
                  "d2": {"Drumming": 0.2, "Song": 0.6}, "s1": {"Song": 0.7}, "amb": {"Drumming": 0.9}}}
    return test, scores


def test_mixed_windows_groups():
    """A window positive for both goes to 'both'; one ambiguous for either class is left out of the pair."""
    test, _ = mixture_test_set()
    pairs = mixed_windows(test["positives"], test["ambiguous"], ["Call", "Drumming", "Song"])
    groups = pairs[("Drumming", "Song")]
    assert groups["both"].tolist() == [0, 1] and groups["Drumming"].tolist() == [2, 3] and groups["Song"].tolist() == [4]
    assert ("Call", "Drumming") in pairs and len(pairs[("Call", "Drumming")]["both"]) == 1


def test_mixture_rows_shares(monkeypatch):
    """In-mix, both, alone and cross-class shares on a hand example (pairs below MIN_MIXED are skipped)."""
    import evaluate
    monkeypatch.setattr(evaluate, "MIN_MIXED", 2)
    test, scores = mixture_test_set()
    rows = mixture_rows(test, scores, [3], [0.5], [], ["Call", "Drumming", "Song"])
    value = {row["metric"]: row["value"] for row in rows if row["pair"] == "Drumming+Song"}
    assert value == {"Drumming_in_mix@0.5": 0.5, "Song_in_mix@0.5": 1.0, "both_in_mix@0.5": 0.5,
                     "Drumming_alone@0.5": 0.5, "Song_alone@0.5": 1.0,
                     "Song_on_Drumming_alone@0.5": 0.5, "Drumming_on_Song_alone@0.5": 0.0}
    assert {row["pair"] for row in rows} == {"Drumming+Song"}          # Call+Drumming: 1 mixed window < 2


def test_score_cached_only(tmp_path):
    """--no-cut: scores come from the cache alone; a window missing from it stops the run."""
    from evaluate import score
    write_csv(tmp_path / "xc_scores.csv", ["window_id", "label", "score"],
              [["w1", "Call", "0.8"], ["w2", "", ""]])
    wavs = {"w1": tmp_path / "w1.wav", "w2": tmp_path / "w2.wav"}       # never read
    scores = score(tmp_path / "model.tflite", wavs, tmp_path, "xc_scores", None, None, cached_only=True)
    assert scores == {"w1": {"Call": 0.8}, "w2": {}}
    with pytest.raises(SystemExit, match="1 windows not in"):
        score(tmp_path / "model.tflite", {**wavs, "w3": tmp_path / "w3.wav"}, tmp_path, "xc_scores", None,
              None, cached_only=True)
