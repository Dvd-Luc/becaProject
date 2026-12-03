"""detect.py: windows merged into events, thresholds and per-clip summaries."""
from conftest import raw_birdnet_csv
from detect import merge_windows, post, raw_path

CFG = {"min_conf": 0.5, "merge_gap_s": 3.0}
LABELS = ["Drumming", "Song", "Call"]


def clip(clip_id):
    """A manifest row.

    Args:
        clip_id (str): Clip id.

    Returns:
        dict: Row with the manifest keys.
    """
    return {"clip_id": clip_id, "site": "S1", "split": "train", "period": "1", "drive": "D9"}


def test_merge_windows_gap():
    """Windows at most `gap` apart make one event (3 s apart still merges); farther ones start a new one."""
    events = merge_windows([(6.0, 9.0, 0.7), (0.0, 3.0, 0.9), (12.0, 15.0, 0.6), (19.0, 22.0, 0.8)], gap=3.0)
    assert [(e["start"], e["end"], e["confs"]) for e in events] == [
        (0.0, 15.0, [0.9, 0.7, 0.6]), (19.0, 22.0, [0.8])]


def test_post_thresholds_and_merge(tmp_path):
    """Windows below min_conf are dropped; kept ones merge per label within the gap."""
    raw_birdnet_csv(raw_path(tmp_path, "c1"), [(0, 3, "Song", 0.9), (3, 6, "Song", 0.6), (6, 9, "Song", 0.3),
                                              (30, 33, "Song", 0.55), (0, 3, "Call", 0.49)])
    events, summary = post([clip("c1")], tmp_path, CFG, LABELS)
    assert [row[5:] for row in events] == [["Song", "0.0", "6.0", 2, "0.9000", "0.7500"],
                                           ["Song", "30.0", "33.0", 1, "0.5500", "0.5500"]]
    assert [row[5:] for row in summary] == [["Drumming", 0, 0, ""], ["Song", 2, 3, "0.9000"], ["Call", 0, 0, ""]]


def test_post_class_floor(tmp_path):
    """min_event_conf drops an event whose BEST window is under the class floor, not its windows."""
    raw_birdnet_csv(raw_path(tmp_path, "c1"), [(0, 3, "Call", 0.6), (3, 6, "Call", 0.95),
                                              (30, 33, "Call", 0.8), (60, 63, "Drumming", 0.6)])
    cfg = {**CFG, "min_event_conf": {"Call": 0.9}}
    events, _ = post([clip("c1")], tmp_path, cfg, LABELS)
    assert [(row[5], row[6], row[8]) for row in events] == [("Call", "0.0", 2), ("Drumming", "60.0", 1)]


def test_post_max_events(tmp_path):
    """max_events_per_clip keeps the most confident events, output in time order."""
    raw_birdnet_csv(raw_path(tmp_path, "c1"), [(0, 3, "Song", 0.6), (30, 33, "Song", 0.9), (60, 63, "Call", 0.8)])
    events, _ = post([clip("c1")], tmp_path, {**CFG, "max_events_per_clip": 2}, LABELS)
    assert [(row[5], row[6]) for row in events] == [("Song", "30.0"), ("Call", "60.0")]


def test_post_empty_clip_has_zero_rows(tmp_path):
    """A clip with no window still gets one summary row per class, with zeros."""
    raw_birdnet_csv(raw_path(tmp_path, "c1"), [])
    events, summary = post([clip("c1")], tmp_path, CFG, LABELS)
    assert events == [] and [row[5:] for row in summary] == [[label, 0, 0, ""] for label in LABELS]
