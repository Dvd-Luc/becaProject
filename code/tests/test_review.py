"""review.py: items linked by copied verdicts, and --item passing a verdict on to them."""
import pytest
import review
from conftest import read_csv, write_csv
from review import JUDGE_HEADER, link_groups, linked_items, rejudge

AUDIT = review.QUEUE_HEADER + ["drive", "rel_path", "offset_s", "snippet_s"]
CLIP = "BECA_SMMICRO_040_43_X_MIC040_20260410_192200"


def item(item_id, start, predicted="Call", split="train", offset="0"):
    """An audit queue row (start_s relative to its snippet, which starts at offset_s).

    Args:
        item_id (str): Item id.
        start (float): Start in the snippet, seconds.
        predicted (str): Predicted class.
        split (str): Site split.
        offset (str): Snippet start in the recording, seconds.

    Returns:
        dict: Queue row.
    """
    return {"item_id": item_id, "kind": "audit", "clip_id": CLIP, "site": "S40", "split": split, "period": "",
            "clip_path": "x.wav", "start_s": f"{start:.1f}", "end_s": f"{start + 3:.1f}", "predicted": predicted,
            "max_conf": "0.9", "stratum": "", "drive": "D2", "rel_path": "", "offset_s": offset, "snippet_s": "30"}


def judgment(row, verdict, time):
    """A judgments row for a queue row.

    Args:
        row (dict): Queue row.
        verdict (str): Verdict.
        time (str): Time column.

    Returns:
        dict: Judgments row.
    """
    return review.judgment_row(row, verdict, time)


@pytest.fixture
def review_dir(tmp_path):
    """Gen 2, 3 and 4 audits: one event copied along gen 2 -> gen 3 -> gen 4, plus look-alikes.

    Args:
        tmp_path (Path): pytest temporary folder.

    Returns:
        Path: The review folder.
    """
    gen2 = [item("g2", 10.0), item("g2_song", 10.0, "Song"), item("g2_far", 20.0)]
    gen3 = [item("g3", 5.5, offset="5"), item("g3_alone", 40.0)]        # 5 + 5.5 = 10.5 s: within REUSE_S
    gen4 = [item("g4", 10.0)]
    write_csv(tmp_path / "audit_D2_queue.csv", AUDIT, gen2)
    write_csv(tmp_path / "audit_gen3_D2_queue.csv", AUDIT, gen3)
    write_csv(tmp_path / "audit_gen4_D2_queue.csv", AUDIT, gen4)
    write_csv(tmp_path / "audit_D2_judgments.csv", JUDGE_HEADER,
              [judgment(row, "Noise", "2026-11-25T15:41:34") for row in gen2])
    write_csv(tmp_path / "audit_gen3_D2_judgments.csv", JUDGE_HEADER,
              [judgment(gen3[0], "Noise", "copied:audit_D2@2026-11-25T15:41:34"),
               judgment(gen3[1], "Song", "2026-11-26T10:00:00")])
    write_csv(tmp_path / "audit_gen4_D2_judgments.csv", JUDGE_HEADER,
              [judgment(gen4[0], "Noise", "copied:audit_gen3_D2@copied:audit_D2@2026-11-25T15:41:34")])
    return tmp_path


def test_link_groups_follow_copies_both_ways(review_dir):
    """A copy joins its source (same file and class, nearest start), along chains; look-alikes stay out."""
    groups, _ = link_groups(review_dir)
    chain = [("audit_D2", "g2"), ("audit_gen3_D2", "g3"), ("audit_gen4_D2", "g4")]
    assert groups[("audit_gen3_D2", "g3")] == chain
    assert groups[("audit_D2", "g2")] == chain
    for alone in [("audit_D2", "g2_song"), ("audit_D2", "g2_far"), ("audit_gen3_D2", "g3_alone")]:
        assert alone not in groups
    assert [name for name, _ in linked_items(review_dir, "audit_gen4_D2", "g4")] == ["audit_D2", "audit_gen3_D2"]


def test_link_needs_a_close_source(review_dir):
    """A copy whose source event starts more than REUSE_S away is linked to nothing."""
    rows = read_csv(review_dir / "audit_gen3_D2_queue.csv")
    rows[0]["offset_s"] = "20"                                      # 25.5 s: 5.5 s from g2_far, 15.5 from g2
    write_csv(review_dir / "audit_gen3_D2_queue.csv", AUDIT, rows)
    groups, _ = link_groups(review_dir)
    assert ("audit_gen3_D2", "g3") not in groups


class FakeReviewer:
    """Stands in for the GUI: judges every item of the session as Call."""

    def __init__(self, cfg, queue, items, judged, judgments_path, classes, save=None, blind=None):
        """Keep what the GUI would get.

        Args:
            cfg (dict): Config (unused).
            queue (str): Queue kind.
            items (list[dict]): Items of the session.
            judged (dict): Verdicts so far.
            judgments_path (Path | None): Judgments CSV (None with save).
            classes (list[str]): Classes.
            save (callable): Stores a verdict.
            blind (bool): Prediction hidden.
        """
        self.items, self.save = items, save
        FakeReviewer.seen = {"queue": queue, "ids": [row["item_id"] for row in items], "blind": blind}

    def run(self):
        """Judge every item as Call."""
        for row in self.items:
            self.save(row, "Call")


def test_rejudge_passes_the_verdict_on(review_dir, monkeypatch):
    """--item on one link of a chain: one GUI item, the verdict reaches the whole chain; others untouched."""
    monkeypatch.setattr(review, "Reviewer", FakeReviewer)
    monkeypatch.setattr(review, "classes_from", lambda cfg: ["Call", "Drumming", "Song"])
    monkeypatch.chdir(review_dir)
    (review_dir / "x.wav").touch()                                   # clip_path of every item
    cfg = {"review": {"dir": str(review_dir)}, "viewer": {}}
    rejudge(cfg, review_dir, ["g3", "g2", "g2_far"])                 # g2 is linked to g3: judged with it
    assert FakeReviewer.seen == {"queue": "audit", "ids": ["g3", "g2_far"], "blind": True}
    last = {}
    for name in ("audit_D2", "audit_gen3_D2", "audit_gen4_D2"):
        for row in read_csv(review_dir / f"{name}_judgments.csv"):
            last[row["item_id"]] = row
    assert {key: last[key]["verdict"] for key in ("g2", "g3", "g4", "g2_far", "g2_song")} == \
        {"g2": "Call", "g3": "Call", "g4": "Call", "g2_far": "Call", "g2_song": "Noise"}
    assert not last["g3"]["time"].startswith("linked:")
    assert last["g2"]["time"].startswith("linked:audit_gen3_D2@") and last["g4"]["time"].startswith("linked:audit_gen3_D2@")
    assert review.judged_at(last["g2"]["time"]) == last["g3"]["time"]


def test_rejudge_refuses_links_to_blind_items(review_dir):
    """An item linked to a heldout item is never re-judged (the blind test set would change)."""
    rows = read_csv(review_dir / "audit_gen4_D2_queue.csv")
    rows[0]["split"] = "heldout"
    write_csv(review_dir / "audit_gen4_D2_queue.csv", AUDIT, rows)
    with pytest.raises(SystemExit, match="blind test items"):
        rejudge({"review": {"dir": str(review_dir)}}, review_dir, ["g2"], list_only=True)
