"""mixture_pass.py and annotator.py --only in a sandbox: list order, freeze, change log, shares."""
import pytest
from annotator import Config, done_log_path, only_files
from conftest import read_csv, write_csv
from mixture_pass import candidates, covered_seconds, run_list, run_report


def write_labels(path, rows):
    """An Audacity label file.

    Args:
        path (Path): Label file.
        rows (list[tuple[float, float, str]]): (start, end, label).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{start:.6f}\t{end:.6f}\t{label}\n" for start, end, label in rows), encoding="utf-8")


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Three training recordings (drum + song, drum only, song only) and one with Call only.

    Args:
        tmp_path (Path): pytest temporary folder.
        monkeypatch (pytest.MonkeyPatch): To run from the sandbox.

    Returns:
        dict: The project config of the sandbox.
    """
    monkeypatch.chdir(tmp_path)
    write_csv(tmp_path / "meta.csv", ["file-name", "rec"],
              [{"file-name": f"{stem}.mp3", "rec": rec} for stem, rec in
               (("a", "Ann"), ("b", "Bob"), ("c", "Ann"), ("d", "Dan"))])
    write_labels(tmp_path / "labels" / "a.txt", [(0, 2, "Drumming"), (5, 7, "Drumming"), (5, 9, "Song")])
    write_labels(tmp_path / "labels" / "b.txt", [(1, 3, "Drumming")])
    write_labels(tmp_path / "labels" / "c.txt", [(2, 6, "Song")])
    write_labels(tmp_path / "labels" / "d.txt", [(0, 1, "Call")])
    return {"annotator": {"labels_dir": "labels", "metadata_csv": "meta.csv", "file_col": "file-name",
                          "audio_dir": "audio"},
            "xc": {"rec_col": "rec"},
            "mixtures": {"seed": 3, "pass_dir": "pass", "results_dir": "results", "v2_gate": 0.10, "boot": 50}}


def test_list_order_and_freeze(sandbox, tmp_path):
    """Drumming recordings first, then Song only; Call-only recordings left out; labels copied; reused once frozen."""
    rows = candidates(sandbox)
    assert [row["group"] for row in rows] == ["drumming", "drumming", "song_only"]
    assert {row["stem"] for row in rows[:2]} == {"a", "b"} and rows[2]["stem"] == "c"
    assert [row["stem"] for row in candidates(sandbox)] == [row["stem"] for row in rows]   # seeded
    run_list(sandbox, dry_run=False, force=False)
    assert sorted(path.name for path in (tmp_path / "pass" / "before").iterdir()) == ["a.txt", "b.txt", "c.txt"]
    write_labels(tmp_path / "labels" / "b.txt", [(1, 3, "Drumming"), (1, 2, "Song")])
    run_list(sandbox, dry_run=False, force=False)                     # frozen: before/ keeps the old b.txt
    assert "Song" not in (tmp_path / "pass" / "before" / "b.txt").read_text(encoding="utf-8")
    write_csv(done_log_path(tmp_path / "pass" / "list.csv"), ["file", "time"], [{"file": "b.mp3", "time": "t"}])
    with pytest.raises(SystemExit, match="pass has started"):
        run_list(sandbox, dry_run=False, force=True)


def test_report_counts_saved_recordings_only(sandbox, tmp_path):
    """A Song box added over one of a's Drumming boxes: 1 of 3 Drumming boxes gained Song (b is saved
    unchanged); c's change is ignored while c is not saved."""
    run_list(sandbox, dry_run=False, force=False)
    write_labels(tmp_path / "labels" / "a.txt", [(0, 2, "Drumming"), (1, 3, "Song"), (5, 7, "Drumming"), (5, 9, "Song")])
    write_labels(tmp_path / "labels" / "c.txt", [(2, 6, "Song"), (3, 4, "Drumming")])
    write_csv(done_log_path(tmp_path / "pass" / "list.csv"), ["file", "time"],
              [{"file": "a.mp3", "time": "t"}, {"file": "b.mp3", "time": "t"}])
    run_report(sandbox, dry_run=False)
    results = {row["boxes"]: row for row in read_csv(tmp_path / "results" / "label_pass.csv")}
    drum = results["Drumming"]
    assert (drum["n_boxes"], drum["n_gained"], drum["seconds"], drum["seconds_gained"]) == ("3", "1", "6.0", "1.0")
    assert float(drum["share"]) == pytest.approx(1 / 3, abs=1e-3)          # written with 3 decimals
    assert results["Song"]["n_boxes"] == "1" and results["Song"]["n_gained"] == "0"   # a's old Song box
    changes = read_csv(tmp_path / "pass" / "changes.csv")
    assert [(row["file"], row["action"], row["label"], row["start"]) for row in changes] == \
        [("a.mp3", "added", "Song", "1.000")]


def test_covered_seconds_counts_overlaps_once():
    """Two new boxes overlapping each other inside a box cover their union only."""
    assert covered_seconds(0, 10, [(2, 5, "Song"), (4, 6, "Song"), (9, 12, "Song")]) == pytest.approx(5.0)
    assert covered_seconds(0, 1, [(2, 3, "Song")]) == 0


def test_only_files_order_and_resume(tmp_path):
    """--only keeps the list order, skips recordings saved in the pass, and refuses a missing recording."""
    (tmp_path / "audio").mkdir()
    for name in ("x.mp3", "y.mp3", "z.mp3"):
        (tmp_path / "audio" / name).touch()
    cfg = Config(audio_dir=str(tmp_path / "audio"), labels_dir=str(tmp_path / "labels"), categories=["Drumming"])
    only = tmp_path / "list.csv"
    write_csv(only, ["file"], [{"file": "z.mp3"}, {"file": "x.mp3"}, {"file": "y.mp3"}])
    assert [path.name for path in only_files(cfg, only)] == ["z.mp3", "x.mp3", "y.mp3"]
    write_csv(done_log_path(only), ["file", "time"], [{"file": "x.mp3", "time": "t"}])
    assert [path.name for path in only_files(cfg, only)] == ["z.mp3", "y.mp3"]
    assert len(only_files(cfg, only, include_done=True)) == 3
    write_csv(only, ["file"], [{"file": "missing.mp3"}])
    with pytest.raises(SystemExit, match="not in"):
        only_files(cfg, only)
