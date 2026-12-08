"""update_clips.py in a sandbox: kept clips hard-linked, removals with their reason, new boxes cut, v1 untouched."""
import os
import sys

import numpy as np
import pytest
import soundfile as sf
import update_clips
import yaml
from conftest import read_csv, write_csv
from make_generation import base_clips_of
from make_training_clips import WIN, has_conflict
from update_clips import generations_using, logged_boxes, plan_update

RATE = 8000
SETTINGS = {"base": "clips", "out": "clips_v2", "changes": ["changes.csv", "corrections.csv"],
            "seed": 5, "runs": 2, "tau": 1.0, "max_overlap": 1.0, "foreign_tol": 0.1, "noise_margin": 0.5}
META = ["recording", "label", "win_start", "win_end", "call_start", "call_end", "kind", "clip"]


def write_labels(path, boxes):
    """An Audacity label file.

    Args:
        path (Path): Label file.
        boxes (list[tuple[float, float, str]]): (start, end, label).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{start:.6f}\t{end:.6f}\t{label}\n" for start, end, label in boxes), encoding="utf-8")


def base_clip(root, recording, label, win_start, box=None, kind="short"):
    """Write one 3 s base clip and return its metadata row.

    Args:
        root (Path): Sandbox folder.
        recording (str): Recording file name.
        label (str): Class.
        win_start (float): Window start, seconds.
        box (tuple[float, float] | None): Source box (None for a Noise window).
        kind (str): "short", "long" or "noise".

    Returns:
        dict: The metadata.csv row.
    """
    path = root / "clips" / label / f"{recording.rsplit('.', 1)[0]}_{win_start:07.2f}s.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(int(WIN * RATE)), RATE)
    return {"recording": recording, "label": label, "win_start": f"{win_start:.3f}",
            "win_end": f"{win_start + WIN:.3f}", "call_start": f"{box[0]:.3f}" if box else "",
            "call_end": f"{box[1]:.3f}" if box else "", "kind": kind, "clip": f"clips/{label}/{path.name}"}


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Three 20 s recordings, a v1 cut from older labels, and the change logs since.

    a: Drumming 2-3 gets a Song box at 3.2-4.0 inside its clip; Song 8-9 is widened to
       8-9.5; Drumming 14-15 is deleted; Call 11-11.5 is unchanged; a new Drumming box
       17-18 lies on the Noise window 16-19.
    b: not in the logs (its label file changed anyway: ignored).
    c: the team relabelled Song 5-6 as Drumming (corrections.csv).

    Args:
        tmp_path (Path): pytest temporary folder.
        monkeypatch (pytest.MonkeyPatch): To run from the sandbox.

    Returns:
        Path: The sandbox folder.
    """
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    for stem in ("a", "b", "c"):
        (tmp_path / "audio").mkdir(exist_ok=True)
        sf.write(tmp_path / "audio" / f"{stem}.wav", rng.normal(0, 0.1, 20 * RATE), RATE)
    write_labels(tmp_path / "labels" / "a.txt", [(2, 3, "Drumming"), (3.2, 4.0, "Song"), (8, 9.5, "Song"),
                                                 (11, 11.5, "Call"), (17, 18, "Drumming")])
    write_labels(tmp_path / "labels" / "b.txt", [(5, 6, "Song"), (5.5, 6, "Drumming")])
    write_labels(tmp_path / "labels" / "c.txt", [(5, 6, "Drumming")])
    rows = [base_clip(tmp_path, "a.wav", "Drumming", 1.5, (2, 3)),
            base_clip(tmp_path, "a.wav", "Song", 7.0, (8, 9)),
            base_clip(tmp_path, "a.wav", "Call", 10.0, (11, 11.5)),
            base_clip(tmp_path, "a.wav", "Drumming", 13.5, (14, 15)),
            base_clip(tmp_path, "a.wav", "Noise", 16.0, kind="noise"),
            base_clip(tmp_path, "b.wav", "Song", 4.0, (5, 6)),
            base_clip(tmp_path, "c.wav", "Song", 4.5, (5, 6))]
    write_csv(tmp_path / "clips" / "metadata.csv", META, rows)
    write_csv(tmp_path / "changes.csv", ["file", "recordist", "action", "label", "start", "end"],
              [{"file": "a.wav", "recordist": "Ann", "action": action, "label": label, "start": start, "end": end}
               for action, label, start, end in (("added", "Song", "3.200", "4.000"), ("removed", "Song", "8.000", "9.000"),
                                                 ("added", "Song", "8.000", "9.500"),
                                                 ("removed", "Drumming", "14.000", "15.000"),
                                                 ("added", "Drumming", "17.000", "18.000"))])
    write_csv(tmp_path / "corrections.csv", ["file", "line", "start", "end", "old", "new"],
              [{"file": "c.txt", "line": 1, "start": "5.000000", "end": "6.000000", "old": "Song", "new": "Drumming"}])
    config = {"annotator": {"labels_dir": "labels", "audio_dir": "audio"}, "generations": {"dir": "gens"},
              "clips_update": SETTINGS}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return tmp_path


def plan_of(root):
    """plan_update() on the sandbox.

    Args:
        root (Path): Sandbox folder.

    Returns:
        dict: The plan.
    """
    logged, _ = logged_boxes(SETTINGS["changes"])
    return plan_update(read_csv(root / "clips" / "metadata.csv"), logged, root / "labels", root / "audio", SETTINGS)


def test_plan_reasons(sandbox):
    """Each v1 clip of a logged recording is kept or removed for the right reason; b is left as it is."""
    plan = plan_of(sandbox)
    removed = {(row["recording"], row["label"], row["win_start"]): reason for row, reason in plan["removed"]}
    assert removed == {("a.wav", "Drumming", "1.500"): "new foreign overlap",
                       ("a.wav", "Song", "7.000"): "box changed",
                       ("a.wav", "Drumming", "13.500"): "box deleted",
                       ("a.wav", "Noise", "16.000"): "noise under a label",
                       ("c.wav", "Song", "4.500"): "box relabelled"}
    assert {(row["recording"], row["label"]) for row in plan["kept"]} == {("a.wav", "Call"), ("b.wav", "Song")}
    assert sorted(plan["updated"]) == ["a", "c"]


def test_plan_cuts_new_boxes_only(sandbox):
    """New, widened, relabelled and re-cut boxes get windows that hold the box and no other class; seeded."""
    plan = plan_of(sandbox)
    added = {(row["recording"], row["label"], row["call_start"]) for row in plan["added"]}
    assert {("a.wav", "Song", "8.000"), ("a.wav", "Drumming", "17.000"), ("c.wav", "Drumming", "5.000")} <= added
    assert not any(row["label"] == "Call" or row["recording"] == "b.wav" for row in plan["added"])
    for row in plan["added"]:
        labels = [(2, 3, "Drumming"), (3.2, 4.0, "Song"), (8, 9.5, "Song"), (11, 11.5, "Call"), (17, 18, "Drumming")]
        if row["recording"] == "a.wav":
            idx = next(i for i, box in enumerate(labels) if box[2] == row["label"] and abs(box[0] - float(row["call_start"])) < 1e-3)
            assert not has_conflict(float(row["win_start"]), idx, labels, SETTINGS["foreign_tol"])
        assert float(row["win_start"]) <= float(row["call_start"]) and float(row["win_end"]) >= float(row["call_end"])
    assert [row["win_start"] for row in plan_of(sandbox)["added"]] == [row["win_start"] for row in plan["added"]]


def run_main(monkeypatch, *flags):
    """update_clips.main() with the sandbox config.

    Args:
        monkeypatch (pytest.MonkeyPatch): To set sys.argv.
        *flags (str): Extra options, e.g. "--force".
    """
    monkeypatch.setattr(sys, "argv", ["update_clips.py", "--config", "config.yaml", *flags])
    update_clips.main()


def test_build_links_v1_and_never_changes_it(sandbox, monkeypatch, capsys):
    """The new version hard-links kept clips, writes the new ones and its logs; v1 is unchanged;
    a second run needs --force; a version a generation used is frozen."""
    v1_meta = (sandbox / "clips" / "metadata.csv").read_text(encoding="utf-8")
    v1_files = sorted(path.name for path in (sandbox / "clips").rglob("*.wav"))
    run_main(monkeypatch, "--dry-run")
    assert not (sandbox / "clips_v2").exists()
    run_main(monkeypatch)
    meta = read_csv(sandbox / "clips_v2" / "metadata.csv")
    assert all((sandbox / row["clip"]).exists() for row in meta)
    kept_call = next(row for row in meta if row["label"] == "Call")
    assert os.path.samefile(sandbox / kept_call["clip"], sandbox / "clips" / "Call" / "a_0010.00s.wav")
    changes = read_csv(sandbox / "clips_v2" / "changes.csv")
    assert {row["action"] for row in changes} == {"removed", "added"} and len(meta) == 2 + sum(
        row["action"] == "added" for row in changes)
    assert (sandbox / "clips" / "metadata.csv").read_text(encoding="utf-8") == v1_meta
    assert sorted(path.name for path in (sandbox / "clips").rglob("*.wav")) == v1_files
    with pytest.raises(SystemExit, match="--force"):
        run_main(monkeypatch)
    run_main(monkeypatch, "--force")
    write_csv(sandbox / "gens" / "gen_4" / "info.csv", ["key", "value"], [{"key": "base_clips", "value": "clips_v2"}])
    assert generations_using(sandbox / "gens", "clips_v2") == ["gen_4"]
    with pytest.raises(SystemExit, match="frozen"):
        run_main(monkeypatch, "--force")
    capsys.readouterr()


def test_generation_base_clips(tmp_path):
    """An existing generation keeps its recorded XC clips; a new one takes the config; --base-clips wins."""
    write_csv(tmp_path / "gen_3" / "info.csv", ["key", "value"], [{"key": "base_clips", "value": "outputs/clips"}])
    gen_cfg = {"base_clips": "outputs/clips_v2"}
    assert base_clips_of(tmp_path, 3, gen_cfg)[0] == "outputs/clips"
    assert base_clips_of(tmp_path, 4, gen_cfg)[0] == "outputs/clips_v2"
    assert base_clips_of(tmp_path, 3, gen_cfg, "other")[0] == "other"
