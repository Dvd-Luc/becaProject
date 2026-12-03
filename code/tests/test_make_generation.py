"""make_generation.py (dry runs in a sandbox): heldout verdicts never train, conflicts dropped, --as-of."""
import pytest
import yaml
from conftest import make_wav, run_script, write_csv
from review import judged_at

QUEUE = ["item_id", "kind", "clip_id", "site", "split", "period", "clip_path", "start_s", "end_s",
         "predicted", "max_conf", "stratum", "offset_s"]
JUDGE = ["item_id", "clip_id", "start_s", "end_s", "kind", "predicted", "max_conf", "verdict", "time"]


def item(item_id, kind, clip_id, split, clip_path, start, end, predicted="Song", offset=""):
    """A queue row.

    Args:
        item_id (str): Item id.
        kind (str): event / background / audit.
        clip_id (str): Clip (or file) id.
        split (str): train / heldout.
        clip_path (Path): Audio of the item.
        start (float): Start, seconds (snippet-relative for audit items).
        end (float): End, seconds.
        predicted (str): Predicted class.
        offset (float | str): Snippet start in the file (audit items).

    Returns:
        dict: Queue row.
    """
    return {"item_id": item_id, "kind": kind, "clip_id": clip_id, "site": f"site_{split}", "split": split,
            "period": "1", "clip_path": str(clip_path), "start_s": start, "end_s": end, "predicted": predicted,
            "max_conf": "0.8", "stratum": "", "offset_s": offset}


def verdict(row, value, time="2026-11-20T10:00:00"):
    """A judgment row for a queue row.

    Args:
        row (dict): Queue row.
        value (str): Verdict.
        time (str): Time column.

    Returns:
        dict: Judgment row.
    """
    return {**{key: row[key] for key in JUDGE if key in row}, "verdict": value, "time": time}


@pytest.fixture
def generation_sandbox(sandbox_cfg, tmp_path):
    """Sandbox with a train queue, a gen 2 audit queue (train + heldout) and XC clips.

    Args:
        sandbox_cfg (tuple): Config and its path.
        tmp_path (Path): Temporary folder.

    Returns:
        tuple[Path, Path]: (config path, XC clips folder).
    """
    cfg, cfg_path = sandbox_cfg
    review_dir = tmp_path / "review"
    cfg["review"]["dir"] = str(review_dir)
    cfg["generations"]["audits"] = {2: str(tmp_path / "gen2_raw")}
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    clip = make_wav(tmp_path / "clips" / "c1.wav", 20)
    snippet = make_wav(tmp_path / "snippets" / "s1.wav", 20)
    train = [item("t1", "event", "c1", "train", clip, 3.0, 6.0),
             item("t2", "background", "c1", "train", clip, 12.0, 15.0, predicted="")]
    audit = [item("a1", "audit", "f1", "train", snippet, 10.0, 13.0, offset=100.0),   # file window 110 s
             item("a2", "audit", "f2", "heldout", snippet, 10.0, 13.0, offset=0.0),
             item("a3", "audit", "c1", "train", snippet, 1.0, 4.0, predicted="Song", offset=2.0)]  # = t1's window
    write_csv(review_dir / "train_queue.csv", QUEUE, train)
    write_csv(review_dir / "train_judgments.csv", JUDGE, [verdict(train[0], "Song"), verdict(train[1], "Noise")])
    write_csv(review_dir / "audit_D9_queue.csv", QUEUE, audit)
    write_csv(review_dir / "audit_D9_judgments.csv", JUDGE, [
        verdict(audit[0], "Drumming"), verdict(audit[1], "Noise"), verdict(audit[2], "Noise"),
        verdict(audit[0], "Song", time="pack:R01+R02@2026-12-03T12:00:00")])      # later consensus
    xc_dir = tmp_path / "xc_clips"
    for cls in ("Song", "Noise"):
        make_wav(xc_dir / cls / f"xc_{cls}.wav", 3)
    write_csv(xc_dir / "metadata.csv", ["recording"], [["XC1.mp3"]])
    return cfg_path, xc_dir


def dry_run(cfg_path, xc_dir, *extra):
    """Output of a gen 3 dry run.

    Args:
        cfg_path (Path): Sandbox config.
        xc_dir (Path): XC clips folder.
        *extra (str): More options.

    Returns:
        str: Printed output.
    """
    return run_script("src/survey/make_generation.py", "--gen", "3", "--dry-run", "--config", cfg_path,
                      "--base-clips", xc_dir, *extra).stdout


def test_heldout_left_out_and_conflict_dropped(generation_sandbox):
    """Heldout audit verdicts are counted and left out; a window judged as two classes is dropped."""
    out = dry_run(*generation_sandbox)
    assert "heldout-site verdicts left out (never trained on): 1 (audit_D9 1)" in out
    assert "warning: 1 windows judged as different classes" in out
    assert "4 judged items (0 unsure), 2 survey windows" in out          # t1 + a3 conflict: both dropped


def test_as_of_uses_earlier_verdicts(generation_sandbox):
    """--as-of before the pack consensus reads a1 as Drumming; without it the later Song wins."""
    assert "Drumming        0       1" in dry_run(*generation_sandbox, "--as-of", "2026-11-30")
    assert "Drumming" not in dry_run(*generation_sandbox).split("survey windows by kind")[0].split("XC  survey")[1]


def test_heldout_site_in_train_queue_refused(generation_sandbox, tmp_path):
    """A train queue holding a heldout site stops the run."""
    cfg_path, xc_dir = generation_sandbox
    path = tmp_path / "review" / "train_queue.csv"
    path.write_text(path.read_text(encoding="utf-8").replace(",site_train,train,", ",site_heldout,heldout,", 1),
                    encoding="utf-8")
    done = run_script("src/survey/make_generation.py", "--gen", "3", "--dry-run", "--config", cfg_path,
                      "--base-clips", xc_dir, check=False)
    assert done.returncode != 0 and "non-train sites, refusing" in done.stderr


def test_judged_at_formats():
    """judged_at reads plain ISO times and the <origin>@<time> forms."""
    assert judged_at("2026-11-20T10:00:00") == "2026-11-20T10:00:00"
    assert judged_at("pack:R01+R02@2026-12-03T12:00:00") == "2026-12-03T12:00:00"
    assert judged_at("copied:audit_D4@2026-11-23T11:56:05") == "2026-11-23T11:56:05" and judged_at("") == ""
