"""Training data: recordist-grouped folds and 3 s window rules (make_folds, make_training_clips)."""
import random
from collections import Counter

from conftest import run_script, write_csv
from make_folds import assign_groups
from make_training_clips import (
    WIN,
    has_conflict,
    long_windows,
    noise_windows,
    overlap,
    short_window,
)


def groups_example():
    """Recordists with clips per class, unequal sizes.

    Returns:
        dict[str, Counter]: Recordist -> clips per class.
    """
    rng = random.Random(3)
    return {f"rec{i:02d}": Counter({"Song": rng.randint(0, 30), "Drumming": rng.randint(0, 20),
                                    "Call": rng.randint(1, 10)}) for i in range(23)}


def test_folds_seeded_and_complete():
    """Same seed, same folds; every recordist gets one fold and no fold is empty."""
    groups = groups_example()
    first = assign_groups(groups, 5, random.Random(1))
    assert first == assign_groups(groups, 5, random.Random(1))
    assert set(first) == set(groups) and set(first.values()) == set(range(5))


def test_folds_balanced():
    """Each fold holds 10-30 % of each class (ideal 20 %) on a realistic spread."""
    groups = groups_example()
    fold_of = assign_groups(groups, 5, random.Random(1))
    for cls in ("Song", "Drumming", "Call"):
        total = sum(counts[cls] for counts in groups.values())
        for fold in range(5):
            share = sum(groups[rec][cls] for rec in groups if fold_of[rec] == fold) / total
            assert 0.10 <= share <= 0.30, (cls, fold, share)


def test_overlap():
    """Interval overlap in seconds, 0 when disjoint."""
    assert overlap(0, 3, 2, 5) == 1 and overlap(0, 3, 3, 5) == 0 and overlap(1, 2, 0, 10) == 1


def test_conflict_with_other_class_only():
    """A window touching another class beyond the tolerance is rejected; the same class is fine."""
    labels = [(1.0, 2.0, "Song"), (3.5, 4.0, "Drumming"), (2.5, 2.8, "Song")]
    assert has_conflict(1.0, 0, labels, tol=0.1)              # 1-4 s holds 0.5 s of Drumming
    assert not has_conflict(0.0, 0, labels, tol=0.1)          # 0-3 s: only Song


def test_short_window_holds_the_call():
    """A call shorter than 3 s lies wholly inside its window, which lies inside the recording."""
    labels = [(0.4, 1.4, "Call"), (8.0, 9.0, "Call")]
    for seed in range(50):
        for idx in range(2):
            (start,) = short_window(idx, labels, 9.5, random.Random(seed), tol=0.1)
            assert 0 <= start <= 9.5 - WIN and start <= labels[idx][0] and start + WIN >= labels[idx][1]


def test_long_windows_cover_call():
    """Windows of a long call each overlap it by >= tau, stay in the recording and differ."""
    labels = [(2.0, 14.0, "Song")]
    for seed in range(30):
        starts = long_windows(0, labels, 20.0, random.Random(seed), tau=1.0, max_overlap=1.0, tol=0.1)
        assert starts and len(set(starts)) == len(starts)
        assert all(0 <= s <= 20.0 - WIN and overlap(s, s + WIN, 2.0, 14.0) >= 1.0 for s in starts)


def test_noise_windows_avoid_labels():
    """Noise windows keep the margin from every label and do not overlap each other."""
    labels = [(5.0, 6.0, "Song"), (20.0, 22.0, "Call")]
    starts = noise_windows(labels, 40.0, 5, random.Random(4), margin=1.0)
    assert 0 < len(starts) <= 5
    for s in starts:
        assert all(overlap(s, s + WIN, a - 1.0, b + 1.0) == 0 for a, b, _ in labels)
    assert all(abs(a - b) >= WIN for i, a in enumerate(starts) for b in starts[i + 1:])
    assert noise_windows(labels, 2.0, 5, random.Random(4), margin=1.0) == []      # shorter than 3 s


def folds_setup(tmp_path):
    """45 clips from 12 recordists (one has two recordings), with their metadata files.

    Args:
        tmp_path (Path): Temporary folder.

    Returns:
        tuple[Path, Path, dict]: (clips metadata, XC metadata, clip name -> recordist).
    """
    recordist_of, clip_rows, xc_rows = {}, [], []
    for i in range(13):
        recording, recordist = f"XC{i}", f"rec{min(i, 11)}"            # XC11 and XC12: same recordist
        xc_rows.append([f"{recording}.mp3", recordist])
        for k in range(3 + i % 2):
            path = tmp_path / "clips" / f"{recording}_{k}.wav"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"x")
            clip_rows.append([f"{recording}.mp3", ["Song", "Call", "Drumming"][(i + k) % 3], str(path)])
            recordist_of[path.name] = recordist
    clips_csv = write_csv(tmp_path / "clips.csv", ["recording", "label", "clip"], clip_rows)
    xc_csv = write_csv(tmp_path / "xc.csv", ["file-name", "rec"], xc_rows)
    return clips_csv, xc_csv, recordist_of


def recordists_in(folder, recordist_of):
    """Recordists of the clips under a folder.

    Args:
        folder (Path): fold_K/train or fold_K/val.
        recordist_of (dict): Clip name -> recordist.

    Returns:
        set[str]: Recordists.
    """
    return {recordist_of[path.name] for path in folder.glob("*/*.wav")}


def test_make_folds_never_splits_a_recordist(tmp_path):
    """make_folds.py: no recordist is in both train and val of a fold; each is in val exactly once."""
    clips_csv, xc_csv, recordist_of = folds_setup(tmp_path)
    run_script("src/training/make_folds.py", "--clips-csv", clips_csv, "--xc-csv", xc_csv,
               "--out-dir", tmp_path / "folds", "--folds", "4", "--mode", "copy")
    val_counts = Counter()
    for fold in range(4):
        val = recordists_in(tmp_path / "folds" / f"fold_{fold}" / "val", recordist_of)
        train = recordists_in(tmp_path / "folds" / f"fold_{fold}" / "train", recordist_of)
        assert not val & train, (fold, val & train)
        val_counts.update(val)
    assert set(val_counts.values()) == {1} and len(val_counts) == 12


def test_make_folds_subsets_nested(tmp_path):
    """--train-fraction subsets of one subset seed are nested (25 % within 50 %), validation unchanged."""
    clips_csv, xc_csv, recordist_of = folds_setup(tmp_path)
    parts = {}
    for fraction in ("0.25", "0.5"):
        out = tmp_path / f"f{fraction}"
        run_script("src/training/make_folds.py", "--clips-csv", clips_csv, "--xc-csv", xc_csv, "--out-dir", out,
                   "--folds", "4", "--mode", "copy", "--train-fraction", fraction, "--subset-seed", "3")
        parts[fraction] = [(recordists_in(out / f"fold_{k}" / "train", recordist_of),
                            recordists_in(out / f"fold_{k}" / "val", recordist_of)) for k in range(4)]
    for (small_train, small_val), (large_train, large_val) in zip(parts["0.25"], parts["0.5"], strict=True):
        assert small_train <= large_train and small_val == large_val


def test_make_training_clips_lists_each_clip_once(tmp_path):
    """A window drawn again (short recording, call at its edge, --runs 3) gives one file and one row."""
    from conftest import make_wav, read_csv
    make_wav(tmp_path / "audio" / "rec.wav", 4.345)
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "rec.txt").write_text("2.399\t3.780\tCall\n", encoding="utf-8")
    out = run_script("src/training/make_training_clips.py", "--audio-dir", tmp_path / "audio", "--labels-dir",
                     tmp_path / "labels", "--out-dir", tmp_path / "clips", "--runs", "3", "--noise-per-file", "0").stdout
    rows = read_csv(tmp_path / "clips" / "metadata.csv")
    files = list((tmp_path / "clips").glob("*/*.wav"))
    assert len(rows) == len(files) == 1 and "2 windows drawn twice" in out
