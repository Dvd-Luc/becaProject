"""Experiment-hygiene rules checked on the real artefacts (queues, packs, generations, test sets)."""
from collections import Counter
from pathlib import Path

import pytest
from conftest import CODE_DIR, need, read_csv
from make_review_packs import conflicts_of, read_packs, round_letters

from common.config import load

CFG = load(CODE_DIR / "config" / "project.yaml")
REVIEW_DIR = CODE_DIR / CFG["review"]["dir"]
QUEUES = sorted(REVIEW_DIR.glob("*_queue.csv"))


def split_of():
    """Train / heldout split of every survey site.

    Returns:
        dict[str, str]: site -> split.
    """
    (sites_path,) = need(Path(CFG["survey"]["dir"]) / "sites.csv")
    return {row["site"]: row["split"] for row in read_csv(sites_path)}


@pytest.mark.parametrize("queue", QUEUES, ids=[path.stem for path in QUEUES])
def test_queue_ids_unique_and_judgments_known(queue):
    """A queue's item ids are unique, and every judgment points to one of its items."""
    ids = [row["item_id"] for row in read_csv(queue)]
    assert len(ids) == len(set(ids))
    judgments = queue.with_name(queue.name.replace("_queue.csv", "_judgments.csv"))
    unknown = {row["item_id"] for row in read_csv(judgments)} - set(ids) if judgments.exists() else set()
    assert not unknown, f"{len(unknown)} judged items not in the queue, e.g. {sorted(unknown)[:2]}"


def test_queue_splits_match_sites():
    """Queue rows carry their site's split (train queues: train sites only; test queue: heldout only)."""
    splits = split_of()
    for queue in QUEUES:
        rows = read_csv(queue)
        wrong = [row["item_id"] for row in rows if row["site"] in splits and row["split"] != splits[row["site"]]]
        assert not wrong, f"{queue.name}: {len(wrong)} rows with another split than sites.csv"
        if queue.name.startswith("train"):
            assert {row["split"] for row in rows} <= {"train"}, queue.name
        if queue.name == "test_queue.csv":
            assert {row["split"] for row in rows} == {"heldout"}


def test_linked_verdicts_agree():
    """A copied verdict and its source (review.link_groups: one sound, two generations) end on the same verdict."""
    from review import link_groups
    need(REVIEW_DIR)
    groups, _ = link_groups(REVIEW_DIR)
    last = {}
    for path in sorted(REVIEW_DIR.glob("*_judgments.csv")):
        name = path.name[:-len("_judgments.csv")]
        for row in read_csv(path):
            last[(name, row["item_id"])] = row["verdict"]
    differ = sorted({tuple(group) for group in groups.values() if len({last.get(key) for key in group}) > 1})
    assert not differ, (f"{len(differ)} linked groups disagree (re-judge one with review.py --item), "
                        f"e.g. {[(key, last.get(key)) for key in differ[0]]}")


def test_test_set_not_rejudged():
    """The survey test set keeps its own blind verdicts: none written by other tools (packs, copies)."""
    (path,) = need(REVIEW_DIR / "test_judgments.csv")
    other = Counter(row["time"].split(":")[0] for row in read_csv(path) if "@" in row["time"])
    assert not other, f"test verdicts written by other tools: {dict(other)}"


def test_generation_clips_from_train_sites():
    """Every survey clip a generation trained on comes from a train site."""
    splits = split_of()
    metas = sorted((CODE_DIR / CFG["generations"]["dir"]).glob("gen_*/survey_clips/metadata.csv"))
    if not metas:
        pytest.skip("no generation survey clips here")
    for meta in metas:
        leak = Counter(row["site"] for row in read_csv(meta) if splits.get(row["site"]) != "train")
        assert not leak, f"{meta.parent.parent.name}: clips from non-train sites {dict(leak)}"


def test_xc_training_clips_avoid_xc_test_recordists(monkeypatch):
    """No XC training clip comes from a recording or recordist of the XC test sample."""
    from make_generation import check_xc_test_leak
    need(Path(CFG["xc_test"]["dir"]) / "sample.csv", Path(CFG["xc"]["clips_dir"]) / "metadata.csv")
    monkeypatch.chdir(CODE_DIR)
    assert check_xc_test_leak(CFG["xc"]["clips_dir"], CFG) > 0


def test_packs_two_series_two_conflicts():
    """Each packed item sits in `copies` packs (one per series); each pack of a round shares items with exactly 2."""
    packs = read_packs(CODE_DIR / CFG["review_packs"]["dir"])
    if not packs:
        pytest.skip("no review packs here")
    copies = int(CFG["review_packs"].get("copies", 2))
    for gen in CFG["review_packs"]["rounds"]:
        letters = round_letters(CFG, int(gen))
        series = {pack_id: rows for pack_id, rows in packs.items() if pack_id[0] in letters}
        holders = Counter(f"{row['queue']}:{row['item_id']}" for rows in series.values() for row in rows)
        assert set(holders.values()) <= {copies}, letters
        assert all(len(others) == 2 for others in conflicts_of(series).values()), letters


def test_frozen_pack_rows_hold_no_names():
    """Frozen packs and the import log hold reviewer codes (R01 ...) or nothing, never names."""
    packs_dir = CODE_DIR / CFG["review_packs"]["dir"]
    rows = [row for rows in read_packs(packs_dir).values() for row in rows]
    log_path = packs_dir / "verdicts_log.csv"
    rows += read_csv(log_path) if log_path.exists() else []
    names = {row["reviewer"] for row in rows if row.get("reviewer")}
    assert all(name[0] == "R" and name[1:].isdigit() for name in names), sorted(names)[:3]


@pytest.mark.parametrize("folder", [CFG["xc"]["clips_dir"], CFG["clips_update"]["out"]])
def test_clips_metadata_matches_files(folder):
    """Each XC clip version (v1 outputs/clips, the corrected one of update_clips.py): metadata.csv
    lists each clip file once, every listed clip exists, and class folders are known classes."""
    clips_dir = CODE_DIR / folder
    (meta,) = need(clips_dir / "metadata.csv")
    listed = Counter(row["clip"] for row in read_csv(meta))
    files = {str(path.relative_to(CODE_DIR)) for path in clips_dir.glob("*/*.wav")}
    assert not [clip for clip, n in listed.items() if n > 1], "duplicated rows"
    assert set(listed) == files, "rows without files or files without rows"
    folders = {path.name for path in clips_dir.iterdir() if path.is_dir()}
    assert folders <= set(CFG["classes"]) | {"Noise"}, f"unknown class folders: {folders}"


def test_no_xc_label_is_other():
    """No XC label says Other: a re-cut would make an Other folder, which make_generation.py turns into a class."""
    labels_dir = CODE_DIR / CFG["xc"]["labels_dir"]
    others = [path.name for path in labels_dir.glob("*.txt")
              if any(line.split("\t")[2:3] == ["Other"] for line in path.read_text(encoding="utf-8").splitlines())]
    assert not others, f"relabel as Noise (import_verdicts convention): {others[:3]}"
