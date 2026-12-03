"""import_verdicts.py in a sandbox: consensus, dispute, water rail, same reviewer, XC relabel, arbitration."""
import pytest
import yaml
from conftest import make_sandbox_cfg, read_csv, run_script, write_csv
from make_review_packs import ARB_HEADER, PACK_HEADER

QUEUE = ["item_id", "kind", "clip_id", "site", "split", "period", "clip_path", "start_s", "end_s",
         "predicted", "max_conf", "stratum"]
EXPORT = ["pack_id", "pack_item", "verdict", "reviewer", "time"]
NAMES = ("Chloé Dupont", "Bob Martin", "Luc")


def queue_row(item_id, clip_id):
    """An audit queue row.

    Args:
        item_id (str): Item id.
        clip_id (str): File id.

    Returns:
        dict: Queue row.
    """
    return {"item_id": item_id, "kind": "audit", "clip_id": clip_id, "site": "S1", "split": "train", "period": "1",
            "clip_path": "x.wav", "start_s": "10.0", "end_s": "13.0", "predicted": "Song", "max_conf": "0.8",
            "stratum": "Song|S1|0.7-0.9"}


def pack_row(pack_id, number, item_id, queue, source="audit", previous="Noise", linked=""):
    """A frozen pack row.

    Args:
        pack_id (str): Pack.
        number (int): Item number in the pack.
        item_id (str): Item id.
        queue (str): Queue name ("xc" for XC items).
        source (str): audit / xc.
        previous (str): Your earlier verdict (XC: the label text).
        linked (str): "queue:item_id" of a linked event.

    Returns:
        dict: Row keyed by PACK_HEADER.
    """
    return {"pack_id": pack_id, "reviewer": "", "pack_item": f"{number:03d}", "source": source, "item_id": item_id,
            "queue": queue, "previous": previous, "linked": linked, "audio": "x.wav", "cut_start": "0",
            "cut_len": "", "start_s": "10", "end_s": "13"}


ITEMS = [("i1", "audit_gen3_D9", "audit", "Noise", "audit_D9:g1"), ("i2", "audit_gen3_D9", "audit", "Song", ""),
         ("i3", "audit_gen3_D9", "audit", "Song", ""), ("i4", "audit_gen3_D9", "audit", "Song", ""),
         ("xc:XCrec:2", "xc", "xc", "Song", "")]
ANSWERS = {  # item -> (A01 answer, B01 answer, B01 signer)
    "i1": ("Song", "Song", NAMES[1]), "i2": ("Drumming", "Noise", NAMES[1]), "i3": ("WaterRail", "Noise", NAMES[1]),
    "i4": ("Song", "Song", " CHLOE DUPONT"), "xc:XCrec:2": ("Drumming", "Drumming", NAMES[1])}


def build_sandbox(tmp_path):
    """Queues, two packs A01 / B01 holding the same 5 items, an XC label file and the two exports.

    Args:
        tmp_path (Path): Temporary folder.

    Returns:
        dict: Paths (cfg, review, packs, labels, exports).
    """
    cfg, cfg_path = make_sandbox_cfg(tmp_path)
    paths = {"cfg": cfg_path, "review": tmp_path / "review", "packs": tmp_path / "packs", "labels": tmp_path / "labels"}
    cfg["review"]["dir"], cfg["review_packs"]["dir"] = str(paths["review"]), str(paths["packs"])
    cfg["xc"]["labels_dir"], cfg["review_packs"]["boot"] = str(paths["labels"]), 50
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    write_csv(paths["review"] / "audit_gen3_D9_queue.csv", QUEUE, [queue_row(i, "f1") for i in ("i1", "i2", "i3", "i4")])
    write_csv(paths["review"] / "audit_D9_queue.csv", QUEUE, [queue_row("g1", "f1")])
    paths["labels"].mkdir()
    (paths["labels"] / "XCrec.txt").write_text("0\t1\tSong\n\\\t100\t900\n2.5\t3,5\tSong\n", encoding="utf-8")
    for pack_id in ("A01", "B01"):
        write_csv(paths["packs"] / f"{pack_id}.csv", PACK_HEADER,
                  [pack_row(pack_id, k + 1, item_id, queue, source, previous, linked)
                   for k, (item_id, queue, source, previous, linked) in enumerate(ITEMS)])
    exports = []
    for pack_id, column in (("A01", 0), ("B01", 1)):
        rows = [[pack_id, f"{k + 1:03d}", ANSWERS[item_id][column],
                 NAMES[0] if column == 0 else ANSWERS[item_id][2], f"2026-12-05T2{column}:0{k}:00"]
                for k, (item_id, *_) in enumerate(ITEMS)]
        exports.append(write_csv(tmp_path / "received" / f"verdicts_{pack_id}.csv", EXPORT, rows))
    paths["exports"] = exports
    return paths


@pytest.fixture
def packs_sandbox(tmp_path):
    """A fresh sandbox, nothing imported yet.

    Args:
        tmp_path (Path): Temporary folder.

    Returns:
        dict: Sandbox paths.
    """
    return build_sandbox(tmp_path)


@pytest.fixture(scope="module")
def imported(tmp_path_factory):
    """A sandbox after importing both exports once (shared by the read-only tests).

    Args:
        tmp_path_factory (pytest.TempPathFactory): Module-level temporary folders.

    Returns:
        dict: Sandbox paths.
    """
    paths = build_sandbox(tmp_path_factory.mktemp("imported"))
    import_files(paths, *paths["exports"])
    return paths


def last_verdicts(path):
    """Last (verdict, time) per item of a judgments file.

    Args:
        path (Path): Judgments CSV.

    Returns:
        dict[str, tuple[str, str]]: item_id -> (verdict, time).
    """
    return {row["item_id"]: (row["verdict"], row["time"]) for row in read_csv(path)} if path.exists() else {}


def import_files(paths, *files):
    """Run import_verdicts.py on export files.

    Args:
        paths (dict): Sandbox paths.
        *files (Path): Export files.

    Returns:
        str: Printed output.
    """
    return run_script("src/survey/import_verdicts.py", *files, "--config", paths["cfg"]).stdout


def test_consensus_dispute_rail_same_reviewer(imported):
    """Agreed answers are stored (also on the linked event), disputes become Unsure, water rail = Noise,
    the same person twice is not counted."""
    gen3 = last_verdicts(imported["review"] / "audit_gen3_D9_judgments.csv")
    assert {item: verdict for item, (verdict, _) in gen3.items()} == {"i1": "Song", "i2": "Unsure", "i3": "Noise"}
    assert gen3["i1"][1] == "pack:R01+R02@2026-12-05T21:00:00" and gen3["i2"][1].startswith("disputed:R01+R02@")
    assert last_verdicts(imported["review"] / "audit_D9_judgments.csv")["g1"][0] == "Song"
    statuses = {(row["pack_id"], row["item_id"]): row["status"]
                for row in read_csv(imported["packs"] / "verdicts_log.csv")}
    assert statuses[("B01", "i4")] == "same reviewer" and statuses[("A01", "i4")] == "waiting"
    assert {row["verdict"] for row in read_csv(imported["packs"] / "verdicts_log.csv")} >= {"WaterRail"}


def test_xc_label_rewritten_and_logged(imported):
    """An agreed XC answer different from the label rewrites that line (0-based index) and logs it."""
    lines = (imported["labels"] / "XCrec.txt").read_text(encoding="utf-8").splitlines()
    assert lines[2] == "2.5\t3,5\tDrumming" and lines[0] == "0\t1\tSong"
    (correction,) = read_csv(imported["labels"] / "corrections.csv")
    assert (correction["line"], correction["old"], correction["new"]) == ("2", "Song", "Drumming")


def test_names_stay_local(imported):
    """Reviewer names appear only in reviewers.csv; every other written file holds codes."""
    assert [row["code"] for row in read_csv(imported["packs"] / "reviewers.csv")] == ["R01", "R02"]
    written = [path for folder in (imported["packs"], imported["review"], imported["labels"])
               for path in folder.glob("*.csv") if path.name != "reviewers.csv"]
    for path in written:
        text = path.read_text(encoding="utf-8").lower()
        assert not any(part in text for part in ("chlo", "dupont", "bob", "martin")), path.name


def test_reimport_adds_nothing(packs_sandbox):
    """Importing the same exports again changes no judgment and adds no log row."""
    import_files(packs_sandbox, *packs_sandbox["exports"])
    files = [packs_sandbox["review"] / "audit_gen3_D9_judgments.csv", packs_sandbox["packs"] / "verdicts_log.csv"]
    before = [path.read_text(encoding="utf-8") for path in files]
    import_files(packs_sandbox, *packs_sandbox["exports"])
    assert [path.read_text(encoding="utf-8") for path in files] == before


def test_arbitration_settles_dispute(packs_sandbox, tmp_path):
    """The arbiter's answer on a disputed item is appended as arbitrated:<code>@<time>."""
    import_files(packs_sandbox, *packs_sandbox["exports"])
    arb = {**pack_row("arb01_luc", 1, "i2", "audit_gen3_D9", previous="Song"), "reviewer": NAMES[2],
           "pack_item": "ARB01-001", "answer_a": "Drumming", "reviewer_a": "R01", "answer_b": "Noise", "reviewer_b": "R02"}
    write_csv(packs_sandbox["packs"] / "arbitration" / "arb01_luc.csv", ARB_HEADER, [arb])
    export = write_csv(tmp_path / "received" / "verdicts_arb01_luc.csv", EXPORT,
                       [["arb01_luc", "ARB01-001", "Drumming", NAMES[2], "2026-12-06T09:00:00"]])
    import_files(packs_sandbox, export)
    verdict, time = last_verdicts(packs_sandbox["review"] / "audit_gen3_D9_judgments.csv")["i2"]
    assert (verdict, time) == ("Drumming", "arbitrated:R03@2026-12-06T09:00:00")


def test_dry_run_writes_nothing(packs_sandbox):
    """--dry-run prints the counts and writes no file."""
    out = run_script("src/survey/import_verdicts.py", *packs_sandbox["exports"], "--config", packs_sandbox["cfg"],
                     "--dry-run").stdout
    assert "nothing written" in out
    assert not (packs_sandbox["packs"] / "verdicts_log.csv").exists()
    assert not (packs_sandbox["review"] / "audit_gen3_D9_judgments.csv").exists()
