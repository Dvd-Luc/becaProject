"""import_verdicts.py in a sandbox: consensus, dispute, water rail, same reviewer, XC relabel, arbitration,
third opinions and the second look at what they contest."""
import json
import re
from pathlib import Path

import pytest
import yaml
from conftest import make_sandbox_cfg, make_wav, read_csv, run_script, write_csv
from import_verdicts import read_exports
from make_review_packs import ARB_HEADER, PACK_HEADER

QUEUE = ["item_id", "kind", "clip_id", "site", "split", "period", "clip_path", "start_s", "end_s",
         "predicted", "max_conf", "stratum"]
EXPORT = ["pack_id", "pack_item", "verdict", "reviewer", "time"]
NAMES = ("Chloé Dupont", "Bob Martin", "Luc")
THIRD_NAME = "Eva Roy"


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


def arbitrate(paths, tmp_path, verdict="Drumming"):
    """Arbitrate i2 (Drumming / Noise) through a first arbitration page.

    Args:
        paths (dict): Sandbox paths.
        tmp_path (Path): Temporary folder.
        verdict (str): The arbiter's decision.
    """
    arb = {**pack_row("arb01_r03", 1, "i2", "audit_gen3_D9", previous="Song"), "reviewer": NAMES[2],
           "pack_item": "ARB01-001", "answer_a": "Drumming", "reviewer_a": "R01", "answer_b": "Noise", "reviewer_b": "R02"}
    write_csv(paths["packs"] / "arbitration" / "arb01_r03.csv", ARB_HEADER, [arb])
    import_files(paths, write_csv(tmp_path / "received" / "verdicts_arb01_r03.csv", EXPORT,
                                  [["arb01_r03", "ARB01-001", verdict, NAMES[2], "2026-12-06T09:00:00"]]))


def third_export(tmp_path, answers):
    """Pack A01 done again by a third person.

    Args:
        tmp_path (Path): Temporary folder.
        answers (dict[str, str]): Item id -> answer.

    Returns:
        Path: The export (same file name as the first A01 export, in a subfolder).
    """
    ids = [item_id for item_id, *_ in ITEMS]
    return write_csv(tmp_path / "received" / "third_opinion" / "verdicts_A01.csv", EXPORT,
                     [["A01", f"{ids.index(item_id) + 1:03d}", verdict, THIRD_NAME, f"2026-12-12T10:0{k}:00"]
                      for k, (item_id, verdict) in enumerate(answers.items())])


def snapshot(paths):
    """Every judgment and label file of the sandbox, as text.

    Args:
        paths (dict): Sandbox paths.

    Returns:
        dict[str, str]: File name -> content.
    """
    files = [*paths["review"].glob("*_judgments.csv"), *paths["labels"].glob("*")]
    return {path.name: path.read_text(encoding="utf-8") for path in files}


def test_third_opinion_changes_no_label(packs_sandbox, tmp_path):
    """A settled pack done again by someone else is logged as extra: no judgment, no label, same 'all' agreement;
    importing every export again adds nothing."""
    import_files(packs_sandbox, *packs_sandbox["exports"])
    arbitrate(packs_sandbox, tmp_path)
    before = snapshot(packs_sandbox)
    overall = read_csv(packs_sandbox["packs"] / "agreement.csv")[-1]
    third = third_export(tmp_path, {"i1": "Song", "i2": "Noise", "i3": "Noise", "xc:XCrec:2": "Song"})
    out = import_files(packs_sandbox, third)
    log = read_csv(packs_sandbox["packs"] / "verdicts_log.csv")
    assert [(row["reviewer"], row["status"], row["stored"]) for row in log[-4:]] == [("R04", "extra", "")] * 4
    assert snapshot(packs_sandbox) == before and "new reviewer R04" in out
    rows = {row["pair"]: row for row in read_csv(packs_sandbox["packs"] / "agreement.csv")}
    assert rows["all"] == overall and list(rows)[-1] == "all"
    assert (rows["final+R04 (third)"]["agree"], rows["final+R04 (third)"]["n"]) == ("2", "4")   # i2 and the XC item differ
    assert "warning" not in import_files(packs_sandbox, *packs_sandbox["exports"], third)     # two people, not one twice
    assert read_csv(packs_sandbox["packs"] / "verdicts_log.csv")[-1]["item_id"] == log[-1]["item_id"]
    assert len(read_csv(packs_sandbox["packs"] / "verdicts_log.csv")) == len(log)


def test_read_exports_keeps_both_people(packs_sandbox, tmp_path):
    """Two people's exports of one pack are both read; one person's later answer replaces the earlier one."""
    third = third_export(tmp_path, {"i1": "Call"})
    again = write_csv(tmp_path / "received" / "verdicts_A01_2.csv", EXPORT,
                      [["A01", "001", "Noise", THIRD_NAME.upper(), "2026-12-13T10:00:00"]])
    lines, warnings = read_exports([packs_sandbox["exports"][0], third, again])
    assert {key[2]: line["verdict"] for key, line in lines.items() if key[1] == "001"} == \
        {"chloe_dupont": "Song", "eva_roy": "Noise"}
    assert len(warnings) == 1


def test_third_opinion_by_a_known_listener_not_counted(packs_sandbox, tmp_path):
    """Someone who already judged the item (in its other pack) is no third opinion."""
    import_files(packs_sandbox, *packs_sandbox["exports"])
    again = write_csv(tmp_path / "received" / "again" / "verdicts_A01.csv", EXPORT,
                      [["A01", "001", "Call", NAMES[1], "2026-12-12T10:00:00"]])          # Bob judged i1 in B01
    import_files(packs_sandbox, again)
    assert read_csv(packs_sandbox["packs"] / "verdicts_log.csv")[-1]["status"] == "same reviewer"


def test_third_opinion_fills_a_missing_answer(packs_sandbox, tmp_path):
    """An item judged twice by one person gets its second answer from the third listener."""
    import_files(packs_sandbox, *packs_sandbox["exports"])
    import_files(packs_sandbox, third_export(tmp_path, {"i4": "Song"}))
    assert last_verdicts(packs_sandbox["review"] / "audit_gen3_D9_judgments.csv")["i4"][0] == "Song"


def test_second_look_page_and_decision(packs_sandbox, tmp_path):
    """What the third listener contests goes to the arbiter: three named answers, no earlier decision; the new
    decision reaches the item and the later generation's copy of its verdict."""
    wav = make_wav(tmp_path / "clip.wav", 20, freq=1500)
    for pack_id in ("A01", "B01"):
        path = packs_sandbox["packs"] / f"{pack_id}.csv"
        write_csv(path, PACK_HEADER, [{**row, "audio": str(wav)} for row in read_csv(path)])
    import_files(packs_sandbox, *packs_sandbox["exports"])
    arbitrate(packs_sandbox, tmp_path, "Drumming")
    import_files(packs_sandbox, third_export(tmp_path, {"i1": "Song", "i2": "WaterRail"}))
    (row,) = read_csv(packs_sandbox["packs"] / "arbiter_disagreements.csv")
    assert (row["item_id"], row["decision"], row["answer_c"], row["case"], row["second_look"]) == \
        ("i2", "Drumming", "WaterRail", "2 of 3 against the arbiter", "")

    write_csv(packs_sandbox["review"] / "audit_gen3_D9_queue.csv", QUEUE,               # i2 alone in its recording
              [queue_row(item, "f2" if item == "i2" else "f1") for item in ("i1", "i2", "i3", "i4")])
    judged = {**queue_row("g4", "f2"), "verdict": "Drumming", "time": "copied:audit_gen3_D9@2026-12-06T09:00:00"}
    write_csv(packs_sandbox["review"] / "audit_gen4_D9_queue.csv", QUEUE, [queue_row("g4", "f2")])
    header = list(read_csv(packs_sandbox["review"] / "audit_gen3_D9_judgments.csv")[0])
    write_csv(packs_sandbox["review"] / "audit_gen4_D9_judgments.csv", header, [{col: judged.get(col, "") for col in header}])

    maker = ("src/survey/make_review_packs.py", "--arbitration", "--second-look", "--config", packs_sandbox["cfg"], "--arbiter")
    assert run_script(*maker, "R77", check=False).returncode != 0                       # a code nobody has
    run_script(*maker, "R03", "--dry-run")
    assert not (packs_sandbox["packs"] / "arbitration" / "arb02_r03.csv").exists()
    run_script(*maker, "R03")
    assert read_csv(packs_sandbox["packs"] / "arbiter_disagreements.csv")[0]["second_look"] == "ARB02-001"
    cfg = yaml.safe_load(packs_sandbox["cfg"].read_text(encoding="utf-8"))
    (page,) = [path for path in (tmp_path / "x").parent.rglob("arb02_r03.html")]
    data = json.loads(re.search(r"const PACK = (\{.*\});</script>", page.read_text(encoding="utf-8")).group(1))
    assert str(page.parent) == str(cfg["review_packs"]["out"]) and data["reviewer"] == NAMES[2]
    assert [item["given"] for item in data["items"]] == [[[NAMES[0], "Drumming"], [NAMES[1], "Noise"], [THIRD_NAME, "WaterRail"]]]
    assert set(data["items"][0]) == {"n", "s0", "s1", "audio", "given"}                 # nothing says what was decided

    import_files(packs_sandbox, write_csv(tmp_path / "received" / "verdicts_arb02_r03.csv", EXPORT,
                                          [["arb02_r03", "ARB02-001", "Noise", NAMES[2], "2026-12-17T09:00:00"]]))
    for queue, item in (("audit_gen3_D9", "i2"), ("audit_gen4_D9", "g4")):
        assert last_verdicts(packs_sandbox["review"] / f"{queue}_judgments.csv")[item] == \
            ("Noise", "arbitrated:R03@2026-12-17T09:00:00")
    (row,) = read_csv(packs_sandbox["packs"] / "arbiter_disagreements.csv")
    assert (row["decision"], row["second_look"], row["second_decision"]) == ("Drumming", "ARB02-001", "Noise")
    assert "nothing written" in run_script(*maker, "R03").stdout                         # sent once only


def test_second_decision_rewrites_xc_label_as_it_is_now(packs_sandbox, tmp_path):
    """An XC label already changed once can go back to its first text (compared with the file, not with the pack)."""
    import_files(packs_sandbox, *packs_sandbox["exports"])                               # Song -> Drumming (consensus)
    arb = {**pack_row("arb01_r03", 1, "xc:XCrec:2", "xc", "xc", "Song"), "reviewer": NAMES[2], "pack_item": "ARB01-001",
           "answer_a": "Drumming", "reviewer_a": "R01", "answer_b": "Drumming", "reviewer_b": "R02",
           "answer_c": "Song", "reviewer_c": "R04"}
    write_csv(packs_sandbox["packs"] / "arbitration" / "arb01_r03.csv", ARB_HEADER, [arb])
    import_files(packs_sandbox, write_csv(tmp_path / "received" / "verdicts_arb01_r03.csv", EXPORT,
                                          [["arb01_r03", "ARB01-001", "Song", NAMES[2], "2026-12-17T09:00:00"]]))
    assert (packs_sandbox["labels"] / "XCrec.txt").read_text(encoding="utf-8").splitlines()[2] == "2.5\t3,5\tSong"
    assert read_csv(packs_sandbox["labels"] / "corrections.csv")[-1]["reviewer_verdict"] == "Drumming/Drumming/Song"


def test_second_round_of_packs(packs_sandbox, tmp_path):
    """Gen 4's round: new series C / D beside A / B, without the events two people judged already; its answers
    import like the first round's; the earlier packs and their sheet are untouched."""
    import_files(packs_sandbox, *packs_sandbox["exports"])
    wav = make_wav(tmp_path / "clip.wav", 20, freq=1500)
    rows = [{**queue_row(item, "f4"), "clip_path": str(wav)} for item in ("new", "by_two", "by_one")]
    write_csv(packs_sandbox["review"] / "audit_gen4_D9_queue.csv", QUEUE, rows)
    header = list(read_csv(packs_sandbox["review"] / "audit_gen3_D9_judgments.csv")[0])
    times = {"by_two": "copied:audit_gen3_D9@pack:R01+R02@2026-12-05T21:00:00", "by_one": "copied:audit_gen3_D9@2026-11-25T10:00:00"}
    write_csv(packs_sandbox["review"] / "audit_gen4_D9_judgments.csv", header,
              [{col: {**queue_row(item, "f4"), "verdict": "Song", "time": time}.get(col, "") for col in header}
               for item, time in times.items()])
    cfg = yaml.safe_load(packs_sandbox["cfg"].read_text(encoding="utf-8"))
    cfg["drive_detection"]["gen"] = 4
    packs_sandbox["cfg"].write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    first = (packs_sandbox["packs"] / "A01.csv").read_text(encoding="utf-8")

    maker = ("src/survey/make_review_packs.py", "--config", packs_sandbox["cfg"])
    assert run_script(*maker, "--refill", check=False).returncode != 0                  # nothing cut yet for gen 4
    run_script(*maker)
    packs = {path.stem: read_csv(path) for path in packs_sandbox["packs"].glob("[A-Z][0-9][0-9].csv")}
    assert sorted(packs) == ["A01", "B01", "C01", "D01"]
    assert all({row["item_id"] for row in packs[name]} == {"new", "by_one"} for name in ("C01", "D01"))
    assert (packs_sandbox["packs"] / "A01.csv").read_text(encoding="utf-8") == first
    out_dir = Path(cfg["review_packs"]["out"])
    assert sorted(path.name for path in out_dir.glob("*.*")) == ["C01.html", "D01.html", "suivi_lots_gen4.xlsx"]

    exports = [write_csv(tmp_path / "received" / f"verdicts_{name}.csv", EXPORT,
                         [[name, row["pack_item"], "Call", who, "2026-12-20T10:00:00"] for row in packs[name]])
               for name, who in (("C01", NAMES[0]), ("D01", THIRD_NAME))]
    import_files(packs_sandbox, *exports)
    last = last_verdicts(packs_sandbox["review"] / "audit_gen4_D9_judgments.csv")
    assert {item: verdict for item, (verdict, _) in last.items()} == {"new": "Call", "by_one": "Call", "by_two": "Song"}
    assert run_script(*maker, "--force", check=False).returncode != 0                   # answers are back: frozen
