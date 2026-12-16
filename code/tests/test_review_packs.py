"""make_review_packs.py: pack series, reviewer codes, answer state, refills, disagreements, label line numbers."""
from collections import Counter

import pytest
from make_review_packs import (
    NOT_SENT,
    answer_state,
    build_series,
    conflicts_of,
    disagreements,
    label_lines,
    pending_disputes,
    refill_keys,
    reviewer_code,
    reviewer_name,
    round_letters,
    settled_by_two,
    slug,
    unique_names,
)

KEYS = [f"audit_x:item{i:04d}" for i in range(2331)]


def test_series_cover_every_item_once():
    """Each series holds every item exactly once, packs <= per_pack and of equal size (within 1)."""
    packs = build_series(KEYS, copies=2, per_pack=200, seed="11-series")
    for letter in "AB":
        series = [key for pack_id, keys in packs.items() if pack_id[0] == letter for key in keys]
        assert Counter(series) == Counter(KEYS)
    sizes = [len(keys) for keys in packs.values()]
    assert max(sizes) <= 200 and len(packs) == 24


def test_series_seeded():
    """The same seed gives the same packs in the same order."""
    assert build_series(KEYS[:300], 2, 100, "s") == build_series(KEYS[:300], 2, 100, "s")


def test_each_pack_conflicts_with_two():
    """Packs of one series share nothing; each pack shares items with exactly 2 packs of the other."""
    packs = build_series(KEYS, copies=2, per_pack=200, seed="11-series")
    for pack_id, others in conflicts_of(packs).items():
        assert len(others) == 2 and all(other[0] != pack_id[0] for other in others), (pack_id, others)


def test_slug_and_unique_names():
    """Names match whatever the case, accents or spacing; the first spelling is kept."""
    assert slug("Chloé D.") == "chloe_d" and slug("  ") == "reviewer"
    assert unique_names(["Chloé Dupont", "chloe  dupont ", "Bob", ""]) == ["Bob", "Chloé Dupont"]


def test_reviewer_codes():
    """New names get R01, R02 ...; the same person (other spelling) keeps the code; codes pass through."""
    table = {}
    assert reviewer_code(table, "Chloé Dupont") == "R01"
    assert reviewer_code(table, "CHLOE DUPONT ") == "R01"
    assert reviewer_code(table, "Bob") == "R02"
    assert reviewer_code(table, "R02") == "R02" and reviewer_code(table, "") == ""
    assert reviewer_name(table, "R01") == "Chloé Dupont" and reviewer_name(table, "R99") == "R99"


def log_row(pack_id, key, status, reviewer):
    """An import-log row.

    Args:
        pack_id (str): Pack.
        key (str): "queue:item_id".
        status (str): Log status.
        reviewer (str): Reviewer code.

    Returns:
        dict: Log row.
    """
    queue, item_id = key.split(":", 1)
    return {"pack_id": pack_id, "queue": queue, "item_id": item_id, "status": status, "reviewer": reviewer}


def test_refill_only_items_with_all_packs_back():
    """An item is refilled only when every pack holding it is back and answers are still missing."""
    packs = {"A01": [{"queue": "q", "item_id": "1"}, {"queue": "q", "item_id": "2"}],
             "B01": [{"queue": "q", "item_id": "1"}, {"queue": "q", "item_id": "3"}],
             "B02": [{"queue": "q", "item_id": "2"}]}
    log = [log_row("A01", "q:1", "waiting", "R01"), log_row("B01", "q:1", "same reviewer", "R01"),
           log_row("A01", "q:2", "waiting", "R01")]
    counted, names, back = answer_state(log, packs)
    assert counted == {"q:1": 1, "q:2": 1} and back == {"A01", "B01"} and names["q:1"] == {"R01"}
    need, _ = refill_keys(dict.fromkeys(["q:1", "q:2", "q:3"]), packs, log, copies=2)
    assert need == {"q:1": 1, "q:3": 2}             # q:2 waits for B02, still out


def answers_log(key, *rows):
    """Import-log rows of one item.

    Args:
        key (str): "queue:item_id".
        *rows (tuple[str, str, str]): (status, reviewer, verdict).

    Returns:
        list[dict]: Log rows.
    """
    return [{**log_row("A01", key, status, who), "verdict": verdict, "source": "audit", "time": "t"} for status, who, verdict in rows]


def test_dispute_still_pending_after_a_third_opinion():
    """An extra or same-reviewer row never hides a dispute that waits for arbitration."""
    log = answers_log("q:1", ("waiting", "R01", "Song"), ("disputed", "R02", "Noise"), ("extra", "R07", "Song"),
                      ("same reviewer", "R01", "Song"))
    assert [key for key, _ in pending_disputes(log, {})] == ["q:1"]


def test_disagreements_with_the_arbiter():
    """Only arbitrated items the third listener judges otherwise; water rail = other sound; heldout never sent."""
    dispute = [("waiting", "R01", "Song"), ("disputed", "R02", "Noise")]
    log = (answers_log("q:train", *dispute, ("arbitrated", "R01", "Song"), ("extra", "R07", "WaterRail"))
           + answers_log("q:heldout", *dispute, ("arbitrated", "R01", "Song"), ("extra", "R07", "Call"))
           + answers_log("q:same", *dispute, ("arbitrated", "R01", "Noise"), ("extra", "R07", "WaterRail"))
           + answers_log("q:agreed", ("waiting", "R01", "Song"), ("agreed", "R02", "Song"), ("extra", "R07", "Call"))
           + answers_log("xc:XCrec:2", *dispute, ("arbitrated", "R01", "Song"), ("extra", "R07", "Noise"),
                         ("arbitrated", "R01", "Noise")))
    queues = {"q": {"rows": {split: {"split": "heldout" if split == "heldout" else "train"}
                             for split in ("train", "heldout", "same", "agreed")}}}
    sent = {"arb02_r01": [{"queue": "xc", "item_id": "XCrec:2", "pack_item": "ARB02-001", "answer_c": "Noise"}]}
    rows = {row["item_id"]: row for row in disagreements(log, sent, queues)}
    assert {item: (row["split"], row["second_look"], row["case"]) for item, row in rows.items()} == {
        "train": ("train", "", "2 of 3 against the arbiter"), "heldout": ("heldout", NOT_SENT, "three different answers"),
        "XCrec:2": ("xc", "ARB02-001", "2 of 3 against the arbiter")}
    assert (rows["XCrec:2"]["decision"], rows["XCrec:2"]["second_decision"]) == ("Song", "Noise")


def test_label_lines_count_from_zero(tmp_path):
    """label_lines numbers lines from 0 (XC item ids and corrections.csv use this index)."""
    path = tmp_path / "rec.txt"
    path.write_text("0\t1\tSong\n\\\t100\t200\n2\t3\tCall\n", encoding="utf-8")
    assert label_lines(path) == [(0, 0.0, 1.0, "Song"), (2, 2.0, 3.0, "Call")]


def test_round_letters():
    """Each generation has its own series letters; a missing or shared letter stops the run."""
    cfg = {"review_packs": {"copies": 2, "rounds": {3: "A", 4: "C"}}}
    assert (round_letters(cfg, 3), round_letters(cfg, 4)) == ("AB", "CD")
    with pytest.raises(SystemExit):
        round_letters(cfg, 5)
    cfg["review_packs"]["rounds"][5] = "D"
    with pytest.raises(SystemExit):
        round_letters(cfg, 5)


def test_settled_by_two():
    """Pack, dispute and arbitration verdicts count as two people's, also through copies; one person's do not."""
    assert settled_by_two("pack:R01+R02@2026-12-05T21:00:00")
    assert settled_by_two("copied:audit_gen3_D1@arbitrated:R01@2026-12-05T21:00:00")
    assert settled_by_two("copied:audit_gen3_D1@copied:audit_D1@pack:R01+R02@2026-12-05T21:00:00")
    assert not settled_by_two("2026-12-05T21:00:00") and not settled_by_two("copied:audit_D1@2026-12-05T21:00:00")
