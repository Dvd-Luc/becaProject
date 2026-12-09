"""make_talk_kit.py: picks, label boxes, département and campaign tables, verdicts per generation,
French formatting."""
from make_talk_kit import (
    campaign_rows,
    clear_boxes,
    dept_table,
    end_label_lines,
    first_then_draws,
    fr_date,
    fr_number,
    judged_by_gen,
    licence_text,
    num,
    scored_on,
    tint,
    xc_window_kinds,
)

from common.io import write_dicts


def test_first_then_draws_best_first_and_seeded():
    """The best row comes first, then a seeded draw among the others, never more than asked."""
    rows = [{"item_id": f"i{k}", "score": k} for k in range(6)]
    picked = first_then_draws(rows, 3, "seed", lambda row: (row["score"],))
    assert picked[0]["item_id"] == "i5" and len(picked) == 3 and len({row["item_id"] for row in picked}) == 3
    assert picked == first_then_draws(list(reversed(rows)), 3, "seed", lambda row: (row["score"],))
    assert first_then_draws(rows[:2], 5, "seed", lambda row: (row["score"],)) == [rows[1], rows[0]]
    assert first_then_draws([], 3, "seed", lambda row: ()) == []


def test_clear_boxes_keeps_label_far_from_others():
    """A Song box is kept only when no other label lies within the margin."""
    boxes = [(1.0, 3.0, "Song"), (3.5, 4.0, "Drumming"), (10.0, 14.0, "Song"), (20.0, 20.0, "Song")]
    assert clear_boxes(boxes, "Song", 1.0) == [(10.0, 14.0, "Song")]
    assert clear_boxes(boxes, "Song", 0.2) == [(1.0, 3.0, "Song"), (10.0, 14.0, "Song")]


def test_licence_text():
    """Creative Commons URLs become short names; anything else stays as it is."""
    assert licence_text("https://creativecommons.org/licenses/by-nc-sa/4.0/") == "CC BY-NC-SA 4.0"
    assert licence_text("//creativecommons.org/licenses/by-nc-nd/2.5/") == "CC BY-NC-ND 2.5"
    assert licence_text("other") == "other"


def test_dept_table_counts_and_order():
    """Sites, train / heldout and drives per département, most sites first."""
    sites = [{"site": "a", "drive": "D1", "split": "train"}, {"site": "b", "drive": "D2", "split": "heldout"},
             {"site": "c", "drive": "D1", "split": "train"}, {"site": "d", "drive": "D4", "split": "train"}]
    table = dept_table(sites, {"a": "15", "b": "15", "c": "25", "d": "15"}, {"15": "Cantal", "25": "Doubs"})
    assert table[0] == {"code": "15", "nom": "Cantal", "sites": 3, "train": 2, "heldout": 1, "drives": "D1 D2 D4"}
    assert table[1]["nom"] == "Doubs" and table[1]["sites"] == 1


def test_campaign_rows_evenings_and_hours():
    """Evenings are distinct dates per site; hours sum the files; one row overall, then per drive."""
    sites = [{"site": "a", "drive": "D1", "split": "train", "first_date": "2026-03-20", "last_date": "2026-05-01"},
             {"site": "b", "drive": "D2", "split": "heldout", "first_date": "2026-03-18", "last_date": "2026-06-01"}]
    files = [{"site": "a", "start": "2026-03-20 19:00:00", "duration_s": "3600"},
             {"site": "a", "start": "2026-03-20 20:00:00", "duration_s": "3600"},
             {"site": "a", "start": "2026-03-21 19:00:00", "duration_s": "3600"},
             {"site": "b", "start": "2026-03-18 19:00:00", "duration_s": "1800"}]
    rows = {row["scope"]: row for row in campaign_rows(sites, files)}
    assert list(rows) == ["tout", "D1", "D2"]
    assert (rows["tout"]["first_date"], rows["tout"]["last_date"], rows["tout"]["files"]) == ("2026-03-18", "2026-06-01", 4)
    assert (rows["D1"]["evenings_median"], rows["D1"]["hours"], rows["D2"]["heldout"]) == (2, 3, 1)
    assert (rows["tout"]["evenings_min"], rows["tout"]["evenings_max"]) == (1, 2)


def test_tint():
    """Share 1 keeps the colour, 0 gives white, in between mixes with white."""
    assert tint("#257de0", 1) == "#257de0"
    assert tint("#257de0", 0) == "#ffffff"
    assert tint("#000000", 0.5) in ("#7f7f7f", "#808080")


def test_french_formatting():
    """Thousands with a narrow no-break space, decimal comma, month names."""
    assert fr_number(16231) == "16 231"
    assert fr_number(97.5, 1) == "97,5"
    assert fr_date("2026-03-16") == "16 mars 2026"


def test_judged_by_gen_splits_each_generations_queues(tmp_path):
    """Gen 0 reads train + test, gen 2 its plain audit / presence queues, gen 3 the audit_gen3 ones; last verdict wins."""
    write_dicts(tmp_path / "sites.csv", ["site", "drive", "split"],
                [{"site": "a", "drive": "D1", "split": "train"}, {"site": "b", "drive": "D1", "split": "heldout"}])
    queues = {"train": [("t1", "train"), ("t2", "train")], "test": [("h1", "heldout")],
              "audit_D1": [("x1", "train"), ("x2", "heldout")], "presence_D1": [("p1", "train")],
              "audit_gen3_D1": [("y1", "train"), ("y2", "heldout")]}
    verdicts = {"train": [("t1", "Noise"), ("t2", "Song"), ("t2", "Drumming")], "test": [("h1", "Noise")],
                "audit_D1": [("x1", "Call"), ("x2", "Unsure")], "presence_D1": [("p1", "Noise")],
                "audit_gen3_D1": [("y1", "Song")]}
    for name, rows in queues.items():
        write_dicts(tmp_path / f"{name}_queue.csv", ["item_id", "split"],
                    [{"item_id": item, "split": split} for item, split in rows])
        write_dicts(tmp_path / f"{name}_judgments.csv", ["item_id", "verdict"],
                    [{"item_id": item, "verdict": verdict} for item, verdict in verdicts[name]])
    cfg = {"review": {"dir": str(tmp_path)}, "survey": {"dir": str(tmp_path)}}
    judged = judged_by_gen(cfg, [0, 1, 2, 3])
    assert judged[0] == {"train": {"Noise": 1, "Drumming": 1}, "heldout": {"Noise": 1}}
    assert judged[1] == {"train": {}, "heldout": {}}
    assert judged[2] == {"train": {"Call": 1, "Noise": 1}, "heldout": {"Unsure": 1}}
    assert judged[3] == {"train": {"Song": 1}, "heldout": {"unjudged": 1}}


def test_xc_window_kinds():
    """A window is its class, a sorted mixture, Noise when nothing is labelled, edge when only partly covered."""
    positives = [{"Song", "Drumming"}, {"Call"}, set(), set(), {"Drumming"}]
    ambiguous = [set(), set(), set(), {"Song"}, {"Song"}]
    assert xc_window_kinds(positives, ambiguous) == {"Drumming+Song": 1, "Call": 1, "Noise": 1, "edge": 1,
                                                     "Drumming": 1}


def test_scored_on_follows_the_score_caches(tmp_path):
    """XC and gen 0's test windows where scored; the frozen gen 2 events from gen 3 on; own test-site verdicts last."""
    caches = {0: ["xc", "test"], 1: ["xc", "test"], 2: ["xc", "test", "audit"], 3: ["xc", "test", "audit"]}
    for gen, names in caches.items():
        (tmp_path / f"gen_{gen}").mkdir()
        for name in names:
            (tmp_path / f"gen_{gen}" / f"{name}_scores.csv").write_text("x\n", encoding="utf-8")
    judged = {0: {"heldout": {"Noise": 5}}, 1: {"heldout": {}}, 2: {"heldout": {"Call": 3}},
              3: {"heldout": {"Song": 1, "unjudged": 2}}}
    xc, frozen = {"Drumming": 4}, {"Call": 2}

    def sources(gen):
        return [source for source, _, _ in scored_on(tmp_path, gen, judged, xc, frozen)]
    assert sources(0) == [None, 0] and sources(1) == [None, 0]
    assert sources(2) == [None, 0, 2]                      # the frozen events are among gen 2's own
    assert sources(3) == [None, 0, 2, 3]
    assert scored_on(tmp_path, 3, judged, xc, frozen)[2][1] == frozen
    assert scored_on(tmp_path, 3, judged, xc, frozen)[0][2] is True    # Xeno-canto drawn light


def test_end_label_lines_top_first():
    """Higher ends first; at one value the survey threshold alone, then the others on one line."""
    assert end_label_lines([(0.958, "≥ 0.5", False), (0.969, "≥ 0.7", False)]) == [("≥ 0.7", False), ("≥ 0.5", False)]
    assert end_label_lines([(0.995, "≥ 0.5 (survey)", True), (1.0, "≥ 0.7", False), (1.0, "≥ 0.9", False)]) == [
        ("≥ 0.7 · ≥ 0.9", False), ("≥ 0.5 (survey)", True)]
    assert end_label_lines([(0.01, "≥ 0.9", False), (0.01, "≥ 0.5 (survey)", True), (0.01, "≥ 0.7", False)]) == [
        ("≥ 0.5 (survey)", True), ("≥ 0.7 · ≥ 0.9", False)]


def test_num_by_language():
    """French: narrow no-break space and decimal comma; English: comma thousands and decimal point."""
    assert num(2039, 0, "en") == "2,039" and num(0.9, 1, "en") == "0.9"
    assert num(2039, 0, "fr") == "2 039" and num(0.9, 1, "fr") == "0,9"
