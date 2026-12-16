"""Bring the team's pack verdicts back: two answers per item, consensus, arbitration.

    cp --update=none /mnt/c/Users/<you>/Downloads/verdicts_*.csv data/survey/review/packs/received/   # keep the exports (WSL)
    python src/survey/import_verdicts.py data/survey/review/packs/received/verdicts_*.csv --dry-run   # check, write nothing
    python src/survey/import_verdicts.py data/survey/review/packs/received/verdicts_*.csv             # import them
    python src/survey/make_review_packs.py --arbitration --arbiter "NAME"        # the disagreements, for you
    python src/survey/import_verdicts.py data/survey/review/packs/received/verdicts_arb01_name.csv   # your decisions
    python src/survey/import_verdicts.py data/survey/review/packs/received/third_opinion/verdicts_A*.csv --dry-run   # packs done again
    python src/survey/make_review_packs.py --arbitration --second-look --arbiter R01   # what they contest, for the arbiter
    python src/survey/audit_events.py report                                    # then as usual

Each file is the CSV exported from a pack page (make_review_packs.py): pack_id, pack_item,
verdict, reviewer, time. Keep them as received in data/survey/review/packs/received/ (never in the packs
folder itself, where every CSV is read as a frozen pack). Every line is checked against its frozen pack and goes to the
import log. A pack done again by someone else exports the same file name: keep it in a subfolder of
received/ (e.g. received/third_opinion/), or it would replace the first one. To rebuild a log
from scratch, import the first exports, then the arbitration, then the third opinions: the first
two people who judged an item make its label.
Each item sits in review_packs.copies (2) packs, for two different people:

first answer   logged ("waiting"), nothing stored.
same name      an answer signed with the name (case and accents ignored) of the item's first
               answer, from its other pack: logged ("same reviewer"), not counted; the item
               still waits for someone else (make_review_packs.py --refill at the end).
second answer  compared with the first, "Water rail" counting as "Other sound" (Noise).
  agreed       the shared answer wins, whatever your earlier verdict was:
                 survey item: appended to the item's judgments and to the event linked to
                 it (the gen 2 event a gen 3 verdict was copied from), time
                 "pack:<A>+<B>@<time>"; both Unsure -> Unsure (left out everywhere);
                 XC annotation: if it is not the label any more, the label text is
                 rewritten (other sound / water rail -> Noise, Unsure -> Unsure, which
                 make_training_clips.py skips) and logged in <xc.labels_dir>/corrections.csv.
  disputed     survey item: Unsure appended to it and its linked event (time
               "disputed:<A>+<B>@<time>"), so audit_events.py report, build_viz.py and
               make_generation.py leave it out until you settle it; XC: logged only.
arbitration    (pages from make_review_packs.py --arbitration): your final answer, appended
               (time "arbitrated:<code>@<time>") to the item, its linked event and any event
               its verdict was copied to (review.link_groups), or written in the XC label file.
third opinion  an answer to an item that has its answers already, by someone who did not judge it
               yet (an answer is known by pack item AND reviewer): logged ("extra"), it changes no
               judgment and no label. It measures the labels: agreement with each earlier
               listener and with the final labels, and the arbitrated items where it differs from
               the arbiter (arbiter_disagreements.csv), which --arbitration --second-look sends
               back to the arbiter (never the test-site ones). The last arbitration wins.

Reviewers are stored as codes (R01, R02 ..., <review_packs.dir>/reviewers.csv, gitignored):
every file written here holds codes only; names are shown on screen only. A log written
with names is converted on the next import.

"Water rail" answers are kept as such in the import log; in judgments and labels they are
stored as Noise (never a new class). An answer imported before is skipped; a pack item
answered differently by the same person after its import keeps its first answer (warning). A
name seen for the first time is announced: check that it is not a known reviewer spelled otherwise.

Printed after each import: counts per status, items with their answers, packs not back,
items to refill, your earlier verdict -> the team's
consensus (how many of your verdicts changed, per class), and the agreement between
reviewers per pair (pairs sharing >= 20 items; all pairs in agreement.csv) and overall:
share of agreeing answers (Wilson 95 % CI) and Cohen's
kappa (item bootstrap, review_packs.boot draws seeded by review.seed, 2.5-97.5 %).

Writes:
    <review_packs.dir>/verdicts_log.csv     every imported answer (raw verdict, stored, status, reviewer code)
    <review_packs.dir>/reviewers.csv        code, name (local only, gitignored)
    <review_packs.dir>/agreement.csv        pair, n, agree, agreement (+ CI), kappa (+ CI); "all" = the two
                                            answers of the design, pairs "... (third)" = third opinions
    <review_packs.dir>/arbiter_disagreements.csv   arbitrated items a third listener contests: the three
                                            answers, the decision, the second look and its decision
    <review.dir>/<queue>_judgments.csv      verdicts appended
    <xc.labels_dir>/<stem>.txt              label text changed (consensus or arbitration)
    <xc.labels_dir>/corrections.csv         file, line, start, end, old, new, arbiter, time,
                                            reviewer, reviewer_verdict

Run from code/.
"""
import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_review_packs import (
    AGREEMENT_NAME,
    ANSWER_STATUSES,
    DISAGREE_HEADER,
    DISAGREE_NAME,
    LOG_HEADER,
    LOG_NAME,
    NOT_SENT,
    SIDE_STATUSES,
    WATER_RAIL,
    disagreements,
    label_lines,
    read_log,
    read_packs,
    read_reviewers,
    refill_keys,
    review_queues,
    reviewer_code,
    reviewer_name,
    slug,
    stored_of,
    write_reviewers,
)
from review import append_judgment, link_groups

from common.config import load
from common.io import read_dicts, write_dicts
from common.stats import kappa, wilson

EXPORT_HEADER = ["pack_id", "pack_item", "verdict", "reviewer", "time"]
THIRD = " (third)"                                        # agreement.csv: pairs with a third opinion
FINAL = "final"                                           # agreement.csv: the final label, in such a pair
CORRECTION_HEADER = ["file", "line", "start", "end", "old", "new", "arbiter", "time", "reviewer", "reviewer_verdict"]
AGREEMENT_HEADER = ["pair", "n", "agree", "agreement", "agreement_lo", "agreement_hi", "kappa", "kappa_lo", "kappa_hi"]


def read_exports(paths):
    """The lines of the exported verdict files, the latest per pack item and person.

    Args:
        paths (list[str]): Exported CSV files.

    Returns:
        tuple[dict, list[str]]: (pack_id, pack_item, slug of the name) -> line (plus "file"), and warnings.

    Raises:
        SystemExit: If a file is missing or has other columns.
    """
    lines, warnings = {}, []
    for path in map(Path, paths):
        if not path.exists():
            raise SystemExit(f"{path} not found")
        rows = read_dicts(path)
        if rows and set(EXPORT_HEADER) - set(rows[0]):
            raise SystemExit(f"{path}: columns {list(rows[0])}, expected {EXPORT_HEADER} (a pack page export?)")
        for row in rows:
            key = (row["pack_id"].strip(), row["pack_item"].strip(), slug(row["reviewer"]))
            if key in lines and lines[key]["time"] >= row["time"]:
                continue
            if key in lines:
                warnings.append(f"{key[0]} {key[1]}: given twice, the later verdict ({row['time']}) kept")
            lines[key] = {**row, "file": path.name}
    return lines, warnings


def judgment_row(queue_row, verdict, time):
    """A judgment row in the review.py format.

    Args:
        queue_row (dict): The item's queue row.
        verdict (str): Verdict to store.
        time (str): Time column.

    Returns:
        dict: Row keyed by review.JUDGE_HEADER.
    """
    return {"item_id": queue_row["item_id"], "clip_id": queue_row["clip_id"], "start_s": queue_row["start_s"],
            "end_s": queue_row["end_s"], "kind": queue_row["kind"], "predicted": queue_row["predicted"],
            "max_conf": queue_row["max_conf"], "verdict": verdict, "time": time}


def targets(pack_row):
    """The queue items a survey answer applies to: the item and its linked events.

    Args:
        pack_row (dict): Frozen pack row.

    Returns:
        list[tuple[str, str]]: (queue name, item_id).
    """
    out = [(pack_row["queue"], pack_row["item_id"])]
    for link in filter(None, (pack_row.get("linked") or "").split(";")):
        name, item_id = link.split(":", 1)
        out.append((name, item_id))
    return out


def relabel(cfg, item_id, new_label, arbiter, time, reviewer, reviewer_verdict, dry_run):
    """Rewrite the text of one XC annotation and log the change.

    Args:
        cfg (dict): The whole project config (xc.labels_dir).
        item_id (str): "xc:<stem>:<line>".
        new_label (str): New label text.
        arbiter (str): Who decided ("consensus:<A>+<B>" or the arbiter's code).
        time (str): When.
        reviewer (str): The reviewers ("A+B").
        reviewer_verdict (str): Their answers ("Song/WaterRail").
        dry_run (bool): Change nothing.

    Returns:
        str: The old label text.

    Raises:
        SystemExit: If the label line is gone or moved.
    """
    _, stem, line = item_id.split(":", 2)
    path = Path(cfg["xc"]["labels_dir"]) / f"{stem}.txt"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    found = {k: (start, end, text) for k, start, end, text in label_lines(path)}
    if int(line) not in found:
        raise SystemExit(f"{path}: line {line} is not a label any more (file edited since the pack was made?)")
    start, end, old = found[int(line)]
    if not dry_run:
        parts = lines[int(line)].split("\t")
        parts[2] = new_label
        lines[int(line)] = "\t".join(parts)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log = Path(cfg["xc"]["labels_dir"]) / "corrections.csv"
        rows = read_dicts(log) if log.exists() else []
        rows.append({"file": path.name, "line": line, "start": start, "end": end, "old": old, "new": new_label,
                     "arbiter": arbiter, "time": time, "reviewer": reviewer, "reviewer_verdict": reviewer_verdict})
        write_dicts(log, CORRECTION_HEADER, rows)
    return old


def label_now(cfg, item_id):
    """The text of an XC annotation as it is in its label file today.

    Args:
        cfg (dict): The whole project config (xc.labels_dir).
        item_id (str): "xc:<stem>:<line>".

    Returns:
        str | None: The label text (None if that line is no label any more: relabel() then stops).
    """
    _, stem, line = item_id.split(":", 2)
    return next((text for k, _, _, text in label_lines(Path(cfg["xc"]["labels_dir"]) / f"{stem}.txt") if k == int(line)), None)


def agreement_rows(pairs, n_boot, seed):
    """Agreement between reviewers, per pair of reviewers and overall.

    Args:
        pairs (list[tuple[str, str, str, str]]): (reviewer A, answer A, reviewer B, answer B) per
            item with two answers (stored values), reviewers in name order.
        n_boot (int): Bootstrap draws for the kappa interval.
        seed (int): Bootstrap seed.

    Returns:
        list[dict]: Rows keyed by AGREEMENT_HEADER, "all" last.
    """
    groups = {}
    for who_a, ans_a, who_b, ans_b in pairs:
        groups.setdefault(f"{who_a}+{who_b}", []).append((ans_a, ans_b))
    groups["all"] = [(ans_a, ans_b) for _, ans_a, _, ans_b in pairs]
    cats = sorted({answer for _, a, _, b in pairs for answer in (a, b)})
    rng, rows = np.random.default_rng(seed), []
    for name, answers in groups.items():
        codes = np.array([[cats.index(a), cats.index(b)] for a, b in answers])
        n, agree = len(codes), int(np.sum(codes[:, 0] == codes[:, 1]))
        draws = [kappa(*codes[rng.integers(0, n, n)].T) for _ in range(n_boot)]
        lo, hi = wilson(agree, n)
        finite = [draw for draw in draws if draw == draw]          # nan when a draw holds one answer only
        k_lo, k_hi = np.percentile(finite, [2.5, 97.5]) if n > 1 and finite else (float("nan"), float("nan"))
        rows.append({"pair": name, "n": n, "agree": agree, "agreement": round(agree / n, 4), "agreement_lo": round(lo, 4),
                     "agreement_hi": round(hi, 4), "kappa": round(kappa(codes[:, 0], codes[:, 1]), 4),
                     "kappa_lo": round(float(k_lo), 4), "kappa_hi": round(float(k_hi), 4)})
    return rows


def third_pairs(log, answers, final):
    """Third opinions paired with each earlier answer and with the final label of their item.

    Args:
        log (list[dict]): Import log rows.
        answers (dict[str, list[dict]]): Item key -> its counted answers.
        final (dict[str, tuple[str, str]]): Item key -> (earlier verdict, final stored answer).

    Returns:
        list[tuple[str, str, str, str]]: agreement_rows() pairs, the third listener last.
    """
    pairs = []
    for entry in log:
        key = f"{entry['queue']}:{entry['item_id']}"
        if entry["status"] != "extra":
            continue
        third = (entry["reviewer"], stored_of(entry["verdict"]))
        pairs += [(answer["reviewer"], stored_of(answer["verdict"]), *third) for answer in answers.get(key, [])[:2]]
        if key in final:
            pairs.append((FINAL, final[key][1], *third))
    return pairs


def main():
    """CLI entry point: check the exported verdicts and import them."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("files", nargs="+", help="CSV files exported from pack pages")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--dry-run", action="store_true", help="check and count, write nothing")
    args = parser.parse_args()
    cfg = load(args.config)
    classes = list(cfg["classes"])
    allowed = set(classes) | {"Noise", "Unsure", WATER_RAIL}
    packs_cfg = cfg["review_packs"]
    packs_dir, copies = Path(packs_cfg["dir"]), int(packs_cfg.get("copies", 2))
    pack_rows = {(row["pack_id"], row["pack_item"]): row for rows in read_packs(packs_dir).values() for row in rows}
    arb_rows = {(row["pack_id"], row["pack_item"]): row for rows in read_packs(packs_dir / "arbitration").values() for row in rows}
    queues = review_queues(cfg)
    log = read_log(packs_dir)
    reviewers = read_reviewers(packs_dir)                          # names never leave this table (gitignored)
    known = {row["code"] for row in reviewers.values()}
    for row in log:
        row["reviewer"] = reviewer_code(reviewers, row["reviewer"])    # a log written before codes: converted


    def answer_id(pack_id, pack_item, reviewer):
        """What makes an answer the same one: its pack item and who gave it (arbitration pages: one arbiter)."""
        return pack_id, pack_item, "" if (pack_id, pack_item) in arb_rows else reviewer

    given = {answer_id(row["pack_id"], row["pack_item"], row["reviewer"]): row["verdict"] for row in log}     # imported before
    status_of, answers, heard = {}, {}, {}                         # heard: who judged each item, counted or not
    for row in log:
        key = f"{row['queue']}:{row['item_id']}"
        if row["status"] not in SIDE_STATUSES:
            status_of[key] = row["status"]
        if row["status"] in ANSWER_STATUSES:
            answers.setdefault(key, []).append(row)
        if row["status"] != "arbitrated":
            heard.setdefault(key, set()).add(row["reviewer"])
    groups = link_groups(Path(cfg["review"]["dir"]))[0] if arb_rows else {}     # copies of a verdict in later generations

    lines, warnings = read_exports(args.files)
    appends, relabels, new_log, counts, other_names = [], [], [], Counter(), Counter()
    imported = datetime.now().isoformat(timespec="seconds")
    for (pack_id, pack_item, _), line in sorted(lines.items(), key=lambda entry: (*entry[0][:2], entry[1]["time"])):
        row = arb_rows.get((pack_id, pack_item)) or pack_rows.get((pack_id, pack_item))
        verdict, time = line["verdict"].strip(), line["time"].strip()
        if row is None:
            warnings.append(f"{line['file']}: {pack_id} {pack_item} is not in a frozen pack: skipped")
            counts["unknown item"] += 1
            continue
        if verdict not in allowed:
            warnings.append(f"{line['file']}: {pack_item} verdict {verdict!r} not one of {sorted(allowed)}: skipped")
            counts["bad verdict"] += 1
            continue
        expected = reviewer_code(reviewers, row["reviewer"])         # arbitration packs: the arbiter's code
        reviewer = reviewer_code(reviewers, line["reviewer"]) or expected
        answer = answer_id(pack_id, pack_item, reviewer)
        if answer in given:
            if given[answer] != verdict:
                warnings.append(f"{line['file']}: {pack_id} {pack_item} answered {verdict} after {given[answer]} "
                                "was imported: the first answer kept")
            counts["imported before"] += 1
            continue
        given[answer] = verdict
        if expected and reviewer != expected:
            other_names[(pack_id, expected, reviewer)] += 1
        stored = stored_of(verdict)
        source, key = row.get("source") or "audit", f"{row['queue']}:{row['item_id']}"
        entry = {"imported": imported, "pack_id": pack_id, "pack_item": pack_item, "source": source, "item_id": row["item_id"],
                 "queue": row["queue"], "linked": row.get("linked", ""), "previous": row.get("previous", ""), "verdict": verdict,
                 "stored": "", "status": "", "reviewer": reviewer, "time": time}
        if (pack_id, pack_item) in arb_rows:                       # your final answer on a disagreement
            entry["status"] = "arbitrated"
            shown = [k for k in "abc" if row.get(f"answer_{k}")]     # c: the third listener of a second look
            both = ("+".join(reviewer_code(reviewers, row[f"reviewer_{k}"]) for k in shown),
                    "/".join(row[f"answer_{k}"] for k in shown))
            if source == "xc":
                if stored != label_now(cfg, row["item_id"]):       # an earlier decision may have changed it already
                    relabels.append((row["item_id"], stored, reviewer, time, *both))
                entry["stored"] = stored
            else:
                copies_of = [member for target in targets(row) for member in groups.get(target, ())]
                for name, item_id in dict.fromkeys(targets(row) + copies_of):
                    appends.append((name, judgment_row(queues[name]["rows"][item_id], stored, f"arbitrated:{reviewer}@{time}")))
                entry["stored"] = stored
            counts[f"arbitrated -> {verdict}"] += 1
        elif reviewer in heard.get(key, ()):
            entry["status"] = "same reviewer"                      # judged twice by one person: not counted
            counts["same reviewer twice (not counted)"] += 1
        elif status_of.get(key) == "arbitrated" or len(answers.get(key, [])) >= copies:
            entry["status"] = "extra"                              # the item has its answers already: logged only
            counts["third opinion (logged only)"] += 1
        else:
            mine = answers.setdefault(key, [])
            mine.append(entry)
            if len(mine) < copies:
                entry["status"] = "waiting"
                counts["first answer of an item"] += 1
            else:
                who = "+".join(answer["reviewer"] for answer in mine)
                said = "/".join(answer["verdict"] for answer in mine)
                last_time = max(answer["time"] for answer in mine)
                values = {stored_of(answer["verdict"]) for answer in mine}
                if len(values) == 1:
                    entry["status"], consensus = "agreed", values.pop()
                    entry["stored"] = consensus
                    counts[f"agreed ({source})"] += 1
                    if source == "xc":
                        if consensus != row["previous"]:
                            relabels.append((row["item_id"], consensus, f"consensus:{who}", last_time, who, said))
                    else:
                        for name, item_id in targets(row):
                            appends.append((name, judgment_row(queues[name]["rows"][item_id], consensus, f"pack:{who}@{last_time}")))
                else:
                    entry["status"] = "disputed"
                    counts[f"disputed ({source})"] += 1
                    if source != "xc":
                        for name, item_id in targets(row):
                            appends.append((name, judgment_row(queues[name]["rows"][item_id], "Unsure", f"disputed:{who}@{last_time}")))
                        entry["stored"] = "Unsure"
        status_of[key] = entry["status"] if entry["status"] not in SIDE_STATUSES else status_of.get(key, "")
        if entry["status"] != "arbitrated":
            heard.setdefault(key, set()).add(reviewer)
        new_log.append(entry)

    for text in warnings:
        print(f"warning: {text}")
    for row in reviewers.values():
        if row["code"] not in known:
            print(f"note: new reviewer {row['code']} ({row['name']}): check it is not another spelling of a known one")
    for (pack_id, expected, signed), n in sorted(other_names.items()):
        print(f"note: pack {pack_id} was for {reviewer_name(reviewers, expected)}, {n} verdicts signed "
              f"{reviewer_name(reviewers, signed)}")
    print(f"{len(lines)} lines in {len(args.files)} files:")
    for what, n in sorted(counts.items()):
        print(f"  {what}: {n}")
    for item_id, new_label, arbiter, *_ in relabels:
        print(f"  XC label {item_id}: -> {new_label} ({arbiter})")
    per_queue = Counter(name for name, _ in appends)
    print("judgments appended: " + (", ".join(f"{name} +{n}" for name, n in sorted(per_queue.items())) or "none"))

    full_log = log + new_log
    final = {}                                                     # key -> (previous, final stored, raw answers)
    for entry in full_log:
        key = f"{entry['queue']}:{entry['item_id']}"
        if entry["status"] in ("agreed", "arbitrated"):
            final[key] = (entry["previous"] or "-", entry["stored"])
    changes = Counter(final.values())
    if changes:
        print("your earlier verdict -> final (team consensus or arbitration), items:")
        for previous in sorted({p for p, _ in changes}):
            row = {after: n for (before, after), n in changes.items() if before == previous}
            kept = row.get(previous, 0)
            print(f"  {previous:>8}: {sum(row.values())} items, {kept} unchanged; "
                  + (", ".join(f"-> {after} {n}" for after, n in sorted(row.items()) if after != previous) or "no change"))
        rails = sum(1 for entry in full_log if entry["verdict"] == WATER_RAIL and entry["status"] in ANSWER_STATUSES + ("arbitrated",))
        print(f"  ('water rail' answers so far: {rails}, stored as Noise)")
    pairs = []
    for mine in answers.values():
        if len(mine) >= copies:
            first, second = sorted(mine[:2], key=lambda answer: answer["reviewer"])
            pairs.append((first["reviewer"], stored_of(first["verdict"]), second["reviewer"], stored_of(second["verdict"])))
    agreement = agreement_rows(pairs, int(packs_cfg.get("boot", 1000)), int(cfg["review"]["seed"])) if pairs else []
    if agreement:
        print("agreement between reviewers (stored answers; water rail = other sound):")
        shown = [row for row in agreement if row["pair"] == "all" or row["n"] >= 20]
        if len(shown) < len(agreement):
            print(f"  ({len(agreement) - len(shown)} pairs sharing fewer than 20 items: in {AGREEMENT_NAME} only)")
        for row in shown:
            names = " + ".join(reviewer_name(reviewers, code) for code in row["pair"].split("+")) if row["pair"] != "all" else ""
            print(f"  {row['pair']}{f' ({names})' if names else ''}: {row['agree']}/{row['n']} = {row['agreement']:.0%} [{row['agreement_lo']:.0%}-{row['agreement_hi']:.0%}], "
                  f"kappa {row['kappa']:.2f} [{row['kappa_lo']:.2f}-{row['kappa_hi']:.2f}]")
    thirds = third_pairs(full_log, answers, final)
    if thirds:
        third_rows = agreement_rows(thirds, int(packs_cfg.get("boot", 1000)), int(cfg["review"]["seed"]))[:-1]
        print("third opinions (packs done again; no label changed), agreement with each earlier listener and with the final labels:")
        for row in third_rows:
            one, third = row["pair"].split("+")
            print(f"  {third} ({reviewer_name(reviewers, third)}) vs {'final labels' if one == FINAL else one}: {row['agree']}/{row['n']} = "
                  f"{row['agreement']:.0%} [{row['agreement_lo']:.0%}-{row['agreement_hi']:.0%}], "
                  f"kappa {row['kappa']:.2f} [{row['kappa_lo']:.2f}-{row['kappa_hi']:.2f}]")
        agreement = agreement[:-1] + [{**row, "pair": row["pair"] + THIRD} for row in third_rows] + agreement[-1:]
    contested = disagreements(full_log, read_packs(packs_dir / "arbitration"), queues)
    if contested:
        per_split = ", ".join(f"{split} {n}" for split, n in sorted(Counter(row["split"] for row in contested).items()))
        n_wait = sum(not row["second_look"] for row in contested)
        print(f"a third listener contests {len(contested)} arbitrated items ({per_split}): {DISAGREE_NAME}; "
              f"{sum(row['second_look'] == NOT_SENT for row in contested)} on test sites, never judged again; {n_wait} to send"
              + (" (make_review_packs.py --arbitration --second-look --arbiter NAME)" if n_wait else "")
              + f"; {sum(bool(row['second_decision']) for row in contested)} decided again")
    frozen = read_packs(packs_dir)
    pack_keys = {f"{row['queue']}:{row['item_id']}" for rows in frozen.values() for row in rows}
    need, _ = refill_keys(dict.fromkeys(pack_keys), frozen, full_log, copies)
    open_packs = set(frozen) - {entry["pack_id"] for entry in full_log}
    disputed = sum(1 for st in status_of.values() if st == "disputed")
    done = sum(1 for key in pack_keys if status_of.get(key) in ("agreed", "disputed", "arbitrated"))
    print(f"{done} of {len(pack_keys)} items have their answers; {len(open_packs)} packs not back yet; "
          f"{len(need)} items miss answers with all their packs back"
          + (" (make_review_packs.py --refill, once no more answers are coming)" if need else "")
          + f"; {disputed} disagreements wait for arbitration"
          + (" (make_review_packs.py --arbitration --arbiter NAME)" if disputed else ""))
    for item_id, new_label, arbiter, time, reviewer, reviewer_verdict in relabels:
        relabel(cfg, item_id, new_label, arbiter, time, reviewer, reviewer_verdict, dry_run=True)    # checks the lines first
    if args.dry_run:
        print("nothing written (--dry-run)")
        return
    write_reviewers(packs_dir, reviewers)
    for name, judgment in appends:
        append_judgment(queues[name]["judgments"], judgment)
    for item_id, new_label, arbiter, time, reviewer, reviewer_verdict in relabels:
        relabel(cfg, item_id, new_label, arbiter, time, reviewer, reviewer_verdict, dry_run=False)
    if new_log:
        packs_dir.mkdir(parents=True, exist_ok=True)
        write_dicts(packs_dir / LOG_NAME, LOG_HEADER, full_log)
    if agreement:
        write_dicts(packs_dir / AGREEMENT_NAME, AGREEMENT_HEADER, agreement)
    if contested:
        write_dicts(packs_dir / DISAGREE_NAME, DISAGREE_HEADER, contested)
    print(f"log: {packs_dir / LOG_NAME} (+{len(new_log)}); next: audit_events.py report, then build_viz.py"
          + ("; XC labels changed: run update_clips.py --force before the next generation" if relabels else ""))


if __name__ == "__main__":
    main()
