"""Bring the team's pack verdicts back into the audit judgments.

    python src/survey/import_verdicts.py ~/Downloads/verdicts_01_anne.csv --dry-run   # check, write nothing
    python src/survey/import_verdicts.py ~/Downloads/verdicts_*.csv                   # append them
    python src/survey/audit_events.py report                                          # then as usual

Each file is the CSV a reviewer exported from a pack page (make_review_packs.py):
pack_id, pack_item, verdict, reviewer, time. Every line is checked against its frozen
pack (review_packs.dir/<pack_id>.csv) and the audit queue the item belongs to, then
appended to that queue's judgments file in the review.py format, so audit_events.py
report and build_viz.py use it like your own verdicts.

- The time column becomes "pack:<reviewer>@<time>": the team's verdicts can always be
  told from yours (review.py) and from copied ones ("copied:"). Like yours, they block
  audit_events.py sample --force.
- An item that already has a verdict (yours, a copied one, an earlier import) is skipped,
  never overwritten: importing the same file twice adds nothing.
- When several files hold the same item, the latest time wins.
- Lines with an unknown pack, item or verdict are skipped with a warning.
- A reviewer name that differs from the pack's is accepted and reported (a pack can be
  handed on); an empty name falls back to the pack's reviewer.

Writes:
    <review.dir>/<queue>_judgments.csv      verdicts appended (item_id, clip_id, start_s,
                                            end_s, kind, predicted, max_conf, verdict, time)

Run from code/.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_review_packs import current_queues, read_packs
from review import append_judgment, load_judgments, read_dicts

from common.config import load

PACK_PREFIX = "pack:"           # time-column prefix of a verdict from a review pack
EXPORT_HEADER = ["pack_id", "pack_item", "verdict", "reviewer", "time"]


def read_exports(paths):
    """The lines of the exported verdict files, the latest per pack item.

    Args:
        paths (list[str]): Exported CSV files.

    Returns:
        tuple[dict, list[str]]: (pack_id, pack_item) -> line (plus "file"), and warnings.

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
            key = (row["pack_id"].strip(), row["pack_item"].strip())
            if key in lines and lines[key]["time"] >= row["time"]:
                continue
            if key in lines:
                warnings.append(f"{key[0]} {key[1]}: given twice, the later verdict ({row['time']}) kept")
            lines[key] = {**row, "file": path.name}
    return lines, warnings


def main():
    """CLI entry point: check the exported verdicts and append the new ones."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("files", nargs="+", help="CSV files exported from pack pages")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--dry-run", action="store_true", help="check and count, write nothing")
    args = parser.parse_args()
    cfg = load(args.config)
    allowed = set(cfg["classes"]) | {"Noise", "Unsure"}
    packs = read_packs(Path(cfg["review_packs"]["dir"]))
    queues = {name: (queue_path, judgments_path) for name, queue_path, judgments_path in current_queues(cfg)}
    queue_rows = {name: {row["item_id"]: row for row in read_dicts(queue_path)} for name, (queue_path, _) in queues.items()}
    judged = {name: load_judgments(judgments_path) for name, (_, judgments_path) in queues.items()}

    lines, warnings = read_exports(args.files)
    pack_items = {pack_id: {row["pack_item"]: row for row in rows} for pack_id, rows in packs.items()}
    new, skipped, other_names = [], Counter(), Counter()
    for (pack_id, pack_item), line in sorted(lines.items()):
        pack_row = pack_items.get(pack_id, {}).get(pack_item)
        verdict = line["verdict"].strip()
        if pack_row is None:
            warnings.append(f"{line['file']}: {pack_id} {pack_item} is not in a frozen pack: skipped")
            skipped["unknown item"] += 1
            continue
        if verdict not in allowed:
            warnings.append(f"{line['file']}: {pack_item} verdict {verdict!r} not one of {sorted(allowed)}: skipped")
            skipped["bad verdict"] += 1
            continue
        queue, item_id = pack_row["queue"], pack_row["item_id"]
        if queue not in queue_rows or item_id not in queue_rows[queue]:
            warnings.append(f"{pack_id} {pack_item}: {item_id} not in the current queue {queue}: skipped")
            skipped["not in queue"] += 1
            continue
        if item_id in judged[queue]:
            skipped["already judged"] += 1
            continue
        reviewer = line["reviewer"].strip() or pack_row["reviewer"]
        if reviewer != pack_row["reviewer"]:
            other_names[(pack_id, pack_row["reviewer"], reviewer)] += 1
        item = queue_rows[queue][item_id]
        new.append((queue, {"item_id": item_id, "clip_id": item["clip_id"], "start_s": item["start_s"], "end_s": item["end_s"],
                            "kind": item["kind"], "predicted": item["predicted"], "max_conf": item["max_conf"],
                            "verdict": verdict, "time": f"{PACK_PREFIX}{reviewer}@{line['time'].strip()}"}))
        judged[queue][item_id] = verdict

    for text in warnings:
        print(f"warning: {text}")
    for (pack_id, expected, given), n in sorted(other_names.items()):
        print(f"note: pack {pack_id} was for {expected}, {n} verdicts signed {given}")
    print(f"{len(lines)} lines in {len(args.files)} files: {len(new)} new verdicts, "
          + (", ".join(f"{n} {why}" for why, n in sorted(skipped.items())) or "none skipped"))
    by_reviewer = Counter((row["time"][len(PACK_PREFIX):].rsplit("@", 1)[0], row["verdict"]) for _, row in new)
    for reviewer in sorted({name for name, _ in by_reviewer}):
        print(f"  {reviewer}: " + ", ".join(f"{verdict} {n}" for (name, verdict), n in sorted(by_reviewer.items()) if name == reviewer))
    per_queue = Counter(queue for queue, _ in new)
    left = {name: sum(item_id not in judged[name] for item_id in rows) for name, rows in queue_rows.items()}
    print("per queue: " + ", ".join(f"{name} +{per_queue.get(name, 0)} ({left[name]} still unjudged)" for name in sorted(queues)))
    if args.dry_run:
        print("nothing written (--dry-run)")
        return
    for queue, row in new:
        append_judgment(queues[queue][1], row)
    if new:
        print(f"appended to {', '.join(str(queues[name][1]) for name in sorted(per_queue))}; "
              "next: audit_events.py report, then build_viz.py")


if __name__ == "__main__":
    main()
