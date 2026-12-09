"""Where each stage of the project stands, and what is out of date.

    python src/tools/project_status.py                    # every section
    python src/tools/project_status.py --problems         # only what is stale or inconsistent (silent if none)
    python src/tools/project_status.py --section packs    # one section: generations, survey, audit, packs, stale, local

Reads only, writes nothing. Sections:
    generations   per gen_K: model, build date, test-set score caches, comparisons holding it
    survey        per full-survey generation x drive: files listed, files with BirdNET results
    audit         current generation (drive_detection.gen), per drive: audit / presence
                  queue sizes, judged, Unsure
    packs         review packs: back, answers, items with all their answers, disagreements
                  waiting for arbitration, items to refill
    stale         outputs older than their inputs (events vs raw, audit report vs verdicts,
                  dashboard vs events / report / its template, progress report vs HISTORY.md)
    local         files that exist only on this computer (reviewer table, received exports)

Problems (also printed by --problems): stale outputs, drives with files still to analyse,
judgments pointing to items missing from their queue. Pending work (packs not back,
disputes to arbitrate) is shown in its section, not as a problem.

Run from code/.
"""
import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "survey"))
from make_review_packs import pending_disputes, read_log, read_packs, refill_keys  # noqa: E402
from review import audit_queue_name  # noqa: E402

from common.config import load  # noqa: E402
from common.io import read_dicts  # noqa: E402

SECTIONS = ["generations", "survey", "audit", "packs", "stale", "local"]
CACHES = {"survey": "test_scores.csv", "xc": "xc_scores.csv", "audit": "audit_scores.csv"}
COMPARISONS = {"survey": "compare.csv", "xc": "compare_xc.csv", "audit": "compare_audit.csv"}


def row(section, item, value, problem=""):
    """One status line.

    Args:
        section (str): Section name.
        item (str): What is described.
        value (str): Its state.
        problem (str): Why it needs action ("" when fine).

    Returns:
        dict: section, item, value, problem.
    """
    return {"section": section, "item": item, "value": value, "problem": problem}


def mtime(path):
    """Modification time of a file, or None.

    Args:
        path (Path): File.

    Returns:
        datetime | None: Last modification.
    """
    return datetime.fromtimestamp(path.stat().st_mtime) if path.exists() else None


def newest(paths):
    """Newest modification time among files.

    Args:
        paths (Iterable[Path]): Files.

    Returns:
        datetime | None: The latest, None if no file.
    """
    times = [mtime(path) for path in paths]
    return max((t for t in times if t), default=None)


def generations(cfg):
    """Models, build dates, score caches and comparisons per generation.

    Args:
        cfg (dict): Project config.

    Returns:
        list[dict]: Status rows.
    """
    gens_dir = Path(cfg["generations"]["dir"])
    in_comparison = {}
    for testset, name in COMPARISONS.items():
        path = Path("results/survey") / name
        in_comparison[testset] = {r["gen"] for r in read_dicts(path)} if path.exists() else set()
    rows = []
    for gen_dir in sorted(gens_dir.glob("gen_*"), key=lambda path: int(path.name[4:])):
        gen = gen_dir.name[4:]
        info = {r["key"]: r["value"] for r in read_dicts(gen_dir / "info.csv")} if (gen_dir / "info.csv").exists() else {}
        caches = [testset for testset, name in CACHES.items() if (gen_dir / name).exists()]
        compared = [testset for testset in COMPARISONS if gen in in_comparison[testset]]
        model = "model" if (gen_dir / "model.tflite").exists() else "NO MODEL"
        rows.append(row("generations", gen_dir.name,
                        f"{model}, built {info.get('built', '-')[:10]}, scores cached: {'/'.join(caches) or '-'}, "
                        f"in comparisons: {'/'.join(compared) or '-'}"))
    return rows


def survey(cfg):
    """Files listed and analysed per full-survey generation and drive.

    Args:
        cfg (dict): Project config.

    Returns:
        list[dict]: Status rows (a problem when files of the current generation still lack results).
    """
    current = Path(cfg["drive_detection"]["dir"])
    rows = []
    for out_dir in sorted(current.parent.glob("gen_*")):
        done_ids = {path.name.split(".BirdNET")[0] for path in (out_dir / "raw").glob("*.BirdNET.results.csv")}
        for list_path in sorted((out_dir / "files").glob("*_files.csv")):
            files = read_dicts(list_path)
            done = sum(file_row["file_id"] in done_ids for file_row in files)
            drive = list_path.name.split("_")[0]
            problem = (f"{len(files) - done} files without results (detect_drive.py --drive {drive})"
                       if out_dir == current and done < len(files) else "")
            rows.append(row("survey", f"{out_dir.name} {drive}", f"{done}/{len(files)} files analysed", problem))
    return rows


def audit(cfg):
    """Audit and presence queues of the current generation per drive.

    Args:
        cfg (dict): Project config.

    Returns:
        list[dict]: Status rows (a problem when judgments point to items missing from the queue);
            one "not sampled yet" row when the current generation has no queue.
    """
    review_dir, gen = Path(cfg["review"]["dir"]), int(cfg["drive_detection"]["gen"])
    rows = []
    for drive in cfg["survey"]["drives"]:
        for kind in ("audit", "presence"):
            name = audit_queue_name(kind, drive, gen)
            queue_path = review_dir / f"{name}_queue.csv"
            if not queue_path.exists():
                continue
            queue_ids = {r["item_id"] for r in read_dicts(queue_path)}
            judgments_path = review_dir / f"{name}_judgments.csv"
            last = {r["item_id"]: r["verdict"] for r in read_dicts(judgments_path)} if judgments_path.exists() else {}
            unknown = set(last) - queue_ids
            unsure = sum(verdict == "Unsure" for verdict in last.values())
            judged = len(set(last) & queue_ids)
            rows.append(row("audit", name, f"{judged}/{len(queue_ids)} judged ({unsure} Unsure)",
                            f"{len(unknown)} judgments not in the queue" if unknown else ""))
    if not rows:                                          # a newly adopted generation, before its full survey
        rows.append(row("audit", f"gen {gen}", "not sampled yet (after its full survey: audit_events.py sample "
                                               "--drive D)", ""))
    return rows


def packs(cfg):
    """Review packs: answers back, items settled, disputes and refills.

    Args:
        cfg (dict): Project config.

    Returns:
        list[dict]: Status rows.
    """
    packs_dir = Path(cfg["review_packs"]["dir"])
    frozen = read_packs(packs_dir)
    if not frozen:
        return []
    log = read_log(packs_dir)
    copies = int(cfg["review_packs"].get("copies", 2))
    keys = {f"{r['queue']}:{r['item_id']}" for rows in frozen.values() for r in rows}
    status = {}
    for entry in log:
        if entry["status"] not in ("extra", "same reviewer"):
            status[f"{entry['queue']}:{entry['item_id']}"] = entry["status"]
    settled = Counter(st for key, st in status.items() if key in keys and st in ("agreed", "disputed", "arbitrated"))
    back = {entry["pack_id"] for entry in log}
    need, _ = refill_keys(dict.fromkeys(keys), frozen, log, copies)
    disputes = pending_disputes(log, read_packs(packs_dir / "arbitration"))
    return [row("packs", "packs back", f"{len(back & set(frozen))}/{len(frozen)}"),
            row("packs", "answers imported", str(sum(entry["status"] != "arbitrated" for entry in log))),
            row("packs", "items settled", f"{sum(settled.values())}/{len(keys)} (agreed {settled['agreed']}, "
                f"disputed {settled['disputed']}, arbitrated {settled['arbitrated']})"),
            row("packs", "to arbitrate", str(len(disputes))),
            row("packs", "to refill (all their packs back)", str(len(need)))]


def stale(cfg):
    """Outputs older than their inputs.

    Args:
        cfg (dict): Project config.

    Returns:
        list[dict]: One row per checked output (a problem when stale).
    """
    out_dir, gen = Path(cfg["drive_detection"]["dir"]), int(cfg["drive_detection"]["gen"])
    review_dir = Path(cfg["review"]["dir"])
    events = out_dir / "events.csv"
    report = Path("results/survey") / f"audit_full_gen{gen}.csv"
    verdicts = [review_dir / f"{audit_queue_name(kind, drive, gen)}_judgments.csv"
                for drive in cfg["survey"]["drives"] for kind in ("audit", "presence")]
    page = Path(cfg["viz"]["out"])
    checks = [(events, [out_dir / "raw"], "detect_drive.py --post-only"),
              (report, verdicts, "audit_events.py report"),
              (page, [events, report, Path(cfg["viz"]["template"])], "build_viz.py"),
              (Path("results/report/progress_full.pdf"), [Path("../HISTORY.md")], "make_report.py")]
    rows = []
    for output, inputs, command in checks:
        made, latest = mtime(output), newest(inputs)
        if made is None:
            rows.append(row("stale", str(output), "missing", f"missing: run {command}" if latest else ""))
        elif latest and latest > made:
            rows.append(row("stale", str(output), f"older than its inputs ({made:%Y-%m-%d %H:%M})", f"run {command}"))
        else:
            rows.append(row("stale", str(output), f"up to date ({made:%Y-%m-%d %H:%M})"))
    return rows


def local(cfg):
    """Files kept only on this computer (never in git): back them up.

    Args:
        cfg (dict): Project config.

    Returns:
        list[dict]: Status rows.
    """
    packs_dir = Path(cfg["review_packs"]["dir"])
    received = sorted((packs_dir / "received").glob("*.csv"))
    return [row("local", "reviewer table", "present" if (packs_dir / "reviewers.csv").exists() else "absent"),
            row("local", "received exports", f"{len(received)} files"),
            row("local", "session log", "present" if Path("../.claude/session-log.md").exists() else "absent")]


def status_rows(cfg, sections=SECTIONS):
    """Every status row of the chosen sections (also used by make_report.py).

    Args:
        cfg (dict): Project config.
        sections (list[str]): Sections to compute.

    Returns:
        list[dict]: Rows with section, item, value, problem.
    """
    makers = {"generations": generations, "survey": survey, "audit": audit, "packs": packs, "stale": stale,
              "local": local}
    return [r for section in sections for r in makers[section](cfg)]


def main():
    """CLI entry point: print the status (or only the problems)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--section", choices=SECTIONS, action="append", help="only this section (repeatable)")
    parser.add_argument("--problems", action="store_true", help="print only what needs action; nothing if all is fine")
    args = parser.parse_args()
    rows = status_rows(load(args.config), args.section or SECTIONS)
    if args.problems:
        for r in rows:
            if r["problem"]:
                print(f"{r['section']}: {r['item']}: {r['problem']}")
        return
    current = None
    for r in rows:
        if r["section"] != current:
            current = r["section"]
            print(f"{current}")
        print(f"  {r['item']:<34} {r['value']}" + (f"   <- {r['problem']}" if r["problem"] else ""))


if __name__ == "__main__":
    main()
