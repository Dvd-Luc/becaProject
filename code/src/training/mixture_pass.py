"""Second labelling pass on the XC training recordings, for Drumming + Song heard together.

    python src/training/mixture_pass.py list --dry-run     # the recordings the pass would reopen
    python src/training/mixture_pass.py list               # freeze the list and the labels as they are now
    python src/tools/annotator.py --only data/mixture_pass/list.csv   # reopen them (GUI), over several sessions
    python src/training/mixture_pass.py status             # recordings done, boxes added so far
    python src/training/mixture_pass.py report --dry-run   # changes and shares, write nothing
    python src/training/mixture_pass.py report             # write the change log and the shares

Why: when Drumming and Song were both audible, Drumming may have been labelled alone. Every
training clip then teaches the model "no Song here", and windows holding both sounds
(mixed windows) are rejected when clips are cut, so the model never learns mixtures. The
pass reopens every training recording with a Drumming box (then those with Song only) to
add the missing boxes. Boxes may overlap: a Song box over part of a Drumming box means both
were audible there. A stretch you cannot decide gets an Unsure box (key 5): no clip is cut
from it.

list    Freezes <mixtures.pass_dir>/list.csv: the training label files with a Drumming box
        (group drumming) first, then those with Song but no Drumming (group song_only), each
        group in a seeded random order (mixtures.seed), with the recordist and box counts.
        Copies each listed label file as it is now to <pass_dir>/before/: the reference the
        report compares with. Reused as is afterwards; --force freezes it again, refused
        once the pass has started (annotator.py --only wrote list_done.csv).
status  Recordings saved in the pass, per group, and boxes added or removed so far.
report  For the recordings saved in the pass, compares each label file with its copy in
        before/: boxes added or removed -> <pass_dir>/changes.csv. Then the shares, with
        95 % intervals from resampling recordists (mixtures.boot resamples):
          Drumming boxes that gained an overlapping Song box (count, and seconds covered)
          Song boxes that gained an overlapping Drumming box
        -> <mixtures.results_dir>/label_pass.csv. It also prints the XC test v2 decision,
        fixed before the pass: a second blind pass on the test set only if the share of
        Drumming boxes that gained Song is >= mixtures.v2_gate, once every recording of the
        drumming group is done.

Writes:
    <mixtures.pass_dir>/list.csv, list_settings.json, before/<stem>.txt      (list)
    <mixtures.pass_dir>/changes.csv, <mixtures.results_dir>/label_pass.csv    (report)
    (annotator.py --only writes <mixtures.pass_dir>/list_done.csv)

Run from code/.
"""
import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import load
from common.io import read_dicts, write_dicts
from common.labels import read_labels
from tools.annotator import done_files, done_log_path

DRUM, SONG = "Drumming", "Song"
LIST_HEADER = ["order", "group", "file", "stem", "recordist", "n_drumming", "n_song"]
CHANGE_HEADER = ["file", "recordist", "action", "label", "start", "end"]
RESULT_HEADER = ["boxes", "gained", "recordings_done", "recordists", "n_boxes", "n_gained", "share",
                 "ci_low", "ci_high", "seconds", "seconds_gained", "share_seconds", "ci_low_seconds",
                 "ci_high_seconds"]


def pass_paths(cfg):
    """Paths of the pass.

    Args:
        cfg (dict): The whole project config (mixtures section).

    Returns:
        dict[str, Path]: list, settings, before, done, changes, results.
    """
    pass_dir = Path(cfg["mixtures"]["pass_dir"])
    return {"list": pass_dir / "list.csv", "settings": pass_dir / "list_settings.json",
            "before": pass_dir / "before", "done": done_log_path(pass_dir / "list.csv"),
            "changes": pass_dir / "changes.csv",
            "results": Path(cfg["mixtures"]["results_dir"]) / "label_pass.csv"}


def boxes(path):
    """The boxes of a label file, times rounded to the millisecond (so rewrites compare equal).

    Args:
        path (Path): Audacity label file.

    Returns:
        list[tuple[float, float, str]]: (start, end, label), sorted.
    """
    return sorted((round(start, 3), round(end, 3), label) for start, end, label in read_labels(path))


def candidates(cfg):
    """The training recordings to reopen, in pass order.

    Args:
        cfg (dict): The whole project config (annotator, xc, mixtures sections).

    Returns:
        list[dict]: Rows keyed by LIST_HEADER: group drumming first, then song_only, each in a
            seeded random order.

    Raises:
        SystemExit: If a label file has no recording in the XC metadata.
    """
    annot = cfg["annotator"]
    file_col, rec_col = annot.get("file_col", "file-name"), cfg["xc"].get("rec_col", "rec")
    meta = {Path(row[file_col]).stem: row for row in read_dicts(annot["metadata_csv"])}
    groups = {"drumming": [], "song_only": []}
    for label_path in sorted(Path(annot["labels_dir"]).glob("*.txt")):
        counts = Counter(label for _, _, label in boxes(label_path))
        group = "drumming" if counts[DRUM] else "song_only" if counts[SONG] else None
        if group is None:
            continue
        if label_path.stem not in meta:
            raise SystemExit(f"{label_path.name}: no recording with this stem in {annot['metadata_csv']}")
        row = meta[label_path.stem]
        groups[group].append({"group": group, "file": row[file_col].strip(), "stem": label_path.stem,
                              "recordist": row.get(rec_col, "").strip(), "n_drumming": counts[DRUM],
                              "n_song": counts[SONG]})
    rng = random.Random(cfg["mixtures"]["seed"])
    rows = []
    for group in ("drumming", "song_only"):
        rng.shuffle(groups[group])
        rows += groups[group]
    for order, row in enumerate(rows, start=1):
        row["order"] = order
    return rows


def run_list(cfg, dry_run, force):
    """list: freeze the recordings to reopen and a copy of their labels.

    Args:
        cfg (dict): The whole project config.
        dry_run (bool): Print the list, write nothing.
        force (bool): Freeze again over an existing list (refused once the pass has started).

    Raises:
        SystemExit: If --force is used after recordings were saved in the pass.
    """
    paths = pass_paths(cfg)
    if paths["list"].exists() and not force:
        rows = read_dicts(paths["list"])
        print(f"{paths['list']} frozen already ({len(rows)} recordings): reused as is (--force to freeze again)")
        return
    if force and paths["done"].exists():
        raise SystemExit(f"the pass has started ({paths['done']} exists): the list and before/ are the "
                         "reference of the report and cannot be frozen again")
    rows = candidates(cfg)
    per_group = Counter(row["group"] for row in rows)
    n_boxes = {label: sum(int(row[key]) for row in rows) for label, key in ((DRUM, "n_drumming"), (SONG, "n_song"))}
    print(f"{len(rows)} recordings: {per_group['drumming']} with Drumming boxes (first), "
          f"{per_group['song_only']} with Song only; boxes: Drumming {n_boxes[DRUM]}, Song {n_boxes[SONG]}; "
          f"{len({row['recordist'] for row in rows})} recordists; order seeded (mixtures.seed {cfg['mixtures']['seed']})")
    if dry_run:
        print("nothing written (--dry-run)")
        return
    write_dicts(paths["list"], LIST_HEADER, rows)
    shutil.rmtree(paths["before"], ignore_errors=True)
    paths["before"].mkdir(parents=True)
    labels_dir = Path(cfg["annotator"]["labels_dir"])
    for row in rows:
        shutil.copy2(labels_dir / f"{row['stem']}.txt", paths["before"] / f"{row['stem']}.txt")
    paths["settings"].write_text(json.dumps({"frozen": datetime.now().isoformat(timespec="seconds"),
                                             "seed": cfg["mixtures"]["seed"], "labels_dir": str(labels_dir),
                                             "recordings": len(rows), "per_group": dict(per_group)}, indent=2)
                                 + "\n", encoding="utf-8")
    print(f"wrote {paths['list']}, {paths['settings']}, {paths['before']}/ ({len(rows)} label files)")
    print(f"next: python src/tools/annotator.py --only {paths['list']}")


def changes_of(cfg, rows):
    """Boxes added and removed in each listed recording, against its copy in before/.

    Args:
        cfg (dict): The whole project config.
        rows (list[dict]): List rows (recordings to compare).

    Returns:
        dict[str, dict]: stem -> {"before": boxes, "added": boxes, "removed": boxes}.
    """
    before_dir, labels_dir = pass_paths(cfg)["before"], Path(cfg["annotator"]["labels_dir"])
    result = {}
    for row in rows:
        before = boxes(before_dir / f"{row['stem']}.txt")
        after = boxes(labels_dir / f"{row['stem']}.txt")
        result[row["stem"]] = {"before": before, "added": sorted(set(after) - set(before)),
                               "removed": sorted(set(before) - set(after))}
    return result


def covered_seconds(start, end, others):
    """Seconds of [start, end] covered by the union of other boxes.

    Args:
        start (float): Box start, s.
        end (float): Box end, s.
        others (list[tuple[float, float, str]]): Boxes (only their times are used).

    Returns:
        float: Covered seconds (overlaps between the other boxes counted once).
    """
    spans = sorted((max(start, other_start), min(end, other_end)) for other_start, other_end, _ in others
                   if min(end, other_end) > max(start, other_start))
    total, reach = 0.0, start
    for span_start, span_end in spans:
        if span_end > reach:
            total += span_end - max(span_start, reach)
            reach = span_end
    return total


def gained_counts(changes, target, other):
    """Per recording: the target's boxes (as they were before) and those that gained an `other` box.

    Args:
        changes (dict): changes_of output.
        target (str): Class of the boxes looked at (e.g. Drumming).
        other (str): Class of the new boxes (e.g. Song).

    Returns:
        dict[str, tuple[int, int, float, float]]: stem -> (boxes, boxes gained, seconds, seconds covered).
    """
    counts = {}
    for stem, change in changes.items():
        new_other = [box for box in change["added"] if box[2] == other]
        n_boxes = n_gained = 0
        seconds = covered = 0.0
        for start, end, label in change["before"]:
            if label != target:
                continue
            gain = covered_seconds(start, end, new_other)
            n_boxes += 1
            n_gained += gain > 0
            seconds += end - start
            covered += gain
        counts[stem] = (n_boxes, n_gained, seconds, covered)
    return counts


def share_interval(counts, recordist_of, n_boot, seed):
    """Shares of boxes and seconds gained, with 95 % intervals from resampling recordists.

    Args:
        counts (dict): gained_counts output.
        recordist_of (dict[str, str]): stem -> recordist.
        n_boot (int): Bootstrap resamples.
        seed (int): Seed of the resampling.

    Returns:
        dict[str, float]: share, ci_low, ci_high, share_seconds, ci_low_seconds, ci_high_seconds
            (NaN when there is no box).
    """
    by_recordist = defaultdict(lambda: np.zeros(4))
    for stem, values in counts.items():
        by_recordist[recordist_of[stem]] += np.array(values, float)
    table = np.array(list(by_recordist.values())) if by_recordist else np.zeros((0, 4))

    def shares(rows):
        """Box and seconds shares of a set of recordist rows.

        Args:
            rows (numpy.ndarray): Recordist rows (boxes, gained, seconds, covered).

        Returns:
            tuple[float, float]: (share of boxes, share of seconds), NaN when empty.
        """
        total = rows.sum(axis=0)
        return (total[1] / total[0] if total[0] else np.nan, total[3] / total[2] if total[2] else np.nan)

    share, share_seconds = shares(table)
    rng = np.random.default_rng(seed)
    boot = np.array([shares(table[rng.integers(0, len(table), len(table))]) for _ in range(n_boot)]) \
        if len(table) and n_boot else np.full((1, 2), np.nan)
    low, high = np.nanpercentile(boot, [2.5, 97.5], axis=0) if np.isfinite(boot).any() else ([np.nan] * 2,) * 2
    return {"share": share, "ci_low": low[0], "ci_high": high[0],
            "share_seconds": share_seconds, "ci_low_seconds": low[1], "ci_high_seconds": high[1]}


def load_pass(cfg):
    """The frozen list and the recordings saved in the pass so far.

    Args:
        cfg (dict): The whole project config.

    Returns:
        tuple[list[dict], list[dict]]: (all list rows, rows of the recordings saved in the pass).

    Raises:
        SystemExit: If the list was not frozen yet.
    """
    paths = pass_paths(cfg)
    if not paths["list"].exists():
        raise SystemExit(f"{paths['list']} not found: run mixture_pass.py list first")
    rows = read_dicts(paths["list"])
    done = done_files(paths["list"])
    return rows, [row for row in rows if row["file"] in done]


def run_status(cfg):
    """status: recordings saved in the pass and boxes changed so far.

    Args:
        cfg (dict): The whole project config.
    """
    rows, done = load_pass(cfg)
    total, finished = Counter(row["group"] for row in rows), Counter(row["group"] for row in done)
    print("recordings saved in the pass: " + ", ".join(f"{group} {finished[group]}/{total[group]}" for group in total))
    changes = changes_of(cfg, rows)
    added = Counter(box[2] for change in changes.values() for box in change["added"])
    removed = Counter(box[2] for change in changes.values() for box in change["removed"])
    print(f"boxes added: {dict(added) or 'none'}; removed: {dict(removed) or 'none'} "
          f"(all listed recordings; the report counts saved ones only)")


def run_report(cfg, dry_run):
    """report: change log and shares of boxes that gained the other class.

    Args:
        cfg (dict): The whole project config.
        dry_run (bool): Print, write nothing.
    """
    paths, mix_cfg = pass_paths(cfg), cfg["mixtures"]
    rows, done = load_pass(cfg)
    changes = changes_of(cfg, done)
    recordist_of = {row["stem"]: row["recordist"] for row in rows}
    file_of = {row["stem"]: row["file"] for row in rows}
    change_rows = [{"file": file_of[stem], "recordist": recordist_of[stem], "action": action, "label": label,
                    "start": f"{start:.3f}", "end": f"{end:.3f}"}
                   for stem, change in changes.items() for action in ("added", "removed")
                   for start, end, label in change[action]]
    results, exact_share = [], {}
    for target, other in ((DRUM, SONG), (SONG, DRUM)):
        counts = gained_counts(changes, target, other)
        totals = np.array(list(counts.values()), float).sum(axis=0) if counts else np.zeros(4)
        interval = share_interval(counts, recordist_of, mix_cfg["boot"], mix_cfg["seed"])
        exact_share[target] = interval["share"]                  # the gate uses it unrounded
        results.append({"boxes": target, "gained": other, "recordings_done": len(done),
                        "recordists": len({recordist_of[stem] for stem in counts}),
                        "n_boxes": int(totals[0]), "n_gained": int(totals[1]), "seconds": f"{totals[2]:.1f}",
                        "seconds_gained": f"{totals[3]:.1f}",
                        **{key: f"{value:.3f}" for key, value in interval.items()}})
    print(f"{len(done)} of {len(rows)} listed recordings saved in the pass; "
          f"{sum(row['action'] == 'added' for row in change_rows)} boxes added, "
          f"{sum(row['action'] == 'removed' for row in change_rows)} removed")
    for row in results:
        print(f"  {row['boxes']} boxes that gained {row['gained']}: {row['n_gained']}/{row['n_boxes']} = "
              f"{row['share']} [{row['ci_low']}, {row['ci_high']}]; seconds {row['seconds_gained']}/{row['seconds']} "
              f"= {row['share_seconds']} [{row['ci_low_seconds']}, {row['ci_high_seconds']}]")
    drumming_rows = [row for row in rows if row["group"] == "drumming"]
    drumming_done = [row for row in done if row["group"] == "drumming"]
    share = exact_share[DRUM]
    if len(drumming_done) < len(drumming_rows):
        print(f"XC test v2 decision: not yet ({len(drumming_done)} of {len(drumming_rows)} drumming recordings done)")
    else:
        verdict = "TRIGGERED: blind mixture pass on the XC test set (v2)" if share >= mix_cfg["v2_gate"] \
            else "not triggered: the XC test set stays v1"
        print(f"XC test v2 decision (gate {mix_cfg['v2_gate']:.2f}, fixed before the pass): share {share:.3f} -> {verdict}")
    if dry_run:
        print("nothing written (--dry-run)")
        return
    write_dicts(paths["changes"], CHANGE_HEADER, change_rows)
    write_dicts(paths["results"], RESULT_HEADER, results)
    print(f"wrote {paths['changes']}, {paths['results']}")


def main():
    """CLI entry point: list, status or report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["list", "status", "report"])
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--dry-run", action="store_true", help="show what would happen, write nothing")
    parser.add_argument("--force", action="store_true", help="list: freeze again (only before the pass starts)")
    args = parser.parse_args()
    cfg = load(args.config)
    if "mixtures" not in cfg:
        raise SystemExit(f"no 'mixtures' section in {args.config}")
    if args.command == "list":
        run_list(cfg, args.dry_run, args.force)
    elif args.command == "status":
        run_status(cfg)
    else:
        run_report(cfg, args.dry_run)


if __name__ == "__main__":
    main()
