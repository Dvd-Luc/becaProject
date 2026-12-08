"""Build a corrected version of the XC training clips from the label changes, without re-cutting.

    python src/training/update_clips.py --dry-run     # what would change, per class and reason; write nothing
    python src/training/update_clips.py               # build clips_update.out (outputs/clips_v2)
    python src/training/update_clips.py --force       # rebuild it (refused once a generation used it)

Why: outputs/clips (v1) was cut in November from the labels as they were then, with options
not all recorded, so it is never re-cut. Labels changed since (the mixture label pass, the
team's consensus corrections): some v1 clips are now wrong (a deleted box, a relabelled box,
another class now inside the window, a Noise window lying on a new box) and new boxes have no
clips. This script links v1 into a new version and fixes only what the changes touch. v1 is
never modified, so gens 0-3 can still be rebuilt exactly (make_generation.py --as-of).

Recordings updated: those named in the change logs (clips_update.changes:
data/mixture_pass/changes.csv and data/annotation_labels/corrections.csv, 'file' column).
For each, against its current label file:
  keep    a clip whose box is still there (same label, start and end within 1.5 ms) and
          whose window no other class overlaps by more than foreign_tol; a Noise clip still
          at least noise_margin s away from every box
  remove  every other clip, with the reason: box deleted, box changed (same label, other
          start / end), box relabelled, new foreign overlap (then the box is cut again from
          scratch, its other clips removed as "box re-cut"), noise under a label
  cut     the boxes the logs add or relabel (changes.csv 'added', corrections.csv 'new') that
          kept no clip, and the boxes cut again: the rules of the original cut
          (make_training_clips.py): runs windows per box, a chain along a box longer than 3 s
          (tau, max_overlap), windows holding another class rejected (foreign_tol), Unsure
          boxes give no clip; seeded per recording (clips_update.seed)
Every other recording keeps its clips unchanged. Clips are hard links to the base version
(no disk space used); only new clips are new files. No new Noise windows are drawn.

A version is frozen once a generation is built from it (generations.base_clips, recorded as
base_clips in generations.dir/gen_K/info.csv): --force is then refused. Later changes go to
a new version: set clips_update.base to the last version and clips_update.out to a new folder
(outputs/clips_v3); boxes that already have clips there are not cut again.

Writes, under clips_update.out:
    <class>/<recording>_<start>s.wav   clips (hard links to the base version, or new files)
    metadata.csv                       as v1's: recording, label, win_start, win_end,
                                       call_start, call_end, kind, clip
    changes.csv                        recording, label, action (removed / added), reason,
                                       win_start, call_start, call_end, clip
    settings.json                      clips_update settings, change logs read, counts, time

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

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_folds import place
from make_training_clips import (
    AUDIO_EXT,
    SKIP_LABELS,
    WIN,
    clip_path,
    has_conflict,
    long_windows,
    overlap,
    safe,
    save_clip,
    short_window,
)

from common.config import load
from common.io import read_dicts, write_dicts
from common.labels import read_labels

NOISE = "Noise"
BOX_TOL = 1.5e-3                  # seconds: change logs and metadata.csv round boxes to 1 ms
META_HEADER = ["recording", "label", "win_start", "win_end", "call_start", "call_end", "kind", "clip"]
CHANGE_HEADER = ["recording", "label", "action", "reason", "win_start", "call_start", "call_end", "clip"]


def same_box(start, end, other_start, other_end):
    """True if two boxes have the same start and end, to the change logs' precision.

    Args:
        start (float): First box start, seconds.
        end (float): First box end, seconds.
        other_start (float): Second box start, seconds.
        other_end (float): Second box end, seconds.

    Returns:
        bool: Whether both ends agree within BOX_TOL.
    """
    return abs(start - other_start) <= BOX_TOL and abs(end - other_end) <= BOX_TOL


def logged_boxes(change_paths):
    """Boxes the change logs add or relabel, per recording stem.

    Args:
        change_paths (list[str | Path]): Change logs: a mixture-pass changes.csv (file, action,
            label, start, end) or a corrections.csv (file, start, end, new). Missing files are
            skipped.

    Returns:
        tuple[dict[str, list[tuple[float, float, str]]], dict[str, int]]: (start, end, label)
            per recording stem, and the rows read per log path.
    """
    boxes, n_rows = defaultdict(list), {}
    for path in change_paths:
        if not Path(path).exists():
            n_rows[str(path)] = 0
            continue
        rows = read_dicts(path)
        n_rows[str(path)] = len(rows)
        for row in rows:
            stem = Path(row["file"]).stem
            if "action" in row:                                          # mixture pass log
                if row["action"] == "added":
                    boxes[stem].append((float(row["start"]), float(row["end"]), row["label"]))
                else:
                    boxes.setdefault(stem, [])                           # removals: recording only
            else:                                                        # corrections.csv
                boxes[stem].append((float(row["start"]), float(row["end"]), row["new"]))
    return dict(boxes), n_rows


def find_box(labels, label, start, end):
    """Index of the box with this label, start and end.

    Args:
        labels (list[tuple[float, float, str]]): Boxes of the recording.
        label (str): Wanted label.
        start (float): Wanted start, seconds.
        end (float): Wanted end, seconds.

    Returns:
        int | None: Index in labels, or None.
    """
    for idx, (box_start, box_end, box_label) in enumerate(labels):
        if box_label == label and same_box(start, end, box_start, box_end):
            return idx
    return None


def missing_reason(labels, label, start, end):
    """Why a clip's box is no longer in the labels.

    Args:
        labels (list[tuple[float, float, str]]): Current boxes of the recording.
        label (str): The clip's class.
        start (float): Its box start, seconds.
        end (float): Its box end, seconds.

    Returns:
        str: "box relabelled", "box changed" or "box deleted".
    """
    if any(same_box(start, end, box_start, box_end) for box_start, box_end, _ in labels):
        return "box relabelled"
    if any(box_label == label and overlap(start, end, box_start, box_end) > 0
           for box_start, box_end, box_label in labels):
        return "box changed"
    return "box deleted"


def review_clips(clip_rows, labels, settings):
    """Sort one recording's clips into kept and removed, and find the boxes to cut again.

    Args:
        clip_rows (list[dict]): The recording's rows of the base metadata.csv.
        labels (list[tuple[float, float, str]]): Its current boxes.
        settings (dict): clips_update section (foreign_tol, noise_margin).

    Returns:
        tuple[list[dict], list[tuple[dict, str]], set[int]]: kept rows, (removed row, reason),
            and the indices of boxes to cut again from scratch (new foreign overlap).
    """
    verdicts, recut = [], set()
    for row in clip_rows:
        win_start = float(row["win_start"])
        if row["label"] == NOISE and row["kind"] == "noise":
            margin = settings["noise_margin"] - BOX_TOL                  # metadata.csv rounds to 1 ms
            clear = all(overlap(win_start, win_start + WIN, start - margin, end + margin) == 0
                        for start, end, _ in labels)
            verdicts.append((row, None if clear else "noise under a label", None))
            continue
        idx = find_box(labels, row["label"], float(row["call_start"]), float(row["call_end"]))
        if idx is None:
            reason = missing_reason(labels, row["label"], float(row["call_start"]), float(row["call_end"]))
            verdicts.append((row, reason, None))
        elif has_conflict(win_start, idx, labels, settings["foreign_tol"]):
            verdicts.append((row, "new foreign overlap", idx))
            recut.add(idx)
        else:
            verdicts.append((row, None, idx))
    kept, removed = [], []
    for row, reason, idx in verdicts:
        if reason is None and idx in recut:
            reason = "box re-cut"
        if reason is None:
            kept.append(row)
        else:
            removed.append((row, reason))
    return kept, removed, recut


def cut_boxes(audio_path, labels, box_ids, taken, settings, rng):
    """Draw the windows of some boxes with the rules of the original cut.

    Args:
        audio_path (Path): Recording.
        labels (list[tuple[float, float, str]]): Its current boxes.
        box_ids (list[int]): Indices of the boxes to cut, in label-file order.
        taken (set[str]): "<class>/<clip name>" already used (kept clips): a window drawn
            on one of them is skipped, as a window drawn twice.
        settings (dict): clips_update section (runs, tau, max_overlap, foreign_tol).
        rng (random.Random): Generator of this recording.

    Returns:
        list[dict]: New metadata rows, with "_folder" (class folder name) and "_name".
    """
    info = sf.info(audio_path)
    rec_len = info.frames / info.samplerate
    new_rows = []
    for idx in box_ids:
        start, end, label = labels[idx]
        if label in SKIP_LABELS or end <= start:
            continue
        for _ in range(settings["runs"]):
            if end - start <= WIN:
                starts, kind = short_window(idx, labels, rec_len, rng, settings["foreign_tol"]), "short"
            else:
                starts, kind = long_windows(idx, labels, rec_len, rng, settings["tau"],
                                            settings["max_overlap"], settings["foreign_tol"]), "long"
            for win_start in starts:
                folder = safe(label)
                name = clip_path(audio_path, win_start, Path(folder)).name
                if f"{folder}/{name}" in taken:
                    continue
                taken.add(f"{folder}/{name}")
                new_rows.append({"recording": audio_path.name, "label": label,
                                 "win_start": f"{win_start:.3f}", "win_end": f"{win_start + WIN:.3f}",
                                 "call_start": f"{start:.3f}", "call_end": f"{end:.3f}", "kind": kind,
                                 "_folder": folder, "_name": name})
    return new_rows


def plan_update(base_rows, logged, labels_dir, audio_dir, settings):
    """Decide, recording by recording, which clips are kept, removed and cut.

    Args:
        base_rows (list[dict]): Rows of the base metadata.csv.
        logged (dict[str, list[tuple[float, float, str]]]): Logged boxes per recording stem.
        labels_dir (Path): Current label files (<stem>.txt).
        audio_dir (Path): Recordings.
        settings (dict): clips_update section.

    Returns:
        dict: "kept" (base rows), "removed" ((row, reason) pairs), "added" (new rows, with
            "_audio"), "updated" (stems), "stale" (logged boxes no longer in the labels),
            "warnings" (text).
    """
    audio_of = {path.stem: path for path in sorted(Path(audio_dir).iterdir())
                if path.suffix.lower() in AUDIO_EXT}
    rows_of = defaultdict(list)
    for row in base_rows:
        rows_of[Path(row["recording"]).stem].append(row)
    plan = {"kept": [], "removed": [], "added": [], "updated": [], "stale": [], "warnings": []}
    for stem, rows in rows_of.items():
        if stem not in logged:
            plan["kept"] += rows
    for stem in sorted(logged):
        label_path = Path(labels_dir) / f"{stem}.txt"
        if stem not in audio_of or not label_path.exists():
            plan["warnings"].append(f"{stem}: no {'audio' if stem not in audio_of else 'label file'}, "
                                    "its clips are kept unchanged")
            plan["kept"] += rows_of.get(stem, [])
            continue
        labels = read_labels(label_path)
        kept, removed, recut = review_clips(rows_of.get(stem, []), labels, settings)
        with_clips = {find_box(labels, row["label"], float(row["call_start"]), float(row["call_end"]))
                      for row in kept if row["kind"] != "noise"}
        to_cut = set(recut)
        for start, end, label in logged[stem]:
            idx = find_box(labels, label, start, end)
            if idx is None:
                plan["stale"].append(f"{stem} {label} {start:.3f}-{end:.3f}")
            elif idx not in with_clips:
                to_cut.add(idx)
        taken = {f"{Path(row['clip']).parent.name}/{Path(row['clip']).name}" for row in kept}
        rng = random.Random(f"{settings['seed']}-{stem}")
        added = cut_boxes(audio_of[stem], labels, sorted(to_cut), taken, settings, rng)
        for row in added:
            row["_audio"] = audio_of[stem]
        plan["kept"] += kept
        plan["removed"] += removed
        plan["added"] += added
        plan["updated"].append(stem)
    position = {id(row): i for i, row in enumerate(base_rows)}            # metadata.csv keeps the base order
    plan["kept"].sort(key=lambda row: position[id(row)])
    return plan


def generations_using(gens_dir, out_dir):
    """Generations whose info.csv records out_dir as their XC clips.

    Args:
        gens_dir (str | Path): generations.dir.
        out_dir (str | Path): A clip version folder.

    Returns:
        list[str]: Generation folder names, e.g. ["gen_4"].
    """
    users = []
    for info_path in sorted(Path(gens_dir).glob("gen_*/info.csv")):
        info = {row["key"]: row["value"] for row in read_dicts(info_path)}
        if info.get("base_clips") and Path(info["base_clips"]) == Path(out_dir):
            users.append(info_path.parent.name)
    return users


def print_summary(base_rows, plan, base_dir, out_dir):
    """Counts per class before and after, removals per reason, warnings.

    Args:
        base_rows (list[dict]): Rows of the base metadata.csv.
        plan (dict): plan_update() result.
        base_dir (str | Path): Base version folder.
        out_dir (str | Path): New version folder.
    """
    before = Counter(row["label"] for row in base_rows)
    removed = Counter(row["label"] for row, _ in plan["removed"])
    added = Counter(row["label"] for row in plan["added"])
    print(f"{len(plan['updated'])} recordings updated (named in the change logs); "
          f"{base_dir} -> {out_dir}")
    print(f"{'class':10s} {'before':>7s} {'removed':>8s} {'added':>6s} {'after':>6s}")
    for label in sorted(set(before) | set(added)):
        print(f"{label:10s} {before[label]:7d} {removed[label]:8d} {added[label]:6d} "
              f"{before[label] - removed[label] + added[label]:6d}")
    reasons = Counter(reason for _, reason in plan["removed"])
    if reasons:
        print("removed:", ", ".join(f"{reason} {n}" for reason, n in sorted(reasons.items())))
    if plan["stale"]:
        print(f"{len(plan['stale'])} logged boxes are no longer in the labels (changed again since), "
              f"e.g. {plan['stale'][0]}")
    for text in plan["warnings"]:
        print(f"warning: {text}")


def write_version(plan, base_dir, out_dir, settings, n_rows):
    """Link the kept clips, write the new ones, metadata.csv, changes.csv and settings.json.

    Args:
        plan (dict): plan_update() result.
        base_dir (Path): Base version folder.
        out_dir (Path): New version folder (absent).
        settings (dict): clips_update section.
        n_rows (dict[str, int]): Rows read per change log.
    """
    meta = []
    for row in plan["kept"]:
        folder, name = Path(row["clip"]).parent.name, Path(row["clip"]).name
        place(base_dir / folder / name, out_dir / folder / name, "hardlink")
        meta.append({**row, "clip": str(out_dir / folder / name)})
    changes = [{"recording": row["recording"], "label": row["label"], "action": "removed",
                "reason": reason, "win_start": row["win_start"], "call_start": row["call_start"],
                "call_end": row["call_end"], "clip": row["clip"]} for row, reason in plan["removed"]]
    for row in sorted(plan["added"], key=lambda new: (new["recording"], float(new["win_start"]))):
        audio = row["_audio"]
        sample_rate = sf.info(audio).samplerate
        clip = save_clip(audio, sample_rate, float(row["win_start"]), out_dir / row["_folder"])
        meta.append({col: row[col] for col in META_HEADER[:-1]} | {"clip": str(clip)})
        changes.append({col: row[col] for col in ("recording", "label", "win_start", "call_start", "call_end")}
                       | {"action": "added", "reason": "new or changed box", "clip": str(clip)})
    write_dicts(out_dir / "metadata.csv", META_HEADER, meta)
    write_dicts(out_dir / "changes.csv", CHANGE_HEADER, changes)
    record = {"built": datetime.now().isoformat(timespec="seconds"), "settings": settings,
              "change_logs": n_rows, "recordings_updated": len(plan["updated"]),
              "clips": len(meta), "removed": len(plan["removed"]), "added": len(plan["added"])}
    (out_dir / "settings.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")


def main():
    """CLI entry point: plan the update, print it, then build the new version."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--dry-run", action="store_true", help="show what would change, write nothing")
    parser.add_argument("--force", action="store_true",
                        help="rebuild an existing version (refused once a generation used it)")
    args = parser.parse_args()
    cfg = load(args.config)
    if "clips_update" not in cfg:
        raise SystemExit(f"no 'clips_update' section in {args.config}")
    settings = cfg["clips_update"]
    base_dir, out_dir = Path(settings["base"]), Path(settings["out"])
    if base_dir == out_dir:
        raise SystemExit("clips_update.base and clips_update.out must differ: the base is never changed")
    if not (base_dir / "metadata.csv").exists():
        raise SystemExit(f"{base_dir / 'metadata.csv'} not found")
    if out_dir.exists():
        users = generations_using(cfg["generations"]["dir"], out_dir)
        if users:
            raise SystemExit(f"{out_dir} was used by {', '.join(users)}: it is frozen. Set clips_update.base "
                             f"to it and clips_update.out to a new folder")
        if not args.force:
            raise SystemExit(f"{out_dir} exists: --force to rebuild it")

    logged, n_rows = logged_boxes(settings["changes"])
    base_rows = read_dicts(base_dir / "metadata.csv")
    plan = plan_update(base_rows, logged, cfg["annotator"]["labels_dir"], cfg["annotator"]["audio_dir"], settings)
    print_summary(base_rows, plan, base_dir, out_dir)
    if args.dry_run:
        print("nothing written (--dry-run)")
        return
    if out_dir.exists():
        shutil.rmtree(out_dir)                         # hard links only: the base is untouched
    write_version(plan, base_dir, out_dir, settings, n_rows)
    print(f"wrote {out_dir}/ ({len(plan['kept']) + len(plan['added'])} clips), metadata.csv, changes.csv, "
          "settings.json")


if __name__ == "__main__":
    main()
