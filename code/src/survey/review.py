"""Review survey detections: say what each item really is (a class, Noise or unsure).

    python src/survey/review.py --queue train --list     # build/show the queue, no GUI
    python src/survey/review.py --queue train            # judge the items still to do
    python src/survey/review.py --queue train --n 20     # only the next 20 this session
    python src/survey/review.py --queue test             # blind heldout test set
    python src/survey/review.py --queue train --gen 1 --list   # queue from gen 1's detections
    python src/survey/review.py --queue train --gen 1          # judge it (feeds gen 2)
    python src/survey/review.py --queue audit --drive D4       # blind audit of full-survey events
    python src/survey/review.py --queue presence --drive D4    # blind site-by-site presence check
    python src/survey/review.py --queue atlas --name rails     # blind: a sound_atlas.py search queue
    python src/survey/review.py --item <item_id> --list        # where an item is, its verdicts and linked items
    python src/survey/review.py --item <item_id> [<item_id> ...]   # re-judge items (train sites only)

Queues, each frozen on first use to <review.dir>/<queue>_queue.csv (delete the file to
re-sample it; existing judgments keep their item_id but may no longer be in the queue):

  train  train-split sites only; feeds the next model (make_generation.py)
         * events from detection.dir/events.csv (v0): review.events_per_class per
           predicted class, spread evenly over review.conf_bins (max_conf)
         * background: review.background_per_clip random 3 s windows per analysed clip,
           at least review.context_s away from any event (expected Noise)
  train_gen<K>  (--queue train --gen K) the same, from generations.dir/gen_K/detections
         (run detect.py --gen K --split train first), so gen K's own errors get judged
         for gen K+1. Items overlapping anything judged in the earlier train queues are
         skipped. Item ids start with gen<K>_. Files: train_gen<K>_{queue,judgments}.csv.
  test   heldout-split sites only; scores every model generation (evaluate.py)
         * 3 s windows on BirdNET's grid (0, 3, 6 s ...), stratified by the best v0
           score in detection.dir/raw over review.test_bins, review.test_per_bin per bin.
           <review.dir>/test_strata.csv keeps each bin's population for re-weighting.
         * BLIND: the prediction is never shown.
  audit_<drive>  (--queue audit --drive D4) a random sample of the full-survey events
         (detect_drive.py), drawn, frozen and cut into snippets by audit_events.py
         (sample, cut); not built here. BLIND like the test queue. The verdicts give the
         precision of all the events (audit_events.py report).
  presence_<drive>  (--queue presence --drive D4) the best events of each site x class
         not confirmed yet (audit_events.py presence, then cut). BLIND. The verdicts say
         at which sites each class is confirmed (audit_events.py report).
  atlas_<name>  (--queue atlas --name rails) train-site detections most similar to an
         example (sound_atlas.py search --queue), frozen there; not built here. BLIND.
         Training material for make_generation.py; never used to estimate precision.

Each judgment is appended to <review.dir>/<queue>_judgments.csv at once; the last one per
item wins, so `b` + another key corrects it. Items with a judgment are skipped next time.
--item re-opens judged items, each found in whichever queue holds it (e.g. wrong verdicts
heard in sound_atlas.py listen), shown like the rest of their queue (blind for audit,
presence, atlas). Train-site items only: the test queue and heldout items are blind test
sets, never re-judged. The new verdict is appended with the time it was given, so builds
made --as-of an earlier time are unchanged. Linked items get the same verdict: when
audit_events.py sample copied a verdict to a later generation's event (same file and
class, start within REUSE_S; time "copied:<queue>@..."), the copy and its source are one
sound judged once. Re-judging either one appends the verdict to both (and along chains),
time "linked:<queue of the item judged>@<time>" on the linked ones; --list shows them.

Keys
    1 2 3 ...   the item is this class (order of annotator.categories, as in annotator.py)
    0 / n       Noise
    y / Enter   the prediction is right (train queue only; background -> Noise)
    u           unsure (left out of training and evaluation)
    Space       play the item          c   play item with its context
    b           back to the previous item          q   quit (everything is saved)

Run from code/.
"""
import argparse
import csv
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import load
from common.io import read_dicts, write_dicts
from tools.annotator import compute_spectrogram

WIN = 3.0
QUEUE_HEADER = ["item_id", "kind", "clip_id", "site", "split", "period", "clip_path",
                "start_s", "end_s", "predicted", "max_conf", "stratum"]
JUDGE_HEADER = ["item_id", "clip_id", "start_s", "end_s", "kind", "predicted",
                "max_conf", "verdict", "time"]

AUDIT_PLAIN_GEN = 2             # the generation whose audit queues are named audit_<drive>
BLIND_QUEUES = ("test", "audit", "presence", "atlas")   # prediction hidden while judging
REUSE_S = 1.5                   # audit_events.py sample: an earlier gen's verdict is reused for an
                                # event of the same file and class starting this close
COPIED = "copied:"              # time-column prefix of a reused verdict (audit_events.py sample)
LINKED = "linked:"              # time-column prefix of a verdict given to a linked item (--item)


def audit_queue_name(kind, drive, gen):
    """Name of a full-survey audit or presence queue.

    Args:
        kind (str): "audit" or "presence".
        drive (str): Drive name.
        gen (int): Generation whose full-survey events the queue judges (drive_detection.gen).

    Returns:
        str: "audit_D1" for gen 2 (the first audited generation), "audit_gen3_D1" for later ones.
    """
    return f"{kind}_{drive}" if gen == AUDIT_PLAIN_GEN else f"{kind}_gen{gen}_{drive}"

NOISE, UNSURE = "Noise", "Unsure"


# ---------------------------------------------------------------- IO


def append_judgment(path, row):
    """Append one judgment to the judgments CSV (header written on first use).

    Args:
        path (Path): <review.dir>/<queue>_judgments.csv.
        row (dict): Judgment keyed by JUDGE_HEADER.
    """
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=JUDGE_HEADER)
        if new:
            writer.writeheader()
        writer.writerow(row)


def load_judgments(path):
    """Read the verdicts given so far.

    Args:
        path (Path): Judgments CSV (may not exist yet).

    Returns:
        dict[str, str]: item_id -> verdict; the last judgment of an item wins.
    """
    return {row["item_id"]: row["verdict"] for row in read_dicts(path)} if path.exists() else {}


def judgment_row(item, verdict, time_text):
    """One judgments-CSV row for a queue item.

    Args:
        item (dict): Queue row.
        verdict (str): A class name, "Noise" or "Unsure".
        time_text (str): Time column (ISO time, or "<origin>@<ISO time>").

    Returns:
        dict: Row keyed by JUDGE_HEADER.
    """
    return {"item_id": item["item_id"], "clip_id": item["clip_id"], "start_s": item["start_s"],
            "end_s": item["end_s"], "kind": item["kind"], "predicted": item["predicted"],
            "max_conf": item["max_conf"], "verdict": verdict, "time": time_text}


def judged_at(time_text):
    """When a verdict was given, from a judgments time column.

    The column holds an ISO time ("2026-11-25T17:35:53"), or "<origin>@<ISO time>" for
    verdicts written by other tools ("copied:audit_D4@...", "pack:R01+R02@...",
    "disputed:...@...", "arbitrated:R03@...", "linked:audit_D2@...").

    Args:
        time_text (str): Time column of a judgment row.

    Returns:
        str: "YYYY-MM-DDTHH:MM:SS", comparable as text ("" when empty).
    """
    return (time_text or "").rsplit("@", 1)[-1].strip()[:19]


def classes_from(cfg):
    """Classes in annotator key order, checked against the model's labels.

    Args:
        cfg (dict): The whole project config.

    Returns:
        list[str]: Class names; key 1 is the first. Falls back to the model's label
            order when annotator.categories does not cover the model labels.
    """
    model = Path(cfg["detection"]["model"])
    labels = [line.strip() for line in model.with_name(model.stem + "_Labels.txt")
              .read_text(encoding="utf-8").splitlines() if line.strip()]
    classes = [category for category in cfg.get("annotator", {}).get("categories", []) if category in labels]
    if sorted(classes) != sorted(labels):
        print(f"note: annotator.categories do not cover the model labels {labels}; "
              f"using the model order")
        classes = labels
    return classes


# ---------------------------------------------------------------- queues
def window_row(kind, clip, start, stratum, predicted="", max_conf=""):
    """Queue row for one 3 s window (background or test item) of a manifest clip.

    Args:
        kind (str): "background" or "test".
        clip (dict): Manifest row of the clip.
        start (float): Window start in seconds.
        stratum (str): Stratum name stored in the queue.
        predicted (str): Expected class ("Noise" for background, "" for test).
        max_conf (str): v0 best score, formatted ("" if not relevant).

    Returns:
        dict[str, str]: Row keyed by QUEUE_HEADER.
    """
    return {"item_id": f"{kind}_{clip['clip_id']}_{start:.0f}", "kind": kind,
            "clip_id": clip["clip_id"], "site": clip["site"], "split": clip["split"],
            "period": clip["period"], "clip_path": clip["clip_path"],
            "start_s": f"{start:.1f}", "end_s": f"{start + WIN:.1f}",
            "predicted": predicted, "max_conf": max_conf, "stratum": stratum}


def analysed_clips(manifest, raw_dir, split):
    """Manifest clips of one split that have a raw BirdNET result.

    Args:
        manifest (list[dict]): Manifest rows.
        raw_dir (Path): detection.dir/raw.
        split (str): "train" or "heldout".

    Returns:
        list[dict]: The matching manifest rows.
    """
    return [clip for clip in manifest if clip["split"] == split
            and (raw_dir / f"{clip['clip_id']}.BirdNET.results.csv").exists()]


def judged_spans(review_dir, queues):
    """Time spans already judged in earlier train queues, per clip.

    Args:
        review_dir (Path): Review folder.
        queues (list[str]): Queue names (e.g. ["train"]).

    Returns:
        dict[str, list[tuple[float, float]]]: clip_id -> [(start s, end s)] of judged items.
    """
    spans = defaultdict(list)
    for queue in queues:
        queue_path = review_dir / f"{queue}_queue.csv"
        if not queue_path.exists():
            continue
        judged = load_judgments(review_dir / f"{queue}_judgments.csv")
        for row in read_dicts(queue_path):
            if row["item_id"] in judged:
                spans[row["clip_id"]].append((float(row["start_s"]), float(row["end_s"])))
    return spans


def build_train(cfg, manifest, rng, detection_dir=None, id_prefix="", skip_spans=None):
    """Build a train queue: stratified events plus background windows.

    Events (train sites) are drawn per predicted class, evenly over review.conf_bins,
    topped up from other bins when one is short. Background = review.background_per_clip
    random grid windows per analysed clip, at least context_s away from any event.

    Args:
        cfg (dict): The whole project config.
        manifest (list[dict]): Manifest rows.
        rng (random.Random): Seeded generator.
        detection_dir (Path | None): Detections to sample from (default detection.dir,
            i.e. v0; generations.dir/gen_K/detections for --gen K).
        id_prefix (str): Prefix of the item ids (e.g. "gen1_"), unique across queues.
        skip_spans (dict | None): clip_id -> judged (start, end) spans; events and
            background windows overlapping them are not queued again.

    Returns:
        tuple[list[dict], None]: (queue rows keyed by QUEUE_HEADER, no strata).
    """
    review_cfg, detection_cfg = cfg["review"], cfg["detection"]
    detection_dir = Path(detection_dir or detection_cfg["dir"])
    skip_spans = skip_spans or {}

    def already_judged(clip_id, start, end):
        """True if [start, end] overlaps an item judged in an earlier queue.

        Args:
            clip_id (str): Manifest clip id.
            start (float): Start, seconds.
            end (float): End, seconds.

        Returns:
            bool: Whether the span overlaps a judged span of that clip.
        """
        return any(start < judged_end and end > judged_start
                   for judged_start, judged_end in skip_spans.get(clip_id, []))

    by_clip = {clip["clip_id"]: clip for clip in manifest}
    all_events = [event for event in read_dicts(detection_dir / "events.csv") if event["split"] == "train"]
    events = [event for event in all_events
              if not already_judged(event["clip_id"], float(event["start_s"]), float(event["end_s"]))]
    bins = review_cfg["conf_bins"]
    n_bins = len(bins) - 1
    def bin_of(conf):
        """Index of the conf_bins bin containing c (the last bin includes its upper edge).

        Args:
            conf (float): An event's max_conf.

        Returns:
            int | None: Bin index, None if c is outside the bins.
        """
        for i in range(n_bins):
            if bins[i] <= conf < bins[i + 1] or (i == n_bins - 1 and conf == bins[-1]):
                return i
        return None
    cells = defaultdict(list)
    for event in events:
        bin_idx = bin_of(float(event["max_conf"]))
        if bin_idx is not None:
            cells[(event["label"], bin_idx)].append(event)
    rows = []
    for label in sorted({event["label"] for event in events}):
        want = review_cfg["events_per_class"]
        pools = [rng.sample(cells[(label, bin_idx)], len(cells[(label, bin_idx)]))
                 for bin_idx in range(n_bins)]
        take = [0] * n_bins
        # spread evenly over the bins, then top up from the bins that still have events
        while want and any(take[bin_idx] < len(pools[bin_idx]) for bin_idx in range(n_bins)):
            for bin_idx in range(n_bins):
                if want and take[bin_idx] < len(pools[bin_idx]):
                    take[bin_idx] += 1
                    want -= 1
        for bin_idx in range(n_bins):
            for event in pools[bin_idx][:take[bin_idx]]:
                clip = by_clip[event["clip_id"]]
                item_id = f"{id_prefix}event_{event['clip_id']}_{event['label']}_{float(event['start_s']):.0f}"
                rows.append({"item_id": item_id,
                             "kind": "event", "clip_id": event["clip_id"], "site": event["site"],
                             "split": event["split"], "period": event["period"],
                             "clip_path": clip["clip_path"], "start_s": event["start_s"],
                             "end_s": event["end_s"], "predicted": event["label"],
                             "max_conf": event["max_conf"],
                             "stratum": f"{label}|{bins[bin_idx]}-{bins[bin_idx + 1]}"})
    event_spans = defaultdict(list)
    for event in all_events:                 # background stays away from every event
        event_spans[event["clip_id"]].append((float(event["start_s"]), float(event["end_s"])))
    context_s = review_cfg["context_s"]
    for clip in analysed_clips(manifest, detection_dir / "raw", "train"):
        n_win = int(float(clip["duration_s"]) // WIN)
        free = [k * WIN for k in range(n_win)
                if all(k * WIN + WIN <= ev_start - context_s or k * WIN >= ev_end + context_s
                       for ev_start, ev_end in event_spans[clip["clip_id"]])
                and not already_judged(clip["clip_id"], k * WIN, k * WIN + WIN)]
        for start in sorted(rng.sample(free, min(review_cfg["background_per_clip"], len(free)))):
            row = window_row("background", clip, start, "background", predicted=NOISE)
            row["item_id"] = id_prefix + row["item_id"]
            rows.append(row)
    return rows, None


def build_test(cfg, manifest, rng):
    """Build the blind test queue from heldout clips.

    Every 3 s grid window gets v0's best score over all classes (0 if absent from raw/),
    is put in a review.test_bins stratum, and review.test_per_bin windows are drawn per
    stratum.

    Args:
        cfg (dict): The whole project config.
        manifest (list[dict]): Manifest rows.
        rng (random.Random): Seeded generator.

    Returns:
        tuple[list[dict], list[dict]]: (queue rows keyed by QUEUE_HEADER,
            strata rows with stratum, population, sampled).
    """
    review_cfg, detection_cfg = cfg["review"], cfg["detection"]
    raw_dir = Path(detection_cfg["dir"]) / "raw"
    bins = review_cfg["test_bins"]
    n_bins = len(bins) - 1
    population = defaultdict(list)
    for clip in analysed_clips(manifest, raw_dir, "heldout"):
        best = defaultdict(float)
        for window in read_dicts(raw_dir / f"{clip['clip_id']}.BirdNET.results.csv"):
            k = round(float(window["Start (s)"]) / WIN)
            best[k] = max(best[k], float(window["Confidence"]))
        for k in range(int(float(clip["duration_s"]) // WIN)):
            conf = best.get(k, 0.0)
            bin_idx = next(i for i in range(n_bins) if conf < bins[i + 1] or i == n_bins - 1)
            population[bin_idx].append((clip, k * WIN, conf))
    rows, strata = [], []
    for bin_idx in range(n_bins):
        picked = rng.sample(population[bin_idx], min(review_cfg["test_per_bin"], len(population[bin_idx])))
        name = f"{bins[bin_idx]}-{bins[bin_idx + 1]}"
        strata.append({"stratum": name, "population": len(population[bin_idx]), "sampled": len(picked)})
        for clip, start, conf in sorted(picked, key=lambda entry: (entry[0]["clip_id"], entry[1])):
            rows.append(window_row("test", clip, start, name, max_conf=f"{conf:.4f}"))
    return rows, strata


def train_queue_names(gen):
    """Names of the train queues up to generation gen's detections.

    Args:
        gen (int): 0 for the first queue (v0 detections), K for gen K's detections.

    Returns:
        list[str]: ["train", "train_gen1", ..., "train_gen<gen>"].
    """
    return ["train"] + [f"train_gen{k}" for k in range(1, gen + 1)]


def get_queue(cfg, queue, review_dir, gen=0):
    """Return the frozen queue, building and saving it (shuffled) on first use.

    Args:
        cfg (dict): The whole project config.
        queue (str): "train", "train_gen<K>" or "test".
        review_dir (Path): Review folder.
        gen (int): For train_gen<K>: K, whose detections are sampled; items judged in
            the earlier train queues are skipped.

    Returns:
        list[dict]: Queue rows keyed by QUEUE_HEADER.

    Raises:
        SystemExit: If gen K's detections do not exist yet.
    """
    path = review_dir / f"{queue}_queue.csv"
    if path.exists():
        return read_dicts(path)
    if queue.startswith("atlas_"):
        raise SystemExit(f"{path} not found: run sound_atlas.py search --scope detections --queue "
                         f"--name {queue[len('atlas_'):]} first")
    if queue.startswith(("audit_", "presence_")):
        kind, drive = queue.split("_", 1)[0], queue.rsplit("_", 1)[1]
        command = "sample" if kind == "audit" else "presence"
        raise SystemExit(f"{path} not found: run audit_events.py {command} --drive {drive} first")
    manifest = read_dicts(Path(cfg["survey"]["dir"]) / "manifest.csv")
    rng = random.Random(f"{cfg['review']['seed']}-{queue}")
    if queue == "test":
        rows, strata = build_test(cfg, manifest, rng)
    elif gen:
        detection_dir = Path(cfg["generations"]["dir"]) / f"gen_{gen}" / "detections"
        if not (detection_dir / "events.csv").exists():
            raise SystemExit(f"{detection_dir / 'events.csv'} not found: run "
                             f"detect.py --gen {gen} --split train first")
        rows, strata = build_train(cfg, manifest, rng, detection_dir, id_prefix=f"gen{gen}_",
                                   skip_spans=judged_spans(review_dir, train_queue_names(gen - 1)))
    else:
        rows, strata = build_train(cfg, manifest, rng)
    rng.shuffle(rows)                       # any session of --n N gets a mix
    write_dicts(path, QUEUE_HEADER, rows)
    if strata:
        write_dicts(review_dir / "test_strata.csv", ["stratum", "population", "sampled"], strata)
    print(f"built {path}: {len(rows)} items")
    return rows


def find_item(review_dir, item_id):
    """The queue holding an item, for re-judging it (--item).

    Args:
        review_dir (Path): review.dir.
        item_id (str): Item id.

    Returns:
        tuple[str, dict]: (queue name, e.g. audit_D2, queue row).

    Raises:
        SystemExit: If no queue or several hold it, or it belongs to a blind test set (the
            test queue, a heldout site).
    """
    found = [(path.name[:-len("_queue.csv")], row) for path in sorted(review_dir.glob("*_queue.csv"))
             for row in read_dicts(path) if row["item_id"] == item_id]
    if not found:
        raise SystemExit(f"{item_id} is in no queue of {review_dir}")
    if len(found) > 1:
        raise SystemExit(f"{item_id} is in several queues: {', '.join(queue for queue, _ in found)}")
    queue, row = found[0]
    if queue == "test" or row.get("split") != "train":
        raise SystemExit(f"{item_id} ({queue}, {row.get('split') or 'test'} site) belongs to a blind test set: "
                         "never re-judged")
    return queue, row


def event_start(row):
    """Start of a queue item in its recording (audit items: snippet offset + start in the snippet).

    Args:
        row (dict): Queue row.

    Returns:
        float: Seconds from the start of the recording (clip_id).
    """
    return float(row.get("offset_s") or 0) + float(row["start_s"])


def link_groups(review_dir):
    """Items that share one verdict through copies, grouped.

    audit_events.py sample copies an earlier generation's verdict to a later generation's
    event of the same file and class starting within REUSE_S (time "copied:<queue>@...").
    The copy and its source are the same sound judged once, so a later verdict must reach
    both. The source is the judged item of <queue> with the same clip_id and predicted class
    nearest in start (as audit_events.py chose it). Chains (gen 4 copied from gen 3, copied
    from gen 2) join one group.

    Args:
        review_dir (Path): review.dir.

    Returns:
        tuple[dict, dict]: (groups, rows): groups maps (queue, item_id) to the sorted list of
            every (queue, item_id) of its group (only linked items are keys); rows maps
            (queue, item_id) to its queue row.
    """
    rows, copied_from, judged = {}, {}, defaultdict(set)
    for path in sorted(review_dir.glob("*_queue.csv")):
        name = path.name[:-len("_queue.csv")]
        judgments_path = review_dir / f"{name}_judgments.csv"
        if not judgments_path.exists():
            continue
        for judgment in read_dicts(judgments_path):
            judged[name].add(judgment["item_id"])
            if judgment["time"].startswith(COPIED):
                copied_from[(name, judgment["item_id"])] = judgment["time"][len(COPIED):].split("@", 1)[0]
        for row in read_dicts(path):
            rows[(name, row["item_id"])] = row
    candidates = defaultdict(list)                       # (queue, clip_id, class) -> judged items
    for (name, item_id), row in rows.items():
        if item_id in judged[name]:
            candidates[(name, row["clip_id"], row["predicted"])].append((event_start(row), item_id))
    neighbours = defaultdict(set)
    for key, source in copied_from.items():
        row = rows.get(key)
        if row is None:
            continue
        here = event_start(row)
        close = [(abs(start - here), item_id)
                 for start, item_id in candidates.get((source, row["clip_id"], row["predicted"]), [])]
        if close and min(close)[0] <= REUSE_S:
            other = (source, min(close)[1])
            neighbours[key].add(other)
            neighbours[other].add(key)
    groups = {}
    for key in neighbours:
        if key in groups:
            continue
        group, todo = {key}, [key]
        while todo:
            for other in neighbours[todo.pop()] - group:
                group.add(other)
                todo.append(other)
        members = sorted(group)
        for member in members:
            groups[member] = members
    return groups, rows


def linked_items(review_dir, queue, item_id):
    """The items of other queues that share this item's verdict (see link_groups).

    Args:
        review_dir (Path): review.dir.
        queue (str): The item's queue.
        item_id (str): The item.

    Returns:
        list[tuple[str, dict]]: (queue, queue row) of each linked item, the item itself left out.
    """
    groups, rows = link_groups(review_dir)
    return [(name, rows[(name, other)]) for name, other in groups.get((queue, item_id), [])
            if (name, other) != (queue, item_id)]


def describe(queue, rows, judged):
    """Print the queue size, items per stratum and the verdicts so far.

    Args:
        queue (str): Queue name.
        rows (list[dict]): Queue rows.
        judged (dict[str, str]): item_id -> verdict.
    """
    print(f"{queue} queue: {len(rows)} items, {sum(row['item_id'] in judged for row in rows)} judged")
    for stratum, count in sorted(Counter(row["stratum"] for row in rows).items()):
        print(f"    {stratum:28s} {count}")
    if judged:
        print("verdicts:", dict(Counter(judged.values())))


# ---------------------------------------------------------------- GUI
class Reviewer:
    """Matplotlib window to judge queue items one by one (keys in the module docstring).

    Attributes:
        items (list[dict]): Queue rows of this session.
        index (int): Index of the item shown.
        judged (dict[str, str]): item_id -> verdict, updated at each key press.
        classes (list[str]): Classes bound to keys 1, 2, 3, ...
        blind (bool): True for the blind queues (prediction hidden, y/Enter disabled).
        save (callable | None): save(item, verdict) used instead of appending to judgments_path.
        audio (numpy.ndarray): Mono samples of the item with its context.
        sample_rate (int): Sample rate.
        load_start (float): Clip time of the first sample of audio, in seconds.
        span (tuple[float, float]): Item start and end, in clip seconds.
    """
    def __init__(self, cfg, queue, items, judged, judgments_path, classes, save=None, blind=None):
        """Set up the figure and key bindings, then show the first item.

        Args:
            cfg (dict): The whole project config (viewer and review sections are used).
            queue (str): Queue kind ("train", "test", "audit", ...), shown in messages.
            items (list[dict]): Queue rows to judge this session.
            judged (dict[str, str]): Verdicts so far (item_id -> verdict).
            judgments_path (Path | None): Judgments CSV to append to (None when save is given).
            classes (list[str]): Classes bound to keys 1, 2, 3, ...
            save (callable | None): save(item, verdict) to store a verdict instead (--item:
                the item's queue and its linked items).
            blind (bool | None): Hide the prediction; None = from the queue kind (BLIND_QUEUES).
        """
        import matplotlib.pyplot as plt
        self.plt = plt
        for key in [key for key in plt.rcParams if key.startswith("keymap.")]:
            plt.rcParams[key] = []
        self.viewer_cfg = cfg.get("viewer", {})
        self.context_s = cfg["review"]["context_s"]
        self.queue, self.items, self.judged, self.judgments_path = queue, items, judged, judgments_path
        self.classes, self.save = classes, save
        self.blind = queue in BLIND_QUEUES if blind is None else blind
        self.index, self._playing, self._timer = 0, False, None
        self.fig = plt.figure(figsize=(13, 6))
        self.ax = self.fig.add_axes([0.06, 0.12, 0.9, 0.76])
        keys = "   ".join(f"[{key + 1}] {cls}" for key, cls in enumerate(classes))
        ok = "" if self.blind else "[y/Enter] prediction right   "
        self.fig.text(0.06, 0.97, f"{keys}   [0/n] Noise   {ok}[u] unsure   "
                      "[Space] play   [c] play+context   [b] back   [q] quit",
                      fontsize=9, va="top")
        self.msg = self.fig.text(0.06, 0.02, "", fontsize=10, color="darkred")
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.show(0)

    def item(self):
        """The queue row currently shown.

        Returns:
            dict: Queue row keyed by QUEUE_HEADER.
        """
        return self.items[self.index]

    def show(self, i):
        """Load item i with review.context_s around it and draw its spectrogram.

        Only that segment is read from the clip. The prediction is hidden for the test queue.

        Args:
            i (int): Index in self.items.
        """
        self._stop()
        self.index = i
        item = self.item()
        start, end = float(item["start_s"]), float(item["end_s"])
        info = sf.info(item["clip_path"])
        sample_rate = info.samplerate
        self.load_start = max(0.0, start - self.context_s)
        load_end = min(info.frames / sample_rate, end + self.context_s)
        audio, _ = sf.read(item["clip_path"], start=int(self.load_start * sample_rate),
                           frames=int((load_end - self.load_start) * sample_rate),
                           dtype="float32", always_2d=True)
        self.audio, self.sample_rate, self.span = audio.mean(axis=1), sample_rate, (start, end)
        viewer_cfg = self.viewer_cfg
        spec, f_low, f_high = compute_spectrogram(
            self.audio, sample_rate, viewer_cfg.get("n_fft", 1024), viewer_cfg.get("hop_length", 256),
            viewer_cfg.get("f_min", 0), min(viewer_cfg.get("f_max", 10000), sample_rate / 2))
        vmax = float(np.percentile(spec, 99.5))
        ax = self.ax
        ax.clear()
        ax.imshow(spec, origin="lower", aspect="auto", cmap=viewer_cfg.get("cmap", "magma"),
                  extent=[self.load_start, self.load_start + len(self.audio) / sample_rate, f_low, f_high],
                  vmin=vmax - viewer_cfg.get("db_range", 70), vmax=vmax, interpolation="nearest")
        ax.axvspan(start, end, ymin=0.97, ymax=1.0, color="cyan", lw=0)   # marker, not over the image
        for edge in (start, end):
            ax.axvline(edge, color="cyan", lw=1.2)
        self.playhead = ax.axvline(start, color="white", lw=1, visible=False)
        ax.set_xlabel("time in clip (s)")
        ax.set_ylabel("frequency (Hz)")
        what = (f"window {start:.0f}-{end:.0f} s" if self.blind else
                f"{item['kind']}  predicted {item['predicted']}"
                + (f" ({float(item['max_conf']):.2f})" if item["max_conf"] else ""))
        done = self.judged.get(item["item_id"])
        ax.set_title(f"[{i + 1}/{len(self.items)}] {item['site']}   {what}"
                     + (f"   -> judged: {done}" if done else ""), loc="left", fontsize=10)
        self._msg("")
        self.fig.canvas.draw_idle()

    def judge(self, verdict):
        """Save a verdict for the current item and move to the next one.

        Args:
            verdict (str): A class name, "Noise" or "Unsure".
        """
        item = self.item()
        if self.save:
            self.save(item, verdict)
        else:
            append_judgment(self.judgments_path,
                            judgment_row(item, verdict, datetime.now().isoformat(timespec="seconds")))
        self.judged[item["item_id"]] = verdict
        if self.index + 1 < len(self.items):
            self.show(self.index + 1)
            self._msg(f"saved: {verdict}")
        else:
            self._msg(f"saved: {verdict}. Session done ({len(self.items)} items), q to quit")
            self.show(self.index)
            self._msg(f"saved: {verdict}. Session done ({len(self.items)} items), q to quit")

    def _msg(self, text):
        """Show a message under the spectrogram.

        Args:
            text (str): Message text ("" clears it).
        """
        self.msg.set_text(text)
        self.fig.canvas.draw_idle()

    def play(self, context):
        """Play the item, or the item with its context, with a moving playhead; again to stop.

        Args:
            context (bool): Play the whole loaded segment instead of the item only.
        """
        if self._playing:
            return self._stop()
        if context:
            start, end = self.load_start, self.load_start + len(self.audio) / self.sample_rate
        else:
            start, end = self.span
        first = int((start - self.load_start) * self.sample_rate)
        last = int((end - self.load_start) * self.sample_rate)
        segment = self.audio[first:last].copy()
        if not len(segment):
            return
        if self.viewer_cfg.get("normalize_playback", True) and np.abs(segment).max() > 0:
            segment *= 0.8 / np.abs(segment).max()
        try:
            import sounddevice as sd
            sd.stop()
            sd.play(segment, self.sample_rate)
        except Exception as err:
            return self._msg(f"cannot play audio: {err}")
        self._playing, self._play_state = True, (start, end - start, time.time())
        self._timer = self.fig.canvas.new_timer(interval=60)
        self._timer.add_callback(self._tick)
        self._timer.start()

    def _tick(self):
        """Timer callback: move the playhead, stop at the end of the segment."""
        start, length, t_started = self._play_state
        elapsed = time.time() - t_started
        if elapsed >= length:
            return self._stop()
        self.playhead.set_xdata([start + elapsed] * 2)
        self.playhead.set_visible(True)
        self.fig.canvas.draw_idle()

    def _stop(self):
        """Stop playback and hide the playhead."""
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        if self._playing:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass
        self._playing = False
        if hasattr(self, "playhead"):
            self.playhead.set_visible(False)

    def _on_key(self, event):
        """Dispatch a key press: verdicts, playback, back, quit.

        Args:
            event (matplotlib.backend_bases.KeyEvent): The key event.
        """
        key = event.key
        if key is None:
            return
        if key.isdigit() and 1 <= int(key) <= len(self.classes):
            self.judge(self.classes[int(key) - 1])
        elif key in ("0", "n"):
            self.judge(NOISE)
        elif key in ("y", "enter"):
            if self.blind:
                self._msg(f"{self.queue} items are blind: choose the class (1-3) or Noise (0)")
            else:
                self.judge(self.item()["predicted"])
        elif key == "u":
            self.judge(UNSURE)
        elif key == " ":
            self.play(context=False)
        elif key == "c":
            self.play(context=True)
        elif key == "b" and self.index > 0:
            self.show(self.index - 1)
        elif key == "q":
            self._stop()
            self.plt.close(self.fig)

    def run(self):
        """Open the window (blocks until it is closed)."""
        self.plt.show()


def verdict_history(review_dir, queue, item_id):
    """The verdicts given so far to one item, oldest first.

    Args:
        review_dir (Path): review.dir.
        queue (str): The item's queue.
        item_id (str): The item.

    Returns:
        str: "Noise (2026-11-25T15:41:34), Call (...)" or "none".
    """
    judgments_path = review_dir / f"{queue}_judgments.csv"
    history = [judgment for judgment in (read_dicts(judgments_path) if judgments_path.exists() else [])
               if judgment["item_id"] == item_id]
    return ", ".join(f"{judgment['verdict']} ({judgment['time']})" for judgment in history) or "none"


def rejudge(cfg, review_dir, item_ids, list_only=False):
    """--item: show judged items again in the GUI; each verdict goes to the item and its linked items.

    A linked item (link_groups: the same event in another generation's audit, whose verdict
    was copied) gets the same verdict, time "linked:<queue of the item judged>@<time>".

    Args:
        cfg (dict): Project config.
        review_dir (Path | None): Output folder (default review.dir).
        item_ids (list[str]): Item ids, judged in this order (an item linked to one before it
            is judged with it, not shown twice).
        list_only (bool): Show where the items are and their verdicts, no GUI.

    Raises:
        SystemExit: See find_item; also if a linked item belongs to a blind test set, or an
            audio file is missing.
    """
    review_dir = review_dir or Path(cfg["review"]["dir"])
    groups, _ = link_groups(review_dir)
    session, covered = [], set()
    for item_id in dict.fromkeys(item_ids):
        queue, row = find_item(review_dir, item_id)
        if (queue, item_id) in covered:
            print(f"{item_id}: linked to an item above, judged with it")
            continue
        linked = linked_items(review_dir, queue, item_id)
        blind = [f"{name}:{other['item_id']}" for name, other in linked
                 if name == "test" or other.get("split") != "train"]
        if blind:
            raise SystemExit(f"{item_id} is linked to blind test items, never re-judged: {blind}")
        print(f"{item_id}: queue {queue}, {row['site']} ({row['split']}), {float(row['start_s']):.1f}-"
              f"{float(row['end_s']):.1f} s; verdicts so far: {verdict_history(review_dir, queue, item_id)}")
        for name, other in linked:
            print(f"    linked: {name}:{other['item_id']}; verdicts so far: "
                  f"{verdict_history(review_dir, name, other['item_id'])}")
        covered.update(groups.get((queue, item_id), [(queue, item_id)]))
        session.append((queue, row, linked))
    if list_only or not session:
        return
    missing = [row["clip_path"] for _, row, _ in session if not Path(row["clip_path"]).exists()]
    if missing:
        raise SystemExit(f"audio file missing: {missing[0]}" + (f" (and {len(missing) - 1} more)" if len(missing) > 1 else ""))
    where = {row["item_id"]: (queue, linked) for queue, row, linked in session}
    saved = []

    def save(item, verdict):
        """Append the verdict to the item's queue and to each linked item's queue.

        Args:
            item (dict): Queue row judged.
            verdict (str): A class name, "Noise" or "Unsure".
        """
        queue, linked = where[item["item_id"]]
        now = datetime.now().isoformat(timespec="seconds")
        append_judgment(review_dir / f"{queue}_judgments.csv", judgment_row(item, verdict, now))
        for name, other in linked:
            append_judgment(review_dir / f"{name}_judgments.csv", judgment_row(other, verdict, f"{LINKED}{queue}@{now}"))
        saved.append((item["item_id"], verdict, [name for name, _ in linked]))

    import matplotlib
    if cfg.get("viewer", {}).get("backend"):
        matplotlib.use(cfg["viewer"]["backend"])
    kinds = sorted({queue.split("_")[0] for queue, _, _ in session})
    judged = {row["item_id"]: load_judgments(review_dir / f"{queue}_judgments.csv").get(row["item_id"])
              for queue, row, _ in session}
    Reviewer(cfg, kinds[0] if len(kinds) == 1 else "re-judged", [row for _, row, _ in session], judged, None,
             classes_from(cfg), save=save, blind=any(kind in BLIND_QUEUES for kind in kinds)).run()
    for item_id, verdict, linked_queues in saved:
        print(f"{item_id} -> {verdict}" + (f" (+ linked: {', '.join(linked_queues)})" if linked_queues else ""))
    print(f"{len(saved)} verdicts saved" + (f", {sum(len(queues) for _, _, queues in saved)} linked items updated"
                                            if any(queues for _, _, queues in saved) else ""))


def main():
    """CLI entry point: load or build the queue, then judge the next items in the GUI."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--queue", choices=["train", "test", "audit", "presence", "atlas"])
    parser.add_argument("--item", nargs="+", help="re-judge these items (their queues are found; train sites only; "
                             "linked items get the same verdict)")
    parser.add_argument("--name", help="atlas queue: its name (atlas_<name>, from sound_atlas.py search --queue)")
    parser.add_argument("--drive", help="audit / presence queue: the drive to judge (audit_<drive>, presence_<drive>; "
                             "audit_gen<K>_<drive> when drive_detection.gen K is not 2)")
    parser.add_argument("--n", type=int, help="only the next N unjudged items this session")
    parser.add_argument("--dir", help="output folder (default: review.dir)")
    parser.add_argument("--list", action="store_true", help="build/show the queue, no GUI")
    parser.add_argument("--gen", type=int, default=0,
                        help="train queue from generation K's detections (train_gen<K>), "
                             "skipping items judged in earlier train queues")
    args = parser.parse_args()
    if bool(args.item) == bool(args.queue):
        raise SystemExit("give --queue (judge a queue) or --item (re-judge items), not both")
    if args.item:
        return rejudge(load(args.config), Path(args.dir) if args.dir else None, args.item, args.list)
    if args.gen and args.queue != "train":
        raise SystemExit("--gen only applies to --queue train (the test queue is fixed)")
    if (args.queue in ("audit", "presence")) != bool(args.drive):
        raise SystemExit("--drive goes with --queue audit or presence (and only with them)")
    if (args.queue == "atlas") != bool(args.name):
        raise SystemExit("--name goes with --queue atlas (and only with it)")
    cfg = load(args.config)
    review_dir = Path(args.dir or cfg["review"]["dir"])
    classes = classes_from(cfg)
    if args.name:
        queue = f"atlas_{args.name}"
    elif args.gen:
        queue = f"train_gen{args.gen}"
    elif args.drive:                 # the full survey of drive_detection.gen
        queue = audit_queue_name(args.queue, args.drive, cfg["drive_detection"]["gen"])
    else:
        queue = args.queue
    rows = get_queue(cfg, queue, review_dir, args.gen)
    judgments_path = review_dir / f"{queue}_judgments.csv"
    judged = load_judgments(judgments_path)
    describe(queue, rows, judged)
    todo = [row for row in rows if row["item_id"] not in judged][:args.n]
    if args.list:
        return
    if not todo:
        print("nothing left to judge in this queue")
        return
    no_audio = [row for row in todo if not Path(row["clip_path"]).exists()]
    if no_audio:
        fix = (f"run audit_events.py cut --drive {args.drive} first" if args.drive
               else "run sound_atlas.py embed --source detections for its drive" if args.name
               else "check the clips (survey.dir)")
        raise SystemExit(f"{len(no_audio)} items have no audio file, e.g. {no_audio[0]['clip_path']}: {fix}")
    import matplotlib
    if cfg.get("viewer", {}).get("backend"):
        matplotlib.use(cfg["viewer"]["backend"])
    print(f"{len(todo)} items this session")
    Reviewer(cfg, args.queue, todo, judged, judgments_path, classes).run()


if __name__ == "__main__":
    main()
