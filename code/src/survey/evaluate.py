"""Compare model generations on a fixed test set: the blind survey windows, or the XC test.

    python src/survey/evaluate.py --gens 0 1 --dry-run
    python src/survey/evaluate.py --gens 0 1
    python src/survey/evaluate.py --gens 0 1 2 --boot 1000
    python src/survey/evaluate.py --gens 0 1 --testset xc
    python src/survey/evaluate.py --gens 2 --testset audit      # check: gen 2 rescored = its max_conf
    python src/survey/evaluate.py --gens 2 3 --testset audit
    python src/survey/evaluate.py --gens 2 3 --testset audit --force   # re-freeze its test set (see below)
    python src/survey/evaluate.py --gens 3 --testset audit3 --dry-run   # gen 3's heldout audit events
    python src/survey/evaluate.py --gens 3 4 --testset audit3
    python src/survey/evaluate.py --gens 0 1 2 3 4 --no-cut    # from the score caches: no clip, no model

--no-cut (survey and xc test sets): use only the scores cached in gen_K/<cache>.csv: no window is
  cut and no model.tflite is needed (other thresholds or bootstrap settings on a machine without
  the survey clips or the models). The xc test set still reads its recordings' durations, so the
  XC audio is needed. Stops if a window is missing from a generation's cache.

Every generation scores exactly the same 3 s windows, so the numbers are comparable:
  1. the test windows are cut once (kept)
  2. each generations.dir/gen_K/model.tflite scores them (BirdNET, min_conf 0.01); the
     scores are cached in one CSV per generation (delete it to re-score)
  3. per class, plus "any" (any snipe sound vs nothing): average precision (AP) and
     precision / recall at generations.eval_thresholds, with 95% bootstrap intervals
     and the paired difference to the first generation.

--testset survey (default): the blind heldout windows judged with review.py --queue test.
  The windows were sampled per v0-score stratum, so each judged window stands for
  population / n_judged windows of its stratum (test_strata.csv); without weights, rare
  high-score windows would be over-represented. Bootstrap: windows resampled within
  strata. Unsure verdicts are left out; Noise windows are negatives for every class.
  Also false_alarms_per_h@t: windows judged NOT of a class that score >= t for it (for
  "any": Noise windows whose best score is >= t), weighted, per hour of heldout audio
  (all stratum populations x 3 s). It needs no snipe at the sites, so it measures field
  false alarms (e.g. a false Drumming = false breeding evidence) even where a class is
  absent and its recall cannot be measured.

--testset xc: the XC test sample (annotation_tools.py sample-test), recordists never
  used for training, annotated with annotator.py --section annotator_xc_test. Only
  recordings with a label file count (annotate in any order, re-run any time). Each
  recording is cut into a grid of 3 s windows. A window is positive for a class when a
  label of that class overlaps it by >= min(TAU s, label length), the rule of
  make_training_clips.py; a smaller overlap makes it ambiguous for that class (left out
  of that class only). Unweighted. Bootstrap: recordists resampled, with all their
  windows (windows of one recording are not independent). XC recordings are focal and
  clean: this measures generalisation to new recordists, not field precision.
  Mixtures (compare_xc_mixtures.csv): for each class pair with >= MIN_MIXED windows positive
  for both (e.g. Drumming+Song), at each threshold: each class found in those mixed windows,
  both found, recall on windows holding one class without the other, and cross-class false
  alarms (the other class >= t on those single-class windows). --dry-run counts them.

--testset audit: the heldout-site events of gen 2's full-survey audit (audit_events.py,
  judged blind with review.py --queue audit) that gen 2 keeps at the test set's floors
  (so gen_2 keeps all of them: it is the reference). Never trained on (only train-site
  verdicts train). The set is FROZEN on first use in <review.dir>/audit_testset.csv
  (event, verdict, weight, floor, snippet) with its settings in audit_testset_settings.json:
  generations.audit_test.floors (class floors, fixed, never tuned on this set and
  independent of the survey's drive_detection thresholds) and .as_of (only verdicts
  given up to then: the team's later pack consensus does not re-judge it). Later runs
  use the frozen file as it is and stop if those settings changed; --force re-freezes it
  from the current settings (a new test set: record it in HISTORY.md). Each event is cut
  into its 3 s windows on its recording's grid (from the snippets). A generation keeps an
  event if its best window inside the event scores >= the event's floor for the predicted
  class. Per class and "all": true events
  kept and precision of the kept events (weighted by audit stratum population /
  judged), false events removed (share); bootstrap over heldout sites. It measures how
  a generation filters gen_2's events, not recall (that is the XC test). Unsure and the
  presence verdicts (chosen by score, not at random) are left out.

--testset audit3: the same for gen 3's full-survey audit (audit_gen3_<drive> queues): its
  heldout-site events at generations.audit_test_gen3.floors (the survey floors), every one
  judged blind by two team members (review packs: consensus or arbitration), verdicts as of
  generations.audit_test_gen3.as_of (defined before gen 4 was trained: gen 4's rule 4).
  Frozen in <review.dir>/audit_testset_gen3.csv on first use; gen_3 keeps all of it.

Writes:
  survey  <review.dir>/test_windows/<item_id>.wav, generations.dir/gen_K/test_scores.csv,
          results/survey/compare.csv, results/survey/pr_<class>.png
  xc      <xc_test.dir>/windows/<window_id>.wav, generations.dir/gen_K/xc_scores.csv,
          results/survey/compare_xc.csv, results/survey/compare_xc_mixtures.csv,
          results/survey/pr_xc_<class>.png
  audit   <review.dir>/audit_testset.csv + audit_testset_settings.json (first use / --force),
          <review.dir>/audit_windows/<item_id>_w<k>.wav, generations.dir/gen_K/audit_scores.csv,
          results/survey/compare_audit.csv
  audit3  <review.dir>/audit_testset_gen3.csv + audit_testset_gen3_settings.json, the same
          windows folder, generations.dir/gen_K/audit3_scores.csv, results/survey/compare_audit3.csv
  (gen_K/<cache>_params.csv: BirdNET's analysis parameters of the last scoring run)

Run from code/.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review import audit_queue_name, judged_at

from common.config import load
from common.io import read_dicts, write_dicts
from common.labels import read_labels
from training.make_training_clips import overlap

WIN = 3.0
TAU = 1.0                      # s, as make_training_clips.py --tau
warnings.filterwarnings("ignore", "All-NaN slice")   # precision is NaN when nothing passes
NOISE, UNSURE = "Noise", "Unsure"
ANY = "any"
MIN_MIXED = 10                 # --testset xc: a class pair is reported with at least this many mixed windows
AUDIT_TESTS = {               # --testset -> (config key, audited gen, frozen file stem, score cache, output suffix)
    "audit": ("audit_test", 2, "audit_testset", "audit_scores", "_audit"),
    "audit3": ("audit_test_gen3", 3, "audit_testset_gen3", "audit3_scores", "_audit3"),
}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # fixed order


def cut_window(src, start_s, dst, subtype=None):
    """Write the 3 s window of src starting at start_s to dst (kept if it exists).

    Args:
        src (str | Path): Source audio file.
        start_s (float): Window start, seconds.
        dst (Path): Output wav file.
        subtype (str | None): Output subtype (None: the source's, e.g. for wav sources).

    Returns:
        bool: True if the window was cut now.
    """
    if dst.exists():
        return False
    info = sf.info(src)
    audio, sample_rate = sf.read(src, start=int(start_s * info.samplerate),
                                 frames=int(WIN * info.samplerate), dtype="float32")
    sf.write(dst, audio, sample_rate, subtype=subtype or info.subtype)
    return True


# ---------- test sets ----------
def load_survey(cfg, args):
    """The judged blind survey windows (review.py --queue test), cut once.

    Args:
        cfg (dict): Whole config (review section).
        args (argparse.Namespace): review_dir, dry_run.

    Returns:
        dict: ids (list[str]), wavs (dict id -> Path), positives (list[set[str]]),
            ambiguous (list[set[str]]), weights (numpy.ndarray), resample
            (callable rng -> index array), cache (score CSV name), legacy (old score
            folder name), suffix (output name suffix).

    Raises:
        SystemExit: If there are no test judgments yet.
    """
    review_dir = Path(args.review_dir or cfg["review"]["dir"])
    queue = {row["item_id"]: row for row in read_dicts(review_dir / "test_queue.csv")}
    judgments_path = review_dir / "test_judgments.csv"
    if not judgments_path.exists():
        raise SystemExit(f"no test judgments yet: {judgments_path}")
    verdict_of = {row["item_id"]: row["verdict"] for row in read_dicts(judgments_path)}
    items = [queue[item_id] for item_id in verdict_of if item_id in queue and verdict_of[item_id] != UNSURE]
    population = {row["stratum"]: int(row["population"])
                  for row in read_dicts(review_dir / "test_strata.csv")}
    n_judged = Counter(item["stratum"] for item in items)
    weights = np.array([population[item["stratum"]] / n_judged[item["stratum"]] for item in items])
    strata = np.array([item["stratum"] for item in items])
    verdicts = [verdict_of[item["item_id"]] for item in items]
    print(f"{len(items)} judged test windows (unsure left out): {dict(Counter(verdicts))}")
    print("judged per stratum:",
          {stratum: f"{n_judged[stratum]}/{population[stratum]}" for stratum in population})

    windows_dir = review_dir / "test_windows"
    wavs = {item["item_id"]: windows_dir / f"{item['item_id']}.wav" for item in items}
    if not args.dry_run and not getattr(args, "no_cut", False):
        windows_dir.mkdir(parents=True, exist_ok=True)
        n_cut = sum(cut_window(item["clip_path"], float(item["start_s"]), wavs[item["item_id"]])
                    for item in items)
        if n_cut:
            print(f"cut {n_cut} test windows into {windows_dir}")

    groups = [np.where(strata == stratum)[0] for stratum in np.unique(strata)]

    def resample(rng):
        """One stratified bootstrap sample: windows resampled within each stratum.

        Args:
            rng (numpy.random.Generator): Random generator.

        Returns:
            numpy.ndarray: Window indices.
        """
        return np.concatenate([rng.choice(indices, len(indices)) for indices in groups])

    hours = sum(population.values()) * WIN / 3600       # all heldout windows, judged or not
    return {"ids": [item["item_id"] for item in items], "wavs": wavs,
            "positives": [set() if verdict == NOISE else {verdict} for verdict in verdicts],
            "ambiguous": [set() for _ in items], "weights": weights, "resample": resample,
            "cache": "test_scores", "legacy": "test_scores", "suffix": "", "hours": hours}


def load_xc(cfg, args):
    """The annotated recordings of the XC test sample, as a grid of 3 s windows.

    Args:
        cfg (dict): Whole config (xc_test, annotator_xc_test sections).
        args (argparse.Namespace): dry_run.

    Returns:
        dict: Same keys as load_survey.

    Raises:
        SystemExit: If the sample is missing or nothing is annotated yet.
    """
    test_cfg = cfg["xc_test"]
    test_dir = Path(test_cfg["dir"])
    sample_path = test_dir / "sample.csv"
    if not sample_path.exists():
        raise SystemExit(f"{sample_path} not found (annotation_tools.py sample-test)")
    annot_cfg = cfg["annotator_xc_test"]
    audio_dir, labels_dir = Path(annot_cfg["audio_dir"]), Path(annot_cfg["labels_dir"])
    file_col, group_col = annot_cfg.get("file_col", "file-name"), annot_cfg["group_cols"][0]
    sample = read_dicts(sample_path)
    annotated = [row for row in sample
                 if (labels_dir / f"{Path(row[file_col]).stem}.txt").exists()]
    if not annotated:
        raise SystemExit(f"no annotated recording of the XC test sample yet in {labels_dir}")

    windows_dir = test_dir / "windows"
    cut = not args.dry_run and not getattr(args, "no_cut", False)
    if cut:
        windows_dir.mkdir(parents=True, exist_ok=True)
    ids, wavs, positives, ambiguous, recordists = [], {}, [], [], []
    confirmed = defaultdict(Counter)       # stratum -> label -> recordings having it
    n_cut, missing = 0, []
    for row in annotated:
        audio_path = audio_dir / row[file_col]
        if not audio_path.exists():
            missing.append(row[file_col])
            continue
        labels = read_labels(labels_dir / f"{Path(row[file_col]).stem}.txt")
        confirmed[row["stratum"]].update({label for _, _, label in labels} | {"(recordings)"})
        n_windows = int(sf.info(audio_path).duration // WIN)
        for k in range(n_windows):
            win_start = k * WIN
            window_id = f"{Path(row[file_col]).stem}_{win_start:07.1f}s"
            positive, partial = set(), set()
            for start, end, label in labels:
                shared = overlap(win_start, win_start + WIN, start, end)
                if shared >= min(TAU, end - start) - 1e-9:
                    positive.add(label)
                elif shared > 0:
                    partial.add(label)
            ids.append(window_id)
            wavs[window_id] = windows_dir / f"{window_id}.wav"
            positives.append(positive)
            ambiguous.append(partial - positive)
            recordists.append(row[group_col].strip())
            if cut:
                n_cut += cut_window(audio_path, win_start, wavs[window_id], subtype="PCM_16")
    if missing:
        print(f"warning: {len(missing)} annotated recordings not found in {audio_dir}, "
              f"e.g. {missing[:3]}")
    print(f"XC test: {len(annotated)}/{len(sample)} sampled recordings annotated, "
          f"{len(set(recordists))} recordists, {len(ids)} windows")
    print("positive windows per class:",
          dict(Counter(label for positive in positives for label in positive)))
    print("recordings with each label, per sampling stratum (XC tags vs annotation):")
    for stratum, counts in confirmed.items():
        n_recordings = counts.pop("(recordings)")
        print(f"  {stratum}: {n_recordings} annotated; "
              + ", ".join(f"{label} {count}" for label, count in sorted(counts.items())))
    if n_cut:
        print(f"cut {n_cut} windows into {windows_dir}")

    recordist_array = np.array(recordists)
    groups = [np.where(recordist_array == recordist)[0] for recordist in np.unique(recordist_array)]

    def resample(rng):
        """One cluster bootstrap sample: recordists resampled, with all their windows.

        Args:
            rng (numpy.random.Generator): Random generator.

        Returns:
            numpy.ndarray: Window indices.
        """
        return np.concatenate([groups[k] for k in rng.choice(len(groups), len(groups))])

    return {"ids": ids, "wavs": wavs, "positives": positives, "ambiguous": ambiguous,
            "weights": np.ones(len(ids)), "resample": resample,
            "cache": "xc_scores", "legacy": None, "suffix": "_xc", "hours": None}


def class_floor(cfg, label):
    """Lowest best-window score a kept full-survey event of this class may have.

    Args:
        cfg (dict): Whole config (drive_detection section).
        label (str): Class name.

    Returns:
        float: max(drive_detection.min_conf, min_event_conf of the class).
    """
    detection_cfg = cfg["drive_detection"]
    return max(detection_cfg["min_conf"], (detection_cfg.get("min_event_conf") or {}).get(label, 0.0))


AUDIT_TEST_HEADER = ["item_id", "drive", "site", "stratum", "predicted", "verdict", "weight", "floor",
                     "max_conf", "clip_path", "start_s", "end_s", "offset_s"]


def audit_test_settings(cfg, key="audit_test"):
    """Settings defining a heldout audit test set (generations.audit_test, .audit_test_gen3).

    Args:
        cfg (dict): Whole config.
        key (str): Its section in generations.

    Returns:
        dict: floors (class -> score; the survey's class floors when not set) and as_of
            ("" = every verdict).
    """
    test_cfg = cfg["generations"].get(key) or {}
    floors = test_cfg.get("floors") or {label: class_floor(cfg, label) for label in cfg["classes"]}
    return {"floors": {label: float(value) for label, value in floors.items()}, "as_of": str(test_cfg.get("as_of") or "")}


def freeze_audit_test(review_dir, settings, gen=2):
    """Draw a heldout audit test set from one generation's audit queues (first use or --force).

    Args:
        review_dir (Path): review.dir.
        settings (dict): audit_test_settings() output.
        gen (int): Audited generation (2: audit_<drive> queues, 3: audit_gen3_<drive>).

    Returns:
        list[dict]: Rows keyed by AUDIT_TEST_HEADER.
    """
    rows = []
    prefix = audit_queue_name("audit", "", gen)
    for queue_path in sorted(review_dir.glob(f"{prefix}D*_queue.csv")):
        drive = queue_path.name[len(prefix):-len("_queue.csv")]
        name = audit_queue_name("audit", drive, gen)
        judgments_path = review_dir / f"{name}_judgments.csv"
        if not judgments_path.exists():
            continue
        verdict_of = {row["item_id"]: row["verdict"] for row in read_dicts(judgments_path)
                      if not settings["as_of"] or judged_at(row["time"]) <= settings["as_of"]}
        population = {row["stratum"]: int(row["population"])
                      for row in read_dicts(review_dir / f"{name}_strata.csv")}
        judged = [row for row in read_dicts(queue_path) if verdict_of.get(row["item_id"], UNSURE) != UNSURE]
        n_judged = Counter(row["stratum"] for row in judged)          # weights over all splits
        for row in judged:
            floor = settings["floors"].get(row["predicted"])
            if row["split"] == "train" or floor is None or float(row["max_conf"]) < floor:
                continue                     # train site, or an event below the test set's floor
            rows.append({"item_id": row["item_id"], "drive": drive, "site": row["site"], "stratum": row["stratum"],
                         "predicted": row["predicted"], "verdict": verdict_of[row["item_id"]],
                         "weight": population[row["stratum"]] / n_judged[row["stratum"]], "floor": floor,
                         "max_conf": row["max_conf"], "clip_path": row["clip_path"], "start_s": row["start_s"],
                         "end_s": row["end_s"], "offset_s": row["offset_s"]})
    return rows


def load_audit(cfg, args):
    """Heldout-site events of the full-survey audit (frozen test set), as 3 s windows on their file's grid.

    Args:
        cfg (dict): Whole config (review, generations.audit_test / audit_test_gen3 sections).
        args (argparse.Namespace): testset ("audit" or "audit3"), review_dir, dry_run, force.

    Returns:
        dict: events (list of dicts: item_id, drive, site, predicted, true, weight, floor,
            windows, max_conf), floors, wavs (window id -> Path), cache, legacy, suffix.

    Raises:
        SystemExit: If the settings changed under the frozen set, nothing is judged, or a
            snippet is missing.
    """
    review_dir = Path(args.review_dir or cfg["review"]["dir"])
    key, gen, stem, cache, suffix = AUDIT_TESTS[getattr(args, "testset", "audit")]
    frozen_path, settings_path = review_dir / f"{stem}.csv", review_dir / f"{stem}_settings.json"
    settings = audit_test_settings(cfg, key)
    if frozen_path.exists() and not args.force:
        frozen = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
        if {key: frozen.get(key) for key in settings} != settings:
            raise SystemExit(f"the heldout audit test set in {frozen_path} was frozen with "
                             f"{ {key: frozen.get(key) for key in settings} }; the config now says {settings}. "
                             f"Restore generations.{key}, or --force to re-freeze it (a new test set: "
                             "every generation must be re-evaluated and HISTORY.md updated).")
        rows = read_dicts(frozen_path)
    else:
        rows = freeze_audit_test(review_dir, settings, gen)
        if not rows:
            raise SystemExit(f"no judged heldout audit event in {review_dir} (audit_events.py, review.py --queue audit)")
        if args.dry_run:
            print(f"would freeze {len(rows)} heldout audit events in {frozen_path} (--dry-run: not written)")
        else:
            write_dicts(frozen_path, AUDIT_TEST_HEADER, rows)
            settings_path.write_text(json.dumps({**settings, "frozen": datetime.now().isoformat(timespec="seconds"),
                                                 "events": len(rows)}, indent=1) + "\n", encoding="utf-8")
            print(f"froze {len(rows)} heldout audit events in {frozen_path} (floors {settings['floors']}, "
                  f"verdicts as of {settings['as_of'] or 'now'})")
    events, wavs = [], {}
    windows_dir = review_dir / "audit_windows"
    n_cut, missing = 0, []
    for row in rows:
        offset = float(row["offset_s"])
        first = round((float(row["start_s"]) + offset) / WIN)
        last = max(first + 1, round((float(row["end_s"]) + offset) / WIN))
        window_ids = []
        for index in range(first, last):
            window_id = f"{row['item_id']}_w{index}"
            window_ids.append(window_id)
            wavs[window_id] = windows_dir / f"{window_id}.wav"
            if not args.dry_run:
                if not Path(row["clip_path"]).exists():
                    missing.append(row["clip_path"])
                    break
                windows_dir.mkdir(parents=True, exist_ok=True)
                n_cut += cut_window(row["clip_path"], index * WIN - offset, wavs[window_id])
        events.append({"item_id": row["item_id"], "drive": row["drive"], "site": row["site"],
                       "predicted": row["predicted"], "true": row["verdict"] == row["predicted"],
                       "weight": float(row["weight"]), "floor": float(row["floor"]),
                       "windows": window_ids, "max_conf": float(row["max_conf"])})
    if missing:
        raise SystemExit(f"{len(missing)} audit snippets missing, e.g. {missing[0]}: audit_events.py cut")
    print(f"heldout audit events (frozen test set, Unsure left out): {len(events)} at {len({e['site'] for e in events})} "
          f"sites, {len(wavs)} windows; " + ", ".join(
              f"{label} {sum(e['true'] for e in events if e['predicted'] == label)} true / "
              f"{sum(not e['true'] for e in events if e['predicted'] == label)} false"
              for label in sorted({e['predicted'] for e in events})))
    if n_cut:
        print(f"cut {n_cut} windows into {windows_dir}")
    return {"events": events, "floors": settings["floors"], "wavs": wavs, "cache": cache, "legacy": None,
            "suffix": suffix}


def run_audit(cfg, args, test, models, gens_dir, out_dir):
    """Event-level comparison of generations on the heldout audit events.

    An event is kept by a generation if its best window, inside the event, scores at
    least the event's floor (the frozen test set's, generations.audit_test.floors) for the
    predicted class. Per class and over all: share of the true events kept (weighted by stratum
    population / judged), share of the false events removed, and the precision of the
    events kept; 95 % CI from a bootstrap over heldout sites.

    Args:
        cfg (dict): Whole config.
        args (argparse.Namespace): gens, boot, threads.
        test (dict): From load_audit.
        models (dict[int, Path]): gen -> model.tflite.
        gens_dir (Path): generations.dir.
        out_dir (Path): Output folder.
    """
    events = test["events"]
    scores = {gen: score(path, test["wavs"], path.parent, test["cache"], test["legacy"], args.threads)
              for gen, path in models.items()}
    best = {gen: np.array([max((scores[gen][w].get(e["predicted"], 0.0) for w in e["windows"]), default=0.0)
                           for e in events]) for gen in args.gens}
    ref = args.gens[0]
    gap = np.abs(best[ref] - np.array([e["max_conf"] for e in events]))
    print(f"check, gen_{ref} rescored vs the full-survey max_conf: {int((gap > 0.01).sum())} of {len(events)} "
          f"events differ by > 0.01 (median gap {np.median(gap):.4f})")
    floors = np.array([e["floor"] for e in events])
    true = np.array([e["true"] for e in events], float)
    weight = np.array([e["weight"] for e in events])
    labels = sorted({e["predicted"] for e in events})
    scopes = {label: np.array([e["predicted"] == label for e in events]) for label in labels}
    scopes["all"] = np.ones(len(events), bool)
    sites = np.array([e["site"] for e in events])
    site_groups = [np.where(sites == site)[0] for site in np.unique(sites)]

    def metrics(idx, gen):
        """Retention, removal, precision of kept events over a resample.

        Args:
            idx (numpy.ndarray): Event indices (with repeats).
            gen (int): Generation.

        Returns:
            dict[str, list[float]]: scope -> [true kept (weighted), false removed (share),
                precision of kept (weighted)].
        """
        kept = (best[gen] >= floors).astype(float)
        out = {}
        for name, mask in scopes.items():
            m = mask[idx]
            t, k, w = true[idx][m], kept[idx][m], weight[idx][m]
            true_w, kept_w = (w * t).sum(), (w * k).sum()
            n_false = (1 - t).sum()
            out[name] = [(w * t * k).sum() / true_w if true_w else np.nan,
                         ((1 - t) * (1 - k)).sum() / n_false if n_false else np.nan,
                         (w * t * k).sum() / kept_w if kept_w else np.nan]
        return out

    names = ["true_kept", "false_removed", "precision_kept"]
    everything = np.arange(len(events))
    point = {gen: metrics(everything, gen) for gen in args.gens}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([site_groups[k] for k in rng.choice(len(site_groups), len(site_groups))])
             for _ in range(args.boot)]
    boot = {gen: [metrics(idx, gen) for idx in boots] for gen in args.gens}
    rows = []
    for name in scopes:
        mask = scopes[name]
        for gen in args.gens:
            for j, metric in enumerate(names):
                row = {"gen": gen, "class": name, "metric": metric, "n_true": int(true[mask].sum()),
                       "n_false": int((1 - true[mask]).sum()), "value": point[gen][name][j]}
                if args.boot:
                    values = np.array([b[name][j] for b in boot[gen]])
                    row["lo"], row["hi"] = np.nanpercentile(values, [2.5, 97.5])
                    if gen != ref:
                        delta = values - np.array([b[name][j] for b in boot[ref]])
                        row[f"diff_vs_gen{ref}"] = point[gen][name][j] - point[ref][name][j]
                        row["diff_lo"], row["diff_hi"] = np.nanpercentile(delta, [2.5, 97.5])
                rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"compare{test['suffix']}.csv"
    header = ["gen", "class", "metric", "n_true", "n_false", "value", "lo", "hi",
              f"diff_vs_gen{ref}", "diff_lo", "diff_hi"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: (f"{value:.4f}" if isinstance(value, float) else value) for col, value in row.items()})
    print(f"\nheldout audit events, kept if best window >= {', '.join(f'{label} {test['floors'][label]:g}' for label in labels)}"
          f" [95% CI, sites resampled]")
    for name in scopes:
        for metric in names:
            cells = []
            for gen in args.gens:
                row = next(r for r in rows if r["gen"] == gen and r["class"] == name and r["metric"] == metric)
                cells.append(f"gen_{gen} {row['value']:.3f} [{row.get('lo', np.nan):.3f}, {row.get('hi', np.nan):.3f}]")
            print(f"  {name:9s} {metric:15s} " + "   ".join(cells))
    print(f"wrote {path}")


# ---------- scoring ----------
def parse_result(path):
    """Best score per label in the first 3 s segment of one BirdNET result file.

    Args:
        path (Path): <window>.BirdNET.results.csv.

    Returns:
        dict[str, float]: label -> score (labels below min_conf absent).
    """
    window_scores = defaultdict(float)
    for window in read_dicts(path):
        if float(window["Start (s)"]) < 0.5:              # the one 3 s segment
            label = window["Common name"] or window["Scientific name"]
            window_scores[label] = max(window_scores[label], float(window["Confidence"]))
    return dict(window_scores)


def score(model, wavs, gen_dir, cache_name, legacy_name, threads, cached_only=False):
    """Scores of one model on the test windows, cached in gen_dir/<cache_name>.csv.

    Windows missing from the cache are taken from the old per-window result folder
    (gen_dir/<legacy_name>/) when present, else scored with BirdNET (a temporary folder
    of links to them, removed afterwards).

    Args:
        model (Path): The generation's model.tflite.
        wavs (dict[str, Path]): Window id -> wav file.
        gen_dir (Path): generations.dir/gen_K.
        cache_name (str): Cache CSV stem (columns window_id, label, score).
        legacy_name (str | None): Old per-window result folder name, if any.
        threads (int | None): BirdNET CPU threads (None: BirdNET's default).
        cached_only (bool): Never run BirdNET (--no-cut): every window must be cached.

    Returns:
        dict[str, dict[str, float]]: window id -> {label: score}; labels below 0.01 absent.

    Raises:
        SystemExit: If BirdNET produced no result for a window, or (cached_only) a window
            is not in the cache.
    """
    cache_path = gen_dir / f"{cache_name}.csv"
    cached = {}
    if cache_path.exists():
        for row in read_dicts(cache_path):
            window_scores = cached.setdefault(row["window_id"], {})
            if row["label"]:
                window_scores[row["label"]] = float(row["score"])
    n_cached = len(cached)
    legacy_dir = gen_dir / legacy_name if legacy_name else None
    if legacy_dir and legacy_dir.is_dir():
        for window_id in wavs:
            result_path = legacy_dir / f"{window_id}.BirdNET.results.csv"
            if window_id not in cached and result_path.exists():
                cached[window_id] = parse_result(result_path)
        params = legacy_dir / "BirdNET_analysis_params.csv"
        if params.exists() and not (gen_dir / f"{cache_name}_params.csv").exists():
            shutil.copy2(params, gen_dir / f"{cache_name}_params.csv")
    todo = [window_id for window_id in wavs if window_id not in cached]
    if todo and cached_only:
        raise SystemExit(f"--no-cut: {len(todo)} windows not in {cache_path}, e.g. {todo[:3]}: "
                         "run without --no-cut (needs the audio and the model)")
    if todo:
        tmp_dir = gen_dir / f"{cache_name}_tmp"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        (tmp_dir / "in").mkdir(parents=True)
        for window_id in todo:
            os.symlink(wavs[window_id].resolve(), tmp_dir / "in" / f"{window_id}.wav")
        cmd = [sys.executable, "-m", "birdnet_analyzer.analyze", str(tmp_dir / "in"),
               "-o", str(tmp_dir / "out"), "-c", str(model), "--min_conf", "0.01",
               "--overlap", "0", "--rtype", "csv"]
        if threads:
            cmd += ["-t", str(threads)]
        print(f"scoring {len(todo)} windows with {model}")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        for window_id in todo:
            result_path = tmp_dir / "out" / f"{window_id}.BirdNET.results.csv"
            if not result_path.exists():
                raise SystemExit(f"no BirdNET result for {window_id} in {tmp_dir / 'out'}")
            cached[window_id] = parse_result(result_path)
        params = tmp_dir / "out" / "BirdNET_analysis_params.csv"
        if params.exists():
            shutil.copy2(params, gen_dir / f"{cache_name}_params.csv")
        shutil.rmtree(tmp_dir)
    if len(cached) != n_cached:
        with open(cache_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["window_id", "label", "score"])
            for window_id in sorted(cached):
                if not cached[window_id]:
                    writer.writerow([window_id, "", ""])      # scored, nothing above 0.01
                for label, value in sorted(cached[window_id].items()):
                    writer.writerow([window_id, label, repr(value)])
        print(f"{len(cached) - n_cached} windows added to {cache_path}")
    return {window_id: cached[window_id] for window_id in wavs}


# ---------- metrics ----------
def ap_pr(y, scores, weights, thresholds):
    """Weighted average precision, and precision / recall per threshold.

    Args:
        y (numpy.ndarray): 1.0 for positive windows, 0.0 otherwise.
        scores (numpy.ndarray): Model scores.
        weights (numpy.ndarray): Window weights (0 leaves a window out).
        thresholds (list[float]): Score thresholds.

    Returns:
        tuple[float, list[tuple[float, float]]]: (AP, [(precision, recall)] per
            threshold); NaN where undefined (no positives, nothing above a threshold).
    """
    pos = (weights * y).sum()
    if pos == 0:
        return np.nan, [(np.nan, np.nan)] * len(thresholds)
    order = np.argsort(-scores, kind="stable")
    tp, fp = np.cumsum((weights * y)[order]), np.cumsum((weights * (1 - y))[order])
    precision = tp / np.maximum(tp + fp, 1e-12)
    ap = float((precision * (weights * y)[order]).sum() / pos)
    pr_points = []
    for threshold in thresholds:
        above = scores >= threshold
        selected = (weights * above).sum()
        true_pos = (weights * y * above).sum()
        pr_points.append((true_pos / selected if selected else np.nan, true_pos / pos))
    return ap, pr_points


def pr_curve(y, scores, weights):
    """Weighted recall and precision along the ranking by score, for plotting.

    Args:
        y (numpy.ndarray): 1.0 for positive windows, 0.0 otherwise.
        scores (numpy.ndarray): Model scores.
        weights (numpy.ndarray): Window weights.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: (recall, precision), one value per window.
    """
    order = np.argsort(-scores, kind="stable")
    tp, fp = np.cumsum((weights * y)[order]), np.cumsum((weights * (1 - y))[order])
    return tp / max((weights * y).sum(), 1e-12), tp / np.maximum(tp + fp, 1e-12)


def mixed_windows(positives, ambiguous, classes):
    """XC test windows holding two classes at once, and windows holding one of them without the other.

    Args:
        positives (list[set[str]]): Classes each window is positive for.
        ambiguous (list[set[str]]): Classes each window is ambiguous for.
        classes (list[str]): Snipe classes to pair (Noise left out by the caller).

    Returns:
        dict[tuple[str, str], dict[str, numpy.ndarray]]: (A, B) -> window indices: "both" (positive
            for A and B), A (positive for A, not for B), B (the reverse). Windows ambiguous for A
            or B are left out of that pair. Only pairs with at least one window holding both.
    """
    pairs = {}
    for k, first in enumerate(classes):
        for second in classes[k + 1:]:
            groups = {"both": [], first: [], second: []}
            for index, (positive, partial) in enumerate(zip(positives, ambiguous, strict=True)):
                if partial & {first, second}:
                    continue
                if {first, second} <= positive:
                    groups["both"].append(index)
                elif first in positive:
                    groups[first].append(index)
                elif second in positive:
                    groups[second].append(index)
            if groups["both"]:
                pairs[(first, second)] = {name: np.array(indices, int) for name, indices in groups.items()}
    return pairs


def mixture_rows(test, scores, gens, thresholds, boots, classes):
    """--testset xc: how each generation handles windows holding two classes (mixtures).

    Per class pair (A, B) with at least MIN_MIXED windows holding both, and per threshold t:
    A_in_mix / B_in_mix (share of mixed windows where that class scores >= t), both_in_mix
    (both >= t), A_alone / B_alone (recall on windows holding one of them without the
    other) and B_on_A_alone / A_on_B_alone (cross-class false alarms: the other class
    >= t on those single-class windows). Bootstrap: the recordist resamples of the main
    metrics.

    Args:
        test (dict): load_xc output.
        scores (dict[int, dict[str, dict[str, float]]]): gen -> window id -> {class: score}.
        gens (list[int]): Generations, the first one being the reference for differences.
        thresholds (list[float]): Score thresholds.
        boots (list[numpy.ndarray]): Bootstrap resamples (window indices).
        classes (list[str]): Snipe classes (Noise left out).

    Returns:
        list[dict]: Rows keyed gen, pair, metric, n, value, lo, hi, diff_vs_gen<ref>, diff_lo, diff_hi.
    """
    ids, ref_gen = test["ids"], gens[0]
    rows = []
    for (first, second), groups in mixed_windows(test["positives"], test["ambiguous"], classes).items():
        if len(groups["both"]) < MIN_MIXED:
            continue
        masks = {name: np.isin(np.arange(len(ids)), indices) for name, indices in groups.items()}
        score_of = {gen: {name: np.array([scores[gen][window_id].get(name, 0.0) for window_id in ids])
                          for name in (first, second)} for gen in gens}
        metrics = [(f"{first}_in_mix", "both", first), (f"{second}_in_mix", "both", second),
                   ("both_in_mix", "both", "both"), (f"{first}_alone", first, first),
                   (f"{second}_alone", second, second), (f"{second}_on_{first}_alone", first, second),
                   (f"{first}_on_{second}_alone", second, first)]
        for threshold in thresholds:
            above = {}
            for gen in gens:
                above[gen] = {name: score_of[gen][name] >= threshold for name in (first, second)}
                above[gen]["both"] = above[gen][first] & above[gen][second]
            for name, group, target in metrics:
                mask = masks[group]

                def share(gen, sample, mask=mask, target=target, above=above):
                    """Share of the group's windows in `sample` where `target` passes the threshold.

                    Args:
                        gen (int): Generation.
                        sample (numpy.ndarray): Window indices (a resample, or all windows).
                        mask (numpy.ndarray): The group's windows.
                        target (str): A class, or "both".
                        above (dict): gen -> class or "both" -> windows passing the threshold.

                    Returns:
                        float: The share (NaN when the sample holds none of the group's windows).
                    """
                    in_group = mask[sample]
                    return float(above[gen][target][sample][in_group].mean()) if in_group.any() else np.nan

                everything = np.arange(len(ids))
                point = {gen: share(gen, everything) for gen in gens}
                boot = {gen: np.array([share(gen, sample) for sample in boots]) for gen in gens}
                for gen in gens:
                    row = {"gen": gen, "pair": f"{first}+{second}", "metric": f"{name}@{threshold:g}",
                           "n": int(mask.sum()), "value": point[gen]}
                    if boots:
                        row["lo"], row["hi"] = np.nanpercentile(boot[gen], [2.5, 97.5])
                        if gen != ref_gen:
                            row[f"diff_vs_gen{ref_gen}"] = point[gen] - point[ref_gen]
                            row["diff_lo"], row["diff_hi"] = np.nanpercentile(boot[gen] - boot[ref_gen], [2.5, 97.5])
                    rows.append(row)
    return rows


def print_mixtures(rows, gens, threshold):
    """Print the mixture metrics at one threshold, one line per pair and metric.

    Args:
        rows (list[dict]): mixture_rows output.
        gens (list[int]): Generations.
        threshold (float): Threshold shown (detection.min_conf).
    """
    shown = [row for row in rows if row["metric"].endswith(f"@{threshold:g}")]
    if not shown:
        print(f"\nno class pair with >= {MIN_MIXED} mixed windows")
        return
    print(f"\nmixtures: windows holding two classes, t={threshold:g}, share [95% CI] "
          "(in_mix: that class found in mixed windows; alone: recall without the other; "
          "X_on_Y_alone: X falsely found on Y-only windows)")
    for pair in dict.fromkeys(row["pair"] for row in shown):
        for metric in dict.fromkeys(row["metric"] for row in shown if row["pair"] == pair):
            cells = []
            for gen in gens:
                row = next(row for row in shown if row["pair"] == pair and row["metric"] == metric and row["gen"] == gen)
                cells.append(f"gen_{gen} {row['value']:.2f} [{row.get('lo', np.nan):.2f}, {row.get('hi', np.nan):.2f}]")
            n_windows = next(row["n"] for row in shown if row["pair"] == pair and row["metric"] == metric)
            print(f"  {pair} {metric.rsplit('@', 1)[0]:26s} n={n_windows:3d}  " + "   ".join(cells))


def main():
    """CLI entry point: load the test set, score it with each generation, compute metrics, plot."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--gens", type=int, nargs="+", required=True)
    parser.add_argument("--testset", choices=["survey", "xc", *AUDIT_TESTS], default="survey")
    parser.add_argument("--review-dir", help="default: review.dir (survey test set)")
    parser.add_argument("--gen-dir", help="default: generations.dir")
    parser.add_argument("--out", default="results/survey")
    parser.add_argument("--boot", type=int, default=500, help="bootstrap resamples (0 = off)")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--dry-run", action="store_true",
                        help="describe the test set and the models, cut / score / write nothing")
    parser.add_argument("--force", action="store_true",
                        help="--testset audit / audit3: re-freeze that heldout audit test set from the current settings")
    parser.add_argument("--no-cut", action="store_true",
                        help="survey / xc: scores from the gen_K caches only; no window cut, no model needed")
    args = parser.parse_args()
    if args.no_cut and args.testset in AUDIT_TESTS:
        raise SystemExit("--no-cut: only for --testset survey or xc")
    cfg = load(args.config)
    gen_cfg = cfg["generations"]
    gens_dir = Path(args.gen_dir or gen_cfg["dir"])
    out_dir = Path(args.out)
    thresholds = sorted(set(gen_cfg.get("eval_thresholds", [0.35, 0.5, 0.7])
                            + [cfg["detection"]["min_conf"]]))

    test = {"xc": load_xc, "survey": load_survey, **dict.fromkeys(AUDIT_TESTS, load_audit)}[args.testset](cfg, args)
    models = {gen: gens_dir / f"gen_{gen}" / "model.tflite" for gen in args.gens}
    for gen, model_path in models.items():
        if not model_path.exists() and not args.no_cut:
            raise SystemExit(f"{model_path} not found (make_generation.py --gen {gen}; gen_0 is linked "
                             f"by any make_generation.py run)")
    if args.dry_run:
        if args.testset == "xc":
            classes = sorted({name for positive in test["positives"] for name in positive} - {NOISE})
            for (first, second), groups in mixed_windows(test["positives"], test["ambiguous"], classes).items():
                note = "" if len(groups["both"]) >= MIN_MIXED else f" (< {MIN_MIXED}: not reported)"
                print(f"mixed windows {first}+{second}: {len(groups['both'])} (alone: {first} "
                      f"{len(groups[first])}, {second} {len(groups[second])}){note}")
        print("models:", {gen: str(path) for gen, path in models.items()})
        print("dry run: nothing cut, scored or written")
        return
    if args.testset in AUDIT_TESTS:
        run_audit(cfg, args, test, models, gens_dir, out_dir)
        return
    labels = [line.strip() for line in models[args.gens[0]].with_name("model_Labels.txt")
              .read_text(encoding="utf-8").splitlines() if line.strip()]
    scores = {gen: score(model_path, test["wavs"], model_path.parent, test["cache"], test["legacy"],
                         args.threads, cached_only=args.no_cut)
              for gen, model_path in models.items()}

    ids, positives, ambiguous = test["ids"], test["positives"], test["ambiguous"]
    # per target: truth, kept windows (0 = ambiguous for that class), scores per generation
    targets = {class_name: (np.array([class_name in positive for positive in positives], float),
                            np.array([class_name not in partial for partial in ambiguous], float),
                            {gen: np.array([scores[gen][window_id].get(class_name, 0.0)
                                            for window_id in ids])
                             for gen in args.gens})
               for class_name in labels}
    targets[ANY] = (np.array([bool(positive) for positive in positives], float),
                    np.array([bool(positive) or not partial
                              for positive, partial in zip(positives, ambiguous, strict=True)],
                             float),
                    {gen: np.array([max(scores[gen][window_id].values(), default=0.0)
                                    for window_id in ids]) for gen in args.gens})

    rng = np.random.default_rng(0)
    boots = [test["resample"](rng) for _ in range(args.boot)]

    hours = test["hours"]

    def metrics(y, scores, weights):
        """All metrics of one resample, flattened in the order of `names`.

        Args:
            y (numpy.ndarray): Positives.
            scores (numpy.ndarray): Scores.
            weights (numpy.ndarray): Weights.

        Returns:
            list[float]: [AP, precision@t1, recall@t1, precision@t2, ...], then (survey
                test set only) false alarms per hour of heldout audio at each threshold.
        """
        ap, pr_points = ap_pr(y, scores, weights, thresholds)
        values = [ap] + [value for point in pr_points for value in point]
        if hours:
            values += [(weights * (1 - y) * (scores >= threshold)).sum() / hours
                       for threshold in thresholds]
        return values

    names = ["AP"] + [f"{metric}@{threshold:g}"
                      for threshold in thresholds for metric in ("precision", "recall")]
    if hours:
        names += [f"false_alarms_per_h@{threshold:g}" for threshold in thresholds]
    rows = []
    for class_name, (y, kept, scores_by_gen) in targets.items():
        weights = test["weights"] * kept
        point = {gen: metrics(y, scores_by_gen[gen], weights) for gen in args.gens}
        boot_metrics = {gen: np.array([metrics(y[sample], scores_by_gen[gen][sample], weights[sample])
                                       for sample in boots])
                        for gen in args.gens}
        ref_gen = args.gens[0]
        for gen in args.gens:
            for j, name in enumerate(names):
                row = {"gen": gen, "class": class_name, "metric": name,
                       "n_pos": int(y.sum()), "value": point[gen][j]}
                if args.boot:
                    row["lo"], row["hi"] = np.nanpercentile(boot_metrics[gen][:, j], [2.5, 97.5])
                    if gen != ref_gen:
                        delta = boot_metrics[gen][:, j] - boot_metrics[ref_gen][:, j]
                        row[f"diff_vs_gen{ref_gen}"] = point[gen][j] - point[ref_gen][j]
                        row["diff_lo"], row["diff_hi"] = np.nanpercentile(delta, [2.5, 97.5])
                rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    compare_path = out_dir / f"compare{test['suffix']}.csv"
    header = ["gen", "class", "metric", "n_pos", "value", "lo", "hi",
              f"diff_vs_gen{args.gens[0]}", "diff_lo", "diff_hi"]
    with open(compare_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: (f"{value:.4f}" if isinstance(value, float) else value)
                             for col, value in row.items()})

    print(f"\n{'class':9s} {'n_pos':>5s}  "
          + "  ".join(f"gen_{gen} AP [95% CI]".rjust(24) for gen in args.gens))
    for class_name in targets:
        cells = []
        for gen in args.gens:
            row = next(row for row in rows
                       if row["gen"] == gen and row["class"] == class_name and row["metric"] == "AP")
            cell = f"{row['value']:.3f} [{row.get('lo', np.nan):.3f}, {row.get('hi', np.nan):.3f}]"
            cells.append(cell.rjust(24))
        print(f"{class_name:9s} {int(targets[class_name][0].sum()):5d}  " + "  ".join(cells))
    for row in rows:
        # skip classes without positives (their difference interval is NaN)
        if row["metric"] == "AP" and "diff_lo" in row and not np.isnan(row["diff_lo"]):
            sig = "" if row["diff_lo"] <= 0 <= row["diff_hi"] else "  (interval excludes 0)"
            diff = row[f"diff_vs_gen{args.gens[0]}"]
            print(f"  {row['class']}: gen_{row['gen']} - gen_{args.gens[0]} AP = {diff:+.3f} "
                  f"[{row['diff_lo']:+.3f}, {row['diff_hi']:+.3f}]{sig}")

    if hours:
        print(f"\nfalse alarms per hour of heldout audio ({hours:.1f} h), windows not of the class "
              f"scoring >= t [95% CI]")
        for threshold in thresholds:
            name = f"false_alarms_per_h@{threshold:g}"
            for class_name in targets:
                cells = []
                for gen in args.gens:
                    row = next(row for row in rows if row["gen"] == gen
                               and row["class"] == class_name and row["metric"] == name)
                    cell = f"{row['value']:.2f} [{row.get('lo', np.nan):.2f}, {row.get('hi', np.nan):.2f}]"
                    cells.append(f"gen_{gen} {cell}")
                print(f"  t={threshold:g} {class_name:9s} " + "   ".join(cells))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for class_name, (y, kept, scores_by_gen) in targets.items():
        if not y.sum():
            continue
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for color_index, gen in enumerate(args.gens):
            recall, precision = pr_curve(y, scores_by_gen[gen], test["weights"] * kept)
            ap_value = next(row["value"] for row in rows
                            if row["gen"] == gen and row["class"] == class_name
                            and row["metric"] == "AP")
            ax.plot(recall, precision, color=COLORS[color_index % len(COLORS)], lw=2,
                    drawstyle="steps-post", label=f"gen_{gen}  AP {ap_value:.2f}")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(color="#e4e3df", lw=0.8)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        weighted = "" if args.testset == "xc" else " (weighted)"
        ax.set_xlabel(f"recall{weighted}")
        ax.set_ylabel(f"precision{weighted}")
        ax.set_title(f"{class_name}  ({int(y.sum())} positive {args.testset} test windows)",
                     loc="left", fontsize=11)
        ax.legend(frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(out_dir / f"pr{test['suffix']}_{class_name}.png", dpi=120)
        plt.close(fig)
    written = [str(compare_path), f"pr{test['suffix']}_<class>.png"]
    if args.testset == "xc":
        mix_rows = mixture_rows(test, scores, args.gens, thresholds, boots,
                                [name for name in labels if name != NOISE])
        mix_path = out_dir / "compare_xc_mixtures.csv"
        mix_header = ["gen", "pair", "metric", "n", "value", "lo", "hi",
                      f"diff_vs_gen{args.gens[0]}", "diff_lo", "diff_hi"]
        write_dicts(mix_path, mix_header, [{col: (f"{value:.4f}" if isinstance(value, float) else value)
                                            for col, value in row.items()} for row in mix_rows])
        print_mixtures(mix_rows, args.gens, cfg["detection"]["min_conf"])
        written.append(str(mix_path))
    print(f"\nwrote {', '.join(written)}")


if __name__ == "__main__":
    main()
