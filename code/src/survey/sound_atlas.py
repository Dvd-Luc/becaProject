"""Sound atlas: BirdNET embeddings of judged windows and detections; search by example, clusters, map.

    python src/survey/sound_atlas.py embed --source judged --dry-run    # windows to embed, write nothing
    python src/survey/sound_atlas.py embed --source judged              # embed + measure them (resumable)
    python src/survey/sound_atlas.py embed --source detections --drive D1 --root /mnt/d --dry-run
    python src/survey/sound_atlas.py embed --source detections --drive D1 --root /mnt/d --limit 20
    python src/survey/sound_atlas.py embed --source detections --drive D1 --root /mnt/d
    python src/survey/sound_atlas.py search --query <item_id | file.wav> --name rails   # most similar items
    python src/survey/sound_atlas.py search --query <item_id> --name rails --scope detections --queue
    python src/survey/sound_atlas.py clips --name rails --drive D1 --root /mnt/d --dry-run
    python src/survey/sound_atlas.py clips --name rails --drive D1 --root /mnt/d   # a queue's event clips
    python src/survey/sound_atlas.py clusters                           # groups of judged false positives
    python src/survey/sound_atlas.py listen --dry-run                   # clusters to name, write nothing
    python src/survey/sound_atlas.py listen                             # hear each cluster, name its sound
    python src/survey/sound_atlas.py listen --cluster 3                 # one cluster only
    python src/survey/sound_atlas.py map --dry-run                      # items and media to build
    python src/survey/sound_atlas.py map                                # local page: judged + detections
    python src/survey/sound_atlas.py map --search rails                 # ... with a search drawn on it
    python src/survey/sound_atlas.py figure --search rails              # one image explaining a search

Every 3 s window gets BirdNET's embedding (the 1,024 numbers its base model computes
before naming species; same audio handling as BirdNET: 48 kHz, 0-15 kHz band-pass). Windows
that sound alike have close embeddings (cosine similarity), whatever class the model gave.

embed     judged       every window of the judged items, placed on the file grid as
                       make_generation.py places them (at most generations.
                       max_windows_per_item per event): train queues (survey clips), the
                       audit and presence queues of every generation in generations.audits
                       (snippets), and the XC training clips. The three TEST SETS are left
                       out entirely: the survey test queue, the XC test sample (never in
                       outputs/clips) and the frozen heldout audit test set
                       (review.dir/audit_testset.csv).
          detections   the best <= 3 windows of every event of one drive in
                       drive_detection.dir/events.csv, read on the plugged-in drive (or a copy,
                       --root), plus the map media of each train-site event (5 s MP3 and
                       spectrogram, see map). Full event clips are cut only for queued
                       events (clips).
          Every window also gets acoustic measures, on the audio BirdNET reads (150 Hz-12 kHz):
          peak frequency, bandwidth (5-95 % of the energy), level, contrast (how much a sound
          stands out of the background), pulse rate (peak of the amplitude envelope's
          spectrum, 1.5-30 Hz) and entropy (0 = pure tone, 1 = white noise). They describe the
          whole 3 s window, background included, and colour the map.
          Resumable: windows already embedded are skipped, but their verdicts are refreshed
          (re-run embed after new verdicts: seconds). settings.json records the model
          (file hash) and the audio settings; a change stops the run (--force re-embeds).
search    The query (an item_id or window_id of the atlas, or an audio file: the mean of
          its windows) is compared with every item (best window); the most similar items are
          written with their site, split, verdict and score. With --queue (detections scope
          only) the train-site results not judged yet are frozen as a review queue
          atlas_<name>, judged blind with review.py --queue atlas --name <name>, and read by
          make_generation.py as training material. A queue needs a train-site or XC seed
          (or an audio file): heldout items may be explored, never queued. Its event clips
          (event +- atlas.context_s) are cut from the drives: --drive D --root PATH here, or
          clips later, once per drive.
clips     Cut the missing event clips of a frozen atlas queue (--name) that are on the
          plugged-in drive (--drive, --root); prints what is still missing on other drives.
clusters  Judged false positives (an event of a class judged Noise) grouped by sound
          (HDBSCAN on PCA-reduced item embeddings): size, classes predicted, sites, and the
          train-site items nearest each cluster centre, to listen to and name the confusers.
listen    One window per cluster (GUI): the spectrograms of its 5 train-site items nearest
          the centre (the 3 s window between cyan lines, 1 s of audio either side). Listen,
          press m for 5 other items (seeded random order) to check the cluster is one sound,
          then type its name. The name is saved for every item shown, so it survives a new
          clusters run (a cluster takes the most common name of its items); clusters.csv
          and the map show it. Heldout items are never shown: what fools the model at the
          blind sites must not steer what we collect for training.
          Keys: 1-5 or a click play one item, Space plays all, m 5 more items, Enter types
          the name (Enter saves, Esc cancels), n / right next cluster, b / left previous,
          q quits. --cluster K: that cluster only.
map       One local page (atlas.dir/map.html) with a switch between the judged items and the
          detections (each embedded drive). Layouts (atlas.map: t-SNE, PCA, UMAP, in 2D and
          3D; 3D: drag to rotate, scroll to zoom), each with how much it keeps: the share of
          each item's 10 nearest neighbours still nearest on the map, and for PCA the share
          of the variance and what each axis follows (Spearman rho with the measures, time
          and score; descriptive, the items of a site are not independent). t-SNE and UMAP
          axes mean nothing. Colours: verdict, predicted class, false-alarm cluster (named by
          listen), neighbours disagreeing with the verdict (a possible label error), source,
          split, drive, generation, BirdNET score, time of day, day of year, each measure.
          Filters: source, split, verdict, predicted class, site. A click on a point: its
          details, 5 s of audio and a spectrogram (0-8 kHz), its 10 nearest items (in the full
          embedding, not on the map), for a detection its 5 nearest judged items, and commands
          to copy (search --queue, review.py --item, listen --cluster).
          Media: one 5 s MP3 (constant atlas.media.mp3_kbps, 16 kHz) and one small
          16-grey PNG per train-site / XC item, next to the page in atlas.dir/media/<scope>/
          (judged: built here; detections: by embed). Heldout items get none, and no command.
          Re-judging items because the atlas flags them biases the train-site precision
          estimates (the heldout ones are untouched).
          Layouts are cached in atlas.dir/projections/ (recomputed when the items change,
          or --force): a first run takes minutes, later ones seconds.
          --search NAME draws search_<name>.csv on it: the seed and its 20 nearest items
          (ringed, numbered).
figure    --search NAME: one image explaining a search: the map with the seed and its 20
          nearest items, the similarity of every item to the seed, and the spectrograms of
          the seed and its 5 nearest items.

Hygiene: atlas queues are training material chosen on purpose, never random: their
verdicts must never estimate precision (audit_events.py report reads only audit and
presence queues). Cluster names describe false alarms already judged: they never change a
verdict.

Writes, under atlas.dir (gitignored, local: site names inside):
    judged/index.csv, embeddings.npy, settings.json, measures.csv, measures.json
    detections/<drive>/index.csv, embeddings.npy, settings.json, measures.csv, measures.json
    detections/<drive>/clips/<event_id>.mp3   clips: event clips of queued events
    media/<scope>/<item>.mp3, <item>.png, media.json   map audio and spectrograms
    projections/<scope>/<method>_<dims>d.npz  map layouts (cache)
    map.html                                  the map page (open it in a browser)
    items_<scope>.csv                         every item of the map: verdict, context,
                                              measures, coordinates of each layout
Writes, under results/survey/atlas/:
    search_<name>.csv                       ranked results, rank 0 = the seed (committed)
    search_<name>.png                       figure --search (gitignored: an image)
    clusters.csv, cluster_items.csv         clusters of false positives (committed)
    cluster_names.csv                       listen: name of each item heard (append-only,
                                            last row of an item wins; committed)
    <review.dir>/atlas_<name>_queue.csv     search --queue: frozen review queue

Run from code/.
"""
import argparse
import base64
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_generation import windows_of  # noqa: E402
from make_review_packs import cut_audio, encode  # noqa: E402
from review import QUEUE_HEADER, audit_queue_name, load_judgments  # noqa: E402

from common.colours import CLASS_COLOURS  # noqa: E402
from common.config import load  # noqa: E402
from common.io import append_dicts, read_dicts, write_dicts  # noqa: E402

WIN = 3.0
RATE = 48000                     # BirdNET's sample rate
INDEX_HEADER = ["window_id", "scope", "source", "queue", "item_id", "site", "split", "label", "predicted",
                "max_conf", "gen", "audio_path", "read_s", "start_s", "clip_path", "clip_start_s",
                "file_id", "event_start_s", "event_end_s"]
RESULT_HEADER = ["rank", "similarity", "scope", "item_id", "queue", "site", "split", "label", "predicted",
                 "max_conf", "window_id"]
ATLAS_QUEUE_HEADER = QUEUE_HEADER + ["offset_s", "gen"]
ATLAS_COLOURS = {**CLASS_COLOURS, "Noise": "#85847e",
                 "Unsure": "#c9c8c1", "": "#dcdbd5"}
SAVE_EVERY = 512                 # windows embedded between two saves (a stopped run loses less)
TRAIN_SPLITS = ("train", "xc")   # items that may seed training material or be listened to when naming
NAMES_HEADER = ["item_id", "cluster", "name", "named_at"]
CLUSTERS_HEADER = ["cluster", "name", "items", "predicted", "sites", "top_sites", "mean_score", "listen_to"]
PAGE = 5                         # items shown at once by listen
LAYOUT_VERSION = 1               # bump when the layout code changes: cached layouts are recomputed
METHOD_NAMES = {"tsne": "t-SNE", "pca": "PCA", "umap": "UMAP"}
NEIGHBOURS_K = 10                # neighbours_kept: nearest items compared
MEASURES = ["peak_hz", "bandwidth_hz", "level_db", "contrast_db", "pulse_hz", "entropy"]
MEASURE_SETTINGS = {"version": 1, "band_hz": [150, 12000], "frame_s": 0.025, "envelope_hop_s": 0.005,
                    "pulse_range_hz": [1.5, 30]}   # a change re-measures every window (measures.json)
NUMBER_NAMES = {"score": "BirdNET score", "hour": "time of day", "day": "day of year",
                "peak_hz": "peak frequency", "bandwidth_hz": "bandwidth", "level_db": "level",
                "contrast_db": "contrast", "pulse_hz": "pulse rate", "entropy": "entropy",
                "disagree": "neighbours disagreeing"}
MEDIA_RATE = 16000               # map MP3s and spectrograms: 0-8 kHz
NEAR_JUDGED_K = 5                # detections map: nearest judged items listed for an event
FILE_TIME = re.compile(r"(\d{8})_(\d{6})(?:_(\d+))?$")   # file / clip ids: date_time[_clip offset s]
TIME_EPOCH = datetime(1900, 1, 1)                         # map page: times in minutes since then (the page uses it too)


# ---------------------------------------------------------------- embedding
def birdnet_settings(threads):
    """Configure birdnet_analyzer for embeddings, as its own embeddings command does.

    Args:
        threads (int): TFLite threads.

    Returns:
        dict: The settings recorded in settings.json (model name and hash, audio settings).
    """
    import birdnet_analyzer.config as bn_cfg
    bn_cfg.MODEL_PATH, bn_cfg.LABELS_FILE = bn_cfg.BIRDNET_MODEL_PATH, bn_cfg.BIRDNET_LABELS_FILE
    bn_cfg.SAMPLE_RATE, bn_cfg.SIG_LENGTH = bn_cfg.BIRDNET_SAMPLE_RATE, bn_cfg.BIRDNET_SIG_LENGTH
    bn_cfg.TFLITE_THREADS, bn_cfg.CPU_THREADS = max(1, int(threads)), 1
    model_path = Path(bn_cfg.MODEL_PATH)
    return {"model": model_path.name, "model_sha1": hashlib.sha1(model_path.read_bytes()).hexdigest()[:16],
            "sample_rate": bn_cfg.SAMPLE_RATE, "sig_length": bn_cfg.SIG_LENGTH,
            "fmin": bn_cfg.BANDPASS_FMIN, "fmax": bn_cfg.BANDPASS_FMAX}


def read_window(path, read_s):
    """One 3 s window as BirdNET reads it: 48 kHz mono, 0-15 kHz band-pass, zero-padded.

    Args:
        path (str | Path): Audio file.
        read_s (float): Window start in that file (s).

    Returns:
        numpy.ndarray: float32 samples, length 144,000.
    """
    from birdnet_analyzer import audio
    sig, _ = audio.open_audio_file(str(path), RATE, max(0.0, read_s), WIN, 0, 15000)
    out = np.zeros(int(WIN * RATE), dtype=np.float32)
    out[:min(len(sig), len(out))] = sig[:len(out)]
    return out


class BirdnetEmbedder:
    """Embeds lists of (audio path, start) windows with BirdNET's base model.

    Attributes:
        settings (dict): birdnet_settings().
        measured (dict): (audio path, start rounded to ms) -> window_measures() of every window
            embedded, so measure_into() need not read the audio a second time.
    """

    def __init__(self, threads):
        """Configure BirdNET.

        Args:
            threads (int): TFLite threads.
        """
        self.settings = birdnet_settings(threads)
        self.measured = {}

    def __call__(self, windows):
        """Embeddings of a batch of windows (their acoustic measures are kept in self.measured).

        Args:
            windows (list[tuple[str, float]]): (audio path, start s).

        Returns:
            numpy.ndarray: float32, shape (len(windows), 1024).
        """
        from birdnet_analyzer import model
        samples = [read_window(path, start) for path, start in windows]
        for (path, start), signal in zip(windows, samples, strict=True):
            self.measured[(str(path), round(float(start), 3))] = window_measures(signal, RATE)
        return np.asarray(model.embeddings(np.stack(samples)), dtype=np.float32)


# ---------------------------------------------------------------- acoustic measures and context
def window_measures(samples, rate):
    """Acoustic measures of one window, to colour the map and read its axes.

    Computed on the audio BirdNET reads (48 kHz, then a 150 Hz-12 kHz band). A window
    measure describes everything in the 3 s, background included, not the call alone.

    Args:
        samples (numpy.ndarray): Mono samples (zero padding past the end of the file is ignored).
        rate (int): Sample rate.

    Returns:
        dict[str, str]: MEASURES -> value as text, all "" for a silent or too short window:
            peak_hz (frequency of the most energy), bandwidth_hz (5-95 % of the energy),
            level_db (band energy, dB re full scale), contrast_db (95th - 5th percentile of
            25 ms frame energies: how much a sound stands out of the background), pulse_hz
            (peak of the amplitude envelope's spectrum, 1.5-30 Hz: pulses or wing beats per
            second), entropy (0 = a pure tone ... 1 = white noise).
    """
    from scipy.signal import butter, sosfiltfilt, welch
    samples = np.trim_zeros(np.asarray(samples, dtype=np.float64), "b")
    low, high = MEASURE_SETTINGS["band_hz"]
    if len(samples) < rate // 2 or not np.any(samples):
        return dict.fromkeys(MEASURES, "")
    freqs, power = welch(samples, rate, nperseg=2048)
    keep = (freqs >= low) & (freqs <= high)
    freqs, power = freqs[keep], power[keep]
    total = float(power.sum())
    if total <= 0:
        return dict.fromkeys(MEASURES, "")
    share = np.cumsum(power) / total
    f_low, f_high = freqs[np.searchsorted(share, 0.05)], freqs[min(np.searchsorted(share, 0.95), len(freqs) - 1)]
    fraction = power[power > 0] / total
    entropy = float(-(fraction * np.log(fraction)).sum() / np.log(len(power)))
    band = sosfiltfilt(butter(4, [low, high], btype="band", fs=rate, output="sos"), samples)
    frame = int(MEASURE_SETTINGS["frame_s"] * rate)
    n_frames = len(band) // frame
    frame_db = 10 * np.log10(np.mean(band[:n_frames * frame].reshape(n_frames, frame) ** 2, axis=1) + 1e-12)
    hop = int(MEASURE_SETTINGS["envelope_hop_s"] * rate)
    n_hops = len(band) // hop
    envelope = np.sqrt(np.mean(band[:n_hops * hop].reshape(n_hops, hop) ** 2, axis=1))
    envelope = (envelope - envelope.mean()) * np.hanning(n_hops)
    modulation = np.abs(np.fft.rfft(envelope, n=8192))
    mod_freqs = np.fft.rfftfreq(8192, d=hop / rate)
    lo_pulse, hi_pulse = MEASURE_SETTINGS["pulse_range_hz"]
    in_range = (mod_freqs >= lo_pulse) & (mod_freqs <= hi_pulse)
    return {"peak_hz": f"{freqs[np.argmax(power)]:.0f}", "bandwidth_hz": f"{f_high - f_low:.0f}",
            "level_db": f"{10 * np.log10(total * (freqs[1] - freqs[0]) + 1e-12):.1f}",
            "contrast_db": f"{np.percentile(frame_db, 95) - np.percentile(frame_db, 5):.1f}",
            "pulse_hz": f"{mod_freqs[in_range][np.argmax(modulation[in_range])]:.2f}", "entropy": f"{entropy:.3f}"}


def read_measures(folder):
    """Measures of the windows of one store, if made with the current MEASURE_SETTINGS.

    Args:
        folder (Path): Store folder.

    Returns:
        dict[str, dict]: window_id -> measures row ({} if none or made with other settings).
    """
    path, settings_path = folder / "measures.csv", folder / "measures.json"
    if not path.exists() or not settings_path.exists() \
            or json.loads(settings_path.read_text(encoding="utf-8")) != MEASURE_SETTINGS:
        return {}
    return {row["window_id"]: row for row in read_dicts(path)}


def save_measures(folder, measured):
    """Write the measures of one store (measures.csv + measures.json).

    Args:
        folder (Path): Store folder.
        measured (dict[str, dict]): window_id -> measures row.
    """
    folder.mkdir(parents=True, exist_ok=True)
    write_dicts(folder / "measures.csv", ["window_id"] + MEASURES, list(measured.values()))
    (folder / "measures.json").write_text(json.dumps(MEASURE_SETTINGS, indent=1) + "\n", encoding="utf-8")


def measure_into(folder, rows, reader=read_window, known=None, dry_run=False):
    """Measure the windows of a store not measured yet (resumable, saving as it goes).

    Args:
        folder (Path): Store folder.
        rows (list[dict]): Index rows of the windows to have (their audio must exist).
        reader (Callable): (audio path, start s) -> 48 kHz samples (read_window).
        known (dict | None): (audio path, start rounded to ms) -> measures already computed
            while embedding (BirdnetEmbedder.measured).
        dry_run (bool): Count only.

    Returns:
        tuple[int, int]: (windows measured before, windows measured now (to measure, dry run)).
    """
    measured = read_measures(folder)
    before = len(measured)
    todo = [row for row in rows if row["window_id"] not in measured]
    if dry_run or not todo:
        return before, len(todo)
    known = known or {}
    for k, row in enumerate(todo):
        values = known.get((row["audio_path"], round(float(row["read_s"]), 3)))
        if values is None:
            values = window_measures(reader(row["audio_path"], float(row["read_s"])), RATE)
        measured[row["window_id"]] = {"window_id": row["window_id"], **values}
        if (k + 1) % SAVE_EVERY == 0 or k + 1 == len(todo):
            save_measures(folder, measured)
    return before, len(todo)


def site_drives(cfg):
    """The drive of each survey site.

    Args:
        cfg (dict): Project config (survey.dir).

    Returns:
        dict[str, str]: site -> drive ({} if sites.csv is missing).
    """
    path = Path(cfg["survey"]["dir"]) / "sites.csv"
    return {row["site"]: row["drive"] for row in read_dicts(path)} if path.exists() else {}


def xc_dates(cfg):
    """Recording date and time of each XC training clip, from the Xeno-canto metadata.

    Args:
        cfg (dict): Project config (xc.clips_dir, xc.metadata_csv, xc.file_col).

    Returns:
        dict[str, tuple[str, str]]: clip file name -> (date, time) as Xeno-canto writes them.
    """
    clips_meta, xc_meta = Path(cfg["xc"]["clips_dir"]) / "metadata.csv", Path(cfg["xc"].get("metadata_csv", ""))
    if not clips_meta.exists() or not xc_meta.is_file():
        return {}
    file_col = cfg["xc"].get("file_col", "file-name")
    when = {row[file_col]: (row.get("date", ""), row.get("time", "")) for row in read_dicts(xc_meta)}
    return {Path(row["clip"]).name: when.get(row["recording"], ("", "")) for row in read_dicts(clips_meta)}


def item_time(item, xc_when):
    """When an item was recorded.

    Survey items: the date_time in their file or clip id (survey clips add their offset in
    the file, the last number of the id), plus the event start. XC clips: the date and time
    the recordist gave.

    Args:
        item (dict): Atlas row.
        xc_when (dict): xc_dates().

    Returns:
        tuple[datetime | None, bool]: (the time, whether the clock time is known).
    """
    if item["source"] == "xc":
        date, clock = xc_when.get(Path(item["audio_path"]).name, ("", ""))
        for text, pattern in ((f"{date} {clock}", "%Y-%m-%d %H:%M"), (date, "%Y-%m-%d")):
            try:
                return datetime.strptime(text, pattern), pattern.endswith("%M")
            except ValueError:
                continue
        return None, False
    match = FILE_TIME.search(item.get("file_id") or "")
    if not match:
        return None, False
    start = datetime.strptime(match[1] + match[2], "%Y%m%d%H%M%S")
    return start + timedelta(seconds=float(match[3] or 0) + float(item.get("event_start_s") or 0)), True


# ---------------------------------------------------------------- the windows to embed
def excluded_items(review_dir):
    """Item ids of the frozen heldout audit test set (never in the atlas).

    Args:
        review_dir (Path): review.dir.

    Returns:
        set[str]: Item ids.
    """
    path = review_dir / "audit_testset.csv"
    return {row["item_id"] for row in read_dicts(path)} if path.exists() else set()


def queue_windows(name, review_dir, raw_dir, max_n, gen, excluded):
    """Index rows of the judged items of one review queue, one per 3 s window.

    Args:
        name (str): Queue name.
        review_dir (Path): review.dir.
        raw_dir (Path): Raw BirdNET results of the run that made the events (best windows).
        max_n (int): Windows kept per event at most.
        gen (int | str): Generation whose detections the queue judges.
        excluded (set[str]): Item ids left out (test sets).

    Returns:
        list[dict]: Rows keyed by INDEX_HEADER.
    """
    queue_path, judgments_path = review_dir / f"{name}_queue.csv", review_dir / f"{name}_judgments.csv"
    if not queue_path.exists() or not judgments_path.exists():
        return []
    verdict_of = load_judgments(judgments_path)
    rows = []
    for item in read_dicts(queue_path):
        if item["item_id"] not in verdict_of or item["item_id"] in excluded:
            continue
        offset = float(item.get("offset_s") or 0.0)
        for start in windows_of(item, raw_dir, max_n):
            rows.append({"window_id": f"{name}:{item['item_id']}:{start:.1f}", "scope": "judged", "source": item["kind"],
                         "queue": name, "item_id": item["item_id"], "site": item["site"], "split": item["split"],
                         "label": verdict_of[item["item_id"]], "predicted": item["predicted"],
                         "max_conf": item["max_conf"], "gen": gen, "audio_path": item["clip_path"],
                         "read_s": f"{max(0.0, start - offset):.3f}", "start_s": f"{start:.1f}",
                         "clip_path": item["clip_path"], "clip_start_s": f"{offset:.3f}", "file_id": item["clip_id"],
                         "event_start_s": f"{float(item['start_s']) + offset:.1f}",
                         "event_end_s": f"{float(item['end_s']) + offset:.1f}"})
    return rows


def judged_windows(cfg):
    """Every judged window to embed: train, audit and presence queues, XC training clips.

    Args:
        cfg (dict): Project config.

    Returns:
        list[dict]: Rows keyed by INDEX_HEADER (test sets left out).
    """
    review_dir = Path(cfg["review"]["dir"])
    gens_dir = Path(cfg["generations"]["dir"])
    max_n = int(cfg["generations"].get("max_windows_per_item", 3))
    excluded = excluded_items(review_dir)
    rows = queue_windows("train", review_dir, Path(cfg["detection"]["dir"]) / "raw", max_n, 0, excluded)
    for path in sorted(review_dir.glob("train_gen*_queue.csv")):
        name = path.name[:-len("_queue.csv")]
        gen = int(re.sub(r"\D", "", name))
        rows += queue_windows(name, review_dir, gens_dir / f"gen_{gen}" / "detections" / "raw", max_n, gen, excluded)
    for gen, raw in sorted((int(g), Path(r)) for g, r in (cfg["generations"].get("audits") or {}).items()):
        for drive in cfg["survey"]["drives"]:
            for kind in ("audit", "presence"):
                rows += queue_windows(audit_queue_name(kind, drive, gen), review_dir, raw, max_n, gen, excluded)
    clips_dir = Path(cfg["xc"]["clips_dir"])
    for clip in sorted(clips_dir.glob("*/*.wav")):
        rows.append({"window_id": f"xc:{clip.parent.name}/{clip.name}", "scope": "judged", "source": "xc",
                     "queue": "xc", "item_id": f"xc:{clip.parent.name}/{clip.name}", "site": "", "split": "xc",
                     "label": clip.parent.name, "predicted": "", "max_conf": "", "gen": "",
                     "audio_path": str(clip), "read_s": "0.000", "start_s": "0.0", "clip_path": str(clip),
                     "clip_start_s": "0.000", "file_id": "", "event_start_s": "", "event_end_s": ""})
    return rows


def detection_windows(cfg, drive, root, context_s, limit=None):
    """Index rows of every kept event of one drive: its best <= 3 windows (read on the drive).

    Each row names the event clip (event +- context_s) a review queue would play; the clip is
    cut only if the event is queued (sound_atlas.py clips).

    Args:
        cfg (dict): Project config.
        drive (str): Drive name.
        root (Path): Drive root, or a copy of it.
        context_s (float): Seconds of the event clip on each side.
        limit (int | None): First N events only (tests).

    Returns:
        list[dict]: Rows keyed by INDEX_HEADER.
    """
    out_dir = Path(cfg["drive_detection"]["dir"])
    files = {row["file_id"]: row for row in read_dicts(out_dir / "files" / f"{drive}_files.csv")}
    events = [row for row in read_dicts(out_dir / "events.csv") if row["drive"] == drive][:limit]
    max_n, gen = int(cfg["generations"].get("max_windows_per_item", 3)), cfg["drive_detection"]["gen"]
    atlas_dir = Path(cfg["atlas"]["dir"]) / "detections" / drive / "clips"
    rows = []
    for event in events:
        start_s, end_s = float(event["start_s"]), float(event["end_s"])
        event_id = f"{event['file_id']}_{event['label']}_{int(start_s)}"
        audio = root / files[event["file_id"]]["rel_path"]
        clip_start = max(0.0, start_s - context_s)
        clip_path = atlas_dir / f"{event_id}.mp3"
        item = {"kind": "event", "clip_id": event["file_id"], "start_s": start_s, "end_s": end_s,
                "predicted": event["label"]}
        for start in windows_of(item, out_dir / "raw", max_n):
            rows.append({"window_id": f"det:{event_id}:{start:.0f}", "scope": "detections", "source": "event",
                         "queue": "", "item_id": event_id, "site": event["site"], "split": event["split"],
                         "label": "", "predicted": event["label"], "max_conf": event["max_conf"], "gen": gen,
                         "audio_path": str(audio), "read_s": f"{start:.3f}", "start_s": f"{start:.1f}",
                         "clip_path": str(clip_path), "clip_start_s": f"{clip_start:.3f}",
                         "file_id": event["file_id"], "event_start_s": f"{start_s:.1f}", "event_end_s": f"{end_s:.1f}"})
    return rows


# ---------------------------------------------------------------- the store
def store_paths(cfg, scope, drive=None):
    """Folder of one atlas store.

    Args:
        cfg (dict): Project config.
        scope (str): "judged" or "detections".
        drive (str | None): Drive (detections).

    Returns:
        Path: The folder.
    """
    base = Path(cfg["atlas"]["dir"]) / scope
    return base / drive if drive else base


def scope_folders(cfg, scope):
    """The store folders of one or both scopes.

    Args:
        cfg (dict): Project config.
        scope (str): "judged", "detections" or "all".

    Returns:
        list[Path]: Folders (detections: one per embedded drive).
    """
    folders = []
    if scope in ("judged", "all"):
        folders.append(store_paths(cfg, "judged"))
    if scope in ("detections", "all"):
        folders += sorted(p for p in store_paths(cfg, "detections").glob("*") if (p / "index.csv").exists())
    return folders


def read_store(folder):
    """Index rows and embeddings of one store.

    Args:
        folder (Path): Store folder.

    Returns:
        tuple[list[dict], numpy.ndarray]: (index rows, float32 embeddings in the same order).
    """
    if not (folder / "index.csv").exists():
        return [], np.zeros((0, 1024), dtype=np.float32)
    return read_dicts(folder / "index.csv"), np.load(folder / "embeddings.npy").astype(np.float32)


def save_store(folder, rows, embeddings, settings):
    """Write one store (index, embeddings as float16, settings).

    Args:
        folder (Path): Store folder.
        rows (list[dict]): Index rows.
        embeddings (numpy.ndarray): Same order as rows.
        settings (dict): Embedding settings.
    """
    folder.mkdir(parents=True, exist_ok=True)
    write_dicts(folder / "index.csv", INDEX_HEADER, rows)
    np.save(folder / "embeddings.npy", embeddings.astype(np.float16))
    (folder / "settings.json").write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")


def embed_into(folder, wanted, embedder, settings, force=False, dry_run=False):
    """Embed the windows not in a store yet, saving as it goes; refresh the others' verdicts.

    The rows of windows embedded earlier are replaced by their wanted rows, so a verdict
    given or corrected since (a pack consensus, a re-judged item) reaches the atlas without
    re-embedding. Rows no longer wanted are kept (a --limit run must not drop a drive).

    Args:
        folder (Path): Store folder.
        wanted (list[dict]): Index rows to have.
        embedder (Callable): list[(path, start)] -> embeddings.
        settings (dict): Settings of the embedder.
        force (bool): Drop a store made with other settings.
        dry_run (bool): Count only.

    Returns:
        tuple[int, int, int]: (windows already there, windows embedded now (to embed for a
            dry run), windows whose verdict changed since they were embedded).

    Raises:
        SystemExit: If the store was made with other settings and force is False.
    """
    rows, embeddings = read_store(folder)
    old = json.loads((folder / "settings.json").read_text(encoding="utf-8")) if (folder / "settings.json").exists() else None
    if rows and old != settings:
        if not force:
            raise SystemExit(f"{folder} was embedded with {old}; now {settings}: --force to re-embed everything")
        rows, embeddings = [], np.zeros((0, 1024), dtype=np.float32)
    done = {row["window_id"] for row in rows}
    todo = [row for row in wanted if row["window_id"] not in done]
    fresh = {row["window_id"]: row for row in wanted}
    relabelled = sum(row["window_id"] in fresh and fresh[row["window_id"]]["label"] != row["label"] for row in rows)
    stale = any(row["window_id"] in fresh and fresh[row["window_id"]] != row for row in rows)
    rows = [fresh.get(row["window_id"], row) for row in rows]
    if dry_run:
        return len(done), len(todo), relabelled
    if not todo:
        if stale:
            save_store(folder, rows, embeddings, settings)
        return len(done), 0, relabelled
    batch_size, pending_rows, pending_vectors = 32, [], []
    for k in range(0, len(todo), batch_size):
        batch = todo[k:k + batch_size]
        pending_vectors.append(embedder([(row["audio_path"], float(row["read_s"])) for row in batch]))
        pending_rows += batch
        if len(pending_rows) >= SAVE_EVERY or k + batch_size >= len(todo):   # save now and then
            embeddings = np.concatenate([embeddings, *pending_vectors])
            rows = rows + pending_rows
            pending_rows, pending_vectors = [], []
            save_store(folder, rows, embeddings, settings)
    return len(done), len(todo), relabelled


# ---------------------------------------------------------------- search, clusters, map
def load_scope(cfg, scope):
    """Index rows and unit-length embeddings of one or both scopes.

    Args:
        cfg (dict): Project config.
        scope (str): "judged", "detections" or "all".

    Returns:
        tuple[list[dict], numpy.ndarray]: (rows, embeddings normalised to unit length).
    """
    rows, parts = [], []
    for folder in scope_folders(cfg, scope):
        folder_rows, vectors = read_store(folder)
        rows += folder_rows
        parts.append(vectors)
    embeddings = np.concatenate(parts) if parts else np.zeros((0, 1024), dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return rows, embeddings / np.maximum(norms, 1e-9)


def query_vector(query, rows, embeddings, embedder_factory):
    """The query embedding and the atlas row it comes from (None for an audio file).

    Args:
        query (str): item_id or window_id of the atlas, or an audio file path.
        rows (list[dict]): Atlas rows (judged scope included, to find a seed).
        embeddings (numpy.ndarray): Unit embeddings, same order.
        embedder_factory (Callable): () -> embedder, used for an audio file only.

    Returns:
        tuple[numpy.ndarray, dict | None]: (unit query vector, a seed row or None).

    Raises:
        SystemExit: If the query is neither in the atlas nor an existing audio file.
    """
    hits = [k for k, row in enumerate(rows) if query in (row["item_id"], row["window_id"])]
    if hits:
        vector = embeddings[hits].mean(axis=0)
        return vector / max(np.linalg.norm(vector), 1e-9), rows[hits[0]]
    path = Path(query)
    if not path.exists():
        raise SystemExit(f"{query}: not an item_id / window_id of the atlas, nor an audio file")
    n = max(1, int(sf.info(str(path)).duration // WIN))
    vectors = embedder_factory()([(str(path), k * WIN) for k in range(min(n, 20))])
    vector = vectors.mean(axis=0)
    return vector / max(np.linalg.norm(vector), 1e-9), None


def rank_items(vector, rows, embeddings, exclude_item=None):
    """Items ranked by the cosine similarity of their best window to the query.

    Args:
        vector (numpy.ndarray): Unit query vector.
        rows (list[dict]): Atlas rows.
        embeddings (numpy.ndarray): Unit embeddings.
        exclude_item (str | None): The query's own item, left out.

    Returns:
        list[tuple[float, dict]]: (similarity, best window row), most similar first.
    """
    similarity = embeddings @ vector
    best = {}
    for k, row in enumerate(rows):
        if row["item_id"] == exclude_item:
            continue
        key = (row["scope"], row["item_id"])
        if key not in best or similarity[k] > best[key][0]:
            best[key] = (float(similarity[k]), row)
    return sorted(best.values(), key=lambda pair: -pair[0])


def atlas_queue_rows(name, ranked, n):
    """Review queue rows for the top train-site detections not judged yet.

    Args:
        name (str): Queue name suffix (atlas_<name>).
        ranked (list[tuple[float, dict]]): rank_items() output (detections scope).
        n (int): Items at most.

    Returns:
        list[dict]: Rows keyed by ATLAS_QUEUE_HEADER: the span relative to the event clip,
            offset_s = the clip's start in its file (as audit snippets).
    """
    rows = []
    for similarity, row in ranked:
        if row["scope"] != "detections" or row["split"] != "train":
            continue
        clip_start = float(row["clip_start_s"])
        rows.append({"item_id": f"atlas_{name}_{row['item_id']}", "kind": "atlas", "clip_id": row["file_id"],
                     "site": row["site"], "split": row["split"], "period": "", "clip_path": row["clip_path"],
                     "start_s": f"{float(row['event_start_s']) - clip_start:.1f}",
                     "end_s": f"{float(row['event_end_s']) - clip_start:.1f}", "predicted": row["predicted"],
                     "max_conf": row["max_conf"], "stratum": f"atlas:{name}:{similarity:.3f}",
                     "offset_s": f"{clip_start:.3f}", "gen": row["gen"]})
        if len(rows) >= n:
            break
    return rows


def item_table(rows, embeddings):
    """One unit vector per item (mean of its windows) with its first row.

    Args:
        rows (list[dict]): Atlas rows.
        embeddings (numpy.ndarray): Unit embeddings.

    Returns:
        tuple[list[dict], numpy.ndarray]: (item rows, unit item vectors).
    """
    groups = {}
    for k, row in enumerate(rows):
        groups.setdefault((row["scope"], row["item_id"]), []).append(k)
    items = [rows[ks[0]] for ks in groups.values()]
    vectors = np.stack([embeddings[ks].mean(axis=0) for ks in groups.values()]) if groups else np.zeros((0, 1024))
    return items, vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


def false_positive_clusters(rows, embeddings, classes, seed, min_size=8):
    """Clusters of judged false positives (an event of a class judged Noise).

    Args:
        rows (list[dict]): Judged atlas rows.
        embeddings (numpy.ndarray): Unit embeddings.
        classes (list[str]): Model classes.
        seed (int): Seed of the PCA.
        min_size (int): Smallest cluster.

    Returns:
        tuple[list[dict], list[int], list[int]]: (item rows, cluster label per item (-1 =
            none), indices of the train-site items nearest each cluster centre, 5 per
            cluster: heldout items are never listened to, so they never steer training).
    """
    from sklearn.cluster import HDBSCAN
    from sklearn.decomposition import PCA
    keep = [k for k, row in enumerate(rows) if row["label"] == "Noise" and row["predicted"] in classes]
    items, vectors = item_table([rows[k] for k in keep], embeddings[keep])
    if len(items) < min_size:
        return items, [-1] * len(items), []
    reduced = PCA(n_components=min(30, len(items) - 1), random_state=seed).fit_transform(vectors)
    labels = HDBSCAN(min_cluster_size=min_size, copy=True).fit_predict(reduced)
    representatives = []
    for cluster in sorted(set(labels) - {-1}):
        members = np.where(labels == cluster)[0]
        centre = reduced[members].mean(axis=0)
        train = np.array([k for k in members if items[k]["split"] in TRAIN_SPLITS], dtype=int)
        order = train[np.argsort(np.linalg.norm(reduced[train] - centre, axis=1))]
        representatives += [int(k) for k in order[:5]]
    return items, [int(label) for label in labels], representatives


def read_names(path):
    """Names given to the sounds of the items heard (listen).

    Args:
        path (Path): cluster_names.csv (an append-only log; may not exist yet).

    Returns:
        dict[str, str]: item_id -> name; the last row of an item wins ("" = name removed).
    """
    return {row["item_id"]: row["name"] for row in read_dicts(path)} if path.exists() else {}


def cluster_names(cluster_of, names):
    """The name of each cluster: the most common name among its named items.

    Names are kept per item, so they survive a new clusters run that renumbers the clusters.

    Args:
        cluster_of (dict[str, int]): item_id -> cluster (-1 = none).
        names (dict[str, str]): item_id -> name (read_names).

    Returns:
        dict[int, str]: cluster -> name ("name1 / name2" for a tie), clusters with no named item left out.
    """
    votes = {}
    for item_id, cluster in cluster_of.items():
        if cluster >= 0 and names.get(item_id):
            votes.setdefault(cluster, Counter())[names[item_id]] += 1
    out = {}
    for cluster, counts in votes.items():
        top = max(counts.values())
        out[cluster] = " / ".join(sorted(name for name, n in counts.items() if n == top))
    return out


def layout_settings(method, dims, seed, n_items, map_cfg):
    """Everything a layout depends on besides the vectors (cache key and record).

    Args:
        method (str): "tsne", "pca" or "umap".
        dims (int): 2 or 3.
        seed (int): atlas.seed.
        n_items (int): Number of items.
        map_cfg (dict): atlas.map section.

    Returns:
        dict: Settings.
    """
    settings = {"version": LAYOUT_VERSION, "method": method, "dims": dims, "seed": seed}
    if method == "tsne":
        settings["perplexity"] = min(30, max(5, n_items // 50))
    if method == "umap":
        settings["n_neighbors"] = min(int(map_cfg.get("umap_neighbors", 15)), n_items - 1)
        settings["min_dist"] = float(map_cfg.get("umap_min_dist", 0.1))
        settings["compatibility_layout"] = True        # the classic UMAP layout, pinned (a later default changes it)
    return settings


def projection(vectors, settings):
    """Coordinates of item vectors in 2 or 3 dimensions (PCA, t-SNE or UMAP), seeded.

    PCA is linear: its axes keep a share of the variance. t-SNE and UMAP (both after a PCA to
    50 dimensions) bend the space to keep neighbours together: their axes mean nothing.

    Args:
        vectors (numpy.ndarray): Unit item vectors.
        settings (dict): layout_settings().

    Returns:
        tuple[numpy.ndarray, list[float]]: ((n, dims) coordinates, the share of the variance
            kept by each axis: PCA only, [] otherwise).
    """
    from sklearn.decomposition import PCA
    method, dims, seed = settings["method"], settings["dims"], settings["seed"]
    if method == "pca":
        pca = PCA(n_components=dims, random_state=seed)
        return pca.fit_transform(vectors), [float(share) for share in pca.explained_variance_ratio_]
    reduced = PCA(n_components=min(50, len(vectors) - 1), random_state=seed).fit_transform(vectors)
    if method == "tsne":
        from sklearn.manifold import TSNE
        return TSNE(n_components=dims, random_state=seed, init="pca",
                    perplexity=settings["perplexity"]).fit_transform(reduced), []
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # umap imports TensorFlow (parametric UMAP): no log lines
    import umap
    return umap.UMAP(n_components=dims, n_neighbors=settings["n_neighbors"], min_dist=settings["min_dist"],
                     random_state=seed, n_jobs=1, compatibility_layout=settings["compatibility_layout"]) \
        .fit_transform(reduced), []


def neighbours_kept(vectors, coords, k=NEIGHBOURS_K):
    """How well a layout keeps neighbourhoods: the mean share of each item's k nearest items
    (in the full embedding) that are still among its k nearest in the layout.

    The one quality number comparable across PCA, t-SNE and UMAP, in 2D or 3D. 1.0 = every
    neighbourhood kept; a random layout gives about k / n.

    Args:
        vectors (numpy.ndarray): Unit item vectors (euclidean order = cosine order).
        coords (numpy.ndarray): Layout coordinates, same order.
        k (int): Neighbours compared.

    Returns:
        float: Mean share, 0-1.
    """
    from sklearn.neighbors import NearestNeighbors
    k = min(k, len(vectors) - 1)
    near_data = NearestNeighbors(n_neighbors=k).fit(vectors).kneighbors(return_distance=False)
    near_map = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(return_distance=False)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(near_data, near_map, strict=True)]))


def cached_layout(cfg, scope, items, vectors, method, dims, force=False):
    """One layout of the map, read from <atlas.dir>/projections/<scope>/ when the items, their
    vectors and the settings are unchanged; computed and saved otherwise.

    Args:
        cfg (dict): Project config (atlas.dir, atlas.seed, atlas.map).
        scope (str): Atlas scope.
        items (list[dict]): Item rows.
        vectors (numpy.ndarray): Unit item vectors, same order.
        method (str): "tsne", "pca" or "umap".
        dims (int): 2 or 3.
        force (bool): Recompute even if cached.

    Returns:
        tuple[numpy.ndarray, list[float], float, bool]: (coordinates centred and scaled into
            [-1, 1], variance share per axis (PCA), neighbours_kept, read from the cache).
    """
    settings = layout_settings(method, dims, int(cfg["atlas"]["seed"]), len(items), cfg["atlas"].get("map", {}))
    digest = hashlib.sha1("\n".join(item["item_id"] for item in items).encode("utf-8"))
    digest.update(np.ascontiguousarray(vectors, dtype=np.float32).tobytes())
    key = digest.hexdigest()
    path = Path(cfg["atlas"]["dir"]) / "projections" / scope / f"{method}_{dims}d.npz"
    if path.exists() and not force:
        cached = np.load(path)
        if str(cached["key"]) == key and json.loads(str(cached["settings"])) == settings:
            return cached["coords"], [float(v) for v in cached["variance"]], float(cached["kept"]), True
    coords, variance = projection(vectors, settings)
    kept = neighbours_kept(vectors, coords)
    coords = coords - coords.mean(axis=0)
    coords = coords / max(float(np.abs(coords).max()), 1e-9)          # one scale for all axes: shape kept
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, coords=coords, variance=np.array(variance, dtype=float), kept=kept, key=key,
             settings=json.dumps(settings, sort_keys=True))
    return coords, variance, kept, False


# ---------------------------------------------------------------- map media (small files next to the page)
def media_name(item_id):
    """File name stem of an item's media (the page computes the same from the item id).

    Args:
        item_id (str): Item id.

    Returns:
        str: The id with every character but A-Z a-z 0-9 _ . - replaced by _.
    """
    return re.sub(r"[^A-Za-z0-9_.-]", "_", item_id)


def media_paths(cfg, scope, item_id):
    """The MP3 and spectrogram of one item.

    Args:
        cfg (dict): Project config (atlas.dir).
        scope (str): "judged" or "detections".
        item_id (str): Item id.

    Returns:
        tuple[Path, Path]: (mp3, png) in atlas.dir/media/<scope>/.
    """
    stem = Path(cfg["atlas"]["dir"]) / "media" / scope / media_name(item_id)
    return stem.with_name(stem.name + ".mp3"), stem.with_name(stem.name + ".png")


def write_mp3(samples, path, kbps):
    """Save samples (MEDIA_RATE) as a constant-bitrate MP3: small, 0 to ~5.5 kHz at 16 kbps.

    libsndfile spreads compression_level 0-1 over MPEG-2 layer III's 160-8 kbps; LAME takes
    the nearest allowed rate.

    Args:
        samples (numpy.ndarray): Mono samples at MEDIA_RATE.
        path (Path): Output file.
        kbps (int): Bitrate (8-160).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, MEDIA_RATE, format="MP3", subtype="MPEG_LAYER_III", bitrate_mode="CONSTANT",
             compression_level=min(1.0, max(0.0, (160 - float(kbps)) / 152)))


def write_spectrogram(samples, path, media_cfg):
    """Save a small spectrogram (0-8 kHz, a few grey levels, loud = dark) as a palette PNG.

    Grey runs from the median level (the background: white) to the loudest 0.5 % (black), so
    field noise does not fill the picture and faint sounds stay visible.

    Args:
        samples (numpy.ndarray): Mono samples at MEDIA_RATE.
        path (Path): Output PNG.
        media_cfg (dict): atlas.media (spec_rows, spec_cols, spec_levels).
    """
    from PIL import Image

    from tools.annotator import compute_spectrogram
    n_rows, n_cols = int(media_cfg.get("spec_rows", 64)), int(media_cfg.get("spec_cols", 120))
    levels = int(media_cfg.get("spec_levels", 16))
    n_fft = 512
    hop = max(1, (len(samples) - n_fft) // max(1, n_cols - 1))
    spec, _, _ = compute_spectrogram(samples, MEDIA_RATE, n_fft, hop, 0, MEDIA_RATE / 2)
    spec = spec[:(spec.shape[0] // n_rows) * n_rows]
    spec = spec.reshape(n_rows, -1, spec.shape[1]).mean(axis=1)[:, :n_cols]
    top, background = float(np.percentile(spec, 99.5)), float(np.median(spec))
    loudness = np.clip((spec - background) / max(top - background, 1e-6), 0, 1)
    grey = ((levels - 1) - np.round(loudness * (levels - 1))).astype(np.uint8)[::-1]   # low frequencies at the bottom
    image = Image.fromarray(grey, "P")
    step = 255 // (levels - 1)
    image.putpalette([value for k in range(levels) for value in (k * step,) * 3])
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, optimize=True, bits=max(1, int(np.ceil(np.log2(levels)))))


def build_media(cfg, scope, items, dry_run=False):
    """The MP3 and spectrogram of every train-site / XC item, written once (existing files kept).

    The clip is the item's window with 1 s before and after (XC clips: the whole 3 s clip).
    Heldout items get none: what fools the model at the blind sites is never listened to.
    media.json records the settings: other atlas.media settings rewrite every file.

    Args:
        cfg (dict): Project config (atlas.dir, atlas.media).
        scope (str): "judged" or "detections".
        items (list[dict]): Item rows (first window of each item).
        dry_run (bool): Count only.

    Returns:
        dict[str, int]: written (to write, dry run), kept (already there), missing (audio not
            found), clashes (items whose media name another item already has: no media).
    """
    media_cfg = cfg["atlas"].get("media", {})
    settings = media_settings(cfg)
    settings_path = Path(cfg["atlas"]["dir"]) / "media" / scope / "media.json"
    same = settings_path.exists() and json.loads(settings_path.read_text(encoding="utf-8")) == settings
    recorded = same
    counts = Counter(written=0, kept=0, missing=0, clashes=0)
    owner = {}
    for item in items:
        if item["split"] not in TRAIN_SPLITS:
            continue
        name = media_name(item["item_id"])
        if owner.setdefault(name, item["item_id"]) != item["item_id"]:
            counts["clashes"] += 1
            continue
        mp3, png = media_paths(cfg, scope, item["item_id"])
        if same and mp3.exists() and png.exists():
            counts["kept"] += 1
            continue
        if not Path(item["audio_path"]).exists():
            counts["missing"] += 1
            continue
        counts["written"] += 1
        if dry_run:
            continue
        if not recorded:                              # first file written: record the settings
            settings_path.parent.mkdir(parents=True, exist_ok=True)
            settings_path.write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")
            recorded = True
        start, length = (0.0, None) if item["source"] == "xc" else (max(0.0, float(item["read_s"]) - 1.0), WIN + 2.0)
        samples = cut_audio(item["audio_path"], start, length, MEDIA_RATE)
        write_mp3(samples, mp3, media_cfg.get("mp3_kbps", 16))
        write_spectrogram(samples, png, media_cfg)
    return dict(counts)


def media_settings(cfg):
    """Everything the map media depend on (recorded in media/<scope>/media.json).

    Args:
        cfg (dict): Project config (atlas.media).

    Returns:
        dict: Settings.
    """
    media_cfg = cfg["atlas"].get("media", {})
    return {"version": 2, "rate": MEDIA_RATE, "clip_s": WIN + 2.0, "mp3_kbps": int(media_cfg.get("mp3_kbps", 16)),
            **{key: int(media_cfg.get(key, default)) for key, default in
               (("spec_rows", 64), ("spec_cols", 120), ("spec_levels", 16))}}


def folder_mb(folder):
    """Size of the files in a folder.

    Args:
        folder (Path): Folder (may not exist).

    Returns:
        float: Megabytes.
    """
    return sum(entry.stat().st_size for entry in os.scandir(folder) if entry.is_file()) / 1e6 if folder.exists() else 0.0


# ---------------------------------------------------------------- map: neighbours, meanings, page data
def nearest_items(vectors, k, others=None, chunk=1024):
    """The k most similar items of each item (cosine, in the full 1,024-number space).

    Args:
        vectors (numpy.ndarray): Unit item vectors.
        k (int): Neighbours per item.
        others (numpy.ndarray | None): Unit vectors to search (None: `vectors`, each item's
            own row left out).
        chunk (int): Rows compared at once (memory).

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: (indices into `others`, similarities), both
            (n, k), most similar first.
    """
    same = others is None
    others = vectors if same else others
    k = min(k, len(others) - (1 if same else 0))
    index = np.zeros((len(vectors), k), dtype=np.int64)
    similarity = np.zeros((len(vectors), k), dtype=np.float32)
    if k <= 0:
        return index, similarity
    others32 = np.asarray(others, dtype=np.float32)
    for start in range(0, len(vectors), chunk):
        block = np.asarray(vectors[start:start + chunk], dtype=np.float32) @ others32.T
        if same:
            block[np.arange(len(block)), np.arange(start, start + len(block))] = -np.inf
        top = np.argpartition(-block, k - 1, axis=1)[:, :k]
        top_sim = np.take_along_axis(block, top, axis=1)
        order = np.argsort(-top_sim, axis=1)
        index[start:start + len(block)] = np.take_along_axis(top, order, axis=1)
        similarity[start:start + len(block)] = np.take_along_axis(top_sim, order, axis=1)
    return index, similarity


def neighbour_disagreement(labels, near_index):
    """Share of each judged item's nearest judged items whose verdict differs from its own.

    A high share flags a possible label error (or a sound between two classes). Unsure and
    unjudged items get no value and are not counted as neighbours.

    Args:
        labels (list[str]): Verdict of each item.
        near_index (numpy.ndarray): nearest_items() indices into the same items.

    Returns:
        numpy.ndarray: Share 0-1 per item, nan when it has no value.
    """
    usable = [label not in ("", "Unsure") for label in labels]
    out = np.full(len(labels), np.nan)
    for i, label in enumerate(labels):
        others = [labels[j] for j in near_index[i] if usable[j]]
        if usable[i] and others:
            out[i] = sum(other != label for other in others) / len(others)
    return out


def axis_meanings(coords, numbers, n_top=3, min_items=10):
    """What each axis of a layout follows: Spearman rho with each numeric variable.

    Descriptive only: items of one site are not independent, so no interval is given.

    Args:
        coords (numpy.ndarray): (n, dims) layout coordinates (meaningful for PCA only).
        numbers (dict[str, numpy.ndarray]): Variable -> value per item (nan = unknown).
        n_top (int): Variables kept per axis.
        min_items (int): Fewest items with a value for a variable to be used.

    Returns:
        list[list[list]]: Per axis, [name, rho, items] of the strongest variables, |rho| first.
    """
    from scipy.stats import spearmanr
    meanings = []
    for axis in range(coords.shape[1]):
        found = []
        for name, values in numbers.items():
            values = np.asarray(values, dtype=float)
            known = np.isfinite(values)
            if known.sum() < min_items or np.ptp(values[known]) == 0:
                continue
            rho = float(spearmanr(coords[known, axis], values[known]).statistic)
            if np.isfinite(rho):
                found.append([name, round(rho, 3), int(known.sum())])
        meanings.append(sorted(found, key=lambda entry: -abs(entry[1]))[:n_top])
    return meanings


def pack(values, dtype):
    """Numbers as base64 of their little-endian bytes (the page reads them as a typed array).

    Args:
        values (array-like): Numbers.
        dtype (str): numpy dtype ("<u1", "<u2", "<u4", "<i2").

    Returns:
        str: Base64 text.
    """
    return base64.b64encode(np.ascontiguousarray(values, dtype=dtype).tobytes()).decode()


def pack_numbers(values):
    """Numbers (nan = unknown) as 16-bit steps over their range: 4 decimals are plenty for colours.

    Args:
        values (array-like): One number per item.

    Returns:
        dict: {"b64": uint16 codes (65535 = unknown), "min": first value, "step": value of a step}.
    """
    values = np.asarray(values, dtype=float)
    known = np.isfinite(values)
    codes = np.full(len(values), 65535, dtype="<u2")
    low = float(values[known].min()) if known.any() else 0.0
    step = (float(values[known].max()) - low) / 65534 if known.any() else 0.0
    step = step or 1.0
    codes[known] = np.round((values[known] - low) / step)
    return {"b64": pack(codes, "<u2"), "min": low, "step": step}


def pack_codes(values):
    """Text values as small codes into a table.

    Args:
        values (list[str]): One value per item.

    Returns:
        dict: {"table": sorted distinct values, "b64": codes, "bytes": 1 or 2}.
    """
    table = sorted(set(values))
    position = {value: k for k, value in enumerate(table)}
    size = 1 if len(table) < 256 else 2
    return {"table": table, "b64": pack([position[value] for value in values], f"<u{size}"), "bytes": size}


def pack_ids(items):
    """Item ids without the site name they contain (the page puts it back: prefix + site + rest).

    Args:
        items (list[dict]): Item rows (item_id, site).

    Returns:
        dict: {"prefixes": table, "b64": uint8 prefix codes (255 = the id holds no site name),
            "rest": the text after the site name (the whole id when it holds none)}.
    """
    prefixes, codes, rest = {}, [], []
    for item in items:
        item_id, site = item["item_id"], item["site"]
        at = item_id.find(site) if site else -1
        if at < 0 or len(prefixes) >= 255 and item_id[:at] not in prefixes:
            codes.append(255)
            rest.append(item_id)
            continue
        codes.append(prefixes.setdefault(item_id[:at], len(prefixes)))
        rest.append(item_id[at + len(site):])
    return {"prefixes": list(prefixes), "b64": pack(codes, "<u1"), "rest": rest}


# ---------------------------------------------------------------- commands
def run_embed(cfg, args, embedder_factory, reader=read_window):
    """embed: the judged windows, or the detections of one drive; their acoustic measures;
    for detections, the map media of the train-site events (the drive is plugged in now).

    Args:
        cfg (dict): Project config.
        args (argparse.Namespace): source, drive, root, limit, force, dry_run.
        embedder_factory (Callable): () -> embedder with a .settings dict.
        reader (Callable): (audio path, start s) -> 48 kHz window, for the measures.

    Raises:
        SystemExit: If --drive / --root are missing for detections.
    """
    detections = args.source == "detections"
    if not detections:
        wanted, folder = judged_windows(cfg), store_paths(cfg, "judged")
    else:
        if not args.drive or not args.root:
            raise SystemExit("embed --source detections needs --drive and --root (the plugged-in drive)")
        wanted = detection_windows(cfg, args.drive, Path(args.root), float(cfg["atlas"]["context_s"]), args.limit)
        folder = store_paths(cfg, "detections", args.drive)
    missing = sorted({row["audio_path"] for row in wanted if not Path(row["audio_path"]).exists()})
    if missing:
        kept = [row for row in wanted if Path(row["audio_path"]).exists()]
        print(f"warning: {len(missing)} audio files not found: {len(wanted) - len(kept)} of {len(wanted)} windows "
              f"skipped (drive not plugged in, or wrong --root?), e.g. {missing[0]}")
        wanted = kept
    by_source = Counter(row["source"] for row in wanted)
    first = {}
    for row in wanted:
        first.setdefault(row["item_id"], row)
    media_dir = Path(cfg["atlas"]["dir"]) / "media" / "detections"
    if args.dry_run:
        done, todo, relabelled = embed_into(
            folder, wanted, None, None if not (folder / "settings.json").exists()
            else json.loads((folder / "settings.json").read_text(encoding="utf-8")), dry_run=True)
        _, to_measure = measure_into(folder, wanted, dry_run=True)
        media = build_media(cfg, "detections", list(first.values()), dry_run=True) if detections else {}
        print(f"{len(wanted)} windows ({dict(by_source)}); {done} already embedded ({relabelled} verdicts "
              f"changed since), {todo} to embed, {to_measure} to measure"
              + (f"; map media of {media['written']} train-site events to write ({media['kept']} there)"
                 if detections else "") + "; nothing written (--dry-run)")
        return
    embedder = embedder_factory()
    done, new, relabelled = embed_into(folder, wanted, embedder, embedder.settings, force=args.force)
    _, measured = measure_into(folder, wanted, reader, getattr(embedder, "measured", None))
    line = (f"{folder}: {done + new} windows ({new} new, {relabelled} verdicts updated; {dict(by_source)}); "
            f"{measured} measured")
    if detections:
        media = build_media(cfg, "detections", list(first.values()))
        line += (f"; map media of {media['written']} train-site events written ({media['kept']} there, "
                 f"{folder_mb(media_dir):.0f} MB in {media_dir})")
    print(line)


def run_search(cfg, args, embedder_factory):
    """search: rank items by similarity to the query; optionally freeze a review queue.

    Args:
        cfg (dict): Project config.
        args (argparse.Namespace): query, scope, n, name, queue, force.
        embedder_factory (Callable): () -> embedder (audio-file queries only).

    Raises:
        SystemExit: If a queue is asked for the judged scope, from a heldout seed, or over a
            queue that exists already.
    """
    seeds_rows, seeds_vectors = load_scope(cfg, "all")
    vector, seed = query_vector(args.query, seeds_rows, seeds_vectors, embedder_factory)
    if args.queue:
        if args.scope != "detections":
            raise SystemExit("--queue needs --scope detections (judged items have their verdicts already)")
        if seed is not None and seed["split"] not in TRAIN_SPLITS:
            raise SystemExit(f"seed {args.query} is from a {seed['split']} site: heldout items may be explored "
                             "but never seed a training queue")
    rows, embeddings = load_scope(cfg, args.scope)
    if not rows:
        raise SystemExit(f"nothing embedded in scope {args.scope} yet (sound_atlas.py embed)")
    ranked = rank_items(vector, rows, embeddings, exclude_item=seed["item_id"] if seed else None)
    n = args.n or int(cfg["atlas"].get("n_results", 200))
    out_dir = Path("results/survey/atlas")
    result = [{"rank": k + 1, "similarity": f"{sim:.4f}", **{col: row.get(col, "") for col in RESULT_HEADER[2:]}}
              for k, (sim, row) in enumerate(ranked[:n])]
    if seed is not None:                                  # rank 0: the seed itself, for map / figure
        result.insert(0, {"rank": 0, "similarity": "1.0000", **{col: seed.get(col, "") for col in RESULT_HEADER[2:]}})
    write_dicts(out_dir / f"search_{args.name}.csv", RESULT_HEADER, result)
    labels = Counter(row["label"] or "not judged" for _, row in ranked[:n])
    print(f"wrote {out_dir / f'search_{args.name}.csv'}: top {n} of {len(ranked)} items; labels {dict(labels)}")
    if args.queue:
        path = Path(cfg["review"]["dir"]) / f"atlas_{args.name}_queue.csv"
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists (frozen): another --name, or --force while nothing is judged")
        queue = atlas_queue_rows(args.name, ranked, n)
        write_dicts(path, ATLAS_QUEUE_HEADER, queue)
        print(f"froze {path}: {len(queue)} train-site detections")
        drive, root = getattr(args, "drive", None), getattr(args, "root", None)
        written, missing = queue_clips(cfg, args.name, drive, root, dry_run=not (drive and root))
        report_queue_clips(args.name, written if drive and root else 0, missing)


def queue_clips(cfg, name, drive, root, dry_run=False):
    """Cut the event clips of a frozen atlas queue that are on one plugged-in drive (resumable).

    Clips are the event +- atlas.context_s, read on the drive, as the queue rows say (offset_s
    = clip start in the file, end_s relative to the clip).

    Args:
        cfg (dict): Project config.
        name (str): Queue name (atlas_<name>_queue.csv).
        drive (str | None): Drive plugged in (None: count only).
        root (str | Path | None): Its root (or a copy).
        dry_run (bool): Count only.

    Returns:
        tuple[int, dict[str, int]]: (clips written (to write, dry run), clips still missing per drive).

    Raises:
        SystemExit: If the queue does not exist.
    """
    queue_path = Path(cfg["review"]["dir"]) / f"atlas_{name}_queue.csv"
    if not queue_path.exists():
        raise SystemExit(f"{queue_path} not found: freeze it first (sound_atlas.py search ... --queue)")
    file_of = {}
    for path in sorted((Path(cfg["drive_detection"]["dir"]) / "files").glob("*_files.csv")):
        for row in read_dicts(path):
            file_of[row["file_id"]] = (path.name[:-len("_files.csv")], row["rel_path"])
    context, written, missing = float(cfg["atlas"]["context_s"]), 0, Counter()
    for row in read_dicts(queue_path):
        clip = Path(row["clip_path"])
        if clip.exists():
            continue
        file_drive, rel_path = file_of.get(row["clip_id"], ("unknown drive", ""))
        audio = Path(root) / rel_path if drive and root and file_drive == drive else None
        if audio is None or not audio.exists():
            missing[file_drive] += 1
            continue
        if not dry_run:
            encode(audio, float(row["offset_s"]), float(row["end_s"]) + context, 16000, clip)
        written += 1
    return written, dict(missing)


def report_queue_clips(name, written, missing):
    """Print what queue_clips() did and what is left.

    Args:
        name (str): Queue name.
        written (int): Clips written.
        missing (dict[str, int]): Clips still missing per drive.
    """
    left = "; ".join(f"{drive} {n}" for drive, n in sorted(missing.items()))
    print(f"{written} event clips written" + (f"; still to cut: {left}: plug each drive in and run "
                                              f"sound_atlas.py clips --name {name} --drive D --root <mount>"
                                              if missing else f"; judge them with review.py --queue atlas --name {name}"))


def run_clips(cfg, args):
    """clips: cut the event clips of a frozen atlas queue that are on the plugged-in drive.

    Args:
        cfg (dict): Project config.
        args (argparse.Namespace): name, drive, root, dry_run.

    Raises:
        SystemExit: If --name, --drive or --root is missing.
    """
    if not args.name or not args.drive or not args.root:
        raise SystemExit("clips needs --name (the queue), --drive and --root (the plugged-in drive)")
    written, missing = queue_clips(cfg, args.name, args.drive, args.root, dry_run=args.dry_run)
    if args.dry_run:
        print(f"{written} event clips to cut on {args.drive}; missing after that: {missing or 'none'}; "
              "nothing written (--dry-run)")
        return
    report_queue_clips(args.name, written, missing)


def run_clusters(cfg, args):
    """clusters: groups of judged false positives, with items to listen to.

    Args:
        cfg (dict): Project config.
        args (argparse.Namespace): min_size.
    """
    rows, embeddings = load_scope(cfg, "judged")
    items, labels, representatives = false_positive_clusters(rows, embeddings, list(cfg["classes"]),
                                                             int(cfg["atlas"]["seed"]), args.min_size)
    out_dir = Path("results/survey/atlas")
    reps = set(representatives)
    names = cluster_names({item["item_id"]: label for item, label in zip(items, labels, strict=True)},
                          read_names(out_dir / "cluster_names.csv"))
    write_dicts(out_dir / "cluster_items.csv", ["cluster", "representative", "item_id", "queue", "site", "split",
                                                "predicted", "max_conf"],
                [{"cluster": label, "representative": int(k in reps), **{c: item[c] for c in
                  ("item_id", "queue", "site", "split", "predicted", "max_conf")}}
                 for k, (item, label) in enumerate(zip(items, labels, strict=True))])
    summary = []
    for cluster in sorted(set(labels) - {-1}):
        members = [items[k] for k, label in enumerate(labels) if label == cluster]
        sites = Counter(item["site"] for item in members)
        summary.append({"cluster": cluster, "name": names.get(cluster, ""), "items": len(members),
                        "predicted": "; ".join(f"{c} {n}" for c, n in Counter(m["predicted"] for m in members).most_common()),
                        "sites": len(sites), "top_sites": "; ".join(f"{s} {n}" for s, n in sites.most_common(3)),
                        "mean_score": f"{np.mean([float(m['max_conf']) for m in members]):.3f}",
                        "listen_to": "; ".join(items[k]["item_id"] for k in representatives
                                               if labels[k] == cluster)})
    write_dicts(out_dir / "clusters.csv", CLUSTERS_HEADER, summary)
    print(f"{len(items)} judged false positives, {len(summary)} clusters "
          f"({sum(label == -1 for label in labels)} items in none, {len(names)} named); "
          f"wrote {out_dir / 'clusters.csv'}")
    for row in summary:
        if not row["listen_to"]:
            print(f"warning: cluster {row['cluster']} has no train-site item ({row['top_sites']}): "
                  "it cannot be listened to or named (heldout sites stay blind)")


def read_search(name):
    """The ranks of a written search.

    Args:
        name (str): Search name (search_<name>.csv).

    Returns:
        dict[str, int]: item_id -> rank (0 = the seed).

    Raises:
        SystemExit: If the search was not run.
    """
    path = Path("results/survey/atlas") / f"search_{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run sound_atlas.py search --name {name} first")
    return {row["item_id"]: int(row["rank"]) for row in read_dicts(path)}


def atlas_items(cfg, scope):
    """Items of a scope and their unit vectors (one per item).

    Args:
        cfg (dict): Project config.
        scope (str): Atlas scope.

    Returns:
        tuple[list[dict], numpy.ndarray]: (items, vectors).

    Raises:
        SystemExit: If too few items are embedded.
    """
    rows, embeddings = load_scope(cfg, scope)
    items, vectors = item_table(rows, embeddings)
    if len(items) < 10:
        raise SystemExit("too few items embedded for a map (sound_atlas.py embed)")
    return items, vectors


def atlas_map(cfg, scope, force=False):
    """Items, their unit vectors and their t-SNE 2-D coordinates (the figure's map).

    Args:
        cfg (dict): Project config.
        scope (str): Atlas scope.
        force (bool): Recompute the layout even if cached.

    Returns:
        tuple[list[dict], numpy.ndarray, numpy.ndarray]: (items, vectors, xy).
    """
    items, vectors = atlas_items(cfg, scope)
    return items, vectors, cached_layout(cfg, scope, items, vectors, "tsne", 2, force)[0]


def map_layouts(cfg, scope, items, vectors, force=False):
    """Every layout of atlas.map for one scope (cached), with what each keeps.

    Args:
        cfg (dict): Project config.
        scope (str): "judged" or "detections".
        items (list[dict]): Item rows.
        vectors (numpy.ndarray): Unit item vectors.
        force (bool): Recompute even if cached.

    Returns:
        tuple[dict, dict, list[str]]: (key "method-dims" -> coordinates, key -> {"kept",
            "variance"}, printed lines).

    Raises:
        SystemExit: If no layout method is available.
    """
    map_cfg = cfg["atlas"].get("map", {})
    layouts, info, lines = {}, {}, []
    for method in map_cfg.get("methods", ["tsne"]):
        if method == "umap" and importlib.util.find_spec("umap") is None:
            print("warning: umap-learn is not installed: UMAP layouts skipped (pip install umap-learn)")
            continue
        for dims in map_cfg.get("dims", [2]):
            coords, variance, kept, cached = cached_layout(cfg, scope, items, vectors, method, int(dims), force)
            key = f"{method}-{dims}"
            layouts[key] = coords
            info[key] = {"kept": round(kept, 4), "variance": [round(share, 4) for share in variance]}
            lines.append(f"{METHOD_NAMES[method]} {dims}D {kept:.0%}" + (f" ({sum(variance):.0%} var.)" if variance else "")
                         + (" cached" if cached else ""))
    if not layouts:
        raise SystemExit("no layout to draw: check atlas.map.methods")
    return layouts, info, lines


def item_numbers(cfg, scope, rows, items):
    """The numeric variables of each item: BirdNET score, time, acoustic measures (medians of
    its windows).

    Args:
        cfg (dict): Project config.
        scope (str): "judged" or "detections".
        rows (list[dict]): Window rows of the scope.
        items (list[dict]): Item rows (item_table order).

    Returns:
        tuple[dict[str, numpy.ndarray], list[datetime | None]]: (variable -> value per item, nan
            = unknown; "hour" is hours after noon so that evening, night and morning follow
            each other), (recording time per item).
    """
    measured = {}
    for folder in scope_folders(cfg, scope):
        measured.update(read_measures(folder))
    windows = {}
    for row in rows:
        if row["window_id"] in measured:
            windows.setdefault((row["scope"], row["item_id"]), []).append(measured[row["window_id"]])
    numbers = {name: np.full(len(items), np.nan) for name in ["score", "hour", "day", *MEASURES]}
    xc_when, times = xc_dates(cfg), []
    for i, item in enumerate(items):
        if item.get("max_conf"):
            numbers["score"][i] = float(item["max_conf"])
        when, clock = item_time(item, xc_when)
        times.append(when)
        if when is not None:
            numbers["day"][i] = when.timetuple().tm_yday
            if clock:
                numbers["hour"][i] = (when.hour + when.minute / 60 - 12) % 24
        for name in MEASURES:
            values = [float(entry[name]) for entry in windows.get((item["scope"], item["item_id"]), []) if entry[name]]
            if values:
                numbers[name][i] = float(np.median(values))
    return numbers, times


def time_codes(times):
    """Recording times as whole minutes since TIME_EPOCH (uint32 on the page; XC goes back decades).

    Args:
        times (list[datetime | None]): Time of each item.

    Returns:
        list[int]: Minutes since TIME_EPOCH, 0xFFFFFFFF when unknown or out of range.
    """
    codes = []
    for when in times:
        minutes = int((when - TIME_EPOCH).total_seconds() // 60) if when else -1
        codes.append(minutes if 0 <= minutes < 0xFFFFFFFF else 0xFFFFFFFF)
    return codes


def scope_page(cfg, scope, args, judged=None):
    """Everything the page shows of one scope, packed small, and the table of its items.

    Args:
        cfg (dict): Project config.
        scope (str): "judged" or "detections".
        args (argparse.Namespace): search (or None), force.
        judged (tuple | None): (judged items, their unit vectors), for the detections map: the
            nearest judged items of each event.

    Returns:
        tuple[dict | None, list[dict], numpy.ndarray, list[dict]]: (page data, None if too few
            items; items; unit vectors; rows of items_<scope>.csv).
    """
    rows, embeddings = load_scope(cfg, scope)
    items, vectors = item_table(rows, embeddings)
    if len(items) < 10:
        return None, items, vectors, []
    layouts, layout_info, lines = map_layouts(cfg, scope, items, vectors, getattr(args, "force", False))
    numbers, times = item_numbers(cfg, scope, rows, items)
    near_index, near_sim = nearest_items(vectors, NEIGHBOURS_K)
    labels = [item["label"] or "" for item in items]
    cluster_of, names = {}, {}
    clusters_path = Path("results/survey/atlas/cluster_items.csv")
    if scope == "judged":
        numbers["disagree"] = neighbour_disagreement(labels, near_index)
        if clusters_path.exists():
            cluster_of = {row["item_id"]: int(row["cluster"]) for row in read_dicts(clusters_path)}
            names = cluster_names(cluster_of, read_names(clusters_path.parent / "cluster_names.csv"))
    for key in layouts:                                  # what the axes of PCA follow (same axes in 2D and 3D)
        if key.startswith("pca"):
            layout_info[key]["axes"] = axis_meanings(layouts[key], numbers)
    media = build_media(cfg, scope, items) if scope == "judged" else {}
    has_media = [int(item["split"] in TRAIN_SPLITS and media_paths(cfg, scope, item["item_id"])[0].exists())
                 for item in items]
    rank_of = read_search(args.search) if getattr(args, "search", None) else {}
    ranks = [rank_of.get(item["item_id"], -1) for item in items]
    ranks = [rank if rank <= 20 else -1 for rank in ranks]
    drives = site_drives(cfg)
    minutes = time_codes(times)
    index_type = "<u2" if len(items) < 65535 else "<u4"
    data = {"n": len(items), "ids": pack_ids(items), "k": int(near_index.shape[1]),
            "codes": {"label": pack_codes(labels), "predicted": pack_codes([item["predicted"] for item in items]),
                      "source": pack_codes([item["source"] for item in items]),
                      "split": pack_codes([item["split"] for item in items]),
                      "site": pack_codes([item["site"] for item in items]),
                      "drive": pack_codes([drives.get(item["site"], "") for item in items]),
                      "gen": pack_codes([str(item["gen"]) for item in items])},
            "numbers": {name: pack_numbers(values) for name, values in numbers.items()},
            "time": pack(minutes, "<u4"), "media": pack(has_media, "<u1"), "rank": pack(ranks, "<i2"),
            "cluster": pack([cluster_of.get(item["item_id"], -2) for item in items], "<i2") if scope == "judged" else "",
            "cluster_names": {str(k): v for k, v in names.items()},
            "layouts": {key: pack(np.round(coords * 32767), "<i2") for key, coords in layouts.items()},
            "dims": {key: int(coords.shape[1]) for key, coords in layouts.items()},
            "layout_info": layout_info, "index_bytes": int(index_type[-1]),
            "near": pack(near_index, index_type), "near_sim": pack(np.clip(np.round(near_sim * 255), 0, 255), "<u1")}
    if judged is not None and scope == "detections":
        judged_index, judged_sim = nearest_items(vectors, NEAR_JUDGED_K, others=judged[1])
        data.update({"near_judged": pack(judged_index, "<u2" if len(judged[0]) < 65535 else "<u4"),
                     "near_judged_sim": pack(np.clip(np.round(judged_sim * 255), 0, 255), "<u1"),
                     "kj": int(judged_index.shape[1]), "judged_index_bytes": 2 if len(judged[0]) < 65535 else 4})
    table = []
    for i, item in enumerate(items):
        row = {"item_id": item["item_id"], "scope": scope, "source": item["source"], "queue": item["queue"],
               "site": item["site"], "drive": drives.get(item["site"], ""), "split": item["split"],
               "label": item["label"], "predicted": item["predicted"], "max_conf": item["max_conf"], "gen": item["gen"],
               "time": times[i].isoformat(timespec="minutes") if times[i] else "",
               "cluster": cluster_of.get(item["item_id"], "")}
        for name, values in numbers.items():
            row[name] = "" if np.isnan(values[i]) else round(float(values[i]), 4)
        for key, coords in layouts.items():
            for axis in range(coords.shape[1]):
                row[f"{key.replace('-', '')}d_{'xyz'[axis]}"] = round(float(coords[i, axis]), 4)
        table.append(row)
    n_measured = int(np.isfinite(numbers["peak_hz"]).sum())
    print(f"{scope}: {len(items)} items, {n_measured} measured; layouts (neighbours kept): {', '.join(lines)}"
          + (f"; media {media['written']} written, {media['kept']} there"
             + (f", {media['missing']} audio missing" if media.get("missing") else "") if media else "")
          + f"; {sum(has_media)} playable ({folder_mb(Path(cfg['atlas']['dir']) / 'media' / scope):.0f} MB of media)")
    if media.get("clashes"):
        print(f"warning: {media['clashes']} items share a media file name with another item: no audio for them")
    return data, items, vectors, table


def run_map(cfg, args):
    """map: one local page of the judged items and the detections (a switch), with every layout of
    atlas.map, colours, filters, and a panel for the clicked item (audio, spectrogram,
    neighbours, commands).

    Args:
        cfg (dict): Project config.
        args (argparse.Namespace): scope, search (a search name to draw, or None), force, dry_run.

    Raises:
        SystemExit: If no scope has enough items embedded.
    """
    atlas_dir = Path(cfg["atlas"]["dir"])
    scopes = ["judged", "detections"] if args.scope == "all" else [args.scope]
    if getattr(args, "dry_run", False):
        for scope in scopes:
            rows, embeddings = load_scope(cfg, scope)
            items, _ = item_table(rows, embeddings)
            media = build_media(cfg, scope, items, dry_run=True) if scope == "judged" else {}
            print(f"{scope}: {len(items)} items" + (f"; media to write {media['written']} ({media['kept']} there, "
                                                    f"{media['missing']} audio missing)" if media else ""))
        print(f"nothing written (--dry-run); the page would be {atlas_dir / 'map.html'}")
        return
    scopes_data, tables, judged = {}, [], None
    if "detections" in scopes and "judged" not in scopes:
        rows, embeddings = load_scope(cfg, "judged")
        judged = item_table(rows, embeddings) if rows else None
    for scope in scopes:
        data, items, vectors, table = scope_page(cfg, scope, args, judged)
        if data is None:
            print(f"{scope}: {len(items)} items embedded, too few for a map: left out (sound_atlas.py embed)")
            continue
        scopes_data[scope] = data
        tables.append((scope, table))
        if scope == "judged":
            judged = (items, vectors)
    if not scopes_data:
        raise SystemExit("too few items embedded for a map (sound_atlas.py embed)")
    for scope, table in tables:
        write_dicts(atlas_dir / f"items_{scope}.csv", list(table[0]), table)
    default = cfg["atlas"].get("map", {}).get("default", "tsne-2")
    template = (Path(__file__).resolve().parent / "viz_assets" / "atlas_page.html").read_text(encoding="utf-8")
    d3 = Path(cfg["viz"]["d3"]).read_text(encoding="utf-8")
    payload = {"scopes": scopes_data, "colours": ATLAS_COLOURS, "search": getattr(args, "search", None) or "",
               "default": default, "number_names": NUMBER_NAMES, "neighbours_k": NEIGHBOURS_K,
               "classes": list(cfg.get("classes", []))}
    page = template.replace("/*__D3__*/", d3).replace("/*__DATA__*/", json.dumps(payload, separators=(",", ":")))
    out = atlas_dir / "map.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB; {', '.join(scopes_data)}) and "
          f"{', '.join(f'items_{scope}.csv' for scope, _ in tables)} next to it: open the page in a browser; keep it local")


def run_figure(cfg, args):
    """figure: one image explaining a search (map, similarity, spectrograms of the nearest items).

    Args:
        cfg (dict): Project config (viewer settings for the spectrograms).
        args (argparse.Namespace): search, scope.

    Raises:
        SystemExit: If the search has no seed from the atlas (an audio-file query).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tools.annotator import compute_spectrogram
    rank_of = read_search(args.search)
    seed_id = next((item for item, rank in rank_of.items() if rank == 0), None)
    if seed_id is None:
        raise SystemExit("figure needs a search seeded with an atlas item (rank 0 in the CSV)")
    items, vectors, xy = atlas_map(cfg, args.scope, getattr(args, "force", False))
    k_seed = next(k for k, item in enumerate(items) if item["item_id"] == seed_id)
    similarity = vectors @ vectors[k_seed]
    near = sorted((rank_of[item["item_id"]], k) for k, item in enumerate(items)
                  if 1 <= rank_of.get(item["item_id"], -1) <= 20)
    colour = [ATLAS_COLOURS.get(item["label"], "#9e9d97") for item in items]

    fig = plt.figure(figsize=(13, 9))
    grid = fig.add_gridspec(3, 6, height_ratios=[1.25, 1.25, 1], hspace=0.6, wspace=0.5)
    ax = fig.add_subplot(grid[:2, :4])
    ax.scatter(xy[:, 0], xy[:, 1], s=4, c=colour, alpha=0.18, linewidths=0)
    ks = [k for _, k in near]
    ax.scatter(xy[ks, 0], xy[ks, 1], s=46, c=[colour[k] for k in ks], edgecolors="#0b0b0b", linewidths=1)
    for rank, k in near[:5]:
        ax.annotate(str(rank), xy[k], xytext=(5, 4), textcoords="offset points", fontsize=8, fontweight="bold")
    ax.scatter(*xy[k_seed], s=260, marker="*", c=colour[k_seed], edgecolors="#0b0b0b", linewidths=1.2, zorder=5)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("The atlas map: each dot is a judged item, close dots sound alike. "
                 "Star = the seed, ringed = its 20 nearest items", fontsize=9, loc="left")
    for label, code in ATLAS_COLOURS.items():
        if label:
            ax.scatter([], [], s=30, c=code, label=label)
    ax.legend(frameon=False, fontsize=8, loc="lower left", title="verdict", title_fontsize=8)

    hist = fig.add_subplot(grid[:2, 4:])
    others = np.delete(similarity, [k_seed] + ks)
    hist.hist(others, bins=50, color="#c9c8c1", label="every other item")
    hist.hist(similarity[ks], bins=12, color="#0b0b0b", label="its 20 nearest items")
    cut = similarity[ks].min()
    hist.axvline(cut, color="#0b0b0b", linewidth=0.8, linestyle="--")
    hist.annotate(f"the 20 nearest:\nsimilarity >= {cut:.2f}", (cut, hist.get_ylim()[1] * 0.55), xytext=(-8, 0),
                  textcoords="offset points", ha="right", fontsize=8)
    hist.set_xlabel("similarity to the seed (cosine)")
    hist.set_ylabel("items")
    hist.set_title("How alike: most items are far from the seed", fontsize=9, loc="left")
    hist.legend(frameon=False, fontsize=8)

    viewer = cfg["viewer"]
    for col, k in enumerate([k_seed] + ks[:5]):
        item, ax_spec = items[k], fig.add_subplot(grid[2, col])
        start = max(0.0, float(item["read_s"]) - 1.0)
        audio, rate = sf.read(item["audio_path"], start=int(start * sf.info(item["audio_path"]).samplerate),
                              frames=int(5 * sf.info(item["audio_path"]).samplerate), dtype="float32", always_2d=True)
        spec, f_lo, f_hi = compute_spectrogram(audio.mean(axis=1), rate, viewer["n_fft"], viewer["hop_length"], 0,
                                               min(8000, rate / 2))
        top = np.percentile(spec, 99.5)
        ax_spec.imshow(spec, origin="lower", aspect="auto", cmap="Greys", vmin=top - 60, vmax=top,
                       extent=[0, len(audio) / rate, f_lo / 1000, f_hi / 1000])
        ax_spec.set_xticks([]), ax_spec.tick_params(labelsize=6)
        head = "SEED" if k == k_seed else f"#{col} · sim {similarity[k]:.2f}"
        ax_spec.set_title(f"{head}\n{item['label'] or 'not judged'} (pred. {item['predicted'] or '-'})",
                          fontsize=7, color=ATLAS_COLOURS.get(item["label"], "#0b0b0b"))
    caption = fig.add_subplot(grid[2, :])
    caption.axis("off")
    caption.set_title("Spectrograms (0-8 kHz, 5 s) of the seed and its 5 nearest items: title colour = your verdict",
                      fontsize=9, loc="left", pad=34)
    out = Path("results/survey/atlas") / f"search_{args.search}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------- naming the clusters (listen)
def listen_plan(cfg, seed):
    """The clusters to listen to, each with its train-site items in listening order.

    Args:
        cfg (dict): Project config (atlas.dir).
        seed (int): Seed of the order of the items after the representatives.

    Returns:
        list[dict]: One dict per row of clusters.csv: "summary" (the row), "items" (atlas rows
            of its train-site and XC items: the representatives first, nearest the centre
            first, then the others in a seeded random order), "members" (item ids of every
            member) and "n_heldout" (members never shown).

    Raises:
        SystemExit: If sound_atlas.py clusters was not run.
    """
    out_dir = Path("results/survey/atlas")
    if not (out_dir / "clusters.csv").exists():
        raise SystemExit(f"{out_dir / 'clusters.csv'} not found: run sound_atlas.py clusters first")
    first_row = {}
    for row in read_dicts(store_paths(cfg, "judged") / "index.csv"):
        first_row.setdefault(row["item_id"], row)
    members = {}
    for row in read_dicts(out_dir / "cluster_items.csv"):
        members.setdefault(int(row["cluster"]), []).append(row["item_id"])
    plan = []
    for summary in read_dicts(out_dir / "clusters.csv"):
        cluster = int(summary["cluster"])
        listenable = [item_id for item_id in members.get(cluster, [])
                      if item_id in first_row and first_row[item_id]["split"] in TRAIN_SPLITS]
        reps = [item_id for item_id in summary["listen_to"].split("; ") if item_id in listenable]
        others = [item_id for item_id in listenable if item_id not in reps]
        others = [others[k] for k in np.random.default_rng(seed + cluster).permutation(len(others))]
        plan.append({"summary": summary, "items": [first_row[item_id] for item_id in reps + others],
                     "members": members.get(cluster, []),
                     "n_heldout": len(members.get(cluster, [])) - len(listenable)})
    return plan


def short_site(text):
    """Site names shortened to the microphone number and the place ("001 Tanavelle").

    Args:
        text (str): A site name, or text holding several (top_sites of clusters.csv).

    Returns:
        str: The text with each site name shortened.
    """
    return re.sub(r"[\w-]*?SMMICRO_(\d+)_\d+_", r"\1 ", text, flags=re.IGNORECASE)


def listen_audio(item):
    """An item's 3 s window with 1 s before and after, mono, read from its audio file.

    Args:
        item (dict): Atlas row (audio_path, read_s = window start in the file).

    Returns:
        tuple[numpy.ndarray | None, int, float]: (samples, sample rate, start of the samples
            in the file in seconds); samples None if the audio file is missing.
    """
    path = Path(item["audio_path"])
    if not path.exists():
        return None, 0, 0.0
    rate = sf.info(path).samplerate
    start = max(0.0, float(item["read_s"]) - 1.0)
    audio, rate = sf.read(path, start=int(start * rate), frames=int((WIN + 2.0) * rate), dtype="float32",
                          always_2d=True)
    return audio.mean(axis=1), rate, start


def name_of(entry, names):
    """The current name of a listen_plan() cluster.

    Args:
        entry (dict): A listen_plan() cluster.
        names (dict[str, str]): item_id -> name.

    Returns:
        str: The name ("" if none of its items is named).
    """
    cluster = int(entry["summary"]["cluster"])
    return cluster_names(dict.fromkeys(entry["members"], cluster), names).get(cluster, "")


def refresh_cluster_names(out_dir, names):
    """Rewrite the name column of clusters.csv from the names given so far.

    Args:
        out_dir (Path): results/survey/atlas.
        names (dict[str, str]): item_id -> name.
    """
    rows = read_dicts(out_dir / "clusters.csv")
    cluster_of = {row["item_id"]: int(row["cluster"]) for row in read_dicts(out_dir / "cluster_items.csv")}
    found = cluster_names(cluster_of, names)
    for row in rows:
        row["name"] = found.get(int(row["cluster"]), "")
    write_dicts(out_dir / "clusters.csv", CLUSTERS_HEADER, rows)


class ClusterListener:
    """Matplotlib window to listen to the clusters one by one and name their sound.

    Keys are listed in the module docstring (listen).

    Attributes:
        plan (list[dict]): listen_plan() clusters.
        names (dict[str, str]): item_id -> name, updated at each save.
        names_path (Path): cluster_names.csv (appended to).
        index (int): Cluster shown.
        page (int): Page of PAGE items shown (0 = the representatives).
        draft (str | None): Name being typed (None when not typing).
        clips (list[dict | None]): Audio, rate and playhead of each item shown.
    """
    def __init__(self, cfg, plan, names, names_path):
        """Set up the figure and the key bindings, then show the first cluster.

        Args:
            cfg (dict): Project config (viewer settings for the spectrograms).
            plan (list[dict]): listen_plan() clusters (at least one).
            names (dict[str, str]): Names so far (item_id -> name).
            names_path (Path): cluster_names.csv.
        """
        import matplotlib.pyplot as plt

        from tools.annotator import compute_spectrogram
        self.plt, self.spectrogram = plt, compute_spectrogram
        for key in [key for key in plt.rcParams if key.startswith("keymap.")]:
            plt.rcParams[key] = []
        self.viewer_cfg = cfg.get("viewer", {})
        self.plan, self.names, self.names_path = plan, names, names_path
        self.index, self.page, self.draft, self.clips = 0, 0, None, []
        self._playing, self._timer, self._queue = None, None, []
        self.fig = plt.figure(figsize=(16, 7))
        self.axes = [self.fig.add_axes([0.04 + k * 0.19, 0.24, 0.17, 0.52]) for k in range(PAGE)]
        self.fig.text(0.04, 0.97, "[1-5 or click] play one   [Space] play all   [m] 5 more items   "
                      "[Enter] type the name (Enter saves, Esc cancels)   [n / right] next cluster   "
                      "[b / left] previous   [q] quit", fontsize=9, va="top")
        self.title = self.fig.text(0.04, 0.92, "", fontsize=13, weight="bold", va="top")
        self.detail = self.fig.text(0.04, 0.875, "", fontsize=9, va="top", color="0.3", linespacing=1.6)
        self.name_line = self.fig.text(0.04, 0.1, "", fontsize=14)
        self.msg = self.fig.text(0.04, 0.04, "", fontsize=10, color="darkred")
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.show(0)

    def entry(self):
        """The cluster shown.

        Returns:
            dict: A listen_plan() cluster.
        """
        return self.plan[self.index]

    def shown_so_far(self):
        """The items of the cluster shown up to the current page (the ones a name applies to).

        Returns:
            list[dict]: Atlas rows.
        """
        return self.entry()["items"][:(self.page + 1) * PAGE]

    def show(self, index, page=0):
        """Draw the spectrograms of one page of a cluster's items.

        Args:
            index (int): Cluster index in the plan.
            page (int): Page (0 = the representatives).
        """
        self._stop()
        self.index, self.page, self.draft, self.clips = index, page, None, []
        entry = self.entry()
        summary, items = entry["summary"], entry["items"]
        shown = items[page * PAGE:(page + 1) * PAGE]
        viewer = self.viewer_cfg
        for k, ax in enumerate(self.axes):
            ax.clear()
            item = shown[k] if k < len(shown) else None
            audio, rate, start = listen_audio(item) if item else (None, 0, 0.0)
            if audio is None or not len(audio):
                ax.set_axis_off()
                if item:
                    ax.text(0.5, 0.5, "audio not found", ha="center", transform=ax.transAxes)
                self.clips.append(None)
                continue
            ax.set_axis_on()
            spec, f_low, f_high = self.spectrogram(audio, rate, viewer.get("n_fft", 1024),
                                                   viewer.get("hop_length", 256), viewer.get("f_min", 0),
                                                   min(viewer.get("f_max", 10000), rate / 2))
            vmax = float(np.percentile(spec, 99.5))
            ax.imshow(spec, origin="lower", aspect="auto", cmap=viewer.get("cmap", "magma"),
                      extent=[0, len(audio) / rate, f_low, f_high], vmin=vmax - viewer.get("db_range", 70),
                      vmax=vmax, interpolation="nearest")
            window = float(item["read_s"]) - start
            for edge in (window, window + WIN):
                ax.axvline(edge, color="cyan", lw=1)
            playhead = ax.axvline(0, color="white", lw=1.2, visible=False)
            site = short_site(item["site"]) or item["queue"]
            site = site if len(site) <= 34 else site[:31] + "..."
            score = f" {float(item['max_conf']):.2f}" if item.get("max_conf") else ""
            ax.set_title(f"{k + 1}   {site}\nBirdNET: {item['predicted']}{score}", fontsize=8, loc="left")
            ax.set_xlabel("seconds", fontsize=8)
            ax.tick_params(labelsize=7)
            if k:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("frequency (Hz)", fontsize=8)
            self.clips.append({"audio": audio, "rate": rate, "playhead": playhead})
        name = name_of(entry, self.names)
        self.title.set_text(f"Cluster {summary['cluster']}   ({self.index + 1}/{len(self.plan)})   "
                            + (f"named: {name}" if name else "not named yet"))
        which = "the 5 nearest its centre" if page == 0 else "other items, random order"
        heldout = f", {entry['n_heldout']} at heldout sites not shown" if entry["n_heldout"] else ""
        self.detail.set_text(
            f"{summary['items']} false alarms (judged Noise), BirdNET said {summary['predicted']}; "
            f"{summary['sites']} sites, most: {short_site(summary['top_sites'])}\n"
            + (f"items {page * PAGE + 1}-{page * PAGE + len(shown)} of {len(items)} on train sites ({which})"
               f"{heldout}. Cyan lines: the 3 s window BirdNET heard."
               if items else f"no train-site item{heldout}: nothing to listen to (blind sites)"))
        self._draw_name()
        self._msg("")

    def _draw_name(self):
        """Show the name line (the draft while typing)."""
        if self.draft is not None:
            self.name_line.set_text(f"name: {self.draft}|      (Enter saves it for the {len(self.shown_so_far())} "
                                    "items shown so far, Esc cancels)")
        else:
            name = name_of(self.entry(), self.names)
            self.name_line.set_text(f"name: {name or '-'}      [Enter] to type a name")
        self.fig.canvas.draw_idle()

    def _msg(self, text):
        """Show a message at the bottom.

        Args:
            text (str): Message ("" clears it).
        """
        self.msg.set_text(text)
        self.fig.canvas.draw_idle()

    def save(self, name):
        """Append the name for every item shown so far, then go to the next cluster.

        Args:
            name (str): The name typed ("" saves nothing).
        """
        self.draft = None
        if not name or not self.entry()["items"]:
            return self._draw_name()
        heard = self.shown_so_far()
        cluster, now = self.entry()["summary"]["cluster"], datetime.now().isoformat(timespec="seconds")
        append_dicts(self.names_path, NAMES_HEADER,
                     [{"item_id": item["item_id"], "cluster": cluster, "name": name, "named_at": now}
                      for item in heard])
        self.names.update({item["item_id"]: name for item in heard})
        if self.index + 1 < len(self.plan):
            self.show(self.index + 1)
        else:
            self.show(self.index, self.page)
        self._msg(f"saved: cluster {cluster} = {name} ({len(heard)} items)"
                  + ("" if self.index + 1 < len(self.plan) else ". Last cluster: q to quit"))

    def play(self, k, then=()):
        """Play item k of the page with a moving playhead; then the items in `then`.

        Args:
            k (int): Position on the page (0-4).
            then (tuple[int]): Items to play next (Space plays them all).
        """
        self._stop()
        clip = self.clips[k] if k < len(self.clips) else None
        if clip is None:
            return self.play(then[0], then[1:]) if then else None
        segment = clip["audio"].copy()
        if self.viewer_cfg.get("normalize_playback", True) and np.abs(segment).max() > 0:
            segment *= 0.8 / np.abs(segment).max()
        try:
            import sounddevice as sd
            sd.stop()
            sd.play(segment, clip["rate"])
        except Exception as err:
            return self._msg(f"cannot play audio: {err}")
        self._playing, self._queue = (k, time.time(), len(segment) / clip["rate"]), list(then)
        self._timer = self.fig.canvas.new_timer(interval=60)
        self._timer.add_callback(self._tick)
        self._timer.start()

    def _tick(self):
        """Timer callback: move the playhead; at the end, play the next queued item or stop."""
        k, started, length = self._playing
        elapsed = time.time() - started
        if elapsed >= length:
            return self.play(self._queue[0], tuple(self._queue[1:])) if self._queue else self._stop()
        self.clips[k]["playhead"].set_xdata([elapsed] * 2)
        self.clips[k]["playhead"].set_visible(True)
        self.fig.canvas.draw_idle()

    def _stop(self):
        """Stop playback and hide the playhead."""
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        if self._playing is not None:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass
            clip = self.clips[self._playing[0]]
            if clip:
                clip["playhead"].set_visible(False)
                self.fig.canvas.draw_idle()
        self._playing, self._queue = None, []

    def _on_click(self, event):
        """Play the item clicked.

        Args:
            event (matplotlib.backend_bases.MouseEvent): The click.
        """
        if event.inaxes in self.axes and self.draft is None:
            self.play(self.axes.index(event.inaxes))

    def _on_key(self, event):
        """Dispatch a key press: typing a name, playback, pages, clusters, quit.

        Args:
            event (matplotlib.backend_bases.KeyEvent): The key event.
        """
        key = event.key
        if key is None:
            return
        if self.draft is not None:
            if key == "enter":
                self.save(self.draft.strip())
            elif key == "escape":
                self.draft = None
                self._draw_name()
            elif key == "backspace":
                self.draft = self.draft[:-1]
                self._draw_name()
            elif len(key) == 1:
                self.draft += key
                self._draw_name()
            return
        if key in [str(k + 1) for k in range(PAGE)]:
            self.play(int(key) - 1)
        elif key == " ":
            if self._playing is not None:
                self._stop()
            else:
                self.play(0, tuple(range(1, len(self.clips))))
        elif key == "m":
            if (self.page + 1) * PAGE < len(self.entry()["items"]):
                self.show(self.index, self.page + 1)
            else:
                self._msg(f"all {len(self.entry()['items'])} train-site items of this cluster shown")
        elif key in ("n", "right") and self.index + 1 < len(self.plan):
            self.show(self.index + 1)
        elif key in ("b", "left") and self.index > 0:
            self.show(self.index - 1)
        elif key in ("enter", "t"):
            if self.entry()["items"]:
                self.draft = name_of(self.entry(), self.names)
                self._draw_name()
        elif key == "q":
            self._stop()
            self.plt.close(self.fig)

    def run(self):
        """Open the window (blocks until it is closed)."""
        self.plt.show()


def run_listen(cfg, args):
    """listen: hear each cluster's train-site items and name their sound (GUI).

    Args:
        cfg (dict): Project config.
        args (argparse.Namespace): cluster (only this one, or None), dry_run.

    Raises:
        SystemExit: If the cluster asked for does not exist.
    """
    out_dir = Path("results/survey/atlas")
    plan = listen_plan(cfg, int(cfg["atlas"]["seed"]))
    if args.cluster is not None:
        plan = [entry for entry in plan if int(entry["summary"]["cluster"]) == args.cluster]
        if not plan:
            raise SystemExit(f"no cluster {args.cluster} in {out_dir / 'clusters.csv'}")
    names_path = out_dir / "cluster_names.csv"
    names = read_names(names_path)
    for entry in plan:
        summary, name = entry["summary"], name_of(entry, names)
        print(f"cluster {summary['cluster']}: {summary['items']} false alarms ({summary['predicted']}), "
              f"{len(entry['items'])} on train sites" + (f", named: {name}" if name else ""))
        if not entry["items"]:
            print(f"warning: cluster {summary['cluster']} has heldout items only: not shown (blind sites)")
    if args.dry_run or not plan:
        return
    before = len(read_dicts(names_path)) if names_path.exists() else 0
    ClusterListener(cfg, plan, names, names_path).run()
    refresh_cluster_names(out_dir, names)
    added = (len(read_dicts(names_path)) if names_path.exists() else 0) - before
    print(f"{added} item names appended to {names_path}; clusters.csv name column updated. "
          "Run sound_atlas.py map to see the names on the map.")


def main():
    """CLI entry point: embed, search, clips, clusters, listen, map or figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["embed", "search", "clips", "clusters", "listen", "map", "figure"])
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--source", choices=["judged", "detections"], default="judged", help="embed: what to embed")
    parser.add_argument("--drive", help="embed --source detections / clips / search --queue: the plugged-in drive")
    parser.add_argument("--root", help="embed --source detections / clips / search --queue: the drive root (or a copy)")
    parser.add_argument("--limit", type=int, help="embed --source detections: first N events only (test)")
    parser.add_argument("--query", help="search: item_id / window_id of the atlas, or an audio file")
    parser.add_argument("--scope", choices=["judged", "detections", "all"], default="all", help="search / map scope")
    parser.add_argument("--n", type=int, help="search: results (default atlas.n_results)")
    parser.add_argument("--name", help="search: name of the result (and queue); clips: the queue")
    parser.add_argument("--queue", action="store_true", help="search: freeze the train-site results as a review queue")
    parser.add_argument("--min-size", type=int, default=8, help="clusters: smallest cluster")
    parser.add_argument("--cluster", type=int, help="listen: this cluster only")
    parser.add_argument("--search", help="map / figure: a search to draw (search_<name>.csv)")
    parser.add_argument("--force", action="store_true",
                        help="re-embed (settings changed) / replace a queue / recompute the map layouts")
    parser.add_argument("--dry-run", action="store_true",
                        help="embed / clips / listen / map: show what would be done, write nothing")
    args = parser.parse_args()
    cfg = load(args.config)
    factory = lambda: BirdnetEmbedder(cfg["atlas"].get("threads", 4))  # noqa: E731
    if args.command == "embed":
        run_embed(cfg, args, factory)
    elif args.command == "search":
        if not args.query or not args.name:
            raise SystemExit("search needs --query and --name")
        run_search(cfg, args, factory)
    elif args.command == "clips":
        run_clips(cfg, args)
    elif args.command == "clusters":
        run_clusters(cfg, args)
    elif args.command == "listen":
        run_listen(cfg, args)
    elif args.command == "figure":
        if not args.search:
            raise SystemExit("figure needs --search NAME")
        run_figure(cfg, args)
    else:
        run_map(cfg, args)


if __name__ == "__main__":
    main()
