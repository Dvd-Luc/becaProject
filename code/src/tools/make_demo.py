"""Build the presentation demo: a demo pack page, a demo review.py queue, an annotator
section and the talk's figures, none of which can touch the real data or the packs.

    python src/tools/make_demo.py --dry-run               # what would be picked, write nothing
    python src/tools/make_demo.py                         # demo page, review queue, annotator section
    python src/tools/make_demo.py --figures               # + figures, English labels
    python src/tools/make_demo.py --figures --lang fr     # + figures, French labels (decimal commas)
    python src/tools/make_demo.py --force                 # rewrite everything, clear the demo verdicts
                                                          # and labels (after a rehearsal)

Then, for the talk (from code/; demo = results/survey/review_packs/demo):
    open demo/DEMO.html in a browser (a private window leaves nothing behind)
    python src/survey/review.py --queue audit --drive DEMO --dir results/survey/review_packs/demo/review
    python src/tools/annotator.py --config results/survey/review_packs/demo/demo_config.yaml --section annotator_demo

Part of the audience is judging the review packs blind, so the demo never shows a packed
item, an event linked to one, or any event from a recording that holds one. Its items are
gen 2 audit events (audit_D1..D4) of train sites, judged by you: snipe drumming, snipe
call, drumming judged as another sound (often a horse) and a call judged as another
sound. No Song: every survey Song verdict is in the packs. The pack page and the review
queue get different items, seeded by review.seed. The picks are frozen in answers.csv
on first use and reused (--force picks again, with the same seed).

The annotator demo opens two Xeno-canto training recordings, short, one with drumming
and one with calls, and none with a Song label (XC Song labels are in the packs). Its
labels go to demo/labels, never to the training labels.

Figures (--figures, --lang en|fr): gens 0-3 on both test sets need an evaluate.py run
into demo/eval (it reuses the cached scores; the committed compare*.csv stay as they are):
    python src/survey/evaluate.py --gens 0 1 2 3 --out results/survey/review_packs/demo/eval
    python src/survey/evaluate.py --gens 0 1 2 3 --testset xc --out results/survey/review_packs/demo/eval
  generations.png   false alarms per hour (survey test set) and XC test AP, gens 0-3
  audit_bins.png    gen 3 precision per class x score bin, train vs heldout sites
  spectrograms.png  snipe drumming, drumming judged as another sound, snipe call (the
                    longest event of each kind; --spec-items DEMO-003 ... to choose)

Writes (under --out, default results/survey/review_packs/demo, gitignored):
    DEMO.html                           demo pack page (page id DEMO: its own browser storage)
    answers.csv                         answer key for you (never shown): where, item_id,
                                        predicted, verdict, max_conf, site
    review/audit_gen<K>_DEMO_queue.csv  demo review.py queue (K = drive_detection.gen)
    demo_config.yaml                    project.yaml + section annotator_demo
    annotator_demo.csv                  the XC recordings of the annotator demo
    annotator_answers.csv               their real labels, recordist and XC link (credit)
    audio/                              MP3 cache of DEMO.html
    figures/<lang>/*.png                with --figures

Run from code/.
"""
import argparse
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "survey"))   # make_review_packs, review
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_review_packs import (
    TEMPLATE,
    frozen_items,
    page_data,
    read_packs,
    review_queues,
    write_page,
)
from review import audit_queue_name

from common.colours import CLASS_COLOURS
from common.config import load
from common.io import read_dicts, write_dicts
from tools.annotator import compute_spectrogram

KINDS = {                                  # demo kind -> (predicted, your verdict)
    "drumming": ("Drumming", "Drumming"),
    "call": ("Call", "Call"),
    "drumming_noise": ("Drumming", "Noise"),
    "call_noise": ("Call", "Noise"),
}
PAGE_PICKS = {"drumming": 2, "call": 2, "drumming_noise": 2}            # best + random
QUEUE_PICKS = {"drumming": 2, "call": 2, "drumming_noise": 2, "call_noise": 1}
ANSWER_HEADER = ["where", "pack_item", "kind", "queue", "item_id", "predicted", "verdict", "max_conf", "site"]
MAX_XC_S = 60.0                            # annotator demo: recordings at most this long
SPEC_S, SPEC_MAX_HZ, SPEC_DB = 8.0, 6000.0, 55.0   # spectrogram figure: event seconds shown, top, dB range
CLASS_ORDER = ("Call", "Drumming", "Song")                       # left to right in the figures
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
TEXTS = {
    "en": {"Call": "Call", "Drumming": "Drumming", "Song": "Song", "gen": "Generation",
           "fa_title": "Field false alarms (survey test set, heldout sites)",
           "fa_axis": "False alarms per hour, any class, score ≥ 0.5 (log)",
           "ap_title": "Recognition on unseen recordists (XC test set)", "ap_axis": "Average precision",
           "lower0": "lower CI bound at 0 drawn at the axis",
           "bins_title": "Gen 3: share of true detections per score bin (blind audit)",
           "bins_axis": "Precision (weighted, 95 % CI)", "bin": "Score bin", "train": "train sites",
           "heldout": "heldout sites", "song_floor": "Song kept from 0.7",
           "spec_drum": "Snipe drumming", "spec_noise": "Taken for drumming: another sound",
           "spec_call": "Snipe call", "time": "Time (s)", "freq": "kHz",
           "spec_note": "White box: the span the model flagged"},
    "fr": {"Call": "Cri", "Drumming": "Chevrotement", "Song": "Chant", "gen": "Génération",
           "fa_title": "Fausses alarmes sur le terrain (sites de test)",
           "fa_axis": "Fausses alarmes par heure, toutes classes, score ≥ 0,5 (log)",
           "ap_title": "Reconnaissance, enregistreurs inconnus (test XC)", "ap_axis": "Précision moyenne (AP)",
           "lower0": "borne basse à 0 dessinée sur l'axe",
           "bins_title": "Gén. 3 : part de vraies détections par classe de score (audit à l'aveugle)",
           "bins_axis": "Précision (pondérée, IC 95 %)", "bin": "Classe de score", "train": "sites d'entraînement",
           "heldout": "sites de test", "song_floor": "Chant gardé à partir de 0,7",
           "spec_drum": "Chevrotement de bécassine", "spec_noise": "Pris pour un chevrotement : autre son",
           "spec_call": "Cri de bécassine", "time": "Temps (s)", "freq": "kHz",
           "spec_note": "Cadre blanc : la zone signalée par le modèle"},
}


def kind_of(row, verdict):
    """The demo kind of a judged audit event.

    Args:
        row (dict): Queue row (predicted).
        verdict (str): Your last verdict.

    Returns:
        str | None: Key of KINDS, or None when the event is no demo kind.
    """
    return next((kind for kind, pair in KINDS.items() if pair == (row["predicted"], verdict)), None)


def packed_sets(cfg, queues):
    """What a reviewer can meet in a pack: packed items, items linked to one, their recordings.

    Args:
        cfg (dict): The whole project config.
        queues (dict): make_review_packs.review_queues() output.

    Returns:
        tuple[set[str], set[str]]: "<queue>:<item_id>" keys packed or linked to a packed
            item, and the clip_id of every recording holding one of them.
    """
    rows_of, linked = frozen_items(read_packs(Path(cfg["review_packs"]["dir"])))
    packed = set(rows_of) | linked
    packed_files = {queues[key.split(":", 1)[0]]["rows"][key.split(":", 1)[1]]["clip_id"]
                    for key in packed if key.split(":", 1)[0] in queues
                    and key.split(":", 1)[1] in queues[key.split(":", 1)[0]]["rows"]}
    return packed, packed_files


def safe_candidates(cfg, queues):
    """Gen 2 audit events that no reviewer can meet in a pack, grouped by demo kind.

    Args:
        cfg (dict): The whole project config.
        queues (dict): make_review_packs.review_queues() output.

    Returns:
        tuple[dict[str, list[dict]], int]: kind -> candidate rows (with queue, verdict),
            sorted by item_id; and the number of recordings holding a packed item.
    """
    packed, packed_files = packed_sets(cfg, queues)
    gen2_names = [name for name in queues if name.startswith(audit_queue_name("audit", "D", 2))]
    candidates = {kind: [] for kind in KINDS}
    for name in sorted(gen2_names):
        queue = queues[name]
        for item_id, row in queue["rows"].items():
            last = queue["last"].get(item_id)
            if (last is None or f"{name}:{item_id}" in packed or row["clip_id"] in packed_files
                    or row["split"] != "train" or not Path(row["clip_path"]).exists()):
                continue
            kind = kind_of(row, last["verdict"])
            if kind:
                candidates[kind].append({**row, "queue": name, "verdict": last["verdict"]})
    for rows in candidates.values():
        rows.sort(key=lambda row: row["item_id"])
    return candidates, len(packed_files)


def pick(candidates, seed):
    """Choose the page items (best-scoring + random per kind) and other items for the queue.

    Args:
        candidates (dict[str, list[dict]]): safe_candidates() output.
        seed (str): Random seed.

    Returns:
        tuple[list[dict], list[dict]]: Page rows and queue rows, each shuffled; no row in both.
    """
    rng = random.Random(seed)
    page, queue = [], []
    for kind, rows in candidates.items():
        left = list(rows)
        n_page, n_queue = PAGE_PICKS.get(kind, 0), QUEUE_PICKS.get(kind, 0)
        if len(left) < n_page + n_queue:
            raise SystemExit(f"only {len(left)} safe '{kind}' events, {n_page + n_queue} needed")
        if n_page:
            best = max(left, key=lambda row: float(row["max_conf"]))
            left.remove(best)
            page += [{**best, "kind": kind}] + [{**row, "kind": kind} for row in rng.sample(left, n_page - 1)]
            left = [row for row in left if row["item_id"] not in {item["item_id"] for item in page}]
        queue += [{**row, "kind": kind} for row in rng.sample(left, n_queue)]
    rng.shuffle(page)
    rng.shuffle(queue)
    return page, queue


def answer_rows(page, queue):
    """The answer key rows.

    Args:
        page (list[dict]): Page picks, in page order.
        queue (list[dict]): Queue picks, in queue order.

    Returns:
        list[dict]: Rows keyed by ANSWER_HEADER.
    """
    rows = []
    for where, picks in (("page", page), ("review", queue)):
        for k, row in enumerate(picks, start=1):
            rows.append({"where": where, "pack_item": f"DEMO-{k:03d}" if where == "page" else k, "kind": row["kind"],
                         "queue": row["queue"], "item_id": row["item_id"], "predicted": row["predicted"],
                         "verdict": row["verdict"], "max_conf": row["max_conf"], "site": row["site"]})
    return rows


def frozen_picks(answers_path, queues):
    """The picks of an earlier run, from answers.csv.

    Args:
        answers_path (Path): answers.csv.
        queues (dict): review_queues() output.

    Returns:
        tuple[list[dict], list[dict]]: Page rows and queue rows, in their frozen order.
    """
    page, queue = [], []
    for answer in read_dicts(answers_path):
        row = {**queues[answer["queue"]]["rows"][answer["item_id"]], "queue": answer["queue"],
               "verdict": answer["verdict"], "kind": answer["kind"]}
        (page if answer["where"] == "page" else queue).append(row)
    return page, queue


def xc_picks(cfg):
    """Two short XC training recordings for the annotator demo: one with drumming, one with calls.

    Args:
        cfg (dict): The whole project config (annotator section).

    Returns:
        list[tuple[dict, list[str]]]: (metadata row, its label lines), drumming first.

    Raises:
        SystemExit: If no recording fits.
    """
    ann_cfg = cfg["annotator"]
    labels_dir, audio_dir = Path(ann_cfg["labels_dir"]), Path(ann_cfg["audio_dir"])
    file_col = ann_cfg["file_col"]
    picks = []
    for wanted in ("Drumming", "Call"):
        best = None
        for meta in read_dicts(Path(ann_cfg["metadata_csv"])):
            stem = Path(meta[file_col]).stem
            label_path = labels_dir / f"{stem}.txt"
            if not label_path.exists() or not (audio_dir / meta[file_col]).exists():
                continue
            lines = [line for line in label_path.read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.startswith("\\")]
            labels = {line.split("\t")[-1].strip() for line in lines}
            minutes, _, seconds = meta["length"].partition(":")
            length_s = int(minutes) * 60 + int(seconds or 0)
            if wanted not in labels or "Song" in labels or length_s > MAX_XC_S or meta["q"] not in ("A", "B"):
                continue
            if any(meta[file_col] == other[file_col] for other, _ in picks):
                continue
            score = (labels != {wanted}, -sum(line.split("\t")[-1].strip() == wanted for line in lines), meta["id"])
            if best is None or score < best[0]:
                best = (score, meta, lines)
        if best is None:
            raise SystemExit(f"no XC training recording <= {MAX_XC_S:.0f} s with {wanted} labels and no Song")
        picks.append((best[1], best[2]))
    return picks


def write_demo(cfg, args, out_dir, page, queue, xc):
    """Write the page, the answer key, the review queue and the annotator section.

    Args:
        cfg (dict): The whole project config.
        args (argparse.Namespace): CLI arguments (config, force).
        out_dir (Path): Demo folder.
        page (list[dict]): Page picks.
        queue (list[dict]): Review queue picks.
        xc (list[tuple[dict, list[str]]]): xc_picks() output.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    write_dicts(out_dir / "answers.csv", ANSWER_HEADER, answer_rows(page, queue))
    rows = [{"pack_item": f"DEMO-{k:03d}", "audio": row["clip_path"], "cut_start": 0.0, "cut_len": "",
             "start_s": row["start_s"], "end_s": row["end_s"]} for k, row in enumerate(page, start=1)]
    data = page_data("DEMO", "", rows, [], int(cfg["review_packs"]["rate"]), out_dir / "audio")
    html = write_page(TEMPLATE.read_text(encoding="utf-8"), out_dir, "DEMO", data)
    print(f"wrote {html} ({len(rows)} items, {html.stat().st_size / 1e6:.1f} MB)")

    review_dir = out_dir / "review"
    queue_name = audit_queue_name("audit", "DEMO", cfg["drive_detection"]["gen"])
    queue_header = list(read_dicts(Path(cfg["review"]["dir"]) / f"{queue[0]['queue']}_queue.csv")[0])
    review_dir.mkdir(exist_ok=True)
    write_dicts(review_dir / f"{queue_name}_queue.csv", queue_header, [{col: row[col] for col in queue_header} for row in queue])
    print(f"wrote {review_dir / f'{queue_name}_queue.csv'} ({len(queue)} items)")

    ann_cfg = cfg["annotator"]
    xc_header = list(read_dicts(Path(ann_cfg["metadata_csv"]))[0])
    write_dicts(out_dir / "annotator_demo.csv", xc_header, [meta for meta, _ in xc])
    write_dicts(out_dir / "annotator_answers.csv", ["file", "xc_id", "recordist", "licence", "url", "labels"],
                [{"file": meta[ann_cfg["file_col"]], "xc_id": f"XC{meta['id']}", "recordist": meta["rec"], "licence": meta["lic"],
                  "url": meta["url"], "labels": " | ".join(line.replace("\t", " ") for line in lines)} for meta, lines in xc])
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    raw["annotator_demo"] = {**{key: value for key, value in ann_cfg.items() if key != "status_file"},
                             "metadata_csv": str(out_dir / "annotator_demo.csv"), "only_csv": True,
                             "labels_dir": str(out_dir / "labels"),
                             "status_file": str(out_dir / "labels" / "annotation_status.csv")}
    raw["annotator_demo"].pop("exclude_csv", None)
    (out_dir / "labels").mkdir(exist_ok=True)
    (out_dir / "demo_config.yaml").write_text("# make_demo.py: project.yaml + annotator_demo (labels in the demo folder)\n"
                                              + yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"wrote {out_dir / 'demo_config.yaml'} (section annotator_demo: {len(xc)} XC recordings), "
          f"{out_dir / 'annotator_answers.csv'}")


def number(value, lang, digits=2):
    """A number as shown in a figure (decimal comma in French).

    Args:
        value (float): The number.
        lang (str): "en" or "fr".
        digits (int): Decimals.

    Returns:
        str: The formatted number.
    """
    text = f"{value:.{digits}f}"
    return text.replace(".", ",") if lang == "fr" else text


def style_axes(axes, lang, digits=1):
    """Recessive grid and spines, numbers with the language's decimal mark.

    Args:
        axes (matplotlib.axes.Axes): The axes.
        lang (str): "en" or "fr".
        digits (int): Decimals of the y tick labels (linear axes).
    """
    from matplotlib.ticker import FuncFormatter
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(TEXT_2)
    axes.tick_params(colors=TEXT_2, labelcolor=TEXT)
    if axes.get_yscale() != "log":
        axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, lang, digits)))


def figure_generations(eval_dir, fig_dir, lang):
    """False alarms per hour and XC AP per class, gens 0-3.

    Args:
        eval_dir (Path): evaluate.py --out folder (compare.csv, compare_xc.csv).
        fig_dir (Path): Output folder.
        lang (str): "en" or "fr".

    Returns:
        Path | None: The figure, or None when eval_dir lacks the CSVs (warning printed).
    """
    import matplotlib.pyplot as plt
    texts = TEXTS[lang]
    paths = [eval_dir / "compare.csv", eval_dir / "compare_xc.csv"]
    if not all(path.exists() for path in paths):
        print(f"warning: no compare.csv / compare_xc.csv in {eval_dir}: generations.png skipped (evaluate.py commands in --help)")
        return None
    survey = [row for row in read_dicts(paths[0]) if row["class"] == "any" and row["metric"] == "false_alarms_per_h@0.5"]
    xc = [row for row in read_dicts(paths[1]) if row["metric"] == "AP" and row["class"] in CLASS_COLOURS]
    gens = sorted({int(row["gen"]) for row in survey})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)
    values = [float(next(row for row in survey if int(row["gen"]) == gen)["value"]) for gen in gens]
    lows = [float(next(row for row in survey if int(row["gen"]) == gen)["lo"]) for gen in gens]
    highs = [float(next(row for row in survey if int(row["gen"]) == gen)["hi"]) for gen in gens]
    floor = min(value for value in values + lows if value > 0) / 3
    left.set_yscale("log")
    for gen, value, low, high in zip(gens, values, lows, highs, strict=True):
        left.plot([gen, gen], [max(low, floor), high], color=TEXT_2, linewidth=2, solid_capstyle="round")
        left.plot(gen, max(value, floor), "o", color=TEXT, markersize=8)
        left.annotate(number(value, lang), (gen, max(value, floor)), textcoords="offset points", xytext=(10, 4), color=TEXT, fontsize=10)
    left.set_ylim(floor * 0.8, max(highs) * 2)
    left.set_xticks(gens)
    left.set_xticklabels([f"gen {gen}" for gen in gens])
    left.set_ylabel(texts["fa_axis"], color=TEXT)
    left.set_title(texts["fa_title"], color=TEXT, loc="left", fontsize=11)
    if any(low <= 0 for low in lows):
        left.text(0.99, 0.97, texts["lower0"], transform=left.transAxes, ha="right", va="top", color=TEXT_2, fontsize=8)
    offsets = {"Call": -0.15, "Drumming": 0.0, "Song": 0.15}
    ends = {cls: float(max((row for row in xc if row["class"] == cls), key=lambda row: int(row["gen"]))["value"])
            for cls in CLASS_COLOURS}
    label_y, previous = {}, None
    for cls in sorted(ends, key=ends.get, reverse=True):                 # labels at least 0.012 apart
        label_y[cls] = ends[cls] if previous is None else min(ends[cls], previous - 0.012)
        previous = label_y[cls]
    for cls, colour in CLASS_COLOURS.items():
        rows = sorted((row for row in xc if row["class"] == cls), key=lambda row: int(row["gen"]))
        xs = [int(row["gen"]) + offsets[cls] for row in rows]
        ys = [float(row["value"]) for row in rows]
        right.plot(xs, ys, color=colour, linewidth=2)
        for x_pos, row in zip(xs, rows, strict=True):
            right.plot([x_pos, x_pos], [float(row["lo"]), float(row["hi"])], color=colour, linewidth=2, alpha=0.5)
        right.plot(xs, ys, "o", color=colour, markersize=8, markeredgecolor="white", markeredgewidth=2)
        right.annotate(f"{texts[cls]} {number(ys[-1], lang)}", (xs[-1], ys[-1]), xytext=(max(xs) + 0.2, label_y[cls]),
                       textcoords="data", va="center", color=TEXT, fontsize=10)
    right.set_xticks(gens)
    right.set_xticklabels([f"gen {gen}" for gen in gens])
    right.set_xlim(min(gens) - 0.4, max(gens) + 1.1)
    right.set_ylabel(texts["ap_axis"], color=TEXT)
    right.set_title(texts["ap_title"], color=TEXT, loc="left", fontsize=11)
    style_axes(left, lang)
    style_axes(right, lang, digits=2)
    fig.tight_layout()
    path = fig_dir / "generations.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def figure_audit_bins(cfg, fig_dir, lang):
    """Gen 3 precision per class x score bin, train vs heldout sites.

    Args:
        cfg (dict): The whole project config (drive_detection.gen).
        fig_dir (Path): Output folder.
        lang (str): "en" or "fr".

    Returns:
        Path: The figure.
    """
    import matplotlib.pyplot as plt
    texts = TEXTS[lang]
    gen = cfg["drive_detection"]["gen"]
    tables = {split: [row for row in read_dicts(Path(f"results/survey/audit_full_gen{gen}_{split}.csv")) if row["scope"] == "class|bin"]
              for split in ("train", "heldout")}
    classes = [cls for cls in CLASS_ORDER if any(row["label"] == cls for row in tables["train"])]
    fig, panels = plt.subplots(1, len(classes), figsize=(12, 4.4), dpi=200, sharey=True)
    for axes, cls in zip(panels, classes, strict=True):
        bins = sorted({row["bin"] for rows in tables.values() for row in rows if row["label"] == cls})
        for split, shift, filled in (("train", -0.12, True), ("heldout", 0.12, False)):
            for k, bin_name in enumerate(bins):
                row = next((row for row in tables[split] if row["label"] == cls and row["bin"] == bin_name), None)
                if row is None or row["precision"] == "":
                    continue
                axes.plot([k + shift] * 2, [float(row["ci_low"]), float(row["ci_high"])], color=CLASS_COLOURS[cls], linewidth=2, alpha=0.6)
                axes.plot(k + shift, float(row["precision"]), "o", markersize=9, color=CLASS_COLOURS[cls],
                          markerfacecolor=CLASS_COLOURS[cls] if filled else "white", markeredgewidth=2,
                          label=texts[split] if k == 0 else None)
                axes.annotate(number(float(row["precision"]), lang), (k + shift, float(row["precision"])), textcoords="offset points",
                              xytext=(-24 if split == "train" else 8, -3), fontsize=8, color=TEXT)
        axes.set_xticks(range(len(bins)))
        axes.set_xticklabels([bin_name.replace(".", ",") if lang == "fr" else bin_name for bin_name in bins])
        axes.set_xlim(-0.6, len(bins) - 0.4)
        axes.set_ylim(0, 1.05)
        axes.set_title(texts[cls], color=TEXT, loc="left", fontsize=12)
        axes.set_xlabel(texts["bin"], color=TEXT_2)
        if cls == "Song" and "0.5-0.7" in bins:
            axes.axvspan(-0.6, bins.index("0.5-0.7") + 0.5, color="#000000", alpha=0.05, linewidth=0)
            axes.text(bins.index("0.5-0.7") + 0.55, 0.06, texts["song_floor"], color=TEXT_2, fontsize=9)
        style_axes(axes, lang)
    panels[0].set_ylabel(texts["bins_axis"], color=TEXT)
    panels[0].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle(texts["bins_title"], color=TEXT, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    path = fig_dir / "audit_bins.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def figure_spectrograms(cfg, page, fig_dir, lang, chosen=()):
    """Spectrograms of three page picks: drumming, drumming judged Noise, call.

    By default the longest event of each kind (more of the sound to see); the best-scoring
    one is often a long event drowned in clicks.

    Args:
        cfg (dict): The whole project config (viewer settings).
        page (list[dict]): Page picks in page order (clip_path, start_s, end_s, kind).
        fig_dir (Path): Output folder.
        lang (str): "en" or "fr".
        chosen (Sequence[str]): Page items to show instead (DEMO-003 ...), one per kind.

    Returns:
        Path: The figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    texts = TEXTS[lang]
    viewer = cfg.get("viewer", {})
    shown = [("drumming", texts["spec_drum"]), ("drumming_noise", texts["spec_noise"]), ("call", texts["spec_call"])]
    numbered = {f"DEMO-{k:03d}": row for k, row in enumerate(page, start=1)}
    unknown = [item for item in chosen if item not in numbered]
    if unknown:
        raise SystemExit(f"--spec-items: {unknown} are not demo page items ({', '.join(numbered)})")
    fig, panels = plt.subplots(1, 3, figsize=(13, 3.8), dpi=200)
    for axes, (kind, title) in zip(panels, shown, strict=True):
        given = [numbered[item] for item in chosen if numbered[item]["kind"] == kind]
        row = given[0] if given else max((row for row in page if row["kind"] == kind),
                                         key=lambda row: float(row["end_s"]) - float(row["start_s"]))
        audio, rate = sf.read(row["clip_path"], dtype="float32", always_2d=True)
        start, end = float(row["start_s"]), float(row["end_s"])
        first = max(0.0, start - 2.0)                                   # at most ~12 s shown
        last = min(len(audio) / rate, min(end, start + SPEC_S) + 2.0)
        audio = audio[int(first * rate):int(last * rate)].mean(axis=1)
        spec, f_low, f_high = compute_spectrogram(audio, rate, int(viewer.get("n_fft", 1024)), int(viewer.get("hop_length", 256)),
                                                  0.0, min(SPEC_MAX_HZ, rate / 2))
        top = float(np.percentile(spec, 99.5))                          # loud clicks don't darken the rest
        axes.imshow(spec, origin="lower", aspect="auto", cmap=viewer.get("cmap", "magma"), vmin=top - SPEC_DB,
                    vmax=top, extent=[0, last - first, f_low / 1000, f_high / 1000])
        axes.add_patch(Rectangle((start - first, f_low / 1000), min(end, last) - start, (f_high - f_low) / 1000,
                                 fill=False, edgecolor="white", linewidth=2))
        axes.set_title(title, color=TEXT, loc="left", fontsize=11)
        axes.set_xlabel(texts["time"], color=TEXT_2)
        axes.tick_params(colors=TEXT_2, labelcolor=TEXT)
    panels[0].set_ylabel(texts["freq"], color=TEXT_2)
    fig.text(0.01, 0.01, texts["spec_note"], color=TEXT_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = fig_dir / "spectrograms.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def main():
    """CLI entry point: pick the demo items, write the demo files, draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--out", default="results/survey/review_packs/demo", help="demo folder")
    parser.add_argument("--figures", action="store_true", help="also draw the figures into <out>/figures/<lang>")
    parser.add_argument("--lang", choices=["en", "fr"], default="en", help="figure language")
    parser.add_argument("--spec-items", nargs="+", default=[],
                        help="page items for spectrograms.png, e.g. DEMO-003 DEMO-004 DEMO-006 (default: longest per kind)")
    parser.add_argument("--dry-run", action="store_true", help="show the picks, write nothing")
    parser.add_argument("--force", action="store_true",
                        help="pick again and rewrite everything; clears the demo verdicts and labels")
    args = parser.parse_args()
    cfg = load(args.config)
    out_dir = Path(args.out)
    queues = review_queues(cfg)
    answers_path = out_dir / "answers.csv"

    candidates, n_packed_files = safe_candidates(cfg, queues)
    print(f"safe gen 2 audit events (train sites, judged, no packed item in their recording; "
          f"{n_packed_files} recordings hold one): " + ", ".join(f"{kind} {len(rows)}" for kind, rows in candidates.items()))
    if answers_path.exists() and not args.force:
        page, queue = frozen_picks(answers_path, queues)
        print(f"picks frozen in {answers_path}: reused (--force to pick again)")
    else:
        page, queue = pick(candidates, f"{cfg['review']['seed']}-demo")
    safe_ids = {row["item_id"] for rows in candidates.values() for row in rows}
    unsafe = [row["item_id"] for row in page + queue if row["item_id"] not in safe_ids]
    if unsafe:
        raise SystemExit(f"{len(unsafe)} frozen demo items are now in a pack or share a recording with one, "
                         f"e.g. {unsafe[0]}: run with --force")
    xc = xc_picks(cfg)
    print(f"page: {len(page)} items ({dict(Counter(row['kind'] for row in page))}); "
          f"review queue: {len(queue)} items ({dict(Counter(row['kind'] for row in queue))})")
    print("annotator demo: " + ", ".join(f"{Path(meta[cfg['annotator']['file_col']]).name} ({meta['length']}, "
                                         f"{len(lines)} labels)" for meta, lines in xc))
    if args.dry_run:
        print("nothing written (--dry-run)")
        return

    if args.force:
        for stale in [*(out_dir / "review").glob("*_judgments.csv"), out_dir / "labels"]:
            if stale.is_dir():
                shutil.rmtree(stale)
            elif stale.exists():
                stale.unlink()
        print("--force: demo verdicts and labels cleared")
    pieces = [out_dir / "DEMO.html", answers_path, out_dir / "demo_config.yaml"]
    if args.force or not all(path.exists() for path in pieces):
        write_demo(cfg, args, out_dir, page, queue, xc)
    else:
        print(f"demo files exist in {out_dir}: kept (--force to rewrite)")

    if args.figures:
        import matplotlib
        matplotlib.use("Agg")
        fig_dir = out_dir / "figures" / args.lang
        fig_dir.mkdir(parents=True, exist_ok=True)
        made = [figure_generations(out_dir / "eval", fig_dir, args.lang), figure_audit_bins(cfg, fig_dir, args.lang),
                figure_spectrograms(cfg, page, fig_dir, args.lang, args.spec_items)]
        print(f"figures ({args.lang}): " + ", ".join(str(path) for path in made if path))
    print(f"answer key: {answers_path} (keep it off the screen)")


if __name__ == "__main__":
    main()
