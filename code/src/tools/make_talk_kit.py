"""Build the talk kit: sound examples with spectrograms, the campaign map and facts, Xeno-canto facts, figures.

    python src/tools/make_talk_kit.py --dry-run             # the picks and counts, write nothing
    python src/tools/make_talk_kit.py                       # write the kit (sound picks frozen on first use)
    python src/tools/make_talk_kit.py --part sounds map     # some parts only: sounds map campaign xc figures
    python src/tools/make_talk_kit.py --force               # pick the sounds again (seeded), rewrite every file

For talks, in French. Everything goes to talk_kit.out (../presentation, gitignored): it holds
audio, pictures and site names (in the item ids of sons.csv), never a recorder position.

sounds    Snipe sounds and the sounds taken for them, each as a WAV (the sound and
          talk_kit.context_s on each side, at most talk_kit.max_s of the sound, peak-normalised)
          and a spectrogram PNG (white box: the span the model flagged, or the label).
            chevrotement_terrain_K, cri_terrain_K: gen 2 audit events of train sites judged
              correct that no reviewer can meet in a pack (make_demo.safe_candidates); the
              longest of those scoring >= talk_kit.min_conf first, then seeded draws.
            faux_chevrotement_terrain_K: the same, for "Drumming" judged another sound (often
              horses at the Massif central sites of the gen 2 audit).
            cheval_terrain_K, rale_terrain_K (talk_kit.confusers): members of the sound-atlas
              clusters named Cheval / Rale d'eau (sound_atlas.py listen), train sites, last
              verdict Noise, not packed, not linked to a packed item, not from a recording
              holding one; the cluster's representatives first. Named by ear per cluster, not
              per item: listen before using one.
            chevrotement_xc, cri_xc: the annotator demo's XC training recordings
              (make_demo.xc_picks: short, no Song label), their longest label of that class.
            chant_xc: a Song label of the XC TEST sample. No field Song can be shown: every
              survey Song verdict and every XC training Song label is in the review packs. The
              test recording is only listened to here, never trained or tuned on. Quality A
              first, no other label within talk_kit.context_s, the longest.
          talk_kit.candidates field examples per kind, to choose by ear. sons.csv lists each
          file with its source, verdict and credit (XC: number, recordist, licence); the picks
          are frozen in it on first use and reused (--force picks again).
map       carte_departements.png: metropolitan France, each département with survey sites
          filled by its number of sites and labelled. The positions only place each site in its
          département (the outline holding the position, else the code in the site name; 027
          Anzat-le-Luguet is named 15 but lies in 63); none is drawn or printed.
          departements.csv: code, name, sites, train, heldout, drives.
campaign  campagne.csv and campagne.md: first and last recording, per drive and overall;
          sites, files, hours, evenings per site; the 20 min survey clips.
xc        xeno-canto.md and xc_pays.csv: the downloaded recordings, the training annotations
          (recordings, recordists, countries, boxes and seconds per class), the clip versions,
          the XC test sample.
figures   generations.png and audit_bins.png (make_demo.py's figures, French), plus
          donnees_par_generation.png (training windows per generation, XC vs field, from
          generations.dir/gen_K/info.csv and survey_clips/metadata.csv) and audit_test.png (the
          frozen heldout audit test set, gen 2 vs gen 3, results/survey/compare_audit.csv), and
          entrainement_et_test.png: one row per generation, its training windows by class
          (Xeno-canto in a light tint, field in full), then the verdicts given to its detections
          at train sites (they train the next generation; arrows) and at heldout sites (they only
          test), by verdict, drawn but not yet judged in a dashed outline. Gen 0: queues train and
          test; gen K: train_gen<K> and gen K's full-survey audit and presence queues.
          entrainee_et_testee_sur.png: the same training panel, then what each generation was
          tested on (its gen_K/*_scores.csv caches): the XC test windows by label, gen 0's judged
          test-site windows, the frozen gen 2 test-site events, its own judged test-site detections.
          generations_par_seuil.png: per class and generation, field false alarms per hour (survey
          test windows) and XC recall at thresholds 0.5 / 0.7 / 0.9, the survey's threshold of each
          class thick with its CI; read from talk_kit.threshold_eval_dir, written by:
            python -c "import yaml; c = yaml.safe_load(open('config/project.yaml', encoding='utf-8')); c['generations']['eval_thresholds'] = [0.5, 0.7, 0.9]; yaml.safe_dump(c, open('../presentation/evaluation/project_seuils.yaml', 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)"
            python src/survey/evaluate.py --config ../presentation/evaluation/project_seuils.yaml --gens 0 1 2 3 --testset survey --out ../presentation/evaluation
            python src/survey/evaluate.py --config ../presentation/evaluation/project_seuils.yaml --gens 0 1 2 3 --testset xc --out ../presentation/evaluation

          precision_rappel_par_seuil.png: the same layout, XC precision and recall per threshold.
          Every figure is drawn in each language of talk_kit.figure_langs: French in figures/,
          English in figures/en/ (training_data_by_generation, audit_test, training_and_test_flow,
          trained_and_tested_on, generations_by_threshold, precision_recall_by_threshold,
          generations, audit_bins).

Existing files are kept (--force rewrites them).

Writes, under talk_kit.out:
    sons/<name>.wav, sons/<name>.png, sons/sons.csv
    carte/carte_departements.png, carte/departements.csv
    campagne/campagne.csv, campagne/campagne.md
    xeno-canto/xeno-canto.md, xeno-canto/xc_pays.csv
    figures/generations.png, audit_bins.png, donnees_par_generation.png, audit_test.png,
        entrainement_et_test.png, entrainee_et_testee_sur.png, generations_par_seuil.png,
        precision_rappel_par_seuil.png; figures/en/ the same in English

Run from code/.
"""
import argparse
import ast
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "survey"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_viz import dept_at, dept_of, match_positions, read_positions
from evaluate import class_floor
from make_review_packs import review_queues

from common.colours import CLASS_COLOURS
from common.config import load
from common.io import read_dicts, write_dicts
from common.labels import read_labels
from tools.annotator import compute_spectrogram
from tools.make_demo import (
    TEXT,
    TEXT_2,
    figure_audit_bins,
    figure_generations,
    packed_sets,
    safe_candidates,
    xc_picks,
)

PARTS = ("sounds", "map", "campaign", "xc", "figures")
CLASS_FR = {"Drumming": "chevrotement", "Song": "chant", "Call": "cri", "Noise": "bruit"}
DISPLAY = {"Rale d'eau": "Râle d’eau"}           # sound-atlas cluster name -> how a title writes it
SOUND_HEADER = ["name", "kind", "source", "queue", "item_id", "file", "start_s", "end_s", "verdict",
                "predicted", "max_conf", "credit", "url"]
DEPT_HEADER = ["code", "nom", "sites", "train", "heldout", "drives"]
CAMPAIGN_HEADER = ["scope", "sites", "train", "heldout", "files", "hours", "first_date", "last_date",
                   "evenings_median", "evenings_min", "evenings_max"]
MONTHS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
             "novembre", "décembre"]
LABEL_FR = {**{label: name.capitalize() for label, name in CLASS_FR.items()}, "Unsure": "Incertain"}
SPEC_DB = 55.0                    # dB range shown under the loudest 0.5 % of the spectrogram
XC_GREY = "#9fb3c8"


# ---------------------------------------------------------------- French formatting
def fr_number(value, digits=0):
    """A number written the French way: narrow no-break space between thousands, decimal comma.

    Args:
        value (float): The number.
        digits (int): Decimals kept.

    Returns:
        str: e.g. "16\u202f231" or "97,5".
    """
    return f"{value:,.{digits}f}".replace(",", "\u202f").replace(".", ",")


def fr_date(iso):
    """A date written the French way.

    Args:
        iso (str): "YYYY-MM-DD".

    Returns:
        str: e.g. "16 mars 2026".
    """
    year, month, day = iso[:10].split("-")
    return f"{int(day)} {MONTHS_FR[int(month) - 1]} {year}"


# ---------------------------------------------------------------- sounds: picks
def first_then_draws(rows, n, seed, best_key):
    """The best row, then seeded draws among the others.

    Args:
        rows (list[dict]): Candidates.
        n (int): How many to keep.
        seed (str): Seed of the draws.
        best_key (Callable[[dict], tuple]): Sort key; the largest is taken first.

    Returns:
        list[dict]: At most n rows, the best first.
    """
    if not rows:
        return []
    best = max(rows, key=best_key)
    others = sorted((row for row in rows if row is not best), key=lambda row: row["item_id"])
    return [best] + random.Random(seed).sample(others, min(n - 1, len(others)))


def snipe_field_picks(candidates, kit_cfg):
    """Field drumming and call examples among the safe gen 2 audit events.

    Args:
        candidates (dict[str, list[dict]]): make_demo.safe_candidates() output.
        kit_cfg (dict): talk_kit section (candidates, min_conf, seed).

    Returns:
        list[dict]: Pick rows keyed by SOUND_HEADER.
    """
    picks = []
    for name, kind, label in (("chevrotement_terrain", "drumming", "Drumming"), ("cri_terrain", "call", "Call"),
                              ("faux_chevrotement_terrain", "drumming_noise", "Noise")):
        rows = candidates.get(kind, [])
        high = [row for row in rows if float(row["max_conf"]) >= kit_cfg["min_conf"]] or rows
        chosen = first_then_draws(high, kit_cfg["candidates"], f"{kit_cfg['seed']}-{name}",
                                  lambda row: (float(row["end_s"]) - float(row["start_s"]), float(row["max_conf"])))
        for k, row in enumerate(chosen, start=1):
            picks.append(field_pick(f"{name}_{k}", label, row["queue"], row, row["verdict"]))
    return picks


def field_pick(name, kind, queue, row, verdict):
    """A sons.csv row for a judged survey window.

    Args:
        name (str): File stem.
        kind (str): What the sound is ("Drumming", "Call", "Cheval" ...).
        queue (str): Its review queue.
        row (dict): Its queue row (clip_path, start_s, end_s, predicted, max_conf).
        verdict (str): Its last verdict.

    Returns:
        dict: Keyed by SOUND_HEADER.
    """
    return {"name": name, "kind": kind, "source": "terrain", "queue": queue, "item_id": row["item_id"],
            "file": row["clip_path"], "start_s": row["start_s"], "end_s": row["end_s"], "verdict": verdict,
            "predicted": row["predicted"], "max_conf": row["max_conf"], "credit": "", "url": ""}


def confuser_picks(kit_cfg, queues, packed, packed_files):
    """Field examples of the sounds taken for snipe sounds, from the named sound-atlas clusters.

    Args:
        kit_cfg (dict): talk_kit section (confusers, atlas_dir, candidates, seed).
        queues (dict): make_review_packs.review_queues() output.
        packed (set[str]): "<queue>:<item_id>" a reviewer can meet in a pack (make_demo.packed_sets).
        packed_files (set[str]): clip_ids of recordings holding one.

    Returns:
        tuple[list[dict], dict[str, int]]: Pick rows, and the safe members per prefix.
    """
    atlas_dir = Path(kit_cfg["atlas_dir"])
    cluster_of = {row["name"]: row["cluster"] for row in read_dicts(atlas_dir / "clusters.csv") if row["name"]}
    members = read_dicts(atlas_dir / "cluster_items.csv")
    picks, n_safe = [], {}
    for prefix, cluster_name in kit_cfg["confusers"].items():
        if cluster_name not in cluster_of:
            print(f"warning: no sound-atlas cluster named {cluster_name!r} (sound_atlas.py listen): no {prefix} example")
            continue
        safe = []
        for member in members:
            queue = queues.get(member["queue"])
            if member["cluster"] != cluster_of[cluster_name] or queue is None:
                continue
            row, last = queue["rows"].get(member["item_id"]), queue["last"].get(member["item_id"])
            if (row is None or last is None or last["verdict"] != "Noise" or row["split"] != "train"
                    or f"{member['queue']}:{member['item_id']}" in packed or row["clip_id"] in packed_files
                    or not Path(row["clip_path"]).exists()):
                continue
            safe.append({**row, "queue": member["queue"], "representative": member["representative"]})
        n_safe[prefix] = len(safe)
        chosen = first_then_draws(safe, kit_cfg["candidates"], f"{kit_cfg['seed']}-{prefix}",
                                  lambda row: (row["representative"] == "1", float(row["max_conf"])))
        for k, row in enumerate(chosen, start=1):
            picks.append(field_pick(f"{prefix}_terrain_{k}", cluster_name, row["queue"], row, "Noise"))
    return picks, n_safe


def licence_text(url):
    """Short Creative Commons name from a licence URL.

    Args:
        url (str): e.g. "https://creativecommons.org/licenses/by-nc-sa/4.0/".

    Returns:
        str: e.g. "CC BY-NC-SA 4.0" (the URL itself if it is not a CC licence URL).
    """
    parts = [part for part in url.split("/") if part]
    if "licenses" in parts and len(parts) >= parts.index("licenses") + 3:
        kind, version = parts[parts.index("licenses") + 1:parts.index("licenses") + 3]
        return f"CC {kind.upper()} {version}"
    return url


def xc_pick(name, kind, meta, audio_path, box):
    """A sons.csv row for a labelled Xeno-canto box.

    Args:
        name (str): File stem.
        kind (str): The label.
        meta (dict): XC metadata row (id, rec, lic, url).
        audio_path (Path): The recording.
        box (tuple[float, float, str]): (start, end, label).

    Returns:
        dict: Keyed by SOUND_HEADER.
    """
    return {"name": name, "kind": kind, "source": "xeno-canto", "queue": "", "item_id": f"XC{meta['id']}",
            "file": str(audio_path), "start_s": f"{box[0]:.3f}", "end_s": f"{box[1]:.3f}", "verdict": kind,
            "predicted": "", "max_conf": "", "credit": f"XC{meta['id']} · {meta['rec']} · {licence_text(meta['lic'])}",
            "url": meta["url"]}


def clear_boxes(boxes, label, margin):
    """Boxes of one label with no box of another label within margin seconds.

    Args:
        boxes (list[tuple[float, float, str]]): Every box of a recording.
        label (str): Wanted label.
        margin (float): Seconds kept clear on each side.

    Returns:
        list[tuple[float, float, str]]: The clear boxes.
    """
    return [box for box in boxes if box[2] == label and box[1] > box[0]
            and not any(other[2] != label and other[0] < box[1] + margin and other[1] > box[0] - margin
                        for other in boxes)]


def xc_example_picks(cfg, kit_cfg):
    """Clean Xeno-canto examples: drumming and call (training), song (test sample, shown only).

    Args:
        cfg (dict): The whole project config (annotator, annotator_xc_test).
        kit_cfg (dict): talk_kit section (context_s).

    Returns:
        list[dict]: Pick rows keyed by SOUND_HEADER.
    """
    ann_cfg = cfg["annotator"]
    picks = []
    for (meta, lines), (name, label) in zip(xc_picks(cfg), (("chevrotement_xc", "Drumming"), ("cri_xc", "Call")),
                                            strict=True):
        boxes = [(float(start.replace(",", ".")), float(end.replace(",", ".")), text.strip())
                 for start, end, text in (line.split("\t")[:3] for line in lines)]
        best = max((box for box in boxes if box[2] == label), key=lambda box: box[1] - box[0])
        picks.append(xc_pick(name, label, meta, Path(ann_cfg["audio_dir"]) / meta[ann_cfg["file_col"]], best))
    test_cfg = cfg["annotator_xc_test"]
    best_song = None
    for meta in read_dicts(test_cfg["metadata_csv"]):
        label_path = Path(test_cfg["labels_dir"]) / f"{Path(meta[test_cfg['file_col']]).stem}.txt"
        audio_path = Path(test_cfg["audio_dir"]) / meta[test_cfg["file_col"]]
        if not label_path.exists() or not audio_path.exists():
            continue
        for box in clear_boxes(read_labels(label_path), "Song", kit_cfg["context_s"]):
            score = (meta["q"] == "A", box[1] - box[0], meta["id"])
            if best_song is None or score > best_song[0]:
                best_song = (score, meta, audio_path, box)
    if best_song:
        picks.append(xc_pick("chant_xc", "Song", best_song[1], best_song[2], best_song[3]))
    else:
        print("warning: no clear Song label in the XC test sample: no chant_xc example")
    return picks


# ---------------------------------------------------------------- sounds: audio and spectrograms
def read_segment(path, start, end, context_s, max_s):
    """The sound and some context around it, mono.

    Args:
        path (str | Path): Audio file.
        start (float): Sound start, seconds.
        end (float): Sound end, seconds.
        context_s (float): Seconds kept on each side.
        max_s (float): At most this much of the sound itself.

    Returns:
        tuple[np.ndarray, int, float, float]: Samples, sample rate, and the sound's start
            and end within the segment, seconds.
    """
    info = sf.info(path)
    length = info.frames / info.samplerate
    end = min(end, start + max_s)
    first, last = max(0.0, start - context_s), min(length, end + context_s)
    audio, rate = sf.read(path, start=int(first * info.samplerate), frames=int((last - first) * info.samplerate),
                          dtype="float32", always_2d=True)
    return audio.mean(axis=1), rate, start - first, end - first


def write_sound(out_dir, pick, cfg, kit_cfg):
    """Write one example's WAV (peak-normalised) and spectrogram PNG.

    Args:
        out_dir (Path): The sons/ folder.
        pick (dict): Its sons.csv row.
        cfg (dict): The whole project config (viewer: n_fft, hop_length, cmap).
        kit_cfg (dict): talk_kit section (context_s, max_s, max_hz).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    audio, rate, box_start, box_end = read_segment(pick["file"], float(pick["start_s"]), float(pick["end_s"]),
                                                   kit_cfg["context_s"], kit_cfg["max_s"])
    peak = float(np.max(np.abs(audio))) or 1.0
    sf.write(out_dir / f"{pick['name']}.wav", 0.9 * audio / peak, rate, subtype="PCM_16")
    viewer = cfg.get("viewer", {})
    spec, f_low, f_high = compute_spectrogram(audio, rate, int(viewer.get("n_fft", 1024)), int(viewer.get("hop_length", 256)),
                                              0.0, min(kit_cfg["max_hz"], rate / 2))
    top = float(np.percentile(spec, 99.5))
    fig, axes = plt.subplots(figsize=(8, 3.6), dpi=200)
    duration = len(audio) / rate
    axes.imshow(spec, origin="lower", aspect="auto", cmap=viewer.get("cmap", "magma"), vmin=top - SPEC_DB, vmax=top,
                extent=[0, duration, f_low / 1000, f_high / 1000])
    axes.add_patch(Rectangle((box_start, f_low / 1000), box_end - box_start, (f_high - f_low) / 1000,
                             fill=False, edgecolor="white", linewidth=2))
    axes.set_title(sound_title(pick), color=TEXT, loc="left", fontsize=10)
    axes.set_xlabel("Temps (s)", color=TEXT_2)
    axes.set_ylabel("kHz", color=TEXT_2)
    axes.tick_params(colors=TEXT_2, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out_dir / f"{pick['name']}.png", facecolor="white")
    plt.close(fig)


def sound_title(pick):
    """Spectrogram title of an example, in French.

    Args:
        pick (dict): Its sons.csv row.

    Returns:
        str: The title.
    """
    if pick["source"] == "xeno-canto":
        return f"{CLASS_FR[pick['kind']].capitalize()} de bécassine · Xeno-canto {pick['credit']}"
    predicted = CLASS_FR.get(pick["predicted"], pick["predicted"])
    if pick["kind"] == "Noise":
        return f"Pris pour un {predicted}, autre son à l’écoute · terrain (cadre : détection)"
    if pick["kind"] in CLASS_FR:
        return f"{CLASS_FR[pick['kind']].capitalize()} de bécassine · terrain, jugé à l’écoute (cadre : détection)"
    return (f"Groupe « {DISPLAY.get(pick['kind'], pick['kind'])} » de l’atlas sonore, pris pour un {predicted}"
            " · terrain (cadre : détection)")


def run_sounds(cfg, kit_cfg, out_dir, dry_run, force):
    """Pick (or reuse) the examples and write their WAVs, PNGs and sons.csv.

    Args:
        cfg (dict): The whole project config.
        kit_cfg (dict): talk_kit section.
        out_dir (Path): talk_kit.out.
        dry_run (bool): Print the picks, write nothing.
        force (bool): Pick again and rewrite the files.
    """
    sound_dir = out_dir / "sons"
    list_path = sound_dir / "sons.csv"
    if list_path.exists() and not force:
        picks = read_dicts(list_path)
        print(f"sounds: {len(picks)} picks reused from {list_path} (--force picks again)")
    else:
        queues = review_queues(cfg)
        packed, packed_files = packed_sets(cfg, queues)
        candidates, _ = safe_candidates(cfg, queues)
        confusers, n_safe = confuser_picks(kit_cfg, queues, packed, packed_files)
        picks = snipe_field_picks(candidates, kit_cfg) + confusers + xc_example_picks(cfg, kit_cfg)
        print(f"sounds: {len(picks)} picked; safe atlas members: "
              + ", ".join(f"{prefix} {n}" for prefix, n in n_safe.items()))
    for pick in picks:
        duration = float(pick["end_s"]) - float(pick["start_s"])
        print(f"  {pick['name']:24s} {pick['kind']:12s} {pick['source']:10s} {duration:5.1f} s"
              + (f"  score {float(pick['max_conf']):.2f}" if pick["max_conf"] else f"  {pick['credit']}"))
    if dry_run:
        return
    sound_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for pick in picks:
        if (sound_dir / f"{pick['name']}.png").exists() and not force:
            continue
        write_sound(sound_dir, pick, cfg, kit_cfg)
        written += 1
    write_dicts(list_path, SOUND_HEADER, picks)
    print(f"sounds: {written} written to {sound_dir}/ (WAV + PNG), list in {list_path.name}")


# ---------------------------------------------------------------- map
def site_departments(cfg, sites):
    """Département code of each survey site.

    The département outline holding its position first (build_viz.read_positions, never
    printed); without a position, the code in the site name. Names disagreeing with the
    position are counted.

    Args:
        cfg (dict): The whole project config (viz: sources, departements).
        sites (list[dict]): sites.csv rows.

    Returns:
        tuple[dict[str, str], int]: site -> code, and the number of name / position disagreements.
    """
    depts = json.loads(Path(cfg["viz"]["departements"]).read_text(encoding="utf-8"))
    names = [row["site"] for row in sites]
    try:
        matched, _, _ = match_positions(names, read_positions(cfg["viz"]))
    except SystemExit as error:
        print(f"warning: {error}; départements from the site names only")
        matched = {}
    codes, disagree = {}, 0
    for site in names:
        located = dept_at(matched[site]["lon"], matched[site]["lat"], depts) if site in matched else ""
        codes[site] = located or dept_of(site)
        disagree += bool(dept_of(site) and located and located != dept_of(site))
    return codes, disagree


def dept_table(sites, codes, names):
    """Sites per département.

    Args:
        sites (list[dict]): sites.csv rows (site, drive, split).
        codes (dict[str, str]): site -> département code.
        names (dict[str, str]): code -> département name.

    Returns:
        list[dict]: Keyed by DEPT_HEADER, by number of sites (most first), then code.
    """
    groups = defaultdict(list)
    for row in sites:
        groups[codes.get(row["site"], "")].append(row)
    table = [{"code": code, "nom": names.get(code, "?"), "sites": len(rows),
              "train": sum(row["split"] == "train" for row in rows),
              "heldout": sum(row["split"] != "train" for row in rows),
              "drives": " ".join(sorted({row["drive"] for row in rows}))} for code, rows in groups.items()]
    return sorted(table, key=lambda row: (-row["sites"], row["code"]))


def draw_map(depts, table, path):
    """Metropolitan France, the départements with sites filled by their count and labelled.

    Args:
        depts (dict): GeoJSON FeatureCollection (code, nom properties).
        table (list[dict]): dept_table() rows.
        path (Path): Output PNG.
    """
    import matplotlib.pyplot as plt
    from matplotlib import colormaps, patheffects
    from matplotlib.patches import Polygon
    count = {row["code"]: row["sites"] for row in table}
    cmap = colormaps["Oranges"]
    top = max(count.values())
    fig, axes = plt.subplots(figsize=(9, 9), dpi=200)
    labels = []
    for feature in depts["features"]:
        code = feature["properties"]["code"]
        if code.startswith("97"):
            continue
        geometry = feature["geometry"]
        polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
        colour = cmap(0.3 + 0.7 * count[code] / top) if code in count else "#ece8df"
        for rings in polygons:
            axes.add_patch(Polygon(rings[0], closed=True, facecolor=colour, edgecolor="white", linewidth=0.6))
        if code in count:
            outer = max((rings[0] for rings in polygons), key=len)
            lon, lat = np.mean(outer, axis=0)
            labels.append((lon, lat, f"{feature['properties']['nom']}\n{count[code]} site{'s' * (count[code] > 1)}"))
    for lon, lat, text in labels:
        axes.text(lon, lat, text, ha="center", va="center", fontsize=7.5, color=TEXT,
                  path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")])
    axes.set_xlim(-5.3, 9.8)
    axes.set_ylim(41.2, 51.3)
    axes.set_aspect(1 / np.cos(np.radians(46.5)))
    axes.axis("off")
    axes.set_title(f"Sites d’enregistrement par département ({sum(count.values())} sites, "
                   f"{len(count)} départements)", color=TEXT, loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def run_map(cfg, out_dir, dry_run, force):
    """Write the département map and table.

    Args:
        cfg (dict): The whole project config.
        out_dir (Path): talk_kit.out.
        dry_run (bool): Print the table, write nothing.
        force (bool): Rewrite existing files.
    """
    sites = read_dicts(Path(cfg["survey"]["dir"]) / "sites.csv")
    codes, disagree = site_departments(cfg, sites)
    depts = json.loads(Path(cfg["viz"]["departements"]).read_text(encoding="utf-8"))
    names = {feature["properties"]["code"]: feature["properties"]["nom"] for feature in depts["features"]}
    table = dept_table(sites, codes, names)
    print(f"map: {len(sites)} sites in {len(table)} départements: "
          + ", ".join(f"{row['nom']} ({row['code']}) {row['sites']}" for row in table))
    if disagree:
        print(f"note: {disagree} site(s) named with another département than the one holding the position "
              "(the position is used)")
    path = out_dir / "carte" / "carte_departements.png"
    if dry_run or (path.exists() and not force):
        print("map: nothing written" + (" (--dry-run)" if dry_run else f": {path} exists (--force to redo)"))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_dicts(path.parent / "departements.csv", DEPT_HEADER, table)
    draw_map(depts, table, path)
    print(f"map: wrote {path} and departements.csv")


# ---------------------------------------------------------------- campaign
def campaign_rows(sites, files):
    """Dates and effort of the campaign, overall and per drive.

    Args:
        sites (list[dict]): sites.csv rows (site, drive, split, first_date, last_date).
        files (list[dict]): drive_detection files rows (site, drive, start "YYYY-MM-DD HH:MM:SS", duration_s).

    Returns:
        list[dict]: Keyed by CAMPAIGN_HEADER, "tout" first, then each drive.
    """
    rows = []
    for scope in ["tout"] + sorted({row["drive"] for row in sites}):
        scope_sites = [row for row in sites if scope in ("tout", row["drive"])]
        names = {row["site"] for row in scope_sites}
        scope_files = [row for row in files if row["site"] in names]
        evenings = Counter()
        for site, _day in {(row["site"], row["start"][:10]) for row in scope_files}:
            evenings[site] += 1
        counts = [evenings[site] for site in names] or [0]
        rows.append({"scope": scope, "sites": len(scope_sites), "train": sum(row["split"] == "train" for row in scope_sites),
                     "heldout": sum(row["split"] != "train" for row in scope_sites), "files": len(scope_files),
                     "hours": round(sum(float(row["duration_s"]) for row in scope_files) / 3600),
                     "first_date": min(row["first_date"] for row in scope_sites),
                     "last_date": max(row["last_date"] for row in scope_sites),
                     "evenings_median": statistics.median(counts), "evenings_min": min(counts),
                     "evenings_max": max(counts)})
    return rows


def campaign_text(rows, n_clips, clip_minutes):
    """campagne.md.

    Args:
        rows (list[dict]): campaign_rows() output.
        n_clips (int): Survey clips (manifest.csv rows).
        clip_minutes (float): Their length.

    Returns:
        str: Markdown, in French.
    """
    total = rows[0]
    lines = ["# La campagne d’enregistrement", "",
             f"- **Période** : du {fr_date(total['first_date'])} au {fr_date(total['last_date'])} (premier et dernier "
             "enregistrement).",
             f"- **{total['sites']} sites**, un enregistreur par site : {total['train']} d’entraînement, "
             f"{total['heldout']} de test (tirés au hasard dans chaque disque, une fois pour toutes).",
             f"- **{fr_number(total['files'])} fichiers d’une heure, {fr_number(total['hours'])} h** : deux fichiers par soir, du coucher "
             "du soleil à +2 h.",
             f"- **Soirées enregistrées par site** : médiane {fr_number(total['evenings_median'], 1)} "
             f"(de {total['evenings_min']} à {total['evenings_max']}).",
             f"- **Extraits du premier suivi** : {n_clips} extraits de {clip_minutes:g} min (3 par site, un par tiers "
             f"de la saison du site), {fr_number(n_clips * clip_minutes / 60)} h : les gén. 0 à 2 y ont été entraînées et testées.",
             "", "| Disque | Sites | Entraînement | Test | Fichiers | Heures | Début | Fin | Soirées par site (médiane) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows[1:]:
        lines.append(f"| {row['scope']} | {row['sites']} | {row['train']} | {row['heldout']} | {fr_number(row['files'])} | "
                     f"{fr_number(row['hours'])} | {fr_date(row['first_date'])} | {fr_date(row['last_date'])} | "
                     f"{fr_number(row['evenings_median'], 1)} |")
    return "\n".join(lines) + "\n"


def run_campaign(cfg, out_dir, dry_run, force):
    """Write campagne.csv and campagne.md.

    Args:
        cfg (dict): The whole project config.
        out_dir (Path): talk_kit.out.
        dry_run (bool): Print the summary, write nothing.
        force (bool): Rewrite existing files.
    """
    survey_dir = Path(cfg["survey"]["dir"])
    sites = read_dicts(survey_dir / "sites.csv")
    files = [row for path in sorted((Path(cfg["drive_detection"]["dir"]) / "files").glob("*_files.csv"))
             for row in read_dicts(path)]
    rows = campaign_rows(sites, files)
    n_clips = len(read_dicts(survey_dir / "manifest.csv"))
    total = rows[0]
    print(f"campaign: {total['first_date']} -> {total['last_date']}, {total['sites']} sites, {total['files']} files, "
          f"{total['hours']} h, evenings per site median {total['evenings_median']:g}")
    path = out_dir / "campagne" / "campagne.md"
    if dry_run or (path.exists() and not force):
        print("campaign: nothing written" + (" (--dry-run)" if dry_run else f": {path} exists (--force to redo)"))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_dicts(path.parent / "campagne.csv", CAMPAIGN_HEADER, rows)
    path.write_text(campaign_text(rows, n_clips, cfg["survey"]["sampling"]["clip_minutes"]), encoding="utf-8")
    print(f"campaign: wrote {path} and campagne.csv")


# ---------------------------------------------------------------- Xeno-canto
def length_s(text):
    """Seconds from an XC length ("1:05", "0:13").

    Args:
        text (str): XC length.

    Returns:
        int: Seconds (0 if unreadable).
    """
    minutes, _, seconds = text.partition(":")
    return int(minutes) * 60 + int(seconds or 0) if minutes.isdigit() else 0


def box_stats(label_paths):
    """Boxes and seconds per label over label files.

    Args:
        label_paths (list[Path]): Audacity label files.

    Returns:
        tuple[dict[str, list[float]], int]: label -> box lengths, and the number of empty files.
    """
    lengths, empty = defaultdict(list), 0
    for path in label_paths:
        boxes = read_labels(path)
        empty += not boxes
        for start, end, label in boxes:
            lengths[label].append(end - start)
    return lengths, empty


def xc_text(meta, train_ids, test_ids, train_boxes, test_boxes, empty, clip_counts):
    """xeno-canto.md.

    Args:
        meta (list[dict]): XC metadata of the downloaded recordings.
        train_ids (set[str]): XC ids of the annotated training recordings.
        test_ids (set[str]): XC ids of the test sample.
        train_boxes (dict[str, list[float]]): Training box lengths per label.
        test_boxes (dict[str, list[float]]): Test box lengths per label.
        empty (int): Training label files with no box.
        clip_counts (dict[str, Counter]): Clip version folder -> clips per class.

    Returns:
        str: Markdown, in French.
    """
    def subset(ids):
        """Facts on a subset of the metadata.

        Args:
            ids (set[str] | None): XC ids, None for every recording.

        Returns:
            dict: n, recordists, countries, hours, years, quality.
        """
        rows = [row for row in meta if ids is None or row["id"] in ids]
        years = sorted(row["date"][:4] for row in rows if row["date"][:4].isdigit() and row["date"][:4] != "0000")
        return {"n": len(rows), "recordists": len({row["rec"] for row in rows}), "countries": Counter(row["cnt"] for row in rows),
                "hours": sum(length_s(row["length"]) for row in rows) / 3600, "years": (years[0], years[-1]) if years else ("?", "?"),
                "quality": Counter(row["q"] for row in rows)}
    every, train, test = subset(None), subset(train_ids), subset(test_ids)

    def describe(facts):
        """One line of facts.

        Args:
            facts (dict): subset() output.

        Returns:
            str: The line.
        """
        quality = ", ".join(f"{q or '?'} {n}" for q, n in sorted(facts["quality"].items()))
        top = ", ".join(f"{country} {n}" for country, n in facts["countries"].most_common(6))
        return (f"{fr_number(facts['n'])} enregistrements, {facts['recordists']} enregistreurs, {len(facts['countries'])} pays "
                f"({top}…), {fr_number(facts['hours'], 1)} h, années {facts['years'][0]}–{facts['years'][1]}, qualité : {quality}")

    lines = ["# Le jeu de données Xeno-canto", "",
             "*Gallinago gallinago*, enregistrements de qualité A ou B téléchargés par l’API Xeno-canto "
             "(`recording_fetch_xc.py`), licences Creative Commons (à créditer).", "",
             f"- **Téléchargés** : {describe(every)}.",
             f"- **Annotés pour l’entraînement** : {describe(train)} ; {empty} fichiers écoutés sans son cible.",
             f"- **Échantillon de test** (enregistreurs absents de l’entraînement, annoté à l’aveugle) : {describe(test)}.",
             "", "| Étiquette | Boîtes (entraînement) | Secondes | Durée médiane (s) | Boîtes (test) |", "|---|---|---|---|---|"]
    for label in sorted(set(train_boxes) | set(test_boxes)):
        lengths = train_boxes.get(label, [])
        lines.append(f"| {LABEL_FR.get(label, label)} | {len(lengths)} | {fr_number(sum(lengths))} | "
                     f"{fr_number(statistics.median(lengths) if lengths else 0, 1)} | "
                     f"{len(test_boxes.get(label, []))} |")
    lines += ["", "Extraits de 3 s découpés dans les annotations (`make_training_clips.py`, `update_clips.py`) :", "",
              "| Version | " + " | ".join(LABEL_FR.get(c, c) for c in sorted({c for counts in clip_counts.values() for c in counts}))
              + " |",
              "|---|" + "---|" * len({c for counts in clip_counts.values() for c in counts})]
    for folder, counts in clip_counts.items():
        lines.append(f"| `{folder}` | " + " | ".join(str(counts[c]) for c in sorted({c for cs in clip_counts.values() for c in cs})) + " |")
    return "\n".join(lines) + "\n"


def run_xc(cfg, out_dir, dry_run, force):
    """Write xeno-canto.md and xc_pays.csv.

    Args:
        cfg (dict): The whole project config.
        out_dir (Path): talk_kit.out.
        dry_run (bool): Print the counts, write nothing.
        force (bool): Rewrite existing files.
    """
    ann_cfg, test_cfg = cfg["annotator"], cfg["annotator_xc_test"]
    meta = read_dicts(ann_cfg["metadata_csv"])
    id_of_stem = {Path(row[ann_cfg["file_col"]]).stem: row["id"] for row in meta}
    train_paths = [path for path in sorted(Path(ann_cfg["labels_dir"]).glob("*.txt")) if path.stem in id_of_stem]
    test_rows = read_dicts(test_cfg["metadata_csv"])
    test_paths = [path for path in sorted(Path(test_cfg["labels_dir"]).glob("*.txt"))]
    train_boxes, empty = box_stats(train_paths)
    test_boxes, _ = box_stats(test_paths)
    train_ids, test_ids = {id_of_stem[path.stem] for path in train_paths}, {row["id"] for row in test_rows}
    clip_counts = {}
    for folder in (cfg["clips_update"]["base"], cfg["clips_update"]["out"]):
        if (Path(folder) / "metadata.csv").exists():
            clip_counts[folder] = Counter(row["label"] for row in read_dicts(Path(folder) / "metadata.csv"))
    print(f"xc: {len(meta)} downloaded, {len(train_paths)} annotated for training, {len(test_rows)} in the test sample")
    path = out_dir / "xeno-canto" / "xeno-canto.md"
    if dry_run or (path.exists() and not force):
        print("xc: nothing written" + (" (--dry-run)" if dry_run else f": {path} exists (--force to redo)"))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xc_text(meta, train_ids, test_ids, train_boxes, test_boxes, empty, clip_counts), encoding="utf-8")
    countries = Counter(row["cnt"] for row in meta)
    write_dicts(path.parent / "xc_pays.csv", ["pays", "telecharges", "entrainement", "test"],
                [{"pays": country, "telecharges": n,
                  "entrainement": sum(row["cnt"] == country and row["id"] in train_ids for row in meta),
                  "test": sum(row["cnt"] == country and row["id"] in test_ids for row in meta)}
                 for country, n in countries.most_common()])
    print(f"xc: wrote {path} and xc_pays.csv")


# ---------------------------------------------------------------- figures
def training_composition(cfg):
    """Training windows per class and generation, XC vs field.

    Args:
        cfg (dict): The whole project config (generations.dir, clips_update.base).

    Returns:
        list[dict]: gen, class, xc, field; gens 0 (the XC clips) to the last built.
    """
    rows = []
    base = Counter(row["label"] for row in read_dicts(Path(cfg["clips_update"]["base"]) / "metadata.csv"))
    rows += [{"gen": 0, "class": label, "xc": n, "field": 0} for label, n in sorted(base.items())]
    for info_path in sorted(Path(cfg["generations"]["dir"]).glob("gen_*/info.csv"), key=lambda p: int(p.parent.name[4:])):
        info = {row["key"]: row["value"] for row in read_dicts(info_path)}
        survey_meta = info_path.parent / "survey_clips" / "metadata.csv"
        if "train_counts" not in info or not survey_meta.exists():
            continue
        totals = ast.literal_eval(info["train_counts"])
        field = Counter(row["class"] for row in read_dicts(survey_meta))
        gen = int(info_path.parent.name[4:])
        rows += [{"gen": gen, "class": label, "xc": totals[label] - field[label], "field": field[label]}
                 for label in sorted(totals)]
    return rows


FIG_TEXT = {
    "fr": {
        "classes": {"Call": "Cri", "Drumming": "Chevrotement", "Song": "Chant", "Noise": "Bruit"},
        "gen": "gén. {gen}", "Gen": "Gén. {gen}", "v0": " (v0)", "planned": " (prévue)",
        "comp_field": "terrain (verdicts)", "comp_ylabel": "Extraits de 3 s d’entraînement",
        "comp_title": "Ce que chaque génération apprend : Xeno-canto (gris) + fenêtres de terrain jugées à l’écoute "
                      "(couleur)",
        "at_bar": "{removed} / {n_false} fausses retirées\nvraies gardées : {kept} %",
        "at_left_y": "Précision (IC 95 %)", "at_right_y": "Part des fausses détections retirées",
        "at_left_title": "Précision des événements gardés (rond vide : gén. 2, plein : gén. 3)",
        "at_right_title": "Gén. 3 sur les événements de la gén. 2 : fausses retirées, vraies gardées",
        "at_title": "Jeu de test d’audit (sites de test, figé) : la gén. 3 filtre les événements de la gén. 2",
        "field_part": "dont {n} de terrain", "xc_only": "Xeno-canto seul",
        "next1": "à construire : gén. {gen} + ses verdicts aux sites d’entraînement",
        "next2": "(corrigés par l’équipe) + extraits Xeno-canto corrigés",
        "trained": ("Entraînée sur", "fenêtres de 3 s : Xeno-canto (clair) + terrain (plein)", "fenêtres de 3 s"),
        "scope": {0: "détecte : 3 × 20 min, les 88 sites", 1: "détecte : 3 × 20 min, sites d’entraînement",
                  2: "détecte : tout le suivi, 88 sites", 3: "détecte : tout le suivi, 88 sites"},
        "judged_so_far": " ({n} jugés à ce jour)", "to_next": "→ {n} fenêtres de terrain de la gén. {gen}",
        "to_gen": "→ gén. {gen}", "not_run": "non lancée aux sites de test",
        "tested_on_first": "testée sur les {n} verdicts de la gén. {gen}",
        "test_all": "→ testent toutes les générations", "precision_of": "→ précision de la gén. {gen}",
        "test_next": " ; {n} testent les suivantes",
        "own": ("Ses détections, 66 sites d’entraînement", "jugées à l’écoute → entraînent la gén. suivante",
                "verdicts"),
        "own_test": ("Ses détections, 22 sites de test", "jugées à l’écoute → testent seulement", "verdicts"),
        "flow_names": ["Cri", "Chevrotement", "Chant", "Bruit (pas de bécassine)", "Incertain (ne sert pas)",
                       "Tiré, pas encore jugé", "Xeno-canto (teinte claire)", "Terrain (teinte pleine)"],
        "verdict_note": "Un verdict : un son jugé à l’écoute, sans voir la prédiction. Il donne jusqu’à 3 fenêtres "
                        "d’entraînement (un événement détecté) ou 1 (une fenêtre tirée au hasard) ; « incertain » n’en "
                        "donne aucune.",
        "flow_xc": "Toutes les générations sont aussi testées sur des enregistrements Xeno-canto jamais appris : "
                   "{rec} enregistrements de {recs} enregistreurs, découpés en {win} fenêtres de 3 s.",
        "piece": "{name} : {n}", "piece_judged": " ({n} jugés)",
        "to_test": "à tester : les mêmes jeux + ses détections aux sites de test",
        "tested": ("Testée sur", "jamais entraîné ni réglé dessus : Xeno-canto (clair) + 22 sites de test (plein)",
                   "fenêtres de 3 s ou événements jugés"),
        "train_scope": "Xeno-canto + {n} sites d’entraînement",
        "tt_names": ["Cri", "Chevrotement", "Chant", "Bruit (pas de bécassine)", "Chevrotement + chant (même fenêtre)",
                     "Écarté (incertain, ou son coupé par le bord)", "Tiré, pas encore jugé",
                     "Xeno-canto (teinte claire)", "Terrain (teinte pleine)"],
        "tt_gen_note": "« gén. K » : détections de la génération K aux 22 sites de test, jugées à l’écoute ; elles "
                       "mesurent sa précision, et certaines testent aussi les générations suivantes.",
        "tt_xc": "Xeno-canto : {rec} enregistrements de {recs} enregistreurs absents de l’entraînement, découpés en "
                 "{win} fenêtres de 3 s.",
        "survey_mark": " (suivi)", "column": "{cls} (suivi : ≥ {t})",
        "row_y": {"false_alarms": "Fausses alarmes par heure\n22 sites de test (échelle log)",
                  "recall": "Rappel : part des vrais sons trouvés\ntest Xeno-canto",
                  "precision": "Précision : part des détections justes\ntest Xeno-canto"},
        "row_note": {
            "false_alarms": "Fausses alarmes : fenêtres des sites de test jugées autre chose que la classe et notées "
                            "au-dessus du seuil, par heure d’audio (361 fenêtres tirées au hasard, pondérées). « 0 » : "
                            "aucune parmi les fenêtres jugées.",
            "recall": "Rappel : part des fenêtres Xeno-canto de la classe notées au-dessus du seuil (727 fenêtres, "
                      "60 enregistreurs jamais appris). Trait épais : le seuil du suivi pour la classe, avec son IC 95 %.",
            "precision": "Précision : part des fenêtres Xeno-canto notées au-dessus du seuil qui contiennent vraiment la "
                         "classe. Sur le terrain, où la bécassine est rare, elle est plus basse : voir les fausses "
                         "alarmes par heure."},
    },
    "en": {
        "classes": {"Call": "Call", "Drumming": "Drumming", "Song": "Song", "Noise": "Noise"},
        "gen": "gen {gen}", "Gen": "Gen {gen}", "v0": " (v0)", "planned": " (planned)",
        "comp_field": "field (verdicts)", "comp_ylabel": "3 s training windows",
        "comp_title": "What each generation learns from: Xeno-canto (grey) + field windows judged by ear (colour)",
        "at_bar": "{removed} / {n_false} false removed\ntrue kept: {kept}%",
        "at_left_y": "Precision (95% CI)", "at_right_y": "Share of false detections removed",
        "at_left_title": "Precision of the kept events (open: gen 2, filled: gen 3)",
        "at_right_title": "Gen 3 on gen 2's events: false ones removed, true ones kept",
        "at_title": "Audit test set (test sites, frozen): gen 3 filters gen 2's events",
        "field_part": "incl. {n} from the field", "xc_only": "Xeno-canto only",
        "next1": "to build: gen {gen} + its verdicts at the training sites",
        "next2": "(corrected by the team) + corrected Xeno-canto clips",
        "trained": ("Trained on", "3 s windows: Xeno-canto (light) + field (full)", "3 s windows"),
        "scope": {0: "detects on: 3 × 20 min, all 88 sites", 1: "detects on: 3 × 20 min, training sites",
                  2: "detects on: whole survey, 88 sites", 3: "detects on: whole survey, 88 sites"},
        "judged_so_far": " ({n} judged so far)", "to_next": "→ {n} field windows of gen {gen}",
        "to_gen": "→ gen {gen}", "not_run": "not run at the test sites",
        "tested_on_first": "tested on gen {gen}'s {n} verdicts",
        "test_all": "→ test every generation", "precision_of": "→ precision of gen {gen}",
        "test_next": "; {n} test the next ones",
        "own": ("Its detections, 66 training sites", "judged by ear → train the next generation", "verdicts"),
        "own_test": ("Its detections, 22 test sites", "judged by ear → test only", "verdicts"),
        "flow_names": ["Call", "Drumming", "Song", "Noise (no snipe)", "Unsure (not used)", "Drawn, not judged yet",
                       "Xeno-canto (light tint)", "Field (full tint)"],
        "verdict_note": "A verdict: one sound judged by ear, without seeing the prediction. It gives up to 3 training "
                        "windows (a detected event) or 1 (a window drawn at random); “unsure” gives none.",
        "flow_xc": "Every generation is also tested on Xeno-canto recordings it never learnt from: {rec} recordings by "
                   "{recs} recordists, cut into {win} windows of 3 s.",
        "piece": "{name}: {n}", "piece_judged": " ({n} judged)",
        "to_test": "to test: the same sets + its detections at the test sites",
        "tested": ("Tested on", "never trained or tuned on: Xeno-canto (light) + 22 test sites (full)",
                   "3 s windows or judged events"),
        "train_scope": "Xeno-canto + {n} training sites",
        "tt_names": ["Call", "Drumming", "Song", "Noise (no snipe)", "Drumming + song (same window)",
                     "Left out (unsure, or sound cut by the window edge)", "Drawn, not judged yet",
                     "Xeno-canto (light tint)", "Field (full tint)"],
        "tt_gen_note": "“gen K”: generation K's detections at the 22 test sites, judged by ear; they measure its "
                       "precision, and some also test the later generations.",
        "tt_xc": "Xeno-canto: {rec} recordings by {recs} recordists absent from training, cut into {win} windows of 3 s.",
        "survey_mark": " (survey)", "column": "{cls} (survey: ≥ {t})",
        "row_y": {"false_alarms": "False alarms per hour\n22 test sites (log scale)",
                  "recall": "Recall: share of true sounds found\nXeno-canto test",
                  "precision": "Precision: share of detections that are right\nXeno-canto test"},
        "row_note": {
            "false_alarms": "False alarms: test-site windows judged as another sound and scored above the threshold, "
                            "per hour of audio (361 windows drawn at random, weighted). “0”: none among the judged "
                            "windows.",
            "recall": "Recall: share of the class's Xeno-canto windows scored above the threshold (727 windows, 60 "
                      "recordists never learnt from). Thick line: the survey's threshold for the class, with its 95% CI.",
            "precision": "Precision: share of the Xeno-canto windows scored above the threshold that really hold the "
                         "class. In the field, where snipe are rare, it is lower: see false alarms per hour."},
    },
}
FIGURE_FILES = {                       # figure -> file name per language (French in figures/, others in figures/<lang>/)
    "composition": {"fr": "donnees_par_generation.png", "en": "training_data_by_generation.png"},
    "audit_test": {"fr": "audit_test.png", "en": "audit_test.png"},
    "flow": {"fr": "entrainement_et_test.png", "en": "training_and_test_flow.png"},
    "thresholds": {"fr": "generations_par_seuil.png", "en": "generations_by_threshold.png"},
    "precision_recall": {"fr": "precision_rappel_par_seuil.png", "en": "precision_recall_by_threshold.png"},
    "trained_tested": {"fr": "entrainee_et_testee_sur.png", "en": "trained_and_tested_on.png"},
}


def num(value, digits=0, lang="fr"):
    """A number as a figure writes it.

    Args:
        value (float): Number.
        digits (int): Decimals.
        lang (str): "fr" (narrow no-break space, decimal comma) or "en" (comma thousands, decimal point).

    Returns:
        str: The formatted number.
    """
    return fr_number(value, digits) if lang == "fr" else f"{value:,.{digits}f}"


def figure_composition(rows, path, lang="fr"):
    """Stacked bars: training windows per generation, XC vs field, one panel per class.

    Args:
        rows (list[dict]): training_composition() output.
        path (Path): Output PNG.
        lang (str): "fr" or "en".
    """
    import matplotlib.pyplot as plt
    text = FIG_TEXT[lang]
    labels = ["Call", "Drumming", "Song", "Noise"]
    gens = sorted({row["gen"] for row in rows})
    fig, panels = plt.subplots(1, 4, figsize=(13, 3.8), dpi=200, sharey=True)
    for axes, label in zip(panels, labels, strict=True):
        by_gen = {row["gen"]: row for row in rows if row["class"] == label}
        xc = [by_gen.get(gen, {}).get("xc", 0) for gen in gens]
        field = [by_gen.get(gen, {}).get("field", 0) for gen in gens]
        axes.bar(gens, xc, color=XC_GREY, label="Xeno-canto")
        axes.bar(gens, field, bottom=xc, color=CLASS_COLOURS.get(label, "#6b6b6b"),
                 label=text["comp_field"])
        for gen, low, high in zip(gens, xc, field, strict=True):
            axes.text(gen, low + high, f"{low + high}", ha="center", va="bottom", fontsize=8, color=TEXT)
        axes.set_title(text["classes"][label], color=TEXT, loc="left", fontsize=11)
        axes.set_xticks(gens, [text["gen"].format(gen=gen) for gen in gens])
        axes.tick_params(colors=TEXT_2, labelcolor=TEXT)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    panels[0].set_ylabel(text["comp_ylabel"], color=TEXT_2)
    panels[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(text["comp_title"], color=TEXT, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def figure_audit_test(compare_path, path, lang="fr"):
    """Heldout audit test set: precision of the kept events and false events removed, gen 2 vs gen 3.

    Args:
        compare_path (Path): results/survey/compare_audit.csv.
        path (Path): Output PNG.
        lang (str): "fr" or "en".
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    text = FIG_TEXT[lang]
    rows = read_dicts(compare_path)
    value = {(row["gen"], row["class"], row["metric"]): row for row in rows}
    labels = ["Call", "Drumming", "Song"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), dpi=200)
    for k, label in enumerate(labels):
        for offset, gen, filled in ((-0.12, "2", False), (0.12, "3", True)):
            row = value.get((gen, label, "precision_kept"))
            if not row:
                continue
            colour = CLASS_COLOURS[label]
            low, high = float(row["value"]) - float(row["lo"]), float(row["hi"]) - float(row["value"])
            left.errorbar(k + offset, float(row["value"]), yerr=[[low], [high]], fmt="o", color=colour,
                          markerfacecolor=colour if filled else "white", markersize=9, capsize=0, linewidth=2)
            shown = f" {float(row['value']):.2f}"
            left.text(k + offset + 0.05, float(row["value"]), shown.replace(".", ",") if lang == "fr" else shown,
                      fontsize=8, color=TEXT, va="center")
        row, kept = value.get(("3", label, "false_removed")), value.get(("3", label, "true_kept"))
        if row and kept:
            n_false = int(row["n_false"])
            removed = round(float(row["value"]) * n_false)
            right.bar(k, float(row["value"]), color=CLASS_COLOURS[label])
            right.text(k, float(row["value"]) + 0.02, text["at_bar"].format(
                removed=removed, n_false=n_false, kept=round(float(kept["value"]) * 100)), ha="center", fontsize=9,
                color=TEXT)
    left.set_ylabel(text["at_left_y"], color=TEXT_2)
    right.set_ylabel(text["at_right_y"], color=TEXT_2)
    for axes in (left, right):
        axes.yaxis.set_major_formatter(FuncFormatter(
            lambda tick, _: f"{tick:.1f}".replace(".", ",") if lang == "fr" else f"{tick:.1f}"))
        axes.set_xticks(range(len(labels)), [text["classes"][label] for label in labels])
        axes.tick_params(colors=TEXT_2, labelcolor=TEXT)
        axes.set_ylim(0, 1.08)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    left.set_title(text["at_left_title"], color=TEXT, loc="left", fontsize=10)
    right.set_title(text["at_right_title"], color=TEXT, loc="left", fontsize=10)
    fig.suptitle(text["at_title"], color=TEXT, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def judged_by_gen(cfg, gens):
    """Verdicts given to each generation's detections, split by site: what trains the next one, what tests.

    Args:
        cfg (dict): The whole project config (review.dir, survey.dir).
        gens (list[int]): Generations to look up.

    Returns:
        dict: gen -> {"train": Counter, "heldout": Counter}: last verdict per drawn item (a class,
            "Unsure", or "unjudged"). Gen 0: queues train and test (the 20 min clips); gen K: queue
            train_gen<K> and the full-survey audit and presence queues of gen K.
    """
    from review import audit_queue_name
    review_dir = Path(cfg["review"]["dir"])
    drives = sorted({row["drive"] for row in read_dicts(Path(cfg["survey"]["dir"]) / "sites.csv")})
    judged = {}
    for gen in gens:
        names = (["train", "test"] if gen == 0 else
                 [f"train_gen{gen}"] + [audit_queue_name(kind, drive, gen) for kind in ("audit", "presence")
                                        for drive in drives])
        counts = {"train": Counter(), "heldout": Counter()}
        for name in names:
            queue_path, judgments_path = review_dir / f"{name}_queue.csv", review_dir / f"{name}_judgments.csv"
            if not queue_path.exists():
                continue
            verdict_of = ({row["item_id"]: row["verdict"] for row in read_dicts(judgments_path)}
                          if judgments_path.exists() else {})
            for row in read_dicts(queue_path):
                counts[row["split"]][verdict_of.get(row["item_id"], "unjudged")] += 1
        judged[gen] = counts
    return judged


def xc_window_kinds(positives, ambiguous):
    """What each XC test window holds: one class, a mixture, nothing labelled, or only a label edge.

    Args:
        positives (list[set[str]]): Classes each window is positive for (evaluate.load_xc).
        ambiguous (list[set[str]]): Classes only partly inside each window (left out for that class).

    Returns:
        Counter: kind -> windows. A kind is a class, classes joined by "+" (sorted), "Noise"
            (no label in the window) or "edge" (only labels cut by the window's edge).
    """
    kinds = Counter()
    for positive, partial in zip(positives, ambiguous, strict=True):
        if positive:
            kinds["+".join(sorted(positive))] += 1
        else:
            kinds["edge" if partial else "Noise"] += 1
    return kinds


def xc_test_facts(cfg):
    """Size of the XC test sample: recordings, recordists, 3 s windows.

    Args:
        cfg (dict): The whole project config (xc_test, annotator_xc_test sections).

    Returns:
        dict: recordings, recordists, windows, kinds (xc_window_kinds).
    """
    import contextlib
    import io
    from argparse import Namespace

    import evaluate
    with contextlib.redirect_stdout(io.StringIO()):         # load_xc prints its own summary
        xc = evaluate.load_xc(cfg, Namespace(dry_run=True))
    sample = read_dicts(Path(cfg["xc_test"]["dir"]) / "sample.csv")
    group_col = cfg["annotator_xc_test"]["group_cols"][0]
    return {"recordings": len(sample), "recordists": len({row[group_col].strip() for row in sample}),
            "windows": len(xc["ids"]), "kinds": xc_window_kinds(xc["positives"], xc["ambiguous"])}


def tint(colour, share):
    """A lighter tint of a colour: the colour mixed with white.

    Args:
        colour (str): "#rrggbb".
        share (float): Share of the colour kept (1 = the colour, 0 = white).

    Returns:
        str: "#rrggbb".
    """
    rgb = np.array([int(colour[k:k + 2], 16) for k in (1, 3, 5)])
    return "#" + "".join(f"{round(value):02x}" for value in 255 - share * (255 - rgb))


BAR_ORDER = ["Call", "Drumming", "Drumming+Song", "Song", "Noise", "Unsure", "edge", "unjudged"]
KIND_COLOURS = {**CLASS_COLOURS, "Noise": "#7a7a7a"}
UNSURE_GREY = "#d9d9d9"                # Unsure verdicts; XC test windows holding only a label's edge
UNSURE_LIGHT = "#ebebeb"               # the same among Xeno-canto parts (lighter than their Noise tint)
XC_SHARE = 0.42                        # Xeno-canto parts drawn in a lighter tint of their class colour
BAR_HEIGHT = 0.44


def part_colour(kind, light=False):
    """Fill colour of one part of a stacked bar.

    Args:
        kind (str): A class, "Unsure", "edge" or "unjudged".
        light (bool): Xeno-canto (light tint) rather than field.

    Returns:
        str: "#rrggbb" or "white".
    """
    if kind in ("Unsure", "edge"):
        return UNSURE_LIGHT if light else UNSURE_GREY
    if kind == "unjudged":
        return "white"
    return tint(KIND_COLOURS[kind], XC_SHARE) if light else KIND_COLOURS[kind]


def stacked_bar(axes, y, counts, light=False, left=0.0):
    """Draw one stacked bar, its parts in BAR_ORDER; a mixture ("A+B") as one stripe per class.

    Args:
        axes (matplotlib.axes.Axes): Panel.
        y (float): Row position.
        counts (dict): kind -> windows or verdicts.
        light (bool): Xeno-canto (light tint) rather than field.
        left (float): Where the bar starts.

    Returns:
        float: Where the bar ends.
    """
    unknown = set(counts) - set(BAR_ORDER)
    if unknown:
        print(f"warning: figure: kinds not drawn: {sorted(unknown)}")
    for kind in BAR_ORDER:
        n = counts.get(kind, 0)
        if not n:
            continue
        if kind == "unjudged":
            axes.barh(y - 0.12, n, left=left, height=BAR_HEIGHT, color="white", edgecolor="#9a9a9a", linewidth=0.9,
                      linestyle="--")
        else:
            labels = kind.split("+")
            stripe = BAR_HEIGHT / len(labels)
            for k, label in enumerate(labels):
                axes.barh(y - 0.12 - BAR_HEIGHT / 2 + stripe * (k + 0.5), n, left=left, height=stripe,
                          color=part_colour(label, light), edgecolor="white", linewidth=0.8)
        left += n
    return left


def row_note(axes, y, text, colour=TEXT_2, size=8.5):
    """Small text under a row's bar, from the panel's left edge.

    Args:
        axes (matplotlib.axes.Axes): Panel.
        y (float): Row position.
        text (str): Text.
        colour (str): Text colour.
        size (float): Font size.
    """
    axes.text(0, y + 0.33, text, ha="left", va="center", fontsize=size, color=colour)


def draw_training_panel(axes, training_rows, lang="fr"):
    """The "trained on" panel: each generation's training windows, Xeno-canto then field, by class.

    Args:
        axes (matplotlib.axes.Axes): Panel.
        training_rows (list[dict]): training_composition() output.
        lang (str): "fr" or "en".

    Returns:
        tuple[list, dict]: (row, end, end label) per generation; field windows per generation.
    """
    text = FIG_TEXT[lang]
    gens = sorted({row["gen"] for row in training_rows})
    next_gen = gens[-1] + 1
    field = {gen: sum(row["field"] for row in training_rows if row["gen"] == gen) for gen in gens}
    ends = []
    for gen in gens:
        parts = [row for row in training_rows if row["gen"] == gen]
        end = stacked_bar(axes, gen, {row["class"]: row["xc"] for row in parts}, light=True)
        end = stacked_bar(axes, gen, {row["class"]: row["field"] for row in parts}, left=end)
        ends.append((gen, end, num(end, 0, lang)))
        row_note(axes, gen, text["field_part"].format(n=num(field[gen], 0, lang)) if field[gen] else text["xc_only"])
    row_note(axes, next_gen - 0.45, text["next1"].format(gen=gens[-1]), colour=TEXT, size=9.5)
    row_note(axes, next_gen - 0.12, text["next2"], colour=TEXT, size=9.5)
    return ends, field


def style_panel(axes, ends, title, subtitle, xlabel, lang="fr"):
    """End-of-bar numbers, title, subtitle and the quiet axis of one panel.

    Args:
        axes (matplotlib.axes.Axes): Panel.
        ends (list[tuple]): (row, end, end label) per bar.
        title (str): Bold title.
        subtitle (str): Grey line under the title.
        xlabel (str): Axis label.
        lang (str): "fr" or "en" (tick numbers).
    """
    from matplotlib.ticker import FuncFormatter
    top = max(end for _, end, _ in ends)
    for y, end, label in ends:
        axes.text(end + top * 0.015, y - 0.12, label, ha="left", va="center", fontsize=10, color=TEXT)
    axes.text(0, 1.075, title, transform=axes.transAxes, fontsize=11, fontweight="bold", color=TEXT)
    axes.text(0, 1.035, subtitle, transform=axes.transAxes, fontsize=9.5, color=TEXT_2)
    axes.set_xlabel(xlabel, color=TEXT_2, fontsize=9.5)
    axes.set_xlim(0, top * 1.32)
    axes.xaxis.set_major_formatter(FuncFormatter(lambda tick, _: num(tick, 0, lang)))
    axes.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=TEXT_2, labelcolor=TEXT_2, labelsize=8.5, left=False)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color("#bdbdbd")


def label_rows(axes, gens, notes=None, lang="fr"):
    """Generation names and a grey note under each, left of the first panel; one more row for the next one.

    Args:
        axes (matplotlib.axes.Axes): First panel (shares its rows with the others).
        gens (list[int]): Built generations.
        notes (dict | None): gen -> note; default what each generation detects on (FIG_TEXT scope).
        lang (str): "fr" or "en".

    Returns:
        matplotlib.transforms.Transform: x in axes fraction, y in rows.
    """
    from matplotlib.transforms import blended_transform_factory
    text = FIG_TEXT[lang]
    rows = gens + [gens[-1] + 1]
    axes.set_ylim(len(rows) - 0.4, -0.55)
    axes.set_yticks([])
    labels_at = blended_transform_factory(axes.transAxes, axes.transData)
    for gen in rows:
        name = text["Gen"].format(gen=gen) + (text["v0"] if gen == 0 else text["planned"] if gen == rows[-1] else "")
        axes.text(-0.03, gen - 0.12, name, transform=labels_at, ha="right", va="center", fontsize=12.5, color=TEXT)
        axes.text(-0.03, gen + 0.24, (text["scope"] if notes is None else notes).get(gen, ""), transform=labels_at,
                  ha="right", va="center", fontsize=8.5, color=TEXT_2)
    return labels_at


def figure_generations_flow(training_rows, judged, n_test_events, xc_facts, path, lang="fr"):
    """One row per generation: its training windows, then its detections judged at train and test sites.

    Colour is what the sound is (label or verdict); in the training panel a light tint marks Xeno-canto
    and a full one the field. Arrows: the train-site verdicts of gen K become field windows of gen K+1.

    Args:
        training_rows (list[dict]): training_composition() output.
        judged (dict): judged_by_gen() output.
        n_test_events (int): Test-site events of the first audited generation frozen as a test set.
        xc_facts (dict): xc_test_facts() output.
        path (Path): Output PNG.
        lang (str): "fr" or "en".
    """
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.patches import ConnectionPatch, Patch
    from matplotlib.transforms import blended_transform_factory
    from review import AUDIT_PLAIN_GEN

    text = FIG_TEXT[lang]
    gens = sorted({row["gen"] for row in training_rows})
    fig, (train_axes, own_axes, test_axes) = plt.subplots(
        1, 3, figsize=(15, 7.8), dpi=200, sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0, 0.95]})
    train_ends, field = draw_training_panel(train_axes, training_rows, lang)
    ends = {own_axes: [], test_axes: []}
    for gen in gens:
        own, test = judged[gen]["train"], judged[gen]["heldout"]
        for axes, counts in ((own_axes, own), (test_axes, test)):
            if not counts:
                continue
            end = stacked_bar(axes, gen, counts)
            ends[axes].append((gen, end, num(end, 0, lang)))
        judged_note = {split: text["judged_so_far"].format(
                           n=num(sum(n for kind, n in counts.items() if kind != "unjudged"), 0, lang))
                       if counts.get("unjudged") else "" for split, counts in (("train", own), ("heldout", test))}
        if own:
            row_note(own_axes, gen, (text["to_next"].format(n=num(field[gen + 1] - field[gen], 0, lang), gen=gen + 1)
                                     if gen + 1 in field else text["to_gen"].format(gen=gen + 1)) + judged_note["train"])
        if not test:
            row_note(test_axes, gen - 0.33, text["not_run"], colour=TEXT, size=9.5)
            row_note(test_axes, gen, text["tested_on_first"].format(
                n=num(sum(judged[gens[0]]["heldout"].values()), 0, lang), gen=gens[0]))
        elif gen == gens[0]:
            row_note(test_axes, gen, text["test_all"])
        else:
            row_note(test_axes, gen, text["precision_of"].format(gen=gen) + (
                text["test_next"].format(n=n_test_events) if gen == AUDIT_PLAIN_GEN else "") + judged_note["heldout"])

    style_panel(train_axes, train_ends, *text["trained"], lang=lang)
    style_panel(own_axes, ends[own_axes], *text["own"], lang=lang)
    style_panel(test_axes, ends[test_axes], *text["own_test"], lang=lang)
    labels_at = label_rows(train_axes, gens, lang=lang)
    for gen in gens:                                   # train-site verdicts of gen K -> training of gen K+1
        if judged[gen]["train"]:
            fig.add_artist(ConnectionPatch(
                xyA=(0, gen + 0.1), coordsA=blended_transform_factory(own_axes.transAxes, own_axes.transData),
                xyB=(1.0, gen + 0.88), coordsB=labels_at, arrowstyle="-|>", mutation_scale=14, color="#8a8a8a",
                linewidth=1.3, connectionstyle="arc3,rad=-0.25"))

    classes = ["Call", "Drumming", "Song", "Noise"]
    handles = [Patch(color=KIND_COLOURS[label]) for label in classes]
    handles += [Patch(facecolor=UNSURE_GREY), Patch(facecolor="white", edgecolor="#9a9a9a", linestyle="--"),
                tuple(Patch(color=tint(KIND_COLOURS[label], XC_SHARE)) for label in classes),
                tuple(Patch(color=KIND_COLOURS[label]) for label in classes)]
    fig.legend(handles, text["flow_names"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, ncol=4,
               frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, 0.065), handlelength=3.2,
               columnspacing=1.8)
    fig.text(0.01, 0.033, text["verdict_note"], fontsize=8.5, color=TEXT_2)
    fig.text(0.01, 0.01, text["flow_xc"].format(rec=xc_facts["recordings"], recs=xc_facts["recordists"],
                                                win=num(xc_facts["windows"], 0, lang)), fontsize=8.5, color=TEXT_2)
    fig.subplots_adjust(left=0.185, right=0.99, top=0.89, bottom=0.2, wspace=0.14)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def scored_on(gens_dir, gen, judged, xc_kinds, frozen_kinds, frozen3_kinds=None):
    """What one generation was scored on, in drawing order (gen_K/*_scores.csv caches written by evaluate.py).

    Args:
        gens_dir (str | Path): generations.dir.
        gen (int): Generation.
        judged (dict): judged_by_gen() output (its first generation's test-site verdicts are the
            survey test windows).
        xc_kinds (Counter): XC test windows by kind (xc_window_kinds).
        frozen_kinds (Counter): Verdicts of the test-site events frozen from the first audited generation.
        frozen3_kinds (Counter | None): Verdicts of gen 3's frozen test-site events (audit_testset_gen3.csv,
            evaluate.py --testset audit3), drawn for the generations scored on them (audit3_scores.csv).

    Returns:
        list[tuple]: (source, counts, light): source None for Xeno-canto, else the generation whose
            test-site detections were judged. A generation's own test-site verdicts come last; the
            frozen events are not repeated for the generation they come from (they are among its own).
    """
    from review import AUDIT_PLAIN_GEN
    gen_dir, first = Path(gens_dir) / f"gen_{gen}", min(judged)
    parts = []
    if (gen_dir / "xc_scores.csv").exists():
        parts.append((None, xc_kinds, True))
    if (gen_dir / "test_scores.csv").exists():
        parts.append((first, judged[first]["heldout"], False))
    if (gen_dir / "audit_scores.csv").exists() and gen != AUDIT_PLAIN_GEN:
        parts.append((AUDIT_PLAIN_GEN, frozen_kinds, False))
    if frozen3_kinds and (gen_dir / "audit3_scores.csv").exists() and gen != 3:
        parts.append((3, frozen3_kinds, False))
    if gen != first and judged.get(gen, {}).get("heldout"):
        parts.append((gen, judged[gen]["heldout"], False))
    return parts


def figure_trained_tested(training_rows, tested, xc_facts, n_train_sites, path, lang="fr"):
    """One row per generation: what it was trained on (as in figure_generations_flow) and what it was tested on.

    Args:
        training_rows (list[dict]): training_composition() output.
        tested (dict): gen -> scored_on() output.
        xc_facts (dict): xc_test_facts() output.
        n_train_sites (int): Survey sites of the train split (the only ones that train).
        path (Path): Output PNG.
        lang (str): "fr" or "en".
    """
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.patches import Patch

    text = FIG_TEXT[lang]
    gens = sorted({row["gen"] for row in training_rows})
    fig, (train_axes, test_axes) = plt.subplots(1, 2, figsize=(15, 7.8), dpi=200, sharey=True,
                                                gridspec_kw={"width_ratios": [1.3, 1.45]})
    train_ends, _ = draw_training_panel(train_axes, training_rows, lang)
    gap = max(sum(sum(counts.values()) for _, counts, _ in parts) for parts in tested.values()) * 0.012
    test_ends = []
    for gen in gens:
        left, pieces = 0.0, []
        for k, (source, counts, light) in enumerate(tested.get(gen, [])):
            left = stacked_bar(test_axes, gen, counts, light=light, left=left + (gap if k else 0.0))
            n_judged = sum(n for kind, n in counts.items() if kind != "unjudged")
            name = "Xeno-canto" if source is None else text["gen"].format(gen=source)
            pieces.append(text["piece"].format(name=name, n=num(sum(counts.values()), 0, lang))
                          + (text["piece_judged"].format(n=num(n_judged, 0, lang)) if counts.get("unjudged") else ""))
        if pieces:
            test_ends.append((gen, left, num(sum(sum(counts.values()) for _, counts, _ in tested[gen]), 0, lang)))
            row_note(test_axes, gen, " · ".join(pieces))
    row_note(test_axes, gens[-1] + 1 - 0.45, text["to_test"], colour=TEXT, size=9.5)
    style_panel(train_axes, train_ends, *text["trained"], lang=lang)
    style_panel(test_axes, test_ends, *text["tested"], lang=lang)
    field = {gen: sum(row["field"] for row in training_rows if row["gen"] == gen) for gen in gens}
    label_rows(train_axes, gens, {gen: text["train_scope"].format(n=n_train_sites) if field[gen] else text["xc_only"]
                                  for gen in gens}, lang=lang)

    classes = ["Call", "Drumming", "Song", "Noise"]
    handles = [Patch(color=KIND_COLOURS[label]) for label in classes]
    handles += [(Patch(color=KIND_COLOURS["Drumming"]), Patch(color=KIND_COLOURS["Song"])),
                Patch(facecolor=UNSURE_GREY), Patch(facecolor="white", edgecolor="#9a9a9a", linestyle="--"),
                tuple(Patch(color=tint(KIND_COLOURS[label], XC_SHARE)) for label in classes),
                tuple(Patch(color=KIND_COLOURS[label]) for label in classes)]
    fig.legend(handles, text["tt_names"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, ncol=5,
               frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, 0.065), handlelength=3.2,
               columnspacing=1.6)
    fig.text(0.01, 0.033, text["tt_gen_note"], fontsize=8.5, color=TEXT_2)
    fig.text(0.01, 0.01, text["tt_xc"].format(rec=xc_facts["recordings"], recs=xc_facts["recordists"],
                                              win=num(xc_facts["windows"], 0, lang)), fontsize=8.5, color=TEXT_2)
    fig.subplots_adjust(left=0.185, right=0.99, top=0.89, bottom=0.2, wspace=0.14)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


THRESHOLDS = ("0.5", "0.7", "0.9")
ROW_METRICS = {"false_alarms": ("survey", "false_alarms_per_h"), "recall": ("xc", "recall"),
               "precision": ("xc", "precision")}            # row kind -> (test set, compare*.csv metric)


def end_label_lines(group):
    """Text lines of one end label shared by lines ending close together, top line first.

    Args:
        group (list[tuple]): (end value, label, main) of the lines sharing the label.

    Returns:
        list[tuple[str, bool]]: (text, main) per line: lines ending higher first; at one value, the
            survey's threshold alone first, the others joined on the next line.
    """
    lines = []
    for value in sorted({round(item[0], 9) for item in group}, reverse=True):
        at_value = [item for item in group if round(item[0], 9) == value]
        lines += [(item[1], True) for item in at_value if item[2]]
        others = sorted(item[1] for item in at_value if not item[2])
        if others:
            lines.append((" · ".join(others), False))
    return lines


def figure_generations_thresholds(eval_dir, floors, path, lang="fr", rows=("false_alarms", "recall")):
    """Per class and generation, one metric per row at each confidence threshold (lines 0.5 / 0.7 / 0.9).

    Rows: "false_alarms" (field false alarms per hour, survey test windows, log scale), "recall" and
    "precision" (XC test windows).

    Args:
        eval_dir (Path): evaluate.py --out run at thresholds 0.5 / 0.7 / 0.9 (compare.csv, compare_xc.csv).
        floors (dict): class -> the survey's threshold (evaluate.class_floor), drawn thick with its CI.
        path (Path): Output PNG.
        lang (str): "fr" or "en".
        rows (tuple[str]): Row kinds, top to bottom.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    text = FIG_TEXT[lang]
    data = {"survey": read_dicts(eval_dir / "compare.csv"), "xc": read_dicts(eval_dir / "compare_xc.csv")}
    gens = sorted({int(row["gen"]) for row in data["survey"]})
    labels = ["Call", "Drumming", "Song"]
    fig, panels = plt.subplots(len(rows), 3, figsize=(15, 8.2), dpi=200, sharex=True)
    positives = [float(row["value"]) for row in data["survey"] if row["metric"].startswith("false_alarms_per_h@")
                 and row["class"] in labels and float(row["value"]) > 0]
    floor = min(positives) / 3
    for column, label in enumerate(labels):
        base = np.array([int(KIND_COLOURS[label][k:k + 2], 16) for k in (1, 3, 5)])
        shades = {"0.5": tint(KIND_COLOURS[label], 0.55), "0.7": KIND_COLOURS[label],
                  "0.9": "#" + "".join(f"{round(value):02x}" for value in base * 0.6)}
        for row_index, kind in enumerate(rows):
            testset, metric = ROW_METRICS[kind]
            log = kind == "false_alarms"
            axes = panels[row_index][column]
            ends = []                                      # (end value as drawn, label text, main)
            for threshold in THRESHOLDS:
                by_gen = {int(row["gen"]): row for row in data[testset] if row["class"] == label
                          and row["metric"] == f"{metric}@{threshold}"}
                values = [float(by_gen[gen]["value"]) for gen in gens]
                shown = [max(value, floor) for value in values] if log else values
                main = abs(float(threshold) - floors[label]) < 1e-9
                if main:
                    for gen in gens:
                        low, high = float(by_gen[gen]["lo"]), float(by_gen[gen]["hi"])
                        if log:
                            low, high = max(low, floor), max(high, floor)
                        axes.plot([gen, gen], [low, high], color=shades[threshold], linewidth=2.2, alpha=0.45,
                                  solid_capstyle="round")
                axes.plot(gens, shown, color=shades[threshold], linewidth=2.6 if main else 1.3,
                          marker="o", markersize=7 if main else 4, markeredgecolor="white",
                          markeredgewidth=1.2 if main else 0.6, zorder=3 if main else 2)
                shown_threshold = threshold.replace(".", ",") if lang == "fr" else threshold
                ends.append((shown[-1], f"≥ {shown_threshold}" + (text["survey_mark"] if main else ""), main))
            groups = []                                    # lines ending at the same height share one label
            for end in sorted(ends):
                close = (end[0] / groups[-1][-1][0] < 1.15 if log else end[0] - groups[-1][-1][0] < 0.02
                         ) if groups else False
                if close:
                    groups[-1].append(end)
                else:
                    groups.append([end])
            for group in groups:
                lines = end_label_lines(group)
                middle = float(np.mean([item[0] for item in group])) if not log else group[0][0]
                for k, (line, main) in enumerate(lines):
                    axes.annotate(line, (gens[-1], middle), xytext=(8, ((len(lines) - 1) / 2 - k) * 11),
                                  textcoords="offset points", va="center", fontsize=9 if main else 8.5,
                                  color=TEXT if main else TEXT_2, fontweight="bold" if main else "normal")
            axes.set_xlim(gens[0] - 0.3, gens[-1] + 1.0)
            axes.set_xticks(gens, [text["gen"].format(gen=gen) for gen in gens])
            axes.grid(axis="y", color="#e6e6e6", linewidth=0.8)
            axes.set_axisbelow(True)
            axes.tick_params(colors=TEXT_2, labelcolor=TEXT_2, labelsize=9)
            for side in ("top", "right"):
                axes.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                axes.spines[side].set_color("#bdbdbd")
            if log:
                axes.set_yscale("log")
                axes.set_ylim(floor * 0.7, 40)
                axes.yaxis.set_major_formatter(FuncFormatter(
                    lambda tick, _: "0" if tick < floor * 1.5 else num(tick, 2 if tick < 1 else 0, lang)))
            else:
                axes.set_ylim(0.5 if kind == "precision" else 0, 1.02)
                axes.yaxis.set_major_formatter(FuncFormatter(
                    lambda tick, _: f"{round(tick * 100)} %" if lang == "fr" else f"{round(tick * 100)}%"))
            if row_index == 0:
                axes.set_title(text["column"].format(cls=text["classes"][label], t=num(floors[label], 1, lang)),
                               loc="left", fontsize=12, color=TEXT, fontweight="bold")
    for row_index in range(len(rows)):
        for axes in panels[row_index][1:]:
            axes.tick_params(labelleft=True)
    for row_index, kind in enumerate(rows):
        panels[row_index][0].set_ylabel(text["row_y"][kind], color=TEXT_2, fontsize=10)
        if kind == "false_alarms":
            for axes in panels[row_index]:
                axes.set_yticks([floor, 0.1, 1, 10])
    for k, kind in enumerate(reversed(rows)):
        fig.text(0.01, 0.02 + 0.025 * k, text["row_note"][kind], fontsize=8.5, color=TEXT_2)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.94, bottom=0.12, hspace=0.25, wspace=0.28)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def run_figures(cfg, kit_cfg, out_dir, dry_run, force):
    """Write the figures, in each language of talk_kit.figure_langs (French in figures/, others in figures/<lang>/).

    Args:
        cfg (dict): The whole project config.
        kit_cfg (dict): talk_kit section (eval_dir, threshold_eval_dir, figure_langs).
        out_dir (Path): talk_kit.out.
        dry_run (bool): Print the training composition, write nothing.
        force (bool): Rewrite existing figures.
    """
    composition = training_composition(cfg)
    for gen in sorted({row["gen"] for row in composition}):
        parts = {row["class"]: row["xc"] + row["field"] for row in composition if row["gen"] == gen}
        print(f"figures: gen {gen} trains on {sum(parts.values())} windows "
              f"({sum(row['field'] for row in composition if row['gen'] == gen)} from the field)")
    gens = sorted({row["gen"] for row in composition})
    judged = judged_by_gen(cfg, gens)
    for gen in gens:
        for split, counts in judged[gen].items():
            if counts:
                print(f"figures: gen {gen} detections judged at {split} sites: {sum(counts.values())} "
                      f"({dict(counts.most_common())})")
    frozen = read_dicts(Path(cfg["review"]["dir"]) / "audit_testset.csv")
    xc_facts = xc_test_facts(cfg)
    print(f"figures: XC test: {xc_facts['recordings']} recordings, {xc_facts['recordists']} recordists, "
          f"{xc_facts['windows']} windows; {len(frozen)} test-site events frozen as a test set")
    frozen3_path = Path(cfg["review"]["dir"]) / "audit_testset_gen3.csv"
    frozen3 = Counter(row["verdict"] for row in read_dicts(frozen3_path)) if frozen3_path.exists() else Counter()
    tested = {gen: scored_on(cfg["generations"]["dir"], gen, judged, xc_facts["kinds"],
                             Counter(row["verdict"] for row in frozen), frozen3) for gen in gens}
    for gen in gens:
        print(f"figures: gen {gen} tested on " + " + ".join(
            f"{'XC' if source is None else f'gen {source} test-site'} {sum(counts.values())}"
            for source, counts, _ in tested[gen]))
    threshold_dir = Path(kit_cfg["threshold_eval_dir"])
    has_thresholds = all((threshold_dir / name).exists() for name in ("compare.csv", "compare_xc.csv"))
    if not has_thresholds:
        print(f"warning: no compare.csv / compare_xc.csv in {threshold_dir}: threshold figures skipped "
              "(evaluate.py commands in --help)")
    langs = kit_cfg.get("figure_langs") or ["fr"]
    if dry_run:
        print(f"figures: nothing written (--dry-run); languages {langs}")
        return
    n_train_sites = sum(row["split"] == "train" for row in read_dicts(Path(cfg["survey"]["dir"]) / "sites.csv"))
    floors = {label: class_floor(cfg, label) for label in ("Call", "Drumming", "Song")}

    def jobs_for(lang, fig_dir):
        """Figure jobs of one language.

        Args:
            lang (str): "fr" or "en".
            fig_dir (Path): Its output folder.

        Returns:
            dict: output path -> function writing it.
        """
        files = {name: fig_dir / by_lang[lang] for name, by_lang in FIGURE_FILES.items()}
        jobs = {
            fig_dir / "generations.png": lambda: figure_generations(Path(kit_cfg["eval_dir"]), fig_dir, lang),
            fig_dir / "audit_bins.png": lambda: figure_audit_bins(cfg, fig_dir, lang),
            files["composition"]: lambda: figure_composition(composition, files["composition"], lang),
            files["audit_test"]: lambda: figure_audit_test(Path("results/survey/compare_audit.csv"),
                                                           files["audit_test"], lang),
            files["flow"]: lambda: figure_generations_flow(composition, judged, len(frozen), xc_facts, files["flow"],
                                                           lang),
            files["thresholds"]: lambda: figure_generations_thresholds(threshold_dir, floors, files["thresholds"], lang),
            files["precision_recall"]: lambda: figure_generations_thresholds(
                threshold_dir, floors, files["precision_recall"], lang, rows=("precision", "recall")),
            files["trained_tested"]: lambda: figure_trained_tested(composition, tested, xc_facts, n_train_sites,
                                                                   files["trained_tested"], lang)}
        if not has_thresholds:
            jobs.pop(files["thresholds"])
            jobs.pop(files["precision_recall"])
        return jobs

    for lang in langs:
        fig_dir = out_dir / "figures" if lang == "fr" else out_dir / "figures" / lang
        fig_dir.mkdir(parents=True, exist_ok=True)
        for path, job in jobs_for(lang, fig_dir).items():
            if path.exists() and not force:
                print(f"figures: {path} exists (--force to redo)")
                continue
            job()
            print(f"figures: wrote {path}")


def main():
    """CLI entry point: build the parts of the talk kit."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--part", nargs="+", choices=PARTS, default=list(PARTS), help="parts to build (default: all)")
    parser.add_argument("--dry-run", action="store_true", help="show the picks and counts, write nothing")
    parser.add_argument("--force", action="store_true", help="pick the sounds again and rewrite existing files")
    args = parser.parse_args()
    cfg = load(args.config)
    if "talk_kit" not in cfg:
        raise SystemExit(f"no 'talk_kit' section in {args.config}")
    kit_cfg = cfg["talk_kit"]
    out_dir = Path(kit_cfg["out"])
    runs = {"sounds": lambda: run_sounds(cfg, kit_cfg, out_dir, args.dry_run, args.force),
            "map": lambda: run_map(cfg, out_dir, args.dry_run, args.force),
            "campaign": lambda: run_campaign(cfg, out_dir, args.dry_run, args.force),
            "xc": lambda: run_xc(cfg, out_dir, args.dry_run, args.force),
            "figures": lambda: run_figures(cfg, kit_cfg, out_dir, args.dry_run, args.force)}
    for part in PARTS:
        if part in args.part:
            runs[part]()


if __name__ == "__main__":
    main()
