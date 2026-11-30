"""Make blind review packs: the unjudged audit events as offline pages the team can judge.

    python src/survey/make_review_packs.py --reviewers "Anne,Ben,Chloé" --dry-run   # who gets what, sizes
    python src/survey/make_review_packs.py --reviewers "Anne,Ben,Chloé"             # freeze packs, write pages
    python src/survey/make_review_packs.py --reviewers "Anne,Ben" --per-reviewer 150  # hand out part only
    python src/survey/make_review_packs.py                    # rewrite missing pages of the frozen packs
    python src/survey/import_verdicts.py verdicts_01_anne.csv --dry-run   # then bring the verdicts back

Team members judge audit snippets with nothing to install: each pack is ONE HTML file
(audio inside) that opens by double-click in any recent browser, offline, on a computer
or a phone. Send the file, the reviewer judges, clicks "Export my verdicts" and sends
the small CSV back; import_verdicts.py appends it to the audit judgments.

What goes in the packs: the events of the current generation's audit queues
(drive_detection.gen: audit_gen<K>_<drive>_queue.csv) that have no verdict yet (copied
verdicts count) and are not in a pack already. They are shuffled (seeded by review.seed
and the first new pack number) and dealt evenly to the reviewers, --per-reviewer at most
each (default: everything left), in packs of review_packs.per_pack items.

Packs are frozen: review_packs.dir/<pack_id>.csv maps each pack item (01-001, ...) to its
audit item_id, and a later run only packs the items left. --force releases the packs
none of whose items has a verdict yet (not sent back) so they can be drawn again, and
rewrites every page.

Blind: a page shows the snippet (event with review.context_s on each side, resampled to
review_packs.rate, peak-normalised), its spectrogram (0 to rate / 2) and the event span,
under a pack item number. Never the item id, site, date, predicted class or score: the
mapping stays in the frozen CSV on this computer. No position is in the pages.
Reference examples help new reviewers: for each class, the best-scoring event judged
correct, and the best-scoring Drumming judged as another sound (often a horse); 8 s each.

Writes:
    <review_packs.dir>/<pack_id>.csv        pack_id, reviewer, pack_item, item_id, queue,
                                            start_s, end_s, snippet_s (frozen)
    <review_packs.out>/<pack_id>.html       the page to send (audio inside, gitignored)
    <review_packs.out>/audio/<item_id>.mp3  encoded snippets, reused by later runs

Run from code/.
"""
import argparse
import base64
import json
import random
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from math import ceil, gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_events import generation_queues
from review import load_judgments, read_dicts, write_dicts

from common.config import load

PACK_HEADER = ["pack_id", "reviewer", "pack_item", "item_id", "queue", "start_s", "end_s", "snippet_s"]
TEMPLATE = Path(__file__).resolve().parent / "viz_assets" / "review_pack.html"
REF_S = 8.0                      # length of a reference example
BYTES_PER_S = 3500               # MP3 bytes per second of audio at 16 kHz (measured), for the --dry-run size estimate


def current_queues(cfg):
    """Audit queues of the current generation.

    Args:
        cfg (dict): The whole project config (drive_detection.gen).

    Returns:
        list[tuple[str, Path, Path]]: (queue name, queue CSV, judgments CSV).
    """
    gen = cfg["drive_detection"]["gen"]
    return [(name, queue_path, judgments_path) for name, queue_gen, queue_path, judgments_path in generation_queues(cfg)
            if queue_gen == gen and name.startswith("audit_")]


def queue_items(cfg):
    """Every item of the current audit queues, and the ones judged so far.

    Args:
        cfg (dict): The whole project config.

    Returns:
        tuple[dict, dict]: item_id -> queue row (plus "queue"), item_id -> verdict.
    """
    items, judged = {}, {}
    for name, queue_path, judgments_path in current_queues(cfg):
        judged.update(load_judgments(judgments_path))
        for row in read_dicts(queue_path):
            items[row["item_id"]] = {**row, "queue": name}
    return items, judged


def read_packs(packs_dir):
    """The frozen packs.

    Args:
        packs_dir (Path): review_packs.dir.

    Returns:
        dict[str, list[dict]]: pack_id -> rows in pack order.
    """
    return {path.stem: read_dicts(path) for path in sorted(packs_dir.glob("*.csv"))} if packs_dir.exists() else {}


def slug(name):
    """A file-name-safe version of a reviewer name ("Chloé D." -> "chloe_d").

    Args:
        name (str): Reviewer name.

    Returns:
        str: Lower-case ASCII letters, digits and underscores.
    """
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "_".join("".join(ch if ch.isalnum() else " " for ch in ascii_name.lower()).split()) or "reviewer"


def deal(free_ids, reviewers, per_reviewer, per_pack, first_number, seed):
    """Shuffle the free items and cut them into packs, reviewer by reviewer.

    Args:
        free_ids (list[str]): Item ids not judged and not packed yet.
        reviewers (list[str]): Reviewer names.
        per_reviewer (int | None): Items per reviewer at most (None: an even share of all).
        per_pack (int): Items per pack at most.
        first_number (int): Number of the first new pack.
        seed (str): Seed of the shuffle.

    Returns:
        list[tuple[str, str, list[str]]]: (pack_id, reviewer, item ids) per new pack.
    """
    ids = sorted(free_ids)
    random.Random(seed).shuffle(ids)
    share = ceil(len(ids) / len(reviewers)) if ids else 0
    if per_reviewer is not None:
        share = min(share, per_reviewer)
    packs, number = [], first_number
    for k, reviewer in enumerate(reviewers):
        mine = ids[k * share:(k + 1) * share]
        for start in range(0, len(mine), per_pack):
            packs.append((f"{number:02d}_{slug(reviewer)}", reviewer, mine[start:start + per_pack]))
            number += 1
    return packs


def encode(src, start_s, length_s, rate, mp3):
    """Cut, resample, peak-normalise and save one clip as MP3 (kept: later runs reuse it).

    Args:
        src (str | Path): Snippet WAV.
        start_s (float): Start in the snippet (s).
        length_s (float | None): Length (s); None = to the end.
        rate (int): Output sample rate.
        mp3 (Path): Output file.

    Returns:
        bytes: The MP3 file.
    """
    if not mp3.exists():
        info = sf.info(str(src))
        frames = -1 if length_s is None else int(length_s * info.samplerate)
        audio, src_rate = sf.read(str(src), start=int(start_s * info.samplerate), frames=frames, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        divisor = gcd(rate, src_rate)
        audio = resample_poly(audio, rate // divisor, src_rate // divisor).astype("float32")
        audio = audio / max(1e-9, float(np.abs(audio).max())) * 0.89
        mp3.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(mp3), audio, rate, format="MP3", subtype="MPEG_LAYER_III", compression_level=0.5)
    return mp3.read_bytes()


def reference_rows(items, judged, classes):
    """The judged events used as reference examples.

    Args:
        items (dict): item_id -> queue row.
        judged (dict): item_id -> verdict.
        classes (list[str]): Model classes.

    Returns:
        list[tuple[str, dict]]: (kind, queue row): one per class judged correct (kind = the
            class) and the best Drumming judged as another sound (kind "Noise"), best
            max_conf first.
    """
    best = {}
    for item_id, verdict in judged.items():
        row = items.get(item_id)
        if row is None or not Path(row["clip_path"]).exists():
            continue
        if verdict == row["predicted"] and verdict in classes:
            kind = verdict
        elif verdict == "Noise" and row["predicted"] == "Drumming":
            kind = "Noise"
        else:
            continue
        if kind not in best or float(row["max_conf"]) > float(best[kind]["max_conf"]):
            best[kind] = row
    return [(kind, best[kind]) for kind in classes + ["Noise"] if kind in best]


def page_data(pack_id, rows, items, refs, rate, audio_dir):
    """The JSON embedded in a pack page.

    Args:
        pack_id (str): Pack id.
        rows (list[dict]): Frozen pack rows.
        items (dict): item_id -> queue row.
        refs (list[tuple[str, dict]]): Reference examples (kind, queue row).
        rate (int): MP3 sample rate.
        audio_dir (Path): MP3 cache.

    Returns:
        dict: id, reviewer, rate, built, items [{n, s0, s1, audio}], refs [{kind, s0, s1, audio}].
    """
    def b64(data):
        return base64.b64encode(data).decode("ascii")

    page_items = []
    for row in rows:
        item = items[row["item_id"]]
        audio = encode(item["clip_path"], 0.0, None, rate, audio_dir / f"{row['item_id']}.mp3")
        page_items.append({"n": row["pack_item"], "s0": float(row["start_s"]), "s1": float(row["end_s"]), "audio": b64(audio)})
    page_refs = []
    for kind, row in refs:
        first = max(0.0, float(row["start_s"]) - 1.0)
        audio = encode(row["clip_path"], first, REF_S, rate, audio_dir / f"ref_{row['item_id']}.mp3")
        page_refs.append({"kind": kind, "s0": round(float(row["start_s"]) - first, 2),
                          "s1": round(min(REF_S, float(row["end_s"]) - first), 2), "audio": b64(audio)})
    return {"id": pack_id, "reviewer": rows[0]["reviewer"], "rate": rate, "built": datetime.now().strftime("%Y-%m-%d"),
            "items": page_items, "refs": page_refs}


def main():
    """CLI entry point: freeze new packs, write their pages."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--reviewers", default="", help='comma-separated names, e.g. "Anne,Ben,Chloé": new packs for them')
    parser.add_argument("--per-reviewer", type=int, default=None, help="items per reviewer at most (default: an even share of all)")
    parser.add_argument("--dry-run", action="store_true", help="show the packs and sizes, write nothing")
    parser.add_argument("--force", action="store_true", help="release packs with no verdict yet, rewrite every page")
    args = parser.parse_args()
    cfg = load(args.config)
    packs_cfg = cfg["review_packs"]
    packs_dir, out_dir = Path(packs_cfg["dir"]), Path(packs_cfg["out"])
    rate, per_pack = int(packs_cfg["rate"]), int(packs_cfg["per_pack"])
    reviewers = [name.strip() for name in args.reviewers.split(",") if name.strip()]
    if len({slug(name) for name in reviewers}) < len(reviewers):
        raise SystemExit(f"two reviewer names give the same file name: {reviewers}")

    items, judged = queue_items(cfg)
    if not items:
        raise SystemExit(f"no audit queue of gen {cfg['drive_detection']['gen']} in {cfg['review']['dir']}")
    packs = read_packs(packs_dir)
    released = []
    if args.force:
        released = [pack_id for pack_id, rows in packs.items() if not any(row["item_id"] in judged for row in rows)]
        packs = {pack_id: rows for pack_id, rows in packs.items() if pack_id not in released}
    unknown = sorted({row["item_id"] for rows in packs.values() for row in rows} - set(items))
    if unknown:
        raise SystemExit(f"{len(unknown)} packed items are not in the current audit queues (generation changed?), e.g. {unknown[0]}")
    packed = {row["item_id"] for rows in packs.values() for row in rows}
    free = [item_id for item_id in items if item_id not in judged and item_id not in packed]
    per_queue = Counter(items[item_id]["queue"] for item_id in free)
    print(f"audit queues gen {cfg['drive_detection']['gen']}: {len(items)} items, {len(judged)} judged, "
          f"{len(packed)} in {len(packs)} frozen packs, {len(free)} free ("
          + ", ".join(f"{name} {n}" for name, n in sorted(per_queue.items())) + ")")
    if released:
        print(f"--force: {len(released)} packs with no verdict released: {', '.join(released)}")

    first_number = max((int(pack_id.split("_", 1)[0]) for pack_id in list(packs) + released), default=0) + 1
    new = deal(free, reviewers, args.per_reviewer, per_pack, first_number,
               f"{cfg['review']['seed']}-packs-{first_number}") if reviewers else []
    for pack_id, reviewer, ids in new:
        seconds = sum(float(items[item_id]["snippet_s"]) for item_id in ids)
        print(f"new pack {pack_id} for {reviewer}: {len(ids)} items, {seconds / 60:.0f} min of audio, "
              f"~{seconds * BYTES_PER_S * 4 / 3 / 1e6:.0f} MB page")
    if reviewers and not new:
        print("warning: nothing left to pack")
    missing = [item_id for _, _, ids in new for item_id in ids if not Path(items[item_id]["clip_path"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} snippets missing (audit_events.py cut first), e.g. {items[missing[0]]['clip_path']}")
    refs = reference_rows(items, judged, cfg["classes"])
    print("reference examples: " + (", ".join(kind for kind, _ in refs) or "none (no verdict yet)"))
    if args.dry_run:
        print("nothing written (--dry-run)")
        return

    for pack_id in released:
        (packs_dir / f"{pack_id}.csv").unlink()
        (out_dir / f"{pack_id}.html").unlink(missing_ok=True)
    for pack_id, reviewer, ids in new:
        rows = [{"pack_id": pack_id, "reviewer": reviewer, "pack_item": f"{pack_id.split('_', 1)[0]}-{k:03d}", "item_id": item_id,
                 "queue": items[item_id]["queue"], "start_s": items[item_id]["start_s"], "end_s": items[item_id]["end_s"],
                 "snippet_s": items[item_id]["snippet_s"]} for k, item_id in enumerate(ids, start=1)]
        packs_dir.mkdir(parents=True, exist_ok=True)
        write_dicts(packs_dir / f"{pack_id}.csv", PACK_HEADER, rows)
        packs[pack_id] = rows
    template = TEMPLATE.read_text(encoding="utf-8")
    written = 0
    for pack_id, rows in sorted(packs.items()):
        page = out_dir / f"{pack_id}.html"
        if page.exists() and not args.force:
            continue
        data = page_data(pack_id, rows, items, refs, rate, out_dir / "audio")
        out_dir.mkdir(parents=True, exist_ok=True)
        page.write_text(template.replace("/*__PACK__*/", json.dumps(data, separators=(",", ":"), ensure_ascii=False)), encoding="utf-8")
        written += 1
        print(f"wrote {page} ({len(rows)} items, {page.stat().st_size / 1e6:.1f} MB) for {rows[0]['reviewer']}")
    print(f"{len(new)} new packs frozen in {packs_dir}, {written} pages written in {out_dir}"
          + ("" if written else " (all pages exist; --force rewrites them)"))


if __name__ == "__main__":
    main()
