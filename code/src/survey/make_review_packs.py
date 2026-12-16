"""Make blind review packs anyone in the team can pick: every item in two packs, as offline pages.

    python src/survey/make_review_packs.py --dry-run          # packs, sizes, which packs share items
    python src/survey/make_review_packs.py                    # freeze the packs, write pages + sign-up sheet
    python src/survey/import_verdicts.py verdicts_A01.csv --dry-run   # then bring the verdicts back
    python src/survey/make_review_packs.py --refill --dry-run # at the end: items still missing answers
    python src/survey/make_review_packs.py --refill
    python src/survey/make_review_packs.py --arbitration --arbiter "NAME" --dry-run   # the disagreements
    python src/survey/make_review_packs.py --arbitration --arbiter "NAME"
    python src/survey/make_review_packs.py --arbitration --second-look --arbiter R01 --dry-run   # decisions a
    python src/survey/make_review_packs.py --arbitration --second-look --arbiter R01             # third listener contests

Team members judge audio with nothing to install: each pack is ONE HTML file (audio
inside) that opens by double-click in any recent browser, offline, on a computer or a
phone. Upload the pages and the sign-up sheet; each reviewer writes their name on a free
pack in the sheet, judges it, clicks "Export my verdicts" and sends the small CSV back;
import_verdicts.py brings it back. Nobody is assigned: any number of reviewers works.

One round of packs per audited generation (drive_detection.gen), all in review_packs.dir:
review_packs.rounds gives the first series letter of each (gen 3: A, B; gen 4: C, D). A later
round holds the audit events not settled by two people yet: an event whose copied verdict came
from a pack is left out, one copied from your own verdict goes in. The recheck and xc items
below belong to the first round only. Each round has its own sign-up sheet.

What goes in the packs, shuffled together so a reviewer can't tell them apart:
  audit    every event of the current generation's audit queues (drive_detection.gen:
           audit_gen<K>_<drive>_queue.csv), judged by you or not. A verdict copied from
           gen 2 is the same audio: the gen 2 event is linked to it and gets the same answer
  recheck  survey items you labelled with a class of review_packs.recheck (Song: some were
           water rails) in the other review queues, except the blind test queue and the
           gen 2 events already linked
  xc       Xeno-canto annotations of those classes (review_packs.recheck_xc), cut as the
           label span with review.context_s on each side from the XC recording

Two series (review_packs.copies): A01, A02, ... hold every item once, B01, B02, ... every
item again, in packs of review_packs.per_pack. Both are cut from one shuffled order
(seeded by review.seed), series B shifted by half a pack: two packs of a series never
share an item, and each pack shares items (about half) with exactly two packs of the
other series. Each page and the sign-up sheet name those two packs: a reviewer who takes
several packs must not take them (the sheet flags it); import_verdicts.py does not count
a second answer by the same name. Packs are frozen in review_packs.dir/<pack_id>.csv;
--force cuts them again, only while no answer came back.

--refill (when no more answers are coming): the items that still lack answers from
different people while all their packs are back (skipped items, same reviewer twice, new
items) go in new packs C01, ... (next letter each round); each such page names who must
not take it (who already answered its items). An item missing both answers needs a
second --refill round once the first is back.

Blind: a page shows the audio (resampled to review_packs.rate, peak-normalised), its
spectrogram (0 to rate / 2) and the span to judge, under a pack item number. Never the
item id, site, date, predicted class, score or your previous verdict: the mapping stays in
the frozen CSV on this computer. No position is in the pages. Answers: Drumming, Song,
Call, Other sound, Water rail, Unsure. Reference examples (8 s each) are never packed
items: review_packs.references (kind -> item_id) when given, else for each class the
best-scoring event of an earlier generation's audit judged correct, and the best-scoring
Drumming judged as another sound (often a horse); none automatic for a class being
re-checked (it could be wrong). review_packs.show_references: false leaves them out
(pages for specialists).

--arbitration: the items whose two answers differ (import log status "disputed", not
arbitrated yet) go in one page for --arbiter (a name, or a code of reviewers.csv), NOT blind:
it shows both reviewers' answers (not your earlier verdict). Its export goes back through
import_verdicts.py.

--arbitration --second-look: a page with the arbitrated items on which someone who judged them
later (a pack done again by a third person: log status "extra") disagrees with the arbiter. It
shows the three answers with their names, and says neither what was decided the first time nor
which answer it was. Train-site and Xeno-canto items only: verdicts of test sites are never
judged again. Every disagreement, sent or not, is in arbiter_disagreements.csv
(import_verdicts.py). An item goes in one second-look page only.

Writes:
    <review_packs.dir>/<pack_id>.csv        pack_id, reviewer (empty), pack_item, source,
                                            item_id, queue, previous, linked, audio,
                                            cut_start, cut_len, start_s, end_s (frozen)
    <review_packs.dir>/arbitration/<id>.csv the same + answer_a, reviewer_a, answer_b, reviewer_b,
                                            answer_c, reviewer_c (third listener, --second-look only)
                                            (reviewer codes; arbitration pack id arbNN_<code>)
    <review_packs.dir>/arbiter_disagreements.csv   second_look = the item's number in the page (--second-look)
    <review_packs.dir>/reviewers.csv        code, name: R01, R02 ... (gitignored; with --arbitration
                                            for a new arbiter). Committed files hold codes only;
                                            pages and the sign-up sheet show the names
    <review_packs.out>/<pack_id>.html       the page to share (audio inside, gitignored)
    <review_packs.out>/suivi_lots.xlsx      sign-up sheet (later rounds: suivi_lots_gen<K>.xlsx): pack, clips, minutes, packs not to
                                            take too, taken by, done, alert (names typed in
                                            an earlier version are kept)
    <review_packs.out>/audio/<key>.mp3      encoded clips, reused by later runs

Run from code/.
"""
import argparse
import base64
import hashlib
import json
import random
import re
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

from common.config import load
from common.io import read_dicts, write_dicts

PACK_HEADER = ["pack_id", "reviewer", "pack_item", "source", "item_id", "queue", "previous", "linked",
               "audio", "cut_start", "cut_len", "start_s", "end_s"]
ARB_HEADER = PACK_HEADER + ["answer_a", "reviewer_a", "answer_b", "reviewer_b", "answer_c", "reviewer_c"]
LOG_NAME = "verdicts_log.csv"     # import_verdicts.py: every imported answer
AGREEMENT_NAME = "agreement.csv"  # import_verdicts.py: agreement between reviewers
REVIEWERS_NAME = "reviewers.csv"  # reviewer code <-> name, local only (gitignored): every other file holds codes
REVIEWER_HEADER = ["code", "name"]
DISAGREE_NAME = "arbiter_disagreements.csv"   # import_verdicts.py: arbitrated items a third listener contests
DISAGREE_HEADER = ["queue", "item_id", "source", "split", "answer_a", "reviewer_a", "answer_b", "reviewer_b", "arbiter",
                   "decision", "answer_c", "reviewer_c", "case", "second_look", "second_decision", "second_time"]
NOT_PACKS = (LOG_NAME, AGREEMENT_NAME, REVIEWERS_NAME, DISAGREE_NAME)    # CSVs of review_packs.dir that are no pack
SHEET_NAME = "suivi_lots.xlsx"     # sign-up sheet for the reviewers, in review_packs.out (first round)
SETTLED_BY = ("pack", "disputed", "arbitrated")   # origins of a verdict that two people's answers made
ANSWER_STATUSES = ("waiting", "agreed", "disputed")   # log statuses of a pack answer (vs "arbitrated", "extra")
SIDE_STATUSES = ("extra", "same reviewer")            # logged only: they never change the state of an item
WATER_RAIL = "WaterRail"
NOT_SENT = "test site, not sent"                      # second_look of a heldout item: never judged again
LOG_HEADER = ["imported", "pack_id", "pack_item", "source", "item_id", "queue", "linked", "previous", "verdict",
              "stored", "status", "reviewer", "time"]
TEMPLATE = Path(__file__).resolve().parent / "viz_assets" / "review_pack.html"
REF_S = 8.0                      # length of a reference example
REUSE_S = 1.5                    # a copied gen 3 verdict's source event starts this close (as audit_events.py)
COPIED = "copied:"
BYTES_PER_S = 3500               # MP3 bytes per second of audio at 16 kHz (measured), for the --dry-run size estimate


def last_rows(path):
    """The last judgment row of each item.

    Args:
        path (Path): Judgments CSV (may not exist).

    Returns:
        dict[str, dict]: item_id -> its last judgment row.
    """
    return {row["item_id"]: row for row in read_dicts(path)} if path.exists() else {}


def review_queues(cfg):
    """Every review queue (train, test, audit, presence, of every generation) with its rows and verdicts.

    Args:
        cfg (dict): The whole project config.

    Returns:
        dict[str, dict]: queue name -> {queue (Path), judgments (Path), rows (item_id -> row),
            last (item_id -> last judgment row)}.
    """
    out = {}
    for queue_path in sorted(Path(cfg["review"]["dir"]).glob("*_queue.csv")):
        name = queue_path.name[:-len("_queue.csv")]
        judgments = queue_path.with_name(f"{name}_judgments.csv")
        out[name] = {"queue": queue_path, "judgments": judgments,
                     "rows": {row["item_id"]: row for row in read_dicts(queue_path)}, "last": last_rows(judgments)}
    return out


def audit_name(cfg, name):
    """True if a queue is an audit queue of the current generation.

    Args:
        cfg (dict): The whole project config.
        name (str): Queue name.

    Returns:
        bool: audit_gen<K>_<drive> for K = drive_detection.gen (audit_<drive> when K is 2).
    """
    gen = cfg["drive_detection"]["gen"]
    if gen == 2:
        return name.startswith("audit_") and not name.startswith("audit_gen")
    return name.startswith(f"audit_gen{gen}_")


def read_packs(packs_dir):
    """The frozen packs.

    Args:
        packs_dir (Path): review_packs.dir (or its arbitration/ folder).

    Returns:
        dict[str, list[dict]]: pack_id -> rows in pack order.
    """
    return {path.stem: read_dicts(path) for path in sorted(packs_dir.glob("*.csv"))
            if path.name not in NOT_PACKS} if packs_dir.exists() else {}


def read_log(packs_dir):
    """The import log of import_verdicts.py.

    Args:
        packs_dir (Path): review_packs.dir.

    Returns:
        list[dict]: Log rows, oldest first.
    """
    path = packs_dir / LOG_NAME
    return read_dicts(path) if path.exists() else []


def stored_of(verdict):
    """The verdict as stored in judgments and labels.

    Args:
        verdict (str): Raw answer of a pack page.

    Returns:
        str: Noise for a water rail, else the answer.
    """
    return "Noise" if verdict == WATER_RAIL else verdict


def slug(name):
    """A file-name-safe version of a reviewer name ("Chloé D." -> "chloe_d").

    Args:
        name (str): Reviewer name.

    Returns:
        str: Lower-case ASCII letters, digits and underscores.
    """
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "_".join("".join(ch if ch.isalnum() else " " for ch in ascii_name.lower()).split()) or "reviewer"


def read_reviewers(packs_dir):
    """The reviewer code table (local only, never committed).

    Args:
        packs_dir (Path): review_packs.dir.

    Returns:
        dict[str, dict]: slug(name) -> {code, name}, in code order.
    """
    path = packs_dir / REVIEWERS_NAME
    return {slug(row["name"]): row for row in read_dicts(path)} if path.exists() else {}


def write_reviewers(packs_dir, reviewers):
    """Save the reviewer code table.

    Args:
        packs_dir (Path): review_packs.dir.
        reviewers (dict): read_reviewers() table.
    """
    packs_dir.mkdir(parents=True, exist_ok=True)
    write_dicts(packs_dir / REVIEWERS_NAME, REVIEWER_HEADER, list(reviewers.values()))


def reviewer_code(reviewers, name):
    """The code standing for a reviewer (R01, R02 ...); a new name gets the next code.

    Names are matched as slug() does (case, accents and spaces ignored). A code already in
    the table is returned as it is, so code or name can be passed.

    Args:
        reviewers (dict): read_reviewers() table, updated in place for a new name.
        name (str): Name as typed, or a code.

    Returns:
        str: The code ("" for an empty name).
    """
    name = (name or "").strip()
    if not name:
        return ""
    if name in {row["code"] for row in reviewers.values()}:
        return name
    if slug(name) not in reviewers:
        reviewers[slug(name)] = {"code": f"R{len(reviewers) + 1:02d}", "name": name}
    return reviewers[slug(name)]["code"]


def reviewer_name(reviewers, code):
    """The name behind a code, for the local pages, sheet and console only.

    Args:
        reviewers (dict): read_reviewers() table.
        code (str): Reviewer code (a name passes through unchanged).

    Returns:
        str: The name, or the code itself when unknown.
    """
    return next((row["name"] for row in reviewers.values() if row["code"] == code), code)


def unique_names(names):
    """Names as typed, one per person (case, accents and spaces ignored), sorted.

    Args:
        names (Iterable[str]): Reviewer names.

    Returns:
        list[str]: The first spelling of each name.
    """
    seen = {}
    for name in sorted(name.strip() for name in names if name and name.strip()):
        seen.setdefault(slug(name), name)
    return sorted(seen.values())


def build_series(keys, copies, per_pack, seed, first_letter="A"):
    """Cut the items into `copies` series of packs: every item once per series.

    The packs are of equal size (at most per_pack). Series k is cut from the same shuffled
    order shifted by k x size / copies, so two
    packs of a series never share an item and each pack shares items with only two
    packs of each other series (two for two series: half a pack with each).

    Args:
        keys (list[str]): Item keys.
        copies (int): Number of series (judgments per item).
        per_pack (int): Items per pack at most.
        seed (str): Seed of the shuffles.
        first_letter (str): Letter of the first series (A; refills use the next free letter).

    Returns:
        dict[str, list[str]]: pack_id ("A01", "B03", ...) -> item keys in page order.
    """
    keys = sorted(keys)
    random.Random(seed).shuffle(keys)
    n_packs = ceil(len(keys) / per_pack)
    size = ceil(len(keys) / n_packs) if keys else 0       # equal packs: 2,331 items at 200 -> 12 of ~195
    packs = {}
    for k in range(copies):
        letter = chr(ord(first_letter) + k)
        shift = round(k * size / copies) % max(1, len(keys))
        order = keys[shift:] + keys[:shift]
        for j in range(n_packs):
            chunk = order[j * size:(j + 1) * size]
            random.Random(f"{seed}-{letter}{j + 1:02d}").shuffle(chunk)
            packs[f"{letter}{j + 1:02d}"] = chunk
    return packs


def conflicts_of(packs):
    """The packs that share items with each pack.

    Args:
        packs (dict[str, list]): pack_id -> item keys (or frozen rows with queue and item_id).

    Returns:
        dict[str, list[str]]: pack_id -> other pack ids holding one of its items, sorted.
    """
    where = {}
    for pack_id, entries in packs.items():
        for entry in entries:
            key = entry if isinstance(entry, str) else f"{entry['queue']}:{entry['item_id']}"
            where.setdefault(key, set()).add(pack_id)
    out = {pack_id: set() for pack_id in packs}
    for holders in where.values():
        for pack_id in holders:
            out[pack_id] |= holders - {pack_id}
    return {pack_id: sorted(others) for pack_id, others in out.items()}


def answer_state(log, packs):
    """What the import log says about each item and pack.

    Args:
        log (list[dict]): Import log rows.
        packs (dict[str, list[dict]]): Frozen packs.

    Returns:
        tuple[dict, dict, set]: key -> number of counted answers (or None once agreed,
            disputed or arbitrated), key -> names that answered it, and pack ids with an answer back.
    """
    counted, names, back = {}, {}, set()
    for row in log:
        key = f"{row['queue']}:{row['item_id']}"
        back.add(row["pack_id"])
        names.setdefault(key, set()).add(row["reviewer"])
        if row["status"] in ("agreed", "disputed", "arbitrated"):
            counted[key] = None
        elif row["status"] == "waiting" and counted.get(key, 0) is not None:
            counted[key] = counted.get(key, 0) + 1
    return counted, names, back


def refill_keys(items, packs, log, copies):
    """Items that still lack answers from different people although none of their packs is open.

    Args:
        items (dict[str, dict]): Every item to judge.
        packs (dict[str, list[dict]]): Frozen packs.
        log (list[dict]): Import log rows.
        copies (int): Judgments per item.

    Returns:
        tuple[dict[str, int], dict[str, set]]: key -> answers still needed, key -> names that answered it.
    """
    counted, names, back = answer_state(log, packs)
    holders = {}
    for pack_id, rows in packs.items():
        for row in rows:
            holders.setdefault(f"{row['queue']}:{row['item_id']}", set()).add(pack_id)
    need = {}
    for key in items:
        if counted.get(key, 0) is None:
            continue
        if holders.get(key, set()) - back:                  # a pack holding it is still out
            continue
        missing = copies - counted.get(key, 0)
        if missing > 0:
            need[key] = missing
    return need, names


def label_lines(path):
    """The region labels of an Audacity label file, with their line number.

    Args:
        path (Path): Label file (start, end, text per line; "\\" lines are frequency ranges).

    Returns:
        list[tuple[int, float, float, str]]: (line index, start, end, label text).
    """
    out = []
    for k, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        parts = line.split("\t")
        if line.startswith("\\") or len(parts) < 3:
            continue
        try:
            start, end = float(parts[0].replace(",", ".")), float(parts[1].replace(",", "."))
        except ValueError:
            continue
        out.append((k, start, end, parts[2].strip()))
    return out


def survey_item(source, name, item_id, row, previous, whole):
    """One survey item to pack.

    Args:
        source (str): "audit" or "recheck".
        name (str): Queue name.
        item_id (str): Item id in the queue.
        row (dict): Queue row.
        previous (str): Your last verdict ("" if none).
        whole (bool): True for an audit snippet (packed whole), False to cut around the span.

    Returns:
        dict: Item (source, item_id, queue, previous, linked, audio, start, end, whole, snippet_s).
    """
    return {"source": source, "item_id": item_id, "queue": name, "previous": previous, "linked": "",
            "audio": row["clip_path"], "start": float(row["start_s"]), "end": float(row["end_s"]),
            "whole": whole, "snippet_s": float(row.get("snippet_s") or 0)}


def round_letters(cfg, gen):
    """Series letters of a generation's round of packs.

    Args:
        cfg (dict): The whole project config (review_packs.rounds, copies).
        gen (int): Audited generation.

    Returns:
        str: One letter per series, e.g. "CD".

    Raises:
        SystemExit: If the generation has no letter, or rounds share one.
    """
    copies = int(cfg["review_packs"].get("copies", 2))
    rounds = {int(k): "".join(chr(ord(first) + i) for i in range(copies))
              for k, first in (cfg["review_packs"].get("rounds") or {}).items()}
    if gen not in rounds:
        raise SystemExit(f"review_packs.rounds gives no series letter for gen {gen}: add one that no pack uses")
    used = "".join(rounds.values())
    if len(set(used)) < len(used):
        raise SystemExit(f"review_packs.rounds: two rounds share a letter ({rounds}, {copies} series each)")
    return rounds[gen]


def settled_by_two(time_text):
    """True if a verdict was made by two people's answers (a pack), directly or through copies.

    Args:
        time_text (str): Time column of a judgment row ("copied:<queue>@pack:R01+R02@<time>").

    Returns:
        bool: False for a verdict given by one person.
    """
    while time_text.startswith(COPIED):
        time_text = time_text.split("@", 1)[-1]
    return time_text.split(":", 1)[0] in SETTLED_BY


def audit_items(cfg, queues, skip_settled=False):
    """Every event of the current generation's audit queues, judged or not.

    Args:
        cfg (dict): The whole project config.
        queues (dict): review_queues() output.
        skip_settled (bool): Leave out the events two people judged already (later rounds).

    Returns:
        dict[str, dict]: key ("<queue>:<item_id>") -> item.
    """
    items = {}
    for name, queue in queues.items():
        if audit_name(cfg, name):
            for item_id, row in queue["rows"].items():
                last = queue["last"].get(item_id)
                if skip_settled and last and settled_by_two(last["time"]):
                    continue
                items[f"{name}:{item_id}"] = survey_item("audit", name, item_id, row, last["verdict"] if last else "", True)
    return items


def link_copies(queues, items):
    """Link each packed item whose verdict was copied from an earlier queue to that source event.

    Args:
        queues (dict): review_queues() output.
        items (dict): Packed items (their "linked" field is filled in, ";"-separated keys).

    Returns:
        tuple[set[str], int]: Keys of the linked source events, and copied verdicts whose source
            was not found (judged on their own).
    """
    index = {}
    for name, queue in queues.items():
        for item_id, row in queue["rows"].items():
            index.setdefault((name, row["clip_id"], row["predicted"]), []).append((item_id, row))
    sources, lost = set(), 0
    for item in items.values():
        last = queues.get(item["queue"], {}).get("last", {}).get(item["item_id"])
        if not last or not last["time"].startswith(COPIED):
            continue
        source = last["time"][len(COPIED):].split("@", 1)[0]
        row = queues[item["queue"]]["rows"][item["item_id"]]
        here = float(row.get("offset_s") or 0) + float(row["start_s"])
        best = None
        for item_id, src in index.get((source, row["clip_id"], row["predicted"]), []):
            gap = abs(float(src.get("offset_s") or 0) + float(src["start_s"]) - here)
            if gap <= REUSE_S and (best is None or gap < best[0]):
                best = (gap, f"{source}:{item_id}")
        if best:
            item["linked"] = ";".join(filter(None, [item["linked"], best[1]]))
            sources.add(best[1])
        else:
            lost += 1
    return sources, lost


def recheck_items(cfg, queues, classes, skip):
    """Survey items you labelled with one of `classes`, outside the current generation's audit.

    Args:
        cfg (dict): The whole project config.
        queues (dict): review_queues() output.
        classes (list[str]): Labels to re-check (review_packs.recheck).
        skip (set[str]): Keys already packed or linked to a packed item.

    Returns:
        dict[str, dict]: key -> item.
    """
    items = {}
    for name, queue in queues.items():
        if name == "test" or audit_name(cfg, name):          # blind test set: never re-labelled here
            continue
        for item_id, last in queue["last"].items():
            row, key = queue["rows"].get(item_id), f"{name}:{item_id}"
            if row is not None and last["verdict"] in classes and key not in skip:
                items[key] = survey_item("recheck", name, item_id, row, last["verdict"], False)
    return items


def xc_items(cfg, classes):
    """Xeno-canto annotations with one of `classes`.

    Args:
        cfg (dict): The whole project config (xc.labels_dir, xc.audio_dir).
        classes (list[str]): Labels to re-check.

    Returns:
        tuple[dict, list[str]]: key ("xc:<stem>:<line>") -> item, and label files without audio.
    """
    audio = {}
    for path in Path(cfg["xc"]["audio_dir"]).iterdir():
        if path.suffix.lower() in (".mp3", ".wav", ".flac", ".ogg"):
            audio[path.stem] = path
    items, missing = {}, []
    for label_path in sorted(Path(cfg["xc"]["labels_dir"]).glob("*.txt")):
        wanted = [line for line in label_lines(label_path) if line[3] in classes and line[2] > line[1]]
        if not wanted:
            continue
        if label_path.stem not in audio:
            missing.append(label_path.name)
            continue
        for k, start, end, text in wanted:
            key = f"xc:{label_path.stem}:{k}"
            items[key] = {"source": "xc", "item_id": key, "queue": "xc", "previous": text, "linked": "",
                          "audio": str(audio[label_path.stem]), "start": start, "end": end, "whole": False}
    return items, missing


def pack_row(pack_id, reviewer, pack_item, item, context_s):
    """The frozen row of one pack item: where its audio is cut and where the span to judge lies.

    Args:
        pack_id (str): Pack id.
        reviewer (str): Reviewer name.
        pack_item (str): Item number shown in the page (01-001).
        item (dict): Item from audit_items / recheck_items / xc_items.
        context_s (float): Seconds of context on each side (review.context_s).

    Returns:
        dict: Row keyed by PACK_HEADER.
    """
    if item["whole"]:                                    # an audit snippet: the whole file
        cut_start, cut_len, s0, s1 = 0.0, "", item["start"], item["end"]
    else:
        cut_start = max(0.0, item["start"] - context_s)
        cut_len = round(item["end"] - cut_start + context_s, 3)
        s0, s1 = item["start"] - cut_start, item["end"] - cut_start
    return {"pack_id": pack_id, "reviewer": reviewer, "pack_item": pack_item, "source": item["source"],
            "item_id": item["item_id"], "queue": item["queue"], "previous": item["previous"], "linked": item["linked"],
            "audio": item["audio"], "cut_start": round(cut_start, 3), "cut_len": cut_len, "start_s": round(s0, 3), "end_s": round(s1, 3)}


def cut_audio(src, start_s, length_s, rate):
    """Cut a stretch of an audio file, mix it to mono, resample and peak-normalise it.

    Args:
        src (str | Path): Audio file.
        start_s (float): Start in the file (s).
        length_s (float | None): Length (s); None = to the end.
        rate (int): Output sample rate.

    Returns:
        numpy.ndarray: float32 samples at `rate`, peak 0.89.
    """
    info = sf.info(str(src))
    frames = -1 if length_s is None else int(length_s * info.samplerate)
    audio, src_rate = sf.read(str(src), start=int(start_s * info.samplerate), frames=frames, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    divisor = gcd(rate, src_rate)
    audio = resample_poly(audio, rate // divisor, src_rate // divisor).astype("float32")
    return audio / max(1e-9, float(np.abs(audio).max())) * 0.89


def encode(src, start_s, length_s, rate, mp3):
    """Cut, resample, peak-normalise and save one clip as MP3 (kept: later runs reuse it).

    Args:
        src (str | Path): Audio file.
        start_s (float): Start in the file (s).
        length_s (float | None): Length (s); None = to the end.
        rate (int): Output sample rate.
        mp3 (Path): Output file.

    Returns:
        bytes: The MP3 file.
    """
    if not mp3.exists():
        audio = cut_audio(src, start_s, length_s, rate)
        mp3.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(mp3), audio, rate, format="MP3", subtype="MPEG_LAYER_III", compression_level=0.5)
    return mp3.read_bytes()


def clip_of(row, rate, audio_dir):
    """The MP3 of one frozen pack row, from the cache when it exists.

    Args:
        row (dict): Frozen pack row.
        rate (int): MP3 sample rate.
        audio_dir (Path): MP3 cache.

    Returns:
        bytes: The MP3 file.
    """
    key = hashlib.sha1(f"{row['audio']}|{row['cut_start']}|{row['cut_len']}|{rate}".encode()).hexdigest()[:20]
    length = float(row["cut_len"]) if row["cut_len"] not in ("", None) else None
    return encode(row["audio"], float(row["cut_start"]), length, rate, audio_dir / f"{key}.mp3")


def reference_rows(cfg, queues, classes, recheck, packed):
    """The judged events used as reference examples, never items of the packs.

    Args:
        cfg (dict): The whole project config (review_packs.references: kind -> item_id).
        queues (dict): review_queues() output.
        classes (list[str]): Model classes.
        recheck (list[str]): Classes being re-checked: no automatic example for them.
        packed (set[str]): Keys of the packed items and of the events linked to them.

    Returns:
        list[tuple[str, dict]]: (kind, queue row), kinds in classes + Noise + WaterRail order.
            Automatic choice (kinds not given): the best-scoring audit event of an earlier
            generation judged correct, and for Noise the best-scoring Drumming judged as another sound.

    Raises:
        SystemExit: If a given reference is in no queue or is a packed item.
    """
    given = cfg["review_packs"].get("references") or {}
    keys_by_id = {item_id: f"{name}:{item_id}" for name, queue in queues.items() for item_id in queue["rows"]}
    rows_by_id = {item_id: row for queue in queues.values() for item_id, row in queue["rows"].items()}
    best = {}
    for kind, item_id in given.items():
        if item_id not in rows_by_id:
            raise SystemExit(f"review_packs.references: {kind} item {item_id} is in no review queue")
        if keys_by_id[item_id] in packed:
            raise SystemExit(f"review_packs.references: {kind} item {item_id} is in the packs (it would give its answer away)")
        best[kind] = rows_by_id[item_id]
    for name, queue in queues.items():
        if not name.startswith("audit") or audit_name(cfg, name):
            continue
        for item_id, last in queue["last"].items():
            row, verdict = queue["rows"].get(item_id), last["verdict"]
            if row is None or f"{name}:{item_id}" in packed or not Path(row["clip_path"]).exists():
                continue
            kind = verdict if verdict == row["predicted"] and verdict in classes else "Noise" if verdict == "Noise" and row["predicted"] == "Drumming" else None
            if kind is None or kind in given or kind in recheck:
                continue
            if kind not in best or float(row["max_conf"]) > float(best[kind]["max_conf"]):
                best[kind] = row
    return [(kind, best[kind]) for kind in classes + ["Noise", "WaterRail"] if kind in best]


def page_data(pack_id, reviewer, rows, refs, rate, audio_dir, mode="review", avoid=(), not_for=()):
    """The JSON embedded in a pack page.

    Args:
        pack_id (str): Pack id.
        reviewer (str): Reviewer (or arbiter) name.
        rows (list[dict]): Frozen pack rows.
        refs (list[tuple[str, dict]]): Reference examples (kind, queue row).
        rate (int): MP3 sample rate.
        audio_dir (Path): MP3 cache.
        mode (str): "review" (blind) or "arbitration" (shows the reviewers' answers).
        avoid (Sequence[str]): Packs sharing items with this one (shown as a warning).
        not_for (Sequence[str]): Names who must not take this (refill) pack.

    Returns:
        dict: id, reviewer, rate, built, mode, avoid, notFor, items [{n, s0, s1, audio (+ given [[name, answer], ...])}], refs.
    """
    def b64(data):
        return base64.b64encode(data).decode("ascii")

    page_items = []
    for row in rows:
        item = {"n": row["pack_item"], "s0": float(row["start_s"]), "s1": float(row["end_s"]), "audio": b64(clip_of(row, rate, audio_dir))}
        if mode == "arbitration":
            item["given"] = [[row[f"reviewer_{k}"], row[f"answer_{k}"]] for k in "abc" if row.get(f"answer_{k}")]
        page_items.append(item)
    page_refs = []
    for kind, row in refs:
        first = max(0.0, float(row["start_s"]) - 1.0)
        audio = encode(row["clip_path"], first, REF_S, rate, audio_dir / f"ref_{row['item_id']}.mp3")
        page_refs.append({"kind": kind, "s0": round(float(row["start_s"]) - first, 2),
                          "s1": round(min(REF_S, float(row["end_s"]) - first), 2), "audio": b64(audio)})
    return {"id": pack_id, "reviewer": reviewer, "rate": rate, "built": datetime.now().strftime("%Y-%m-%d"), "mode": mode,
            "avoid": list(avoid), "notFor": sorted(not_for), "items": page_items, "refs": page_refs}


def write_page(template, out_dir, pack_id, data):
    """Write one pack page.

    Args:
        template (str): review_pack.html.
        out_dir (Path): review_packs.out.
        pack_id (str): Pack id (file name).
        data (dict): page_data() output.

    Returns:
        Path: The page.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    page = out_dir / f"{pack_id}.html"
    page.write_text(template.replace("/*__PACK__*/", json.dumps(data, separators=(",", ":"), ensure_ascii=False)), encoding="utf-8")
    return page


def write_sheet(path, packs_info):
    """Write the sign-up spreadsheet: one row per pack, the packs to avoid, an alert formula.

    Names already typed in an earlier version of the file (Pris par, Terminé) are kept.

    Args:
        path (Path): The round's sheet in review_packs.out.
        packs_info (list[dict]): pack, n, minutes, avoid (pack ids), not_for (names), per pack.
    """
    from openpyxl import Workbook, load_workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    kept = {}
    if path.exists():
        old = load_workbook(path)["Lots"]
        for row in old.iter_rows(min_row=2, values_only=True):
            if row and row[0]:
                kept[row[0]] = (row[4] or "", row[5] or "")
    n_avoid = max([len(info["avoid"]) for info in packs_info] + [1])
    wb = Workbook()
    sheet = wb.active
    sheet.title = "Lots"
    header = ["Lot", "Extraits", "Durée (min)", "Ne pas faire aussi", "Pris par", "Terminé", "Alerte"]
    helpers = [f"évite {k + 1}" for k in range(n_avoid)] + ["noms exclus"]
    sheet.append(header + helpers)
    last = len(packs_info) + 1
    first_helper = len(header) + 1
    for r, info in enumerate(packs_info, start=2):
        taken, done = kept.get(info["pack"], ("", ""))
        avoid_cells = (info["avoid"] + [""] * n_avoid)[:n_avoid]
        excluded = "," + ",".join(name.strip().lower() for name in info["not_for"]) + "," if info["not_for"] else ""
        shown = ", ".join(info["avoid"]) if not info["not_for"] else "lot de complément, pas pour : " + ", ".join(info["not_for"])
        tests = []
        for k in range(n_avoid):
            col = sheet.cell(row=1, column=first_helper + k).column_letter
            tests.append(f'IF({col}{r}="","",IF(IFERROR(LOWER(TRIM(VLOOKUP({col}{r},$A$2:$E${last},5,0)))=LOWER(TRIM(E{r})),FALSE),{col}{r}&" ",""))')
        excl_col = sheet.cell(row=1, column=first_helper + n_avoid).column_letter
        tests.append(f'IF({excl_col}{r}="","",IF(ISNUMBER(FIND(","&LOWER(TRIM(E{r}))&",",{excl_col}{r})),"(déjà jugé par vous) ",""))')
        alert = f'=IF(TRIM(E{r})="","",IF(TRIM({"&".join(tests)})="","","⚠ aussi pris par vous : "&TRIM({"&".join(tests)})))'
        sheet.append([info["pack"], info["n"], info["minutes"], shown, taken, done, alert] + avoid_cells + [excluded])
    bold = Font(bold=True)
    for cell in sheet[1]:
        cell.font = bold
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for col, width in zip("ABCDEFG", (8, 9, 11, 30, 22, 10, 34), strict=True):
        sheet.column_dimensions[col].width = width
    for k in range(n_avoid + 1):
        sheet.column_dimensions[sheet.cell(row=1, column=first_helper + k).column_letter].hidden = True
    for row in sheet.iter_rows(min_row=2, min_col=2, max_col=3):
        for cell in row:
            cell.alignment = Alignment(horizontal="center")
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = f"A1:G{last}"
    choice = DataValidation(type="list", formula1='"Oui,Non"', allow_blank=True)
    sheet.add_data_validation(choice)
    choice.add(f"F2:F{last}")
    sheet.conditional_formatting.add(f"A2:G{last}", FormulaRule(formula=['$G2<>""'], fill=PatternFill("solid", start_color="F8C9C4", end_color="F8C9C4")))
    sheet.conditional_formatting.add(f"A2:G{last}", FormulaRule(formula=['$F2="Oui"'], fill=PatternFill("solid", start_color="CDEBC8", end_color="CDEBC8")))
    guide = wb.create_sheet("Mode d'emploi")
    lines = [
        "Bécassine des marais : écoute à l'aveugle en équipe",
        "",
        "1. Choisissez un lot libre (colonne « Pris par » vide) et écrivez-y votre nom AVANT de commencer.",
        "2. Écrivez toujours le même nom, ici et dans la page du lot.",
        "3. Chaque extrait est dans deux lots, pour être jugé par deux personnes différentes. Si vous faites plusieurs lots,",
        "   ne prenez jamais un lot listé dans « Ne pas faire aussi » d'un lot que vous avez fait ou pris.",
        "   La colonne « Alerte » le signale (ligne rouge).",
        "4. Ouvrez le fichier HTML du lot (double-clic, sans connexion), jugez, puis « Exporter mes verdicts ».",
        "5. Envoyez le fichier CSV exporté et mettez « Terminé » à Oui (ligne verte).",
        "",
        "Les lots de complément sont à faire par quelqu'un d'autre que les personnes indiquées.",
    ]
    for line in lines:
        guide.append([line])
    guide["A1"].font = bold
    guide.column_dimensions["A"].width = 110
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def pending_disputes(log, arb_packs):
    """Items whose two answers differ, not arbitrated and not in an arbitration pack yet.

    Args:
        log (list[dict]): Import log rows.
        arb_packs (dict): Frozen arbitration packs.

    Returns:
        list[tuple[str, list[dict]]]: (key, the item's last two pack answers) per pending dispute.
    """
    status, answers = {}, {}
    for row in log:
        key = f"{row['queue']}:{row['item_id']}"
        if row["status"] not in SIDE_STATUSES:
            status[key] = row["status"]
        if row["status"] in ANSWER_STATUSES:
            answers.setdefault(key, []).append(row)
    in_arb = {f"{row['queue']}:{row['item_id']}" for rows in arb_packs.values() for row in rows}
    return [(key, answers[key][-2:]) for key, st in status.items() if st == "disputed" and key not in in_arb]


def disagreements(log, arb_packs, queues):
    """Arbitrated items on which a later listener disagrees with the arbiter's first decision.

    Answers are compared as stored (water rail = other sound).

    Args:
        log (list[dict]): Import log rows.
        arb_packs (dict): Frozen arbitration packs.
        queues (dict): review_queues() output (for the train / heldout split of an item).

    Returns:
        list[dict]: One row per item and later listener, keyed by DISAGREE_HEADER, in log order.
            second_look is the item's number in a second-look page, NOT_SENT for a heldout
            site, or "" while it waits; second_decision is filled once that page is imported.
    """
    answers, decisions, extras = {}, {}, []
    for row in log:
        key = f"{row['queue']}:{row['item_id']}"
        if row["status"] in ANSWER_STATUSES:
            answers.setdefault(key, []).append(row)
        elif row["status"] == "arbitrated":
            decisions.setdefault(key, []).append(row)
        elif row["status"] == "extra":
            extras.append((key, row))
    pages = {f"{row['queue']}:{row['item_id']}": row["pack_item"]
             for rows in arb_packs.values() for row in rows if row.get("answer_c")}
    out = []
    for key, extra in extras:
        if key not in decisions or len(answers.get(key, [])) < 2:
            continue
        first, second = answers[key][:2]
        decision = decisions[key][0]
        third = stored_of(extra["verdict"])
        if third == stored_of(decision["verdict"]):
            continue
        split = "xc" if extra["queue"] == "xc" else queues[extra["queue"]]["rows"][extra["item_id"]]["split"]
        later = decisions[key][1] if len(decisions[key]) > 1 else {"verdict": "", "time": ""}
        out.append({"queue": extra["queue"], "item_id": extra["item_id"], "source": extra["source"], "split": split,
                    "answer_a": first["verdict"], "reviewer_a": first["reviewer"], "answer_b": second["verdict"],
                    "reviewer_b": second["reviewer"], "arbiter": decision["reviewer"], "decision": decision["verdict"],
                    "answer_c": extra["verdict"], "reviewer_c": extra["reviewer"],
                    "case": "2 of 3 against the arbiter" if third in (stored_of(first["verdict"]), stored_of(second["verdict"]))
                    else "three different answers",
                    "second_look": NOT_SENT if split not in ("train", "xc") else pages.get(key, ""),
                    "second_decision": later["verdict"], "second_time": later["time"]})
    return out


def arbiter_of(reviewers, given):
    """The arbiter's code and name, from a name or a code.

    Args:
        reviewers (dict): read_reviewers() table, updated in place for a new name.
        given (str): --arbiter.

    Returns:
        tuple[str, str]: (code, name).

    Raises:
        SystemExit: If it looks like a code that is not in the table.
    """
    if re.fullmatch(r"R\d+", given.strip()) and given.strip() not in {row["code"] for row in reviewers.values()}:
        raise SystemExit(f"--arbiter {given}: no such code in {REVIEWERS_NAME} ({len(reviewers)} reviewers)")
    n_known = len(reviewers)
    code = reviewer_code(reviewers, given)
    if len(reviewers) > n_known:
        print(f"note: new name, code {code}: check it is not another spelling of a known reviewer")
    return code, reviewer_name(reviewers, code)


def write_arbitration(reviewers, arbiter, items, frozen, arb_packs, packs_dir, out_dir, rate):
    """Freeze one arbitration pack and write its page.

    Args:
        reviewers (dict): read_reviewers() table.
        arbiter (tuple[str, str]): arbiter_of() output.
        items (list[tuple[str, dict]]): (item key, its answers: answer_a, reviewer_a (code), ...).
        frozen (dict[str, dict]): Item key -> frozen pack row.
        arb_packs (dict): Frozen arbitration packs (for the next number).
        packs_dir (Path): review_packs.dir.
        out_dir (Path): review_packs.out.
        rate (int): MP3 sample rate.
    """
    code, name = arbiter                                              # files hold codes, the page names
    arb_dir = packs_dir / "arbitration"
    number = max((int(pack_id[3:].split("_", 1)[0]) for pack_id in arb_packs), default=0) + 1
    pack_id = f"arb{number:02d}_{code.lower()}"
    rows = [{**{h: frozen[key][h] for h in PACK_HEADER}, "answer_c": "", "reviewer_c": "", **given, "pack_id": pack_id,
             "reviewer": code, "pack_item": f"ARB{number:02d}-{k:03d}"} for k, (key, given) in enumerate(items, start=1)]
    write_reviewers(packs_dir, reviewers)
    arb_dir.mkdir(parents=True, exist_ok=True)
    write_dicts(arb_dir / f"{pack_id}.csv", ARB_HEADER, rows)
    shown = [{**row, **{who: reviewer_name(reviewers, row[who]) for who in ("reviewer_a", "reviewer_b", "reviewer_c")}}
             for row in rows]
    data = page_data(pack_id, name, shown, [], rate, out_dir / "audio", mode="arbitration")
    page = write_page(TEMPLATE.read_text(encoding="utf-8"), out_dir, pack_id, data)
    print(f"wrote {page} ({len(rows)} items, {page.stat().st_size / 1e6:.1f} MB) for {name}; frozen in {arb_dir}")


def run_second_look(cfg, args, packs_dir, out_dir, rate):
    """Freeze and write one page with the arbiter's decisions that a later listener contests.

    Args:
        cfg (dict): The whole project config.
        args (argparse.Namespace): CLI options (arbiter, dry_run).
        packs_dir (Path): review_packs.dir.
        out_dir (Path): review_packs.out.
        rate (int): MP3 sample rate.

    Raises:
        SystemExit: If no arbiter is given.
    """
    if not args.arbiter:
        raise SystemExit("--second-look needs --arbiter NAME or CODE (who decides again)")
    log, queues, arb_packs = read_log(packs_dir), review_queues(cfg), read_packs(packs_dir / "arbitration")
    rows = disagreements(log, arb_packs, queues)
    waiting = {}
    for row in rows:
        if not row["second_look"]:
            waiting.setdefault(f"{row['queue']}:{row['item_id']}", row)
    print(f"decisions contested by a later listener: {len(rows)} ("
          + ", ".join(f"{split} {n}" for split, n in sorted(Counter(row["split"] for row in rows).items())) + f"); "
          f"{sum(row['second_look'] == NOT_SENT for row in rows)} on test sites (never judged again), "
          f"{len(waiting)} for a second look ("
          + ", ".join(f"{case} {n}" for case, n in sorted(Counter(row["case"] for row in waiting.values()).items())) + ")")
    if not waiting or args.dry_run:
        print("nothing written" + (" (--dry-run)" if args.dry_run else ""))
        return
    reviewers = read_reviewers(packs_dir)
    columns = ("answer_a", "reviewer_a", "answer_b", "reviewer_b", "answer_c", "reviewer_c")
    items = [(key, {column: row[column] for column in columns}) for key, row in waiting.items()]
    frozen, _ = frozen_items(read_packs(packs_dir))
    write_arbitration(reviewers, arbiter_of(reviewers, args.arbiter), items, frozen, arb_packs, packs_dir, out_dir, rate)
    write_dicts(packs_dir / DISAGREE_NAME, DISAGREE_HEADER,                   # now with the page number of each item
                disagreements(log, read_packs(packs_dir / "arbitration"), queues))


def run_arbitration(cfg, args, packs_dir, out_dir, rate):
    """Freeze and write one arbitration page with the pending disputes.

    Args:
        cfg (dict): The whole project config.
        args (argparse.Namespace): CLI options (arbiter, dry_run).
        packs_dir (Path): review_packs.dir.
        out_dir (Path): review_packs.out.
        rate (int): MP3 sample rate.
    """
    if not args.arbiter:
        raise SystemExit("--arbitration needs --arbiter NAME (who settles the disputes)")
    arb_packs = read_packs(packs_dir / "arbitration")
    disputes = pending_disputes(read_log(packs_dir), arb_packs)
    frozen = {f"{row['queue']}:{row['item_id']}": row for rows in read_packs(packs_dir).values() for row in rows}
    pairs = Counter(" / ".join(sorted(row["verdict"] for row in answers)) for _, answers in disputes)
    print(f"disagreements waiting for arbitration: {len(disputes)} ({', '.join(f'{pair} {n}' for pair, n in pairs.most_common())}); "
          f"{sum(len(rows) for rows in arb_packs.values())} already in {len(arb_packs)} arbitration pages")
    if not disputes or args.dry_run:
        print("nothing written" + (" (--dry-run)" if args.dry_run else ""))
        return
    reviewers = read_reviewers(packs_dir)
    items = [(key, {"answer_a": first["verdict"], "reviewer_a": reviewer_code(reviewers, first["reviewer"]),
                    "answer_b": second["verdict"], "reviewer_b": reviewer_code(reviewers, second["reviewer"])})
             for key, (first, second) in disputes]
    write_arbitration(reviewers, arbiter_of(reviewers, args.arbiter), items, frozen, arb_packs, packs_dir, out_dir, rate)


def frozen_items(packs):
    """The items of the frozen packs, as their first frozen row (the set never changes after the cut).

    Args:
        packs (dict[str, list[dict]]): Frozen packs.

    Returns:
        tuple[dict[str, dict], set[str]]: key -> frozen row, and keys of the events linked to them.
    """
    rows, linked = {}, set()
    for pack_rows in packs.values():
        for row in pack_rows:
            rows.setdefault(f"{row['queue']}:{row['item_id']}", row)
            linked.update(filter(None, (row.get("linked") or "").split(";")))
    return rows, linked


def main():
    """CLI entry point: freeze the series (or a refill), write the pages and the sign-up sheet."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--refill", action="store_true",
                        help="new packs with the items still missing answers from different people (at the end)")
    parser.add_argument("--arbitration", action="store_true", help="one page with the disagreements, for --arbiter")
    parser.add_argument("--second-look", action="store_true",
                        help="with --arbitration: the arbiter's decisions that a later listener contests (train sites and XC)")
    parser.add_argument("--arbiter", default="", help="who settles the disagreements: name, or code of reviewers.csv (with --arbitration)")
    parser.add_argument("--dry-run", action="store_true", help="show the packs and sizes, write nothing")
    parser.add_argument("--force", action="store_true", help="re-cut the packs (only while no answer came back), rewrite every page")
    args = parser.parse_args()
    cfg = load(args.config)
    packs_cfg = cfg["review_packs"]
    packs_dir, out_dir = Path(packs_cfg["dir"]), Path(packs_cfg["out"])
    rate, per_pack, context_s = int(packs_cfg["rate"]), int(packs_cfg["per_pack"]), float(cfg["review"]["context_s"])
    copies = int(packs_cfg.get("copies", 2))
    if args.second_look and not args.arbitration:
        raise SystemExit("--second-look goes with --arbitration")
    if args.arbitration:
        (run_second_look if args.second_look else run_arbitration)(cfg, args, packs_dir, out_dir, rate)
        return

    queues = review_queues(cfg)
    recheck = list(packs_cfg.get("recheck") or [])
    packs, log = read_packs(packs_dir), read_log(packs_dir)
    reviewers = read_reviewers(packs_dir)                     # the log holds codes; pages and sheet show names
    gen = cfg["drive_detection"]["gen"]
    letters = round_letters(cfg, gen)                         # this generation's series; earlier rounds are never touched
    mine = {pack_id for pack_id in packs if pack_id[0] in letters}
    if args.force and mine:
        answered = {row["pack_id"] for row in log} & mine
        if answered:
            raise SystemExit(f"--force: {len(answered)} packs already have answers back; "
                             "the packs can't be cut again any more (use --refill for what is missing)")
        print(f"--force: the {len(mine)} frozen packs of gen {gen} are dropped and cut again")
        packs = {pack_id: rows for pack_id, rows in packs.items() if pack_id not in mine}
    dropped, earlier = mine if args.force else set(), bool(packs)

    new_rows, not_for = {}, {}
    if not mine or args.force:                             # the round's first cut: the item set is decided here, once
        if args.refill:
            raise SystemExit(f"--refill: the packs of gen {gen} are not cut yet (run without --refill first)")
        items = audit_items(cfg, queues, skip_settled=earlier)
        if not items:
            raise SystemExit(f"no event to judge in the audit queues of gen {gen}")
        n_settled = len(audit_items(cfg, queues)) - len(items)
        if n_settled:
            print(f"{n_settled} audit events of gen {gen} left out: two people judged the same sound in an earlier round")
        recheck = [] if earlier else recheck               # old labels were checked again once, in the first round
        sources, lost = link_copies(queues, items)
        survey = recheck_items(cfg, queues, recheck, set(items) | sources) if recheck else {}
        xc, xc_missing = xc_items(cfg, recheck) if recheck and packs_cfg.get("recheck_xc") else ({}, [])
        n_judged = sum(1 for item in items.values() if item["previous"])
        items.update(survey)
        items.update(xc)
        print(f"items: {sum(1 for i in items.values() if i['source'] == 'audit')} audit events of gen {gen} "
              f"({n_judged} judged by you, {len(sources)} linked to the earlier event their verdict was copied from"
              + (f", {lost} copied verdicts without a source found" if lost else "") + f"), "
              f"{len(survey)} other survey items labelled {'/'.join(recheck) or '-'}, {len(xc)} XC annotations: {len(items)} in all, "
              f"{len(items) * copies} judgments with {copies} per item")
        if xc_missing:
            print(f"warning: {len(xc_missing)} label files with {'/'.join(recheck)} have no XC audio, skipped: {', '.join(xc_missing[:5])}")
        seed = f"{cfg['review']['seed']}-series" + (f"-gen{gen}" if earlier else "")
        for pack_id, keys in build_series(list(items), copies, per_pack, seed, first_letter=letters[0]).items():
            new_rows[pack_id] = [pack_row(pack_id, "", f"{pack_id}-{k:03d}", items[key], context_s) for k, key in enumerate(keys, start=1)]
        packed = set(items) | sources
    else:
        rows_of, linked = frozen_items(packs)
        packed = set(rows_of) | linked
        print(f"frozen: {len(rows_of)} items in {len(packs)} packs ({sum(len(rows) for rows in packs.values())} judgments); "
              f"{len({row['pack_id'] for row in log})} packs have answers back")
        if args.refill:
            need, names = refill_keys(rows_of, packs, log, copies)
            names = {key: {reviewer_name(reviewers, code) for code in codes} for key, codes in names.items()}
            letter = chr(max(map(ord, [pack_id[0] for pack_id in packs] + list(letters))) + 1)
            for pack_id, keys in build_series(list(need), 1, per_pack, f"{cfg['review']['seed']}-refill-{letter}", first_letter=letter).items():
                new_rows[pack_id] = [{**rows_of[key], "pack_id": pack_id, "pack_item": f"{pack_id}-{k:03d}"} for k, key in enumerate(keys, start=1)]
                not_for[pack_id] = unique_names(name for key in keys for name in names.get(key, ()))
            twice = sum(1 for n in need.values() if n > 1)
            print(f"--refill: {len(need)} items still miss answers from different people with all their packs back"
                  + (f" ({twice} miss both: run --refill again once this round is back)" if twice else ""))
            if not need:
                print("nothing to refill")
    all_packs = {**packs, **new_rows}
    conflicts = conflicts_of(all_packs)
    snippet_s = {f"{name}:{item_id}": float(row.get("snippet_s") or 0) for name, queue in queues.items() for item_id, row in queue["rows"].items()}

    def seconds_of(rows):
        return sum(float(row["cut_len"]) if row["cut_len"] != "" else snippet_s.get(f"{row['queue']}:{row['item_id']}", 0) for row in rows)

    for pack_id, rows in new_rows.items():
        seconds = seconds_of(rows)
        extra = (f"; not for {', '.join(not_for[pack_id]) or '-'}" if pack_id in not_for else
                 f"; shares items with {', '.join(conflicts[pack_id]) or '-'}")
        print(f"new pack {pack_id}: {len(rows)} items ({dict(Counter(row['source'] for row in rows))}), "
              f"{seconds / 60:.0f} min of audio, ~{seconds * BYTES_PER_S * 4 / 3 / 1e6:.0f} MB page{extra}")
    if new_rows:
        series = Counter(pack_id[0] for pack_id in new_rows)
        print(f"{len(new_rows)} new packs ({', '.join(f'{letter}: {n}' for letter, n in sorted(series.items()))}), "
              f"{sum(len(rows) for rows in new_rows.values())} judgments")
    missing = [row["audio"] for rows in new_rows.values() for row in rows if not Path(row["audio"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} audio files missing (audit_events.py cut first?), e.g. {missing[0]}")
    if cfg["review_packs"].get("show_references", True):
        refs = reference_rows(cfg, queues, cfg["classes"], recheck, packed)
        print("reference examples: " + (", ".join(f"{kind} ({row['item_id']})" for kind, row in refs) or "none")
              + (f"; none automatic for {'/'.join(recheck)}: set review_packs.references" if recheck else ""))
    else:
        refs = []
        print("reference examples: hidden (review_packs.show_references: false)")
    if args.dry_run:
        print("nothing written (--dry-run)")
        return

    for pack_id in dropped:
        (packs_dir / f"{pack_id}.csv").unlink(missing_ok=True)
        (out_dir / f"{pack_id}.html").unlink(missing_ok=True)
    for pack_id, rows in new_rows.items():
        packs_dir.mkdir(parents=True, exist_ok=True)
        write_dicts(packs_dir / f"{pack_id}.csv", PACK_HEADER, rows)
    _, names, _ = answer_state(log, all_packs)
    names = {key: {reviewer_name(reviewers, code) for code in codes} for key, codes in names.items()}   # pages, sheet: local
    round_keys = {f"{row['queue']}:{row['item_id']}" for pack_id, rows in all_packs.items() if pack_id[0] in letters for row in rows}
    round_packs = {pack_id: rows for pack_id, rows in all_packs.items()      # the two series and their refills
                   if f"{rows[0]['queue']}:{rows[0]['item_id']}" in round_keys}
    refill_names = {pack_id: unique_names(name for row in rows for name in names.get(f"{row['queue']}:{row['item_id']}", ()))
                    for pack_id, rows in round_packs.items() if pack_id[0] not in letters}
    refill_names.update(not_for)
    template = TEMPLATE.read_text(encoding="utf-8")
    written = 0
    for pack_id, rows in sorted(round_packs.items()):
        if (out_dir / f"{pack_id}.html").exists() and pack_id not in new_rows:
            continue
        is_refill = pack_id in refill_names
        data = page_data(pack_id, "", rows, refs, rate, out_dir / "audio", avoid=[] if is_refill else conflicts[pack_id],
                         not_for=refill_names.get(pack_id, []))
        page = write_page(template, out_dir, pack_id, data)
        written += 1
        print(f"wrote {page} ({len(rows)} items, {page.stat().st_size / 1e6:.1f} MB)")
    first_round = all(pack_id in round_packs or pack_id[0] > max(letters) for pack_id in all_packs)
    sheet = out_dir / (SHEET_NAME if first_round else f"suivi_lots_gen{gen}.xlsx")
    if new_rows or not sheet.exists():
        write_sheet(sheet, [{"pack": pack_id, "n": len(rows), "minutes": round(seconds_of(rows) / 60),
                             "avoid": [] if pack_id in refill_names else conflicts[pack_id],
                             "not_for": refill_names.get(pack_id, [])} for pack_id, rows in sorted(round_packs.items())])
        print(f"wrote {sheet} (sign-up sheet: upload it with the pages)")
    print(f"{len(new_rows)} new packs frozen in {packs_dir}, {written} pages written in {out_dir}")


if __name__ == "__main__":
    main()
