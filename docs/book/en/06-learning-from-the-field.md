---
title: "Learning from the field"
chapter: 6
status: written
sources:
  - code/src/survey/review.py
  - code/src/survey/make_generation.py
---

The first model, v0 (also called gen 0), learned the three snipe sounds from Xeno-canto
recordings only. Those recordings are made by birders pointing a microphone at a bird. The
survey recorders hear something else: wind, cattle, horses, other birds, two hours every
evening. On the blind survey test set v0 raised **17.5 false alarms per hour** at a score of
0.5 (HISTORY.md). The way out is to tell the model where it was wrong, *in the field*, and
retrain it. Each round gives a new **generation**.

In this chapter you will:

- judge detections in the review queues, and learn which queue is for what,
- see how verdicts become 3 s training clips,
- build a generation, and rebuild an old one exactly with `--as-of`,
- learn the rules that keep heldout sites out of training.

## The review queues

A *queue* is a frozen list of items to judge. `review.py` builds it on first use, saves it
as `data/survey/review/<queue>_queue.csv`, and appends every verdict to
`<queue>_judgments.csv`.

| Queue | Sites | What you judge | Used for |
|---|---|---|---|
| `train` | train | v0's events, spread over score bins, plus background windows | training gen 1 and later |
| `train_gen<K>` | train | gen K's own events, skipping spans already judged | training gen K+1 |
| `test` | heldout | 3 s windows stratified by v0 score, **prediction hidden** | comparing every generation (chapter 7) |
| `audit_*`, `presence_*` | both | full-survey events (chapter 9) | precision; train rows also train |

::: note
Sites were split once, per drive, into 66 *train* and 22 *heldout* sites (chapter 5).
Everything that trains a model comes from train sites. Heldout sites only measure.
:::

## Judging

List the queue first, then judge a few items per session:

```bash | Building and judging the train queue (from code/)
python src/survey/review.py --queue train --list   # build or show it
python src/survey/review.py --queue train --n 30   # judge the next 30 items
```

The window shows the spectrogram with the item boxed and plays it on demand.

| Key | Verdict |
|---|---|
| `1` `2` `3` | Drumming, Song, Call |
| `0` or `n` | Noise (any other sound) |
| `y` or `Enter` | the prediction is right (train queues only) |
| `u` | Unsure: left out of training and evaluation |
| `Space` / `c` | play the item / play it with its context |
| `b` / `q` | back (to correct a verdict) / quit, everything is saved |

Every key press is saved at once, so you can stop anywhere. The last verdict of an item
wins: going back with `b` and pressing another key corrects it.

```python | Last verdict wins, and when it was given (review.py)
def load_judgments(path):
    return ({row["item_id"]: row["verdict"] for row in read_dicts(path)}  # ①
            if path.exists() else {})

def judged_at(time_text):
    return (time_text or "").rsplit("@", 1)[-1].strip()[:19]              # ②
```

① Rows are read in file order, so a later row for the same item replaces an earlier one.

② The `time` column is an ISO time when you judged the item yourself, and
`<origin>@<time>` when a tool wrote the verdict: `copied:audit_D4@...` (an earlier
generation's verdict reused), `pack:R01+R02@...` (the team's consensus, chapter 10),
`disputed:...@`, `arbitrated:...@`. `judged_at()` reads both forms.

::: warning
The `test` queue is **blind**: the window never shows the prediction, and a test item is
never re-judged once results are known. Judge the whole test queue; a half-judged
low-score stratum gives very wide intervals.
:::

## From verdicts to training clips

`make_generation.py` turns verdicts into 3 s windows on BirdNET's grid (0, 3, 6 s ...):

- an event judged as a class (or as Noise) gives its grid windows, at most
  `generations.max_windows_per_item` (3) of them: the ones the detecting model scored
  highest, so the gaps bridged when windows were merged are dropped;
- a background window judged Noise gives itself;
- Unsure gives nothing.

```python | Which 3 s windows a judged event gives (make_generation.py: windows_of)
offset = float(item.get("offset_s") or 0.0)                          # ①
start, end = float(item["start_s"]) + offset, float(item["end_s"]) + offset
window_indices = list(range(round(start / WIN),
                            max(round(start / WIN) + 1, round(end / WIN))))
if item["kind"] in EVENT_KINDS and len(window_indices) > max_n:      # ②
    scores = raw_scores(raw_dir, item["clip_id"], item["predicted"])
    window_indices = sorted(sorted(
        window_indices, key=lambda index: -scores.get(index, 0.0))[:max_n])
return [index * WIN for index in window_indices]                     # ③
```

① Audit items are snippets cut from a one-hour file; `offset_s` puts them back on the
file's grid, so a window here is the same window BirdNET scored.

② Long events keep their best-scored windows only.

③ Start times in seconds; the clips are cut from the queue's audio and written to
`generations/gen_K/survey_clips/<class>/`.

The XC clips (`outputs/clips/`) and the survey clips are then hard-linked into one
`train/` folder and BirdNET is trained with v0's hyperparameters and the seed
`generations.train_seed`.

| File | Holds | Written by | Read by |
|---|---|---|---|
| `gen_K/survey_clips/metadata.csv` | file, class, item_id, kind, predicted, clip_id, site, start_s | `make_generation.py` | tests (train sites only) |
| `gen_K/info.csv` | build time, queues used, `as_of`, counts per class | `make_generation.py` | the report, `--as-of` rebuilds |
| `gen_K/model.tflite` | the model | BirdNET | `evaluate.py`, `detect.py --gen K` |

## Rules that protect the test sets

```python | Heldout verdicts never train (make_generation.py: main)
if queue_name.startswith(("audit_", "presence_")):                   # ①
    heldout = [item_id for item_id in queue_verdicts
               if queue_rows[item_id]["split"] != "train"]
    heldout_skipped[queue_name] = len(heldout)
    queue_verdicts = {item_id: verdict
                      for item_id, verdict in queue_verdicts.items()
                      if item_id not in heldout}
...
leak = sorted({queue[item_id]["site"] for item_id in verdicts
               if queue[item_id]["split"] != "train"})
if leak:                                                             # ②
    raise SystemExit(f"judgments from non-train sites, refusing: {leak[:5]}")
```

① Audit and presence queues cover both splits on purpose (their heldout events become a
test set, chapter 7); their heldout rows are counted and left out.

② Any other queue holding a heldout site stops the run.

Two more checks run every time: XC clips from a recordist of the XC test sample are
refused, and a window judged as two different classes in two queues is left out with a
warning. All of these rules have tests in `code/tests/` (chapter 12).

## Building a generation

```bash | Building generation 3 (from code/)
python src/survey/make_generation.py --gen 3 --dry-run   # counts per class
python src/survey/make_generation.py --gen 3             # cut, build, train
```

The dry run prints the queues it reads, the heldout verdicts it leaves out, and a table of
XC and survey clips per class. Check it before training: training takes a few minutes and
the model is kept (`--force` retrains).

![Training set of each generation: XC clips plus the judged field windows of train sites](../figures/training.svg)

Gen 1 added 728 field windows from 496 verdicts, mostly Noise: the model learned what the
field sounds like. That alone cut false alarms from 17.5 to 0.28 per hour. Gen 3 added
the full-survey audit of gen 2 (2,233 field windows in all), which removed the horses
that gen 2 took for Drumming.

## Rebuilding an earlier generation

Verdicts keep arriving after a generation is built: the team's answers (chapter 10)
append new verdicts to old queues. To rebuild exactly the training set of a past
generation, give the time it was built (in its `info.csv`):

```bash | The verdicts as they were when gen 3 was built
python src/survey/make_generation.py --gen 3 --dry-run \
    --as-of 2026-11-25T17:35:53
```

::: tip
`code/tests/data/test_reproduce.py` runs this command and compares it with
`gen_3/info.csv`; run `pytest` after touching `make_generation.py`.
:::

## The loop

Each generation learns from the previous one's own errors:

```bash | One round of the loop (from code/)
python src/survey/detect.py --gen 1 --split train          # gen 1, train sites
python src/survey/review.py --queue train --gen 1 --list   # freeze train_gen1
python src/survey/review.py --queue train --gen 1          # judge it
python src/survey/make_generation.py --gen 2               # train + train_gen1
python src/survey/evaluate.py --gens 1 2                   # chapter 7
```

## Summary

- Queues are frozen lists; verdicts are appended and the last one wins.
- A judged event gives at most three 3 s grid windows; Unsure gives nothing.
- Only train-site verdicts train; heldout rows are counted and left out.
- `--as-of` rebuilds a past training set exactly.

## Going further

- `python src/survey/review.py --help` and `python src/survey/make_generation.py --help`.
- Chapter 7 compares the generations; chapter 9 explains the audit queues; chapter 10
  the team's second listening.
