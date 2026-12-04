---
title: "Into the field"
chapter: 5
status: written
sources:
  - code/src/survey/sample_clips.py
  - code/src/survey/detect.py
---

The field recordings sit on four drives: 88 sites, two one-hour files every evening from
sunset, about 16,200 files in all. Before running a model on all of them (chapter 8), the
project took a small, fair sample: three 20-minute clips per site, spread over the
season, to see what the XC-trained model does in the field and to have material to judge.
This chapter also makes the most important decision of the whole project: which sites may
ever train a model.

In this chapter you will:

- sample one drive at a time, and see how sites and files are found,
- split the sites into train and heldout, once and for all,
- cut the 20-minute clips,
- run the detector and read its windows, events and summaries.

## One drive at a time

The drives cannot be plugged in together, so each run handles one drive, named in the
configuration (`survey.drives`: D1 to D4, each with its usual mount point).

```bash | Sampling a drive (from code/, the drive plugged in)
python src/survey/sample_clips.py --drive D1 --dry-run  # show the plan
python src/survey/sample_clips.py --drive D1            # plan once, cut clips
# other mount point
python src/survey/sample_clips.py --drive D2 --root /mnt/e
```

Recordings are found with `survey.audio_globs` (`*/*.wav` and `*/Data/*.wav`, relative
to the drive root): the first folder is the site. The date and time come from the file
name (`survey.filename_pattern`, `..._YYYYMMDD_HHMMSS.wav`).

## The train / heldout split

Each drive's sites are shuffled with a seed made of `survey.split.seed` and the drive
name, then cut by the fractions in `survey.split.fractions` (train 0.75, heldout 0.25):

```python | Splitting one drive's sites (sample_clips.py: split_sites)
order = sorted(sites)                                               # ①
random.Random(f"{split_cfg['seed']}-{drive}").shuffle(order)        # ②
split_of, cumulative, start = {}, 0.0, 0
for split_name, fraction in fractions.items():
    cumulative += fraction
    end = round(cumulative * len(order))                            # ③
```

① Sorting first makes the shuffle independent of the order the drive lists its folders.

② The drive name is part of the seed, so each drive is split on its own and no drive
needs to know about the others.

③ Cumulative rounded fractions: the parts always add up to all the sites.

The result is 66 train and 22 heldout sites, frozen in `plan/<drive>_sites.csv`.

::: warning
The split is the foundation of every honest result in this book. Heldout sites never
train anything: their clips form the survey test set (chapter 7), their audit events a
second test set. Never change the split, its seed or its fractions, and never move a site.
:::

## Sampling 20-minute clips

For each site, the date range is cut into `survey.sampling.periods` (3) parts, and one
`clip_minutes` (20) clip is drawn per part: a random day, one of its files, a random
offset in that file, all seeded by `survey.sampling.seed`, the site and the period, so the
draw is reproducible. That made 264 clips, about 88 hours.

| File | Holds | Written by | Read by |
|---|---|---|---|
| `data/survey/plan/<drive>_sites.csv` | the drive's sites and their split (frozen) | `sample_clips.py` | itself, the next runs |
| `data/survey/plan/<drive>_manifest.csv` | the drive's sampled clips (frozen) | `sample_clips.py` | itself |
| `data/survey/sites.csv` | every site of every drive done: drive, files, dates, split | `sample_clips.py` | almost every later script |
| `data/survey/manifest.csv` | every clip: clip_id, site, split, period, drive, source file, offset | `sample_clips.py` | `detect.py`, `review.py` |
| `data/survey/clips/<clip_id>.wav` | the 20-minute clips | `sample_clips.py` | `detect.py`, `review.py` |

A drive's plan is drawn once and reused as it is; delete it on purpose to resample that
drive. `sites.csv` and `manifest.csv` are rebuilt from every frozen drive after each run.

## Running the detector

```bash | Detecting on the clips (from code/)
python src/survey/detect.py --dry-run  # how many clips would be analysed
python src/survey/detect.py            # analyse new clips, rebuild the tables
# new threshold, no model run
python src/survey/detect.py --post-only --min-conf 0.4
```

Two steps. First, BirdNET (`detection.model`, v0) scores every 3 s window of every clip
that has no result yet, about 25 s per clip on the CPU, and keeps every window at or above
`raw_min_conf` (0.1). Second, windows at or above `min_conf` (0.5) are merged into events:

```python | Windows become events (detect.py: merge_windows)
events = []
for start, end, conf in sorted(windows):
    if events and start - events[-1]["end"] <= gap:     # ①
        event = events[-1]
        event["end"] = max(event["end"], end)
        event["confs"].append(conf)
    else:
        events.append({"start": start, "end": end, "confs": [conf]})
return events
```

① Windows of one class at most `merge_gap_s` (3 s) apart join the same event: a drumming
display that dips below the threshold for one window stays one event.

Because the low-scoring windows are kept, `--post-only` re-thresholds without running the
model again. If the model, the overlap or `raw_min_conf` change, the raw results no longer
match and the script stops (`raw/run_params.csv` records them); `--force` re-runs
everything.

## Events and summaries

| File (`data/survey/detections/`) | Holds |
|---|---|
| `raw/<clip_id>.BirdNET.results.csv` | every window ≥ `raw_min_conf`: start, end, class, confidence |
| `events.csv` | one row per event: the clip's fields, label, start, end, windows, best and mean score |
| `clip_summary.csv` | one row per clip × class, zeros included: events, windows, best score |

`detect.py --gen K` runs generation K instead of v0 and writes to
`generations/gen_K/detections/` (chapter 6). The events are what you judge next.

::: tip
`clip_summary.csv` keeps the zeros: a clip with no Drumming has a row saying so. Rates
per site or period then need no special case for "nothing found".
:::

## Summary

- One drive per run; sites and dates come from folders and file names.
- Sites are split once, per drive and seeded: 66 train, 22 heldout. Never change it.
- Three 20-minute clips per site, frozen in per-drive plans.
- `detect.py` keeps raw windows ≥ 0.1, then merges windows ≥ 0.5 into events.

## Going further

- `--help` of `sample_clips.py` and `detect.py`.
- Chapter 6 judges these events; chapter 7 tests on the heldout clips; chapter 8 runs a
  model on every recording.
