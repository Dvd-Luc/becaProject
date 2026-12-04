---
title: "A training set from Xeno-canto"
chapter: 3
status: written
sources:
  - code/src/tools/recording_fetch_xc.py
  - code/src/tools/annotator.py
  - code/src/tools/annotation_tools.py
  - code/src/training/make_training_clips.py
  - code/src/common/labels.py
---

BirdNET learns from short examples: 3 s windows, each filed under the class it contains.
The first model was taught entirely from Xeno-canto (XC), the public library of bird
recordings, where snipe Drumming, Song and Calls are plentiful and well recorded. This
chapter turns XC recordings into those windows: download, listen and label, cut.

In this chapter you will:

- download the XC recordings and their metadata,
- annotate recordings in the spectrogram annotator, and know the label file format,
- track annotation progress,
- cut labelled recordings into 3 s training clips, and know the rules behind the cuts.

## Fetching the recordings

```bash | Downloading the XC recordings (from code/)
export XC_API_KEY="your_key"
python src/tools/recording_fetch_xc.py
```

The script asks the XC API for every *Gallinago gallinago* recording of quality A or B
and downloads it into `data/xc_gallinago_gallinago/`, with `metadata.csv` beside it.
Files already downloaded are skipped, so you can run it again later to pick up new
recordings. That gave 1,536 recordings (HISTORY.md).

| Column of `metadata.csv` | Meaning |
|---|---|
| `file-name` | the audio file in the folder |
| `rec` | the recordist: used to group folds (chapter 4) and draw the XC test (chapter 7) |
| `q` | XC quality, A or B |
| `type` | the XC sound type tag (often wrong: a hint, never the truth) |

## Annotating in the spectrogram annotator

You label time regions, each with a class. The annotator shows the spectrogram, plays the
audio and saves your labels.

```bash | Annotating (from code/)
# preview the queue, best quality first
python src/tools/annotator.py --list
# annotate the next 5 recordings
python src/tools/annotator.py --n 5
# recordings tagged 'drum'
python src/tools/annotator.py --type drum --n 25
# progress summary
python src/tools/annotator.py --status
```

| Action | Key |
|---|---|
| select a region | drag on the spectrogram |
| give it a class | `1` Drumming, `2` Song, `3` Call |
| edit a label | right-click it |
| play | `Space` |
| save and go to the next recording | `s` |
| "listened, no calls" | `x` (writes an empty file) |
| back to the previous recording | `b` |

Work in progress is autosaved to `<stem>.partial` and reloaded next time. The training
annotations cover 115 recordings by 109 recordists (HISTORY.md).

::: warning
Label only Drumming, Song and Call. The label text becomes a class folder later, and any
other text becomes a class of its own. Other sounds stay unlabelled: noise windows are
drawn from the unlabelled time. The annotator's fourth key, `Other`, is a leftover; a test
refuses `Other` labels (chapter 12).
:::

The annotator skips every recordist of the XC test sample (`annotator.exclude_csv`), so
test recordings never become training material (chapter 7).

## Audacity labels: the file format

Each recording gets one label file, `data/annotation_labels/<recording stem>.txt`, in
Audacity's label format, so you can also annotate in Audacity:

```text | A label file
0.000000	12.529322	Song
15.531191	22.018811	Song
21.976316	22.769562	Drumming
```

One line per region: start, end (seconds), label, separated by tabs. An empty file means
"listened, no calls". One shared reader parses these files for every script:

```python | Reading a label file (src/common/labels.py: read_labels)
for line in Path(path).read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.startswith("\\"):           # ①
        continue
    parts = line.split("\t")
    if len(parts) < 3:
        continue
    labels.append((float(parts[0].replace(",", ".")),       # ②
                   float(parts[1].replace(",", ".")), parts[2].strip()))
```

① Lines starting with `\` hold Audacity's frequency ranges: skipped, as are blank lines.

② Decimal commas (a French Audacity) are accepted.

## Tracking progress

```bash | Progress and statistics (from code/)
python src/tools/annotation_tools.py status \
    --csv data/xc_gallinago_gallinago/metadata.csv \
    --labels-dir data/annotation_labels --allowed Drumming Song Call
python src/training/label_stats.py --labels-dir data/annotation_labels \
    --xc-csv data/xc_gallinago_gallinago/metadata.csv
```

`status` counts recordings to do, done and "no calls". `label_stats.py` summarises the
labels per class: number, durations, how many recordings and recordists they come from,
and how concentrated they are in one file. A class whose labels all come from three
recordists will not generalise.

## Cutting 3 s clips

```bash | Cutting the training clips (from code/)
python src/training/make_training_clips.py \
    --audio-dir data/xc_gallinago_gallinago \
    --labels-dir data/annotation_labels --out-dir outputs/clips
```

The rules:

- A call shorter than 3 s gets one window containing the whole call, at a random place.
- A longer call gets a chain of windows, each covering at least `--tau` (1 s) of it.
- A window that contains another call type is rejected.
- Noise windows are drawn away from every label (`--noise-per-file`, `--noise-total`).
- `Unsure` labels (settled disputes, chapter 10) give no clip but still keep noise away.
- A window drawn twice (the same file name) is written once.

```python | One window for a short call (make_training_clips.py: short_window)
start, end, _ = labels[idx]
for _ in range(tries):
    delta = rng.uniform(0, WIN - (end - start))     # ① padding before the call
    win_start = clamp_start(start - delta, rec_len)  # ② inside the recording
    if win_start is None:
        return []
    if win_start > start or win_start + WIN < end:   # ③ call must be inside
        continue
    if has_conflict(win_start, idx, labels, tol):    # ④
        continue
    return [win_start]
return []
```

① The call lands at a random place in its window, so the model does not learn "a call
always starts at 1 s".

② Near the edges of a recording the window is shifted back inside.

③ After shifting, the whole call must still be in the window.

④ Another class overlapping by more than `--foreign-tol` (0.1 s) rejects the window.

| File | Holds | Written by | Read by |
|---|---|---|---|
| `outputs/clips/<class>/*.wav` | 3 s clips, one folder per class | `make_training_clips.py` | `make_folds.py`, `make_generation.py` |
| `outputs/clips/metadata.csv` | recording, label, window, call span, kind, clip | `make_training_clips.py` | folds, label statistics |

Today the folders hold 749 Song, 633 Call, 473 Drumming and 184 Noise clips.

::: warning
Never re-cut `outputs/clips` from scratch: the options of the first cut are not
recorded, so a re-cut would silently change every generation's training set. After a
label correction (chapter 10), fix only the clips of that label.
:::

## Summary

- `recording_fetch_xc.py` downloads XC quality A/B recordings with their recordists.
- Labels are Audacity files, one per recording; only Drumming, Song and Call.
- `make_training_clips.py` cuts 3 s windows with fixed rules and lists them in
  `metadata.csv`.
- Training clips come only from training annotations, never from the XC test sample.

## Going further

- `--help` of `recording_fetch_xc.py`, `annotator.py`, `annotation_tools.py`,
  `make_training_clips.py`, `label_stats.py`.
- Chapter 4 trains and validates on these clips; chapter 7 explains the XC test sample.
