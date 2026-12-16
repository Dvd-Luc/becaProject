# becaProject: Common Snipe detection with BirdNET

Detecting **Common Snipe** (*Gallinago gallinago*, "bécassine") vocalisations in
passive acoustic recordings with a custom **BirdNET** classifier. The model has three
classes: **Drumming**, **Song** and **Call**.

The pipeline has two halves:

1. **Training on Xeno-canto (XC)**: download recordings → annotate them by hand → cut
   3 s training clips → train and evaluate BirdNET with cross-validation grouped by
   recordist (plus a learning curve).
2. **Survey**: apply the model to 20 min clips sampled from field recordings at ~80
   sites → review its detections → train the next model *generation* on the reviewed
   material → compare generations on a fixed, blind test set.

Everything is plain Python scripts: no package, no build step. Each script's docstring
holds its full usage (`python <script> --help`, or the documentation site below).

---

## Contents

- [Setup](#setup)
- [Repository layout](#repository-layout)
- [Configuration](#configuration)
- [Part 1: training on Xeno-canto](#part-1-training-on-xeno-canto)
- [Part 2: the survey](#part-2-the-survey)
- [Script reference](#script-reference)
- [Tests, commit guard, status, report and book](#tests-commit-guard-status-report-and-book)
- [Documentation site](#documentation-site)
- [Good to know](#good-to-know)

---

## Setup

```bash
cd becaProject
source .becavenv/bin/activate      # Python 3.12 virtualenv
cd code                            # every command below is run from code/
```

The virtualenv contains `birdnet_analyzer` 2.4 (called as `python -m
birdnet_analyzer.train` / `.analyze`, with TensorFlow), `numpy`, `soundfile`,
`matplotlib`, `pyyaml`, `requests`, `sounddevice` (audio playback in the GUIs) and
`pdoc` (documentation). Tooling: `pytest` (tests), `ruff` (lint), `pandas`, `jinja2`,
`markdown-it-py` + `mdit-py-plugins` and `weasyprint` (progress report and book PDFs),
`pypdfium2` (renders PDF pages to images, to check them), `openpyxl` (pack sign-up sheet).
The sound atlas uses `scikit-learn` (PCA, t-SNE, HDBSCAN; comes with BirdNET) and
`umap-learn` (UMAP layouts of the map; without it they are skipped).

To create it from scratch:

```bash
python3 -m venv .becavenv && source .becavenv/bin/activate
pip install birdnet-analyzer==2.4.* numpy soundfile matplotlib pyyaml requests sounddevice pdoc
pip install pytest ruff pandas jinja2 markdown-it-py mdit-py-plugins weasyprint pypdfium2 openpyxl
pip install umap-learn
python src/tools/check_commit.py --install     # from code/: the pre-commit privacy guard
```

Downloading from Xeno-canto needs an API key from your xeno-canto account page:

```bash
export XC_API_KEY="your_key"
```

**What is not in git:** audio (`*.wav`, `*.mp3`, `*.flac`), images, models
(`*.tflite`), training logs and `__pycache__`. Only code, configuration, label files
and CSV results are versioned. **Back up the `.tflite` models yourself**, in particular
`models/final/` and `generations/`.

---

## Repository layout

```
code/
├── config/project.yaml          unified configuration, one section per stage
├── src/
│   ├── common/                  config.py (YAML loader), io.py, labels.py, stats.py (shared helpers)
│   ├── tools/                   fetching, annotation, status, report, commit guard
│   ├── training/                training clips, folds, learning curve
│   └── survey/                  sampling, detection, review, generations, evaluation
├── data/
│   ├── xc_gallinago_gallinago/  XC audio + metadata.csv
│   ├── annotation_labels/       one Audacity label file per XC recording
│   └── survey/                  sites.csv, manifest.csv, plan/, clips/, detections/, review/
├── outputs/                     clips/, folds/, lc/ (training material)
├── models/                      final/ (v0 model), lc/ (learning-curve models + metrics)
├── generations/                 gen_0 (= v0), gen_1, ... (created by make_generation.py)
├── results/                     lc/ (learning curve), survey/ (generation comparison), report/
└── tests/                       pytest suite: unit, data/ (local data), browser/ (headless Chrome)
docs/book/                       project book (EN + FR chapters, figures; PDFs in build/, gitignored)
```

---

## Configuration

`code/config/project.yaml` holds one section per stage:

| Section | Used by | Content |
|---|---|---|
| `classes`, `label_map` | reference | the three classes; `Other` is mapped to Noise |
| `xc` | reference | XC data paths and CSV columns |
| `viewer` | `annotator.py`, `review.py` | spectrogram settings (FFT, frequency range, colours) |
| `annotator` | `annotator.py` | folders, metadata CSV, categories (keys 1–9) |
| `learning_curve` | reference | the values used for the learning curve |
| `survey` | `sample_clips.py`, `detect.py` | drives, file patterns, sampling, train/heldout split |
| `detection` | `detect.py`, `review.py`, `make_generation.py`, `evaluate.py` | model, thresholds, event merging |
| `review` | `review.py`, `make_generation.py`, `evaluate.py`, `audit_events.py` | review queues, audit sample |
| `generations` | `make_generation.py`, `evaluate.py`, `detect.py --gen` | training seed, XC clips of a new generation (`base_clips`), evaluation thresholds |
| `xc_test` | `annotation_tools.py sample-test`, `evaluate.py --testset xc`, `make_generation.py` | XC test sample: seed, strata, caps |
| `annotator_xc_test` | `annotator.py --section annotator_xc_test` | annotating the XC test sample (own labels folder) |
| `review_packs` | `make_review_packs.py`, `import_verdicts.py` | team review packs: frozen pack folder, pages folder, items per pack (200), MP3 rate, series = judgments per item (2), kappa bootstrap draws, classes to re-check, first series letter of each generation's round, reference examples |
| `viz` | `build_viz.py` | microphone GeoPackages, schedule offset, output page |
| `drive_detection` | `detect_drive.py` | generation, output folder, thresholds, threads, batch size |
| `mixtures` | `mixture_pass.py` | Drumming + Song stage: seed, pass folder, results folder, XC test v2 gate, bootstrap draws |
| `clips_update` | `update_clips.py` | corrected XC clip versions: base (v1) and new folder, change logs, seed, the November cut's options |

The training scripts (Part 1, except `update_clips.py`) don't read the YAML: they take everything as
command-line options. Paths in the YAML are relative to `code/`, which is why every
script must be run from there.

> `annotator.py` rejects unknown keys in `viewer` / `annotator` / `annotator_xc_test`:
> a key added there must also be added to its `Config` dataclass.

---

## Part 1: training on Xeno-canto

### 1. Fetch the recordings

```bash
python src/tools/recording_fetch_xc.py
```

Downloads every quality A and B *Gallinago gallinago* recording into
`data/xc_gallinago_gallinago/`, with `metadata.csv` (XC fields: `file-name`, `rec` =
recordist, `q` = quality, `type`, ...). Files already downloaded are skipped.

### 2. Annotate

Label time regions in **Audacity label format**: one file per recording,
`data/annotation_labels/<recording stem>.txt`, one `start<TAB>end<TAB>label` line per
call. Labels must be `Drumming`, `Song`, `Call`, `Noise` or `Unsure` (annotator keys 1–5): the
label text becomes the class folder name later on, except `Unsure`, which gets no clip (it
still keeps noise windows away). `Other` is retired. Boxes of two classes may overlap where
both are audible (e.g. Drumming under Song). **An empty file means "listened, no calls".**

With the built-in spectrogram annotator:

```bash
python src/tools/annotator.py                  # recordings still to do, best quality first
python src/tools/annotator.py --type drum --n 25
python src/tools/annotator.py --list           # preview the queue
python src/tools/annotator.py --status         # progress summary
python src/tools/annotator.py --max-per-group 5   # cap per recordist (group_cols)
```

Main keys: drag to select, `1`–`9` to label, right-click a label to edit it, `Space`
to play, `s` to save and go to the next recording, `x` for "no calls", `b` to go back.
Unsaved work is autosaved to `<stem>.partial` and restored next time.

Annotating in Audacity instead works too. `annotation_tools.py` tracks progress:

```bash
python src/tools/annotation_tools.py status --csv data/xc_gallinago_gallinago/metadata.csv \
    --labels-dir data/annotation_labels --allowed Drumming Song Call Noise Unsure
python src/tools/annotation_tools.py next --csv data/xc_gallinago_gallinago/metadata.csv \
    --labels-dir data/annotation_labels --n 10 --type drum
```

To summarise the annotations (labels per class, durations, recordists, concentration
in one file):

```bash
python src/training/label_stats.py --labels-dir data/annotation_labels \
    --xc-csv data/xc_gallinago_gallinago/metadata.csv
```

### 3. Cut 3 s training clips

```bash
python src/training/make_training_clips.py --audio-dir data/xc_gallinago_gallinago \
    --labels-dir data/annotation_labels --out-dir outputs/clips
```

→ `outputs/clips/<label>/*.wav` (3 s windows), `outputs/clips/Noise/` and
`outputs/clips/metadata.csv`.

- A call shorter than 3 s gets one window containing the whole call, at a random position.
- A longer call gets a chain of windows, each covering at least `--tau` s of it.
- Windows containing another call type are rejected.
- Noise windows are drawn away from every label (`--noise-per-file`, `--noise-total`).

Add `--clips-csv outputs/clips/metadata.csv` to `label_stats.py` to see the clips per class.

The November cut (`outputs/clips`, v1: gens 0–3) is never re-cut: its options were not
recorded. Read back from its clips, they were `--runs 2 --foreign-tol 1.5` (another class may
cover up to 1.5 s of a window), `--tau 1.0`, `--noise-margin 0.5`; the noise options are unknown.

**Corrected versions after label changes** (the mixture pass, the team's consensus corrections):

```bash
python src/training/update_clips.py --dry-run   # per class: clips removed (with the reason), added
python src/training/update_clips.py             # outputs/clips_v2 = v1 + the fixes (clips_update)
python src/training/update_clips.py --force     # again after the pack import, before gen 4 is built
```

- It touches only the recordings named in the change logs (`clips_update.changes`):
  - A clip is removed when its box was deleted, changed or relabelled, when another class now
    covers its window, or when a Noise window lies on a new box.
  - New and changed boxes are cut with the November options (seeded per recording).
- Every other clip is a hard link to v1, so v1 never changes and gens 0–3 rebuild exactly.
- `make_generation.py` takes a new generation's XC clips from `generations.base_clips`; an
  existing one keeps those recorded in its `info.csv`.
- A version is frozen once a generation used it: later fixes go to a new folder
  (`clips_update.out: outputs/clips_v3`, `base:` the last version).

### 4. Cross-validation (5 folds, grouped by recordist)

```bash
python src/training/make_folds.py --clips-csv outputs/clips/metadata.csv \
    --xc-csv data/xc_gallinago_gallinago/metadata.csv --out-dir outputs/folds \
    --folds 5 --drop-labels Other
bash src/training/birdnet_training.sh       # one model per fold → models/fold_K.tflite
bash src/training/model_analysis.sh         # predictions on each fold's val set → models/preds/
python src/tools/confusion_matrix.py outputs/folds models/preds results/confusion_matrices.csv
```

All clips of one recordist stay on the same side of each split, so validation measures
generalisation to *unseen sources*. `--seed` fixes the fold assignment. The clips are
hard-linked, so no disk space is duplicated.

### 5. Learning curve

```bash
python src/training/run_learning_curve.py --clips-csv outputs/clips/metadata.csv \
    --xc-csv data/xc_gallinago_gallinago/metadata.csv --drop-labels Other
python src/training/plot_learning_curve.py --models-dir models/lc --work-dir outputs/lc \
    --out-dir results/lc
```

Trains one model per (training fraction × subset seed × fold): by default fractions
0.25/0.5/0.75/1.0, subset seeds 0/1/2, 5 folds. Layout:
`outputs/lc/frac_X/seed_S/fold_K/` and `models/lc/frac_X/seed_S/fold_K.tflite`. The
run can be resumed: existing folds and models are skipped. The plot step writes
`learning_curve_long.csv`, `learning_curve_summary.csv` and one PNG per metric, and
prints the paired gap between the two largest fractions.

The final model used for the survey is `models/final/gallinago_v0.tflite` (generation 0).

---

## Part 2: the survey

The survey loop: **sample → detect → review → train the next generation → evaluate →
detect again with the better model.**

### 6. Sample clips (one drive at a time)

The field recordings are on several drives that can't be plugged in together. Plug in
one drive and run it under its name (a key of `survey.drives`):

```bash
python src/survey/sample_clips.py --drive D1 --dry-run   # show this drive's plan
python src/survey/sample_clips.py --drive D1             # plan (once) + cut the clips
python src/survey/sample_clips.py --drive D2 --root /mnt/e   # other mount point
```

For each site, the date range is cut into `survey.sampling.periods` parts, and one 20 min
clip is drawn per part. The sites are split into **train / heldout** within each drive
(`survey.split.fractions`).

**heldout sites are never used for training: they are the test set.**

The plan of each drive is frozen in `data/survey/plan/<drive>_{sites,manifest}.csv` and
reused as is; delete it to resample that drive. After each run, `data/survey/sites.csv`
and `manifest.csv` are rebuilt from all frozen drives, and the clips go to
`data/survey/clips/`.

### 7. Detect

```bash
python src/survey/detect.py --dry-run            # how many clips would be analysed
python src/survey/detect.py                      # analyse new clips + rebuild the tables
python src/survey/detect.py --min-conf 0.35      # other event threshold for this run
python src/survey/detect.py --post-only --min-conf 0.4   # new threshold on the saved scores, model not re-run
python src/survey/detect.py --split heldout      # one split only
```

Runs `detection.model` on every clip of the manifest that has no result yet (the run
can be resumed) → `data/survey/detections/`:

- `raw/<clip_id>.BirdNET.results.csv`: every 3 s window ≥ `raw_min_conf`. Because the
  low-scoring windows are kept, the threshold can be changed later without running the
  model again.
- `events.csv`: windows ≥ `min_conf`, merged per label when they are ≤ `merge_gap_s` apart.
- `clip_summary.csv`: one row per clip × class, zeros included.

About 25 s per 20 min clip on CPU.

### 8. Review the detections

```bash
python src/survey/review.py --queue train --list   # build/show the queue, no GUI
python src/survey/review.py --queue train --n 30   # judge the next 30 items
python src/survey/review.py --queue test           # blind heldout test set
```

There are two main queues, each frozen on first use in `data/survey/review/<queue>_queue.csv`
(delete it to resample). For later generations, `--queue train --gen K` builds a further
train queue (`train_gen<K>`) from generation K's own detections (see step 9).

| Queue | Sites | Content | Purpose |
|---|---|---|---|
| `train` | train | ~100 events per predicted class over confidence bins + background windows | training material for the next generation |
| `test` | heldout | 3 s windows stratified by v0 score, **prediction hidden** | fixed benchmark for every generation |

Keys:

| Key | Verdict |
|---|---|
| `1` / `2` / `3` | Drumming / Song / Call (same order as the annotator) |
| `0` or `n` | Noise |
| `y` or `Enter` | prediction is right (train queue only) |
| `u` | unsure (left out of training and evaluation) |
| `Space` / `c` | play the item / play it with its context |
| `b` / `q` | back (to change a verdict) / quit |

Every verdict is saved at once to `<queue>_judgments.csv`, and the last verdict of an
item wins. A new session resumes where the last one stopped. **Judge the whole test
queue**: a partly judged low-score stratum gives very wide intervals.

To correct verdicts later (wrong verdicts heard in `sound_atlas.py listen`, say),
re-open the items by their ids; each queue is found for you, and the new verdict is
appended with today's time (builds made `--as-of` an earlier time do not change):

```bash
python src/survey/review.py --item <item_id> --list          # where it is, its verdicts, its linked items
python src/survey/review.py --item <item_id> [<item_id> ...] # judge them again (GUI, one after the other)
```

Only train-site items can be re-judged: the test queue and heldout items are refused.
An event audited in two generations is one sound judged once: the gen 3 audit copied the
gen 2 verdict (`copied:audit_D2@…`). Re-judging either one gives the same verdict to the
other (time `linked:<queue>@…`), so the two never disagree; a data test checks it.

### 9. Train the next generation and compare

```bash
python src/survey/make_generation.py --gen 1 --dry-run   # clips per class
python src/survey/make_generation.py --gen 1             # cut, build, train
python src/survey/evaluate.py --gens 0 1                 # compare on the test queue
python src/survey/detect.py --gen 1                      # whole survey with gen_1
```

**`make_generation.py`** builds generation K:

- It turns the train verdicts into 3 s clips (`generations/gen_K/survey_clips/`):
  - false positives and confirmed background → **Noise**;
  - confirmed or relabelled calls → their class;
  - Unsure → skipped.
- It adds the clips to the XC clips (`gen_K/train/`, hard links, removed after training
  unless `--keep-train`).
- It trains with v0's hyperparameters and `generations.train_seed` →
  `gen_K/model.tflite`.
- `gen_0/` holds links to v0.
- Verdicts from heldout sites are refused.

**`evaluate.py`** scores every listed generation on **the same** judged test windows:

- Per class, and for "any snipe vs Noise", it gives average precision (AP) plus
  precision and recall at `generations.eval_thresholds`, with 95 % bootstrap intervals.
- For each newer generation it adds the paired difference to the first one listed.
- Each window is weighted by the population of its score stratum, which corrects for
  the stratified sampling.
- **False alarms per hour** (`false_alarms_per_h@t`): windows judged *not* to be a
  class that score ≥ t for it, per hour of heldout audio (~22 h). This needs no snipe
  at the sites, so it measures field false alarms even for classes too rare in the
  field for recall to be measured (Song and Drumming).
- Output: `results/survey/compare.csv` and `pr_<class>.png`.

**Reading the result:** look at the `diff_vs_gen0` column and its interval. If the
interval excludes 0, the change is probably real. Adding a generation later only means
one more value after `--gens`: no new labelling is needed.

**The loop (each generation learns from the previous one's own errors):**

```bash
python src/survey/detect.py --gen 1 --split train           # gen 1 on the train sites
python src/survey/review.py --queue train --gen 1 --list    # freeze queue train_gen1
python src/survey/review.py --queue train --gen 1           # judge it
python src/survey/make_generation.py --gen 2                # train + train_gen1 verdicts
python src/survey/evaluate.py --gens 0 1 2                  # and --testset xc
```

The `train_gen<K>` queue skips anything already judged in the earlier train queues, and
generation K is trained on every train queue judged before it (gen 2: `train` +
`train_gen1`). See `HISTORY.md` for what each generation was trained on.

**From gen 3: the full-survey audit verdicts** (step 12) are training material too.
Generation K also reads the audit and presence queues of every audited generation G < K
listed in `generations.audits` (G → raw dir of G's full survey): `audit_<drive>` /
`presence_<drive>` for gen 2, `audit_gen<G>_<drive>` / `presence_gen<G>_<drive>` after it.
So gen 3 = + gen 2's audit, and **gen 4 = + gen 3's audit**, whose verdicts hold the
team's review-pack answers once imported. Their **heldout rows are left out**: the
audit covers both splits by design, and its heldout events become a test set instead.
Windows are chosen on the recording's 3 s grid from G's raw results and cut from the
audit snippets (no drive needed). A window judged as two different classes in two queues
(a gen 3 event over a gen 2 one) is left out with a warning (`info.csv` counts them).

```bash
python src/survey/make_generation.py --gen 3 --dry-run      # counts per class and source
python src/survey/make_generation.py --gen 3                # cut, build, train
python src/survey/evaluate.py --gens 2 3 --testset xc       # recall on unseen recordists
python src/survey/evaluate.py --gens 2 3                    # field false alarms (survey test set)
python src/survey/evaluate.py --gens 2 3 --testset audit    # heldout audit events
python src/survey/evaluate.py --gens 3 4 --testset audit3 --out results/survey/gen4   # gen 3's heldout audit
python src/survey/make_generation.py --gen 4 --dry-run      # + gen 3's audit (review-pack answers)
python src/survey/make_generation.py --gen 3 --dry-run --as-of 2026-11-25T17:35:53   # gen 3's set as built
```

`--as-of <ISO time>` keeps only the verdicts given at or before that time (the `time` column, also
`pack:...@<time>`), so a past generation's training set is rebuilt exactly (its `info.csv` holds `built`).

`--testset audit` rescores the **heldout** audit events that gen 2 keeps. The set is
**frozen** on first use in `review/audit_testset.csv` (event, verdict, weight, floor) with
its settings in `audit_testset_settings.json`, from `generations.audit_test`: the class
floors (Drumming 0.5, Song 0.5, Call 0.9: those of gen 3's evaluation, independent of the
survey's current `min_event_conf`) and `as_of` (only verdicts given up to gen 3's
evaluation, so the team's later consensus never re-judges it). Later runs use the frozen
file and stop if those settings change; `--force` re-freezes it (a new test set: re-run
every generation and record it in HISTORY.md). Events are cut into their 3 s windows
(`review/audit_windows/`). An event is kept if its best window inside the event reaches
its floor. Per class it reports:
- the share of true events kept (weighted by audit strata)
- the share of false events removed
- the precision of the kept events

`--testset audit3` does the same with the heldout events of **gen 3's** audit
(`audit_gen3_<drive>` queues, every one judged by two team members), at the survey floors
(Drumming 0.5, Song 0.7, Call 0.9), verdicts as of 2026-12-09T16:52:54
(`generations.audit_test_gen3`, defined before gen 4 was trained: its rule 4). Frozen in
`review/audit_testset_gen3.csv`; gen 3 keeps all of it.

The bootstrap resamples heldout sites. Gen 2 is the reference: it keeps 100 % by
construction, and its rescored scores equal the survey's (checked). This measures how a
generation filters gen 2's events. Recall comes from the XC test.

### 10. XC test set (recordists never used for training)

The survey test set has few Song and Drumming positives. A second benchmark comes from
XC recordings that were never annotated, by recordists that **never appear in the
training annotations**:

```bash
python src/tools/annotation_tools.py sample-test --csv data/xc_gallinago_gallinago/metadata.csv \
    --labels-dir data/annotation_labels --dry-run      # show the draw
python src/tools/annotation_tools.py sample-test --csv data/xc_gallinago_gallinago/metadata.csv \
    --labels-dir data/annotation_labels                # freeze data/xc_test/sample.csv
python src/tools/annotator.py --section annotator_xc_test   # annotate it (blind)
python src/survey/evaluate.py --gens 0 1 --testset xc       # compare generations
```

- **The sample** (`xc_test` section) is stratified by XC `type` tag (`drum`, `song`, plus
  `random` from all eligible recordings). The tags are often wrong, so they only enrich
  the sample: the truth is the annotation. At most `max_per_recordist` recordings per
  recordist, and only recordists with at most `max_recordist_recordings` unannotated
  recordings (each test recordist is lost for training, with all their recordings).
  The sample is frozen with its settings (`sample_settings.json`); a changed setting
  stops the run (`--force` to redraw).
- **Annotation** goes to `data/xc_test/labels/`, never to `data/annotation_labels/`, so
  the test recordings never become training clips. The normal annotator skips every
  test recordist (`annotator.exclude_csv`), and `make_generation.py` refuses XC clips
  from a test recordist.
- **Evaluation:** each annotated recording is cut into a grid of 3 s windows
  (`data/xc_test/windows/`). A window is positive for a class when a label overlaps it
  by at least min(1 s, label length), the rule of `make_training_clips.py`. A smaller
  overlap leaves it out of that class. The metrics are unweighted, and the bootstrap
  resamples recordists. Annotate in any order and re-run at any time: only annotated
  recordings count. Output: `results/survey/compare_xc.csv`, `pr_xc_<class>.png`.
- **Mixtures:** a window can be positive for two classes (e.g. Drumming and Song in the
  same 3 s). `results/survey/compare_xc_mixtures.csv` reports, per class pair with at least
  10 such windows: each class found in the mixed windows, both found, recall on windows
  holding one class without the other, and cross-class false alarms (the other class
  scored ≥ t on those single-class windows). `--dry-run` counts the mixed windows.
- XC recordings are focal and clean, so this measures generalisation to **new
  recordists**, not precision in the field. The survey test set stays the reference
  for that.

### 11. Detect on every recording, straight from the drives

Steps 6–7 only analyse the sampled 20 min clips. `detect_drive.py` runs a generation
(`drive_detection.gen`, gen 2 by default) on **every** recording of a drive. BirdNET reads
the WAV files on the plugged-in drive, and only CSVs are written to the computer:

```bash
python src/survey/detect_drive.py --drive D1 --dry-run     # files, hours per site, done / to do
python src/survey/detect_drive.py --drive D1 --limit 20    # speed test
python src/survey/detect_drive.py --drive D1               # whole drive, with a progress bar
python src/survey/detect_drive.py --post-only --min-conf 0.35   # new threshold on the saved scores, model not re-run
```

- **One drive per run**, as in step 6. The drive's file list is frozen on the first run
  (`files/<drive>_files.csv`, with each file's duration and split). If the sites found
  belong to another drive in `sites.csv`, the run stops.
- **Resumable file by file:** stop at any time (Ctrl-C, unplug) and run the same
  command again. There are about 16 200 one-hour files in all, so a drive takes several
  nights.
- **Speed:** BirdNET runs the custom model on the CPU only (TFLite, no GPU). Tune
  `threads` and `batch_size` in the config after the `--limit 20` test. WSL gets only
  part of the RAM by default: raise it in `C:\Users\<you>\.wslconfig` (`[wsl2]`
  `memory=12GB`), then run `wsl --shutdown`.
- **Output** (`drive_detection.dir`, `data/survey/full/gen_2/`):
  - `events.csv` gives each event's absolute `event_time`.
  - `file_summary.csv` gives one row per file and class, with zeros and the file
    duration, for detection rates per hour, site or date.
  - Both are rebuilt from every drive done so far.
- This is inference, not an experiment. The `split` column is kept so that any later
  review of these detections for training uses train sites only.

#### Running on the MeSU cluster

On the laptop a drive takes days. The Sorbonne MeSU cluster
([docs](https://sacado.sorbonne-universite.fr/documentation-mcmesu/), Slurm) runs a drive
in a few hours on one 64-core node. The whole survey uses about 1 300 of the 30 000 yearly core-hours.
The cluster is a separate computer, so it needs its own copy of the code (git), the model
(scp), a Python environment (pip) and the audio (rsync). The whole survey is run there
from scratch, so all results come from one machine and one environment.

| What | How | Where on the cluster |
|---|---|---|
| scripts, config, `sites.csv`, model labels | `git clone` | `$HOME/becaProject/` |
| `generations/gen_2/model.tflite` (gitignored) | `scp` from the laptop | same path in the clone |
| Python packages | `pip install -r cluster/requirements.txt` | `$HOME/becavenv/` |
| audio of one drive | `rsync` from the laptop | `$SCRATCH/beca/audio/<drive>/` |

Commands are typed on the login node (setup, copies, submitting only: heavy processes
there are killed). The detection runs as a Slurm job (`cluster/detect_drive.sbatch`).

```bash
# 1. once, on the laptop: SSH key, then log in
ssh-keygen                                              # if you have no key yet
ssh-copy-id <user>@login.mesu.sorbonne-universite.fr
ssh <user>@login.mesu.sorbonne-universite.fr

# 2. once, on the cluster: project + environment
git clone https://github.com/Dvd-Luc/becaProject.git $HOME/becaProject
module avail python                                     # set the exact name in cluster/detect_drive.sbatch
module load python/3.12
python -m venv $HOME/becavenv && source $HOME/becavenv/bin/activate
pip install -r $HOME/becaProject/code/cluster/requirements.txt
mkdir -p $HOME/becaProject/code/logs $SCRATCH/beca/audio
#    and from the laptop (in code/):
scp generations/gen_2/model.tflite <user>@login.mesu.sorbonne-universite.fr:becaProject/code/generations/gen_2/

# 3. per drive, on the laptop with the drive plugged in (resumable: re-run if cut)
rsync -av --partial --prune-empty-dirs --include='*/' --include='*.wav' --exclude='*' \
    /mnt/d/2026_Becacoustic_LPO_BFC_part1/ <user>@login.mesu.sorbonne-universite.fr:/scratch/<user>/beca/audio/D4/

# 4. per drive, on the cluster (in $HOME/becaProject/code)
srun -p std -c 4 --time=1:0:0 --pty bash                # short interactive job: reads every WAV header
python src/survey/detect_drive.py --drive D4 --root $SCRATCH/beca/audio/D4 --dry-run
exit
sbatch --export=ALL,DRIVE=D4,EXTRA="--limit 64" cluster/detect_drive.sbatch   # test job: speed line in logs/
sbatch --export=ALL,DRIVE=D4 cluster/detect_drive.sbatch                      # the whole drive
myqueue; tail -f logs/beca_detect_<jobid>.out           # follow; scancel <jobid> to stop

# 5. on the laptop: fetch the results, rebuild the tables, then commit [DATA]
rsync -av <user>@login.mesu.sorbonne-universite.fr:becaProject/code/data/survey/full/gen_2/ data/survey/full/gen_2/
python src/survey/detect_drive.py --post-only
```

- The source of the rsync is the folder that holds the site folders (the `rel_path`
  column of `files/<drive>_files.csv` is relative to it).
- Files not uploaded yet are skipped with a warning, so a job can start before the upload ends.
  A job that hits the walltime can be submitted again. Both resume where they stopped.
- Code changes: commit and push on the laptop, then `git pull` on the cluster. The job
  log prints the commit it ran.
- `$SCRATCH` is purged after 3 months and is not backed up. Delete
  `$SCRATCH/beca/audio/<drive>` once its results are back; the originals stay on the drives.

### 12. Audit the full-survey events

Step 11 gives thousands of events per drive. The test sets don't say how many of them are
right, because they hold too few field Song and Drumming events. `audit_events.py` draws a random
sample of the events, you judge it blind, and the verdicts give the **precision of all the
events**, with confidence intervals. Do this one drive at a time, as soon as its events exist:

```bash
python src/survey/audit_events.py sample --drive D1 --dry-run   # strata and their populations
python src/survey/audit_events.py sample --drive D1             # draw and freeze the sample
python src/survey/audit_events.py cut --drive D1 --root /mnt/d  # snippets: audit + presence candidates
python src/survey/review.py --queue audit --drive D1            # judge (blind), in several sessions if needed
python src/survey/audit_events.py presence --drive D1           # after the audit: sites still to confirm
python src/survey/review.py --queue presence --drive D1         # judge them (blind), snippets already cut
python src/survey/audit_events.py report                        # precision + presence, every drive so far
python src/survey/audit_events.py report --gen 3                # an earlier generation's audit (generations.audits)
```

- **sample**: each event goes in a stratum and a random sample is drawn per stratum,
  seeded by `review.seed` and the drive. `review.audit_strata` picks the strata:
  - `site_bin` (default, D1 on): class × site × `max_conf` bin (`review.audit_bins`),
    `review.audit_per_site_bin` (3) events each. Every site is heard at low and high
    scores, so precision can be compared between sites and between bins, and one hotspot
    can't fill the sample. `--per-stratum N` draws more for one drive (D2: 5).
  - `site`: class × site, `review.audit_per_site` (5) events each, drawn at random, so
    mostly low scores are heard.
  - `bin`: class × `max_conf` bin, `review.audit_per_stratum` (30) each. Used for D4, to
    choose the thresholds.

  The sample, the population of each stratum and the stratum kind are frozen in
  `data/survey/review/audit_<drive>_{queue,strata}.csv`. `--force` redraws, and only
  while nothing is judged yet.
- **One audit per generation.** The queues belong to the generation in
  `drive_detection.gen`: `audit_<drive>` for gen 2, and `audit_gen<K>_<drive>` after it
  (`review.py --queue audit --drive D` picks the right one). A gen 3 event that gen 2's
  audit already judged gets that verdict copied, so you never judge the same audio twice:
  - "Already judged" means same file, same class, start within 1.5 s, and not Unsure.
  - The copy is marked `copied:<queue>@<time>` in the time column.
  - The sample stays random. Copied verdicts never block `--force`.
  - A site × class confirmed by any earlier generation stays **present**, and is never
    queued for the presence check again.
- **presence**: for each class of `review.presence_labels` (Drumming, Song) and each site
  with events of it: if no verdict confirms the class there yet, the best events not yet
  judged (highest `max_conf`) are queued, up to `review.presence_per_site` (5) judged per
  site. The queue is frozen in `presence_<drive>_queue.csv`. Run it after the audit is judged, so
  sites the audit already confirmed are skipped.
- **cut**: writes the audio of every queued event (audit and presence), with 10 s on each
  side, as a snippet in `data/survey/full/gen_2/audit/snippets/` (gitignored WAVs). It
  reads from the plugged-in drive or from the cluster copy
  (`--root $SCRATCH/beca/audio/<drive>`). Before the presence queue exists, it also cuts
  the presence candidates: the best `presence_per_site` events per class × site outside
  the audit queue. The presence queue only ever takes events among them, so one cut right
  after `sample` covers both queues and the drive is needed once. On the cluster, no drive is needed at all:

  ```bash
  # laptop: commit and push the sample (audit_gen<K>_<drive>_{queue,strata,judgments}.csv)
  # cluster, login node:
  ls $SCRATCH/beca/audio                                     # the audio is purged after 3 months
  cd $HOME/becaProject && mv code/data/survey/full/gen_4 ~/gen_4_cluster_backup   # else git pull refuses to replace them
  git pull && cd code
  srun -p std -c 4 --time=1:0:0 --pty bash                   # then activate the environment
  for d in D1 D2 D3 D4; do python src/survey/audit_events.py cut --drive $d --root $SCRATCH/beca/audio/$d --dry-run; done
  # same line without --dry-run, then on the laptop (in code/):
  rsync -av <user>@login.mesu.sorbonne-universite.fr:becaProject/code/data/survey/full/gen_4/audit/ data/survey/full/gen_4/audit/
  ```
- **review**: the queue is **blind**, so neither the predicted class nor the score is shown. You
  say what each event really is (class, Noise or Unsure).
- **report** (`--split heldout|train` for one split; this needs site strata): an event
  is correct when the verdict is its predicted class (Unsure left out). For gen 3 and
  later, **heldout precision is the number to report**. These generations trained on
  the train sites' audit verdicts, so their train-site precision is optimistic. Precision is given per class × bin, per class, over the events still kept by
  `min_event_conf` ("kept") and overall, each stratum weighted by its population. The 95 %
  CI comes from a bootstrap that resamples sites, because events cluster by site. It also gives:
  - correct / judged per class × site, with a Wilson CI
  - a confusion table (predicted → verdict, judged and estimated events)
  - each site's presence status per class: present, not confirmed or not judged

  Outputs: `results/survey/audit_full_gen2.csv`, `_sites.csv`, `_confusion.csv`,
  `presence_full_gen2.csv`. Run it any time; strata not judged yet are flagged.
- **Call threshold:** the D4 audit gave Call a precision of 0.46 and 0.65 in the 0.5–0.7 and 0.7–0.9 bins, but
  0.97 at ≥ 0.9. So `drive_detection.min_event_conf: {Call: 0.9}` keeps a Call event
  only if its best window reaches 0.9. Windows are still merged from 0.5, so the kept
  events are exactly the audited ≥ 0.9 stratum. Changing it needs only `detect_drive.py --post-only`.
- The sample covers train and heldout sites, which is fine for measuring the frozen model.
  Only train-site verdicts may ever be used to train a later generation.
- The audit gives precision only. Recall still comes from the XC test set.

#### Review packs: the team picks packs, every item judged by two people (nothing to install)

```bash
python src/survey/make_review_packs.py --dry-run          # packs, sizes, which packs share items
python src/survey/make_review_packs.py                    # freeze the packs, write the pages + suivi_lots.xlsx
cp --update=none /mnt/c/Users/<you>/Downloads/verdicts_*.csv data/survey/review/packs/received/   # keep the exports (WSL: Windows Downloads)
python src/survey/import_verdicts.py data/survey/review/packs/received/verdicts_*.csv --dry-run   # check what came back
python src/survey/import_verdicts.py data/survey/review/packs/received/verdicts_*.csv             # import it (answers imported before are skipped)
python src/survey/make_review_packs.py --refill --dry-run # at the end: items still missing answers
python src/survey/make_review_packs.py --refill
python src/survey/make_review_packs.py --arbitration --arbiter "NAME"            # the disagreements, for you
python src/survey/import_verdicts.py data/survey/review/packs/received/verdicts_arb01_name.csv   # your final answers
# packs done again by a third person (same file names: a subfolder, or they would replace the first exports)
mkdir -p data/survey/review/packs/received/third_opinion
cp --update=none /mnt/c/Users/<you>/Downloads/verdicts_*.csv data/survey/review/packs/received/third_opinion/
python src/survey/import_verdicts.py data/survey/review/packs/received/third_opinion/verdicts_*.csv   # logged, no label changed
python src/survey/make_review_packs.py --arbitration --second-look --arbiter R01   # what they contest, back to the arbiter
```

Keep every export as received in `data/survey/review/packs/received/`: not in `packs/` itself, where
every CSV is read as a frozen pack. **Reviewer names stay local**: the exports (`received/`) and the
code table `packs/reviewers.csv` (R01, R02 …, first import first) are gitignored; every file the
import writes (log, `agreement.csv`, judgments `pack:R01+R02@…`, XC `corrections.csv`, arbitration
packs `arbNN_<code>.csv`) holds codes only, and only the local pages, sign-up sheet and console show
names. Back `received/` and `reviewers.csv` up yourself (they are the only link to the names). A second export of the same pack keeps both
files (rename the new one, e.g. `verdicts_A01_2.csv`): the later answer of an item wins.

- **What goes in**, shuffled together so a reviewer can't tell them apart:
  - `audit`: **every** event of the current generation's audit queues, judged by you or not. A gen 3
    verdict copied from gen 2 is the same audio: the gen 2 event is linked and gets the same answer;
  - `recheck`: survey items you labelled with a class of `review_packs.recheck` (Song, since water
    rails were heard as Song) in the other review queues, except the blind `test` queue;
  - `xc`: the Xeno-canto annotations of those classes (`review_packs.recheck_xc`), cut as the label
    span ± 10 s from the recording.

  In December 2026 that is 2,025 gen 3 audit events (991 judged by you, 244 linked to their gen 2
  event), 185 other survey songs and 121 XC song annotations: 2,331 items, fixed at the first cut.
- **Nobody is assigned; each item is in two packs.** Series A (A01–A12) holds every item once, series
  B (B01–B12) every item again (`review_packs.copies`: 2), in equal packs of at most
  `review_packs.per_pack` (200; here 12 packs of ~195, ~1 h 30 and ~25 MB each). Both series are
  cut from one shuffled order (seeded by `review.seed`), B shifted by half a pack: two packs of a
  series never share an item, and each pack shares about half its items with exactly **two** packs
  of the other series (A03 with B02 and B03). One person can do a whole series without hearing an
  item twice. Packs are frozen in `data/survey/review/packs/<pack_id>.csv` (with your previous
  verdict, never shown); `--force` cuts them again, only while no answer came back.
- **One round per audited generation**, in the same folder. `review_packs.rounds` gives each its first
  series letter (gen 3: A + B, gen 4: C + D), so the same commands cut, refill and import every round.
  A later round holds the audit events two people have not settled yet (an event whose copied verdict came
  from a pack is left out, one copied from your own verdict goes in) and no `recheck` / `xc` item. Gen 4:
  530 of 813 events, 6 packs of ~177. Its sheet is `suivi_lots_gen4.xlsx`.
- **Sign-up sheet** `results/survey/review_packs/suivi_lots.xlsx` (Calc, Excel, Google Sheets): one
  row per pack with clips, minutes, « Ne pas faire aussi » (the two packs sharing its items),
  « Pris par », « Terminé » (Oui/Non) and an « Alerte » formula that turns the row red when the same
  name (case and spaces ignored) is written on a pack to avoid; green when done; a « Mode d'emploi »
  sheet. Upload it with the pages. Rewritten when packs are added; names already typed are kept.
- **The page** (`results/survey/review_packs/<pack_id>.html`, gitignored) is one file. It opens by
  double-click, offline, on a computer or a phone, in French (English switch). Under the name box it
  says which packs not to take as well (« Ce lot partage des extraits avec B02, B03… »). Each clip
  comes with its spectrogram (0–8 kHz) and the span to judge in a white box. Answers: Drumming /
  Song / Call / Other sound / **Water rail** / Unsure (keys 1–6, ← →, space to play). Verdicts are
  kept in the browser; **Export my verdicts** (name required, always the same one) downloads a CSV.
  Reference examples are never packed items: `review_packs.references` (kind → item_id), else the
  best gen 2 audit event judged correct per class, never for a class being re-checked (set a song
  you are sure of). `review_packs.show_references: false` (current setting: the reviewers are
  specialists) leaves them out. Pages are rebuilt only when missing: delete the `.html` files
  and run the script again (frozen packs and the MP3 cache are reused).
- **Blind:** the page shows a pack item number (A01-001) only, never the item id, site, date,
  predicted class, score or your previous verdict, and holds no position.
- **Import** (`import_verdicts.py`; every answer goes to `data/survey/review/packs/verdicts_log.csv`,
  water rails kept as such, stored as Noise):
  - first answer of an item: logged, nothing stored;
  - an answer from the **same name** as the item's first answer: logged as `same reviewer`, not
    counted; the item still needs someone else;
  - second answer, **same** as the first (water rail = other sound): the consensus **wins over your
    verdict**: appended to the item and its linked gen 2 event (`pack:<A>+<B>@<time>`), or, for an
    XC annotation, the label text is rewritten if it changed (logged in
    `data/annotation_labels/corrections.csv`). Both Unsure → Unsure (left out everywhere);
  - second answer, **different**: disputed. A survey item and its linked event get `Unsure`
    (`disputed:<A>+<B>@…`), so the report, the dashboard and `make_generation.py` leave it out until
    you decide; an XC annotation only goes to the log;
  - the summary prints items done, packs not back, items to refill, your earlier verdict → final
    answer per class, and the agreement between reviewers (share agreeing with a Wilson 95 % CI,
    Cohen's kappa with a seeded item bootstrap) overall and for pairs sharing ≥ 20 items, all
    pairs in `data/survey/review/packs/agreement.csv`;
  - re-importing a file adds nothing; a pack item answered differently by the same person after its
    import keeps its first answer;
  - **third opinion**: an answer to an item that has its answers already, by someone who did not judge
    it yet, is logged as `extra` and changes no verdict and no label. It measures the labels: agreement
    with each earlier listener and with the final labels (pairs `… (third)` of `agreement.csv`; the
    `all` row stays the two answers of the design), and the arbitrated items it contests
    (`packs/arbiter_disagreements.csv`: the three answers, the decision, the second look).
- **Refill** (`--refill`, when no more answers are coming): items still lacking answers from two
  different people while all their packs are back (skipped clips, same name twice) go in new packs
  C01, … (next letter each round), whose page and sheet row say who must not take them (the names
  already on those items). An item that got no answer at all needs a second round.
- **Arbitration** (`--arbitration --arbiter NAME`): one page with the disagreements, not blind: it
  shows both reviewers' answers (« Anne : Chant · Ben : Râle d'eau »), not your earlier verdict.
  Your final answer is appended (`arbitrated:<name>@…`), or rewrites the XC label text (another
  sound or water rail → `Noise`, Unsure → `Unsure`, which `make_training_clips.py` skips). Then:
  `audit_events.py report` (gen 3 and gen 2: linked gen 2 verdicts change too), `build_viz.py` and a
  new generation. If XC labels changed, `outputs/clips` must follow before training; the options the
  clips were first cut with are not recorded, so fix only the clips of the corrected labels
  (`metadata.csv` gives each clip's source call) rather than re-cutting everything.
- **Second look** (`--arbitration --second-look --arbiter NAME or CODE`): one page with the arbitrated
  items a third listener contests, train sites and XC only (test-site ones stay in
  `arbiter_disagreements.csv`, never sent). It shows the three answers with their names, and not what
  was decided the first time. Import it like any arbitration: the last decision wins, and it reaches
  the linked gen 2 event and every copy of the verdict in a later generation's audit.
- **Test sets are not re-judged** (survey `test` queue, XC test labels): correcting a blind test set
  after its results are known breaks the test-set rule; that is a separate, explicit decision.
- Needs `openpyxl` in the venv (`pip install openpyxl`, laptop only) for the sign-up sheet.

### 13. Visualise the full survey (local page)

```bash
python src/survey/build_viz.py --dry-run   # matched positions, counts, status (prints no position)
python src/survey/build_viz.py             # writes results/survey/viz/full_gen4.html (~10 MB)
python src/survey/build_viz.py --no-overlap   # the same without the Song & Drumming panel: full_gen4_no_overlap.html
```

Run `audit_events.py report --split train` and `--split heldout` first, so the page can show precision.

This writes **one self-contained HTML file** (~10 MB). Open it by double-click: no server.
It works on a phone too: filters in a drawer, a sticky section bar, tap for details.
Explanations are folded behind the **i** next to each panel title, as bullet points that
name each statistical method, and each panel's SVG / PNG / CSV downloads are in its
**Export** menu. The page opens **in French**; the **FR | EN** switch at the top changes every
text, date and number format (remembered in the browser). CSV and GeoJSON columns stay English.
Data, d3, d3-tile, the département outlines and the audio examples are inlined.

- **Thresholds:** the viewer picks the threshold per class (0.5 / 0.7 / 0.9; ● marks the
  survey thresholds). The page opens with `viz.thresholds` (Drumming 0.7; other classes at
  their survey threshold), and **Default thresholds** goes back to them.
- **Detections checked:** the class tiles, the site card and the map and presence tooltips say how
  many detections at the chosen threshold were checked by listening, and how many were right
  (every verdict on the current generation's detections: audit, presence, copied and team packs). Every view is recomputed, and the audited precision at that
  threshold is shown for heldout sites (train in smaller type).
- **Reliability:** a "How reliable" panel shows precision by score bin (heldout and train
  sites, with CIs), precision per site at the chosen threshold, and what the false detections
  were. Per site, its own audit verdicts are pulled toward the class × bin value (2
  pseudo-verdicts: Beta-binomial empirical-Bayes shrinkage, 95 % credible interval), so a
  site with few verdicts isn't over-trusted. ✕ ("unreliable" / « peu fiable ») marks a site where fewer
  than half of the detections checked are estimated right (≥ 3 verdicts); the export panel's info explains it too. The map has an **All detections / Estimated real**
  switch: "estimated real" counts each detection for the audited precision at its site and
  score (10 detections where 8 of the 10 checked were right ≈ 8 real). The site card and the
  tiles give these counts with 95 % intervals ("≈ 46 estimated real [39–51]"). They rely on
  the audit, so rebuild the page as you judge. Precision by score bin is the audit's
  stratified (population-weighted) estimate with a cluster bootstrap over sites. The table below
  (what the detections were) follows the chosen threshold: random audit verdicts of the strata at or
  above it, each weighted by its stratum's population, as `audit_events.py report` (at 0.5 it equals
  `audit_full_gen<K>_confusion.csv`).
- **Review list:** click or tap evenings in the site panel's chart to collect site × evening
  recordings. **Export list (CSV)** gives one row per detection: drive, file path, file
  start, class, start and end in the file, clock time, score, and whether it's kept at the
  thresholds. The list is remembered in the browser.
- **Song & Drumming together:**
  - **Same evenings:** do two classes share site-evenings more than expected if independent?
    The expectation is computed within each site × period (selectable: 1, 2 or 4 weeks, or the
    whole season; 2 weeks by default). Test: Mantel–Haenszel-type stratified test of
    independence (hypergeometric variance per stratum, z, two-sided). The ratio's 95 % interval
    is a cluster bootstrap over sites (sites drawn with replacement, all their evenings kept
    together). Drumming + Song is compared with Drumming + Call by a paired cluster bootstrap.
  - **Close in time:** the gap from each Song (or Call) to the nearest Drumming (bars), against
    the gaps with the times of another evening at the same site and period (dashed line).
    Test: Monte Carlo randomisation test (restricted permutation, 1,000 draws, one-sided,
    p = (k + 1) / 1001 on the median gap). That reference keeps each class's usual time of
    night: a uniform-random null would wrongly flag their shared evening peak.
  - **Site by site:** for each site with both classes, a forest plot (observed ÷ expected shared
    evenings, grey band = the middle 95 % chance gives at that site, hollow dot = the Drumming +
    Call control, diamond = all tested sites) and a table (evenings, ratio, p, q, control, gap in
    time, display spans, precision). Only sites where both classes are confirmed by listening and
    neither is flagged unreliable (✕) are tested. The test is exact: the Song evenings are placed
    at random among each period's recorded evenings (hypergeometric per period, combined =
    Fisher's exact test over several periods), one-sided, with Benjamini–Hochberg q over the
    sites. **Repeated display** = Drumming on two evenings ≥ 7 days apart and Song too, after the
    breeding-evidence codes of the European bird atlases (EOAC code 4: territorial behaviour on
    two days a week or more apart; the week rules out birds on passage). Its own Export menu
    gives the forest plot as SVG / PNG and the table as CSV.
- **Export & report:**
  - Pick classes, départements, period, a presence rule and minimum counts, and the
    coordinate precision (exact / ~1 km / ~10 km / none; WGS84 + Lambert-93).
  - Download the site table as CSV or GeoJSON, or open a printable report in French or
    English (print or save as PDF), with criteria, method, audited precision, key figures,
    a summary per département and the site table.
  - Exact coordinates carry a confidentiality notice.
- **Audio:** one 8 s example per site × class, with a spectrogram, in the site card.
  "Verified" means you judged that event correct. Clips are cut from the audit
  snippets (no drive needed) and cached in `results/survey/viz/audio_gen<K>/`.

Linked views:
- **Map:** bubble area = kept events per hour recorded. Fill = presence status from
  your verdicts. Zoom and pan, one button per département. **Base map** (off by default):
  Plan IGN, aerial photo, relief, land cover (CORINE 2018) or wetlands and water
  (CORINE HR 2015). It is loaded from IGN's Géoplateforme only when chosen, so it needs
  internet; IGN then sees which tiles are shown, never the site positions.
- **Selected site:** events per hour evening by evening; hatched evenings had no
  recording. Scroll to zoom the dates, drag to pan, "Reset zoom".
- **Presence and activity by site** (one panel, three views): **Status** per site × class from your
  verdicts, or detections per hour recorded per **Month** or per **Week** (one colour scale, hatched =
  no recording); the grid stretches to the page width. Sites are grouped
  by **département**: the code in the site name (`_25_` = Doubs), or for names without
  one (the RNNSG sites), the département holding the position. Labels read
  "commune · recorder" (`Sainte Colombe · 041`).
- **Time from sunset:** read from the recorders' schedule, not the clock. Each evening is
  two one-hour files from sunset (`viz.schedule_start_min: 0`): the first file starts at
  sunset in the recorder's own clock (checked against computed sunsets, median +1 min;
  most clocks stayed on UTC+1 after the March time change). Events are placed from the
  evening's first file start. Set-up tests (before noon, shorter than 30 min) are left
  out; a single-file evening is matched to its neighbours as file 1 or file 2. 5-min
  bins, 2 or 1 min when zoomed in.
- **Season overview:** all sites pooled, events per hour each week, and the number of
  sites recording. Per site, two views: **Detections** (the recording period, one dot per
  evening with detections, sized by their number, and the total) or **Curve** (detections
  per hour recorded, 7-day rolling, one square-root scale for all sites, so sparse sites
  stay flat). A ring marks a first or last detection within 3 days of the recording's edges.
  Click or tap a site's row at a date to add that evening to the review list (as in the site
  panel; evenings in the list are outlined). Zoom on dates with the − + ◀ ▶ buttons or Ctrl + wheel
  (trackpad pinch), drag to pan; the plain wheel keeps scrolling the page.

Each view has **SVG / PNG / CSV** buttons (map exports embed the base-map tiles, © IGN).
Re-run the script after each new drive or audit.

- **Microphone positions are sensitive** (snipe breeding sites) **and never leave this computer.**
  - The GeoPackages (`viz.sources`, copied to `code/data/geo/`) and the page are gitignored.
  - The script never prints a position.
  - Don't upload the page or map exports anywhere. `viz.round_coords` can blur the positions written into the page.
  - Only `data/geo/departements.geojson` (public outlines, france-geojson / Etalab
    Licence Ouverte, rounded to 0.001°) is committed.
- Positions are matched to `sites.csv` by the exact site name (`Station` column), or else
  by the recorder number (`MIC011`, `Mic049`).
- Needs `pyproj` (Lambert-93 → WGS84) in `.becavenv`.

### 14. Sound atlas: find more like this (BirdNET embeddings)

```bash
python src/survey/sound_atlas.py embed --source judged --dry-run   # windows to embed
python src/survey/sound_atlas.py embed --source judged             # every judged window + measures (minutes)
python src/survey/sound_atlas.py search --query <item_id> --name rails   # most similar items
python src/survey/sound_atlas.py clusters                         # groups of judged false positives
python src/survey/sound_atlas.py listen                           # hear each group, name its sound (GUI)
python src/survey/sound_atlas.py map --dry-run                    # items and media to build
python src/survey/sound_atlas.py map                              # local page: judged items + detections
python src/survey/sound_atlas.py map --search rails             # ... with that search drawn on it
python src/survey/sound_atlas.py figure --search rails          # one image explaining the search
python src/survey/sound_atlas.py embed --source detections --drive D1 --root /mnt/d   # every detection
python src/survey/sound_atlas.py search --query <item_id> --name rails --scope detections --queue
python src/survey/sound_atlas.py clips --name rails --drive D1 --root /mnt/d   # its event clips, per drive
python src/survey/review.py --queue atlas --name rails             # judge the queue (blind)
```

Every 3 s window gets BirdNET's embedding (1,024 numbers from its base model; same audio
handling as BirdNET). Windows that sound alike have close embeddings, whatever class the
model gave them. `embed --source judged` covers every judged window (train queues, the
audit and presence snippets of every audited generation, the XC training clips) but never
the three test sets. `embed --source detections` takes the best windows of every event of
the plugged-in drive and writes the map media of its train-site events (a 5 s MP3 and a
small spectrogram each). Every window also gets **acoustic measures**, on the audio
BirdNET reads: peak frequency, bandwidth, level, contrast (how much a sound stands out of
the background), pulse rate (pulses or wing beats per second, from the amplitude envelope)
and entropy (0 = pure tone, 1 = white noise). They describe the whole 3 s window,
background included.

- `search` ranks items by similarity to an example (an atlas item, or any audio file)
  → `results/survey/atlas/search_<name>.csv`. With `--queue` (detections only) the
  train-site results become a frozen review queue `atlas_<name>`, judged blind with
  `review.py --queue atlas --name <name>` and read by `make_generation.py` as training
  material. **Heldout items may be explored, never queued**, and atlas verdicts never
  estimate precision (they are chosen on purpose). The queue's event clips (event +-
  `atlas.context_s`) are cut from the drives: `--drive D --root <mount>` on the search, or
  `clips --name <name> --drive D --root <mount>` later, once per drive (it says which
  drives are still missing).
- `clusters` groups judged false positives by sound (HDBSCAN): `clusters.csv` lists the
  train-site items nearest each group's centre, to listen to.
- `listen` opens one window per group: the spectrograms of those 5 items (the 3 s window
  between cyan lines, 1 s either side). Keys `1`-`5` (or a click) play one, `Space` all,
  `m` shows 5 other items of the group (to check it is one sound), `Enter` types the
  name (`Enter` saves), `n` / `b` next / previous group, `q` quits. The name is saved for
  every item shown in `cluster_names.csv` (append-only, last row per item wins), so it
  survives a new `clusters` run that renumbers the groups; `clusters.csv` and the map
  show it. Heldout items are never shown, so a group seen only at heldout sites cannot be
  named: what fools the model at the blind sites must not steer what we collect.
- `map` writes one local page, `data/survey/atlas/map.html` (gitignored: site names),
  with a switch between the **judged items** and the **detections** (each embedded drive).
  Buttons switch between layouts (`atlas.map`): **t-SNE, PCA (ACP) and UMAP, in 2D and
  3D** (2D: scroll to zoom, drag to pan; 3D: drag to rotate, scroll to zoom).
  - **Colours**: verdict, predicted class, false-alarm cluster (with the names from
    `listen`), *neighbours disagreeing with the verdict* (a possible label error), source,
    split, drive, generation, BirdNET score, time of day, day of year, and each acoustic
    measure (one-hue scale over the 5-95 % range). Click a legend name to pick those
    items out.
  - **Filters**: source, split, verdict, predicted class, site.
  - **Click a point**: its details, 5 s of audio and a spectrogram (0-8 kHz), its 10
    nearest items (in the full embedding, not on the map; ringed and numbered on it), for
    a detection its 5 nearest judged items (what the sound is like), and commands to copy:
    `search ... --queue`, `review.py --item`, `listen --cluster K`. Heldout items have no
    audio, no spectrogram and no command. Re-judging items *because the atlas flags them*
    biases the train-site precision estimates (the heldout ones are untouched).
  - Media are small files next to the page, in `data/survey/atlas/media/<scope>/`: one 5 s
    MP3 at a constant `atlas.media.mp3_kbps` (16 kbps: ~10 KB, keeps 0-5.5 kHz) and one
    16-grey PNG (~3 KB) per train-site / XC item; `media.json` records the settings and a
    change rewrites them. `items_<scope>.csv` next to the page lists every item with its
    verdict, context, measures and coordinates in each layout (for R / Python).
  - Each layout says how much it keeps: the share of each item's 10 nearest neighbours
    still nearest on the map (comparable across methods); for PCA also the share of the
    variance its axes keep and what each axis follows (Spearman rho with the measures,
    time and score; descriptive: the items of a site are not independent). On the judged
    atlas (2026-12-07):

  | | 2D | 3D |
  |---|---|---|
  | t-SNE | 49 % of neighbours | 52 % |
  | UMAP | 39 % | 43 % |
  | PCA | 7 % (12.8 % of the variance) | 12 % (17.7 %) |

  PCA is the honest global view (straight axes) but blurs neighbourhoods; t-SNE and UMAP
  keep neighbourhoods and bend everything else (their axes and the distances between
  groups mean little). UMAP packs each Xeno-canto recording into its own island: clips
  of one recording sound alike, which is why the folds are split by recordist. Layouts are
  cached in `data/survey/atlas/projections/`: the first run takes ~4 min, later ones
  seconds (recomputed when items change, or `--force`). `--search <name>` draws a search
  on it: the seed and its 20 nearest items, numbered.
- `figure --search <name>` writes `search_<name>.png` (gitignored): the map with the seed
  and its 20 nearest items, the similarity of every item to the seed, and the spectrograms
  of the seed and its 5 nearest items. `search_<name>.csv` starts with the seed (rank 0).
- Embeddings, measures, media and the page live in `data/survey/atlas/` (gitignored);
  `settings.json` records the model and audio settings, and a change stops the run
  (`--force` re-embeds); `measures.json` the measure settings (a change re-measures).
  Re-run `embed --source judged` after new verdicts (an import, a correction): it embeds
  only the new windows and refreshes the verdicts of the others (seconds).

### 15. Mixtures: Drumming and Song in the same window

A **mixed window** is a 3 s window where both Drumming and Song are present, according to
the labels (not the model). On the XC test, the models find both in only 2 % of the 41
mixed windows, and mostly miss the Drumming (`evaluate.py --testset xc` →
`results/survey/compare_xc_mixtures.csv`, step 10). Every training clip carries one class:
a window holding more than 1.5 s of another class is rejected when clips are cut, and one
holding less is labelled with its own class only. Drumming may also have been labelled
alone where Song was audible: a second labelling pass checked it.

**Outcome (2026-12-08):** 4.6 % [0, 9.3 %] of the Drumming boxes gained Song, under the
10 % gate, so the XC test set stays as it is. No model is trained on mixtures. A bout lasts
longer than 3 s, so the sound the model drops in a mixed window shows in the neighbouring
windows. Presence, shared evenings and closeness in time therefore come from the separate
Drumming and Song detections (step 13). A classifier cannot count birds either way. The known
cost is a slight undercount of Drumming windows where Song overlaps it. The pass's label fixes
reach training through corrected clips (step 3, `update_clips.py`).

**Second labelling pass** on the training recordings (33 with Drumming boxes first, then 16
with Song only, in a seeded order):

```bash
python src/training/mixture_pass.py list --dry-run   # what would be reopened
python src/training/mixture_pass.py list             # freeze the list + a copy of the labels (before/)
python src/tools/annotator.py --only data/mixture_pass/list.csv   # reopen them; resumable
python src/training/mixture_pass.py status           # progress
python src/training/mixture_pass.py report           # change log + shares (95 % CI by recordist)
```

- In each recording, wherever Song is audible inside or next to a Drumming box, add a Song
  box over it (boxes may overlap); the same for Drumming inside Song stretches. An undecidable
  stretch gets an `Unsure` box (key 5). Save with `s` even when nothing changed: the
  recording is then counted as checked (`list_done.csv`).
- `report` compares each checked recording with its copy in `before/`: boxes added or
  removed (`changes.csv`), and the share of Drumming boxes that gained a Song box (by count
  and by seconds), with a 95 % interval from resampling recordists.
- **XC test v2 decision**, fixed before the pass (`mixtures.v2_gate`: 0.10): if at least 10 %
  of the Drumming boxes gain Song, the blind XC test recordings get the same pass into a
  separate labels folder (test set v2, recorded in HISTORY.md); otherwise the test set stays
  as it is.

---

## Script reference

All paths relative to `code/`.

| Script | Stage | Reads | Writes |
|---|---|---|---|
| `src/tools/recording_fetch_xc.py` | 1 fetch | XC API (`XC_API_KEY`) | `data/xc_gallinago_gallinago/` |
| `src/tools/annotator.py` | 2, 10, 15 annotate | XC audio + metadata, `project.yaml`; `--only`: a frozen list | `data/annotation_labels/*.txt` (or `data/xc_test/labels/`), status CSV; `--only`: `<list>_done.csv` |
| `src/tools/annotation_tools.py` | 2 annotate, 10 sample | metadata, label files | `annotation_status.csv`, batch folders, `data/xc_test/sample.csv` |
| `src/training/label_stats.py` | 2–3 | label files, metadata, clip metadata | console summary |
| `src/training/make_training_clips.py` | 3 clips | audio + labels | `outputs/clips/` |
| `src/training/update_clips.py` | 3 clips | `outputs/clips` (v1), current labels, change logs (`mixture_pass/changes.csv`, `corrections.csv`) | `outputs/clips_v2/` (clips, `metadata.csv`, `changes.csv`, `settings.json`) |
| `src/training/make_folds.py` | 4 folds | clip + XC metadata | `outputs/folds/fold_K/`, `fold_stats.csv` |
| `src/training/birdnet_training.sh` | 4 train | `outputs/folds/` | `models/fold_K.tflite` |
| `src/training/model_analysis.sh` | 4 evaluate | folds + models | `models/preds/fold_K/` |
| `src/tools/confusion_matrix.py` | 4 evaluate | folds + predictions | confusion-matrix CSV |
| `src/training/run_learning_curve.py` | 5 learning curve | clip + XC metadata | `outputs/lc/`, `models/lc/` |
| `src/training/plot_learning_curve.py` | 5 learning curve | `models/lc/`, `outputs/lc/` | `results/lc/` |
| `src/survey/sample_clips.py` | 6 sample | a survey drive | `data/survey/{plan,clips}/`, `sites.csv`, `manifest.csv` |
| `src/survey/detect.py` | 7 detect | manifest, clips, model | `data/survey/detections/` (or `generations/gen_K/detections/`) |
| `src/survey/detect_drive.py` | 11 full survey | a survey drive, `sites.csv`, a generation | `data/survey/full/gen_K/` (`files/`, `raw/`, `events.csv`, `file_summary.csv`) |
| `src/survey/audit_events.py` | 12 audit | full-survey `events.csv` + `files/`, a drive, audit judgments | `data/survey/review/audit_<drive>_{queue,strata}.csv`, `data/survey/full/gen_K/audit/snippets/`, `results/survey/audit_full_gen<K>*.csv` |
| `src/survey/make_review_packs.py` | 12 audit (team, 2 per item), label re-check | review queues + judgments, snippets, XC labels + audio | `data/survey/review/packs/<pack_id>.csv`, `results/survey/review_packs/<pack_id>.html` + `suivi_lots.xlsx` (gitignored) |
| `src/survey/import_verdicts.py` | 12 audit (team, 2 per item), label re-check | exported pack verdicts, frozen packs, review queues | `data/survey/review/*_judgments.csv` (appended), `packs/verdicts_log.csv`, `packs/agreement.csv`, `packs/arbiter_disagreements.csv`, XC label files + `corrections.csv` |
| `src/survey/sound_atlas.py` | 14 atlas | judged queues + snippets, XC clips; full-survey events + the drive | `data/survey/atlas/` (gitignored: embeddings, measures, map page + media, item tables), `results/survey/atlas/` (search, clusters, cluster names), `review.dir/atlas_<name>_queue.csv` + its event clips |
| `src/training/mixture_pass.py` | 15 mixtures | training label files, XC metadata, `list_done.csv` | `data/mixture_pass/` (`list.csv`, `list_settings.json`, `before/`, `changes.csv`), `results/mixtures/label_pass.csv` |
| `src/survey/build_viz.py` | 13 visualise | full-survey tables, audit/presence results, microphone GeoPackages | `results/survey/viz/full_gen<K>.html` (local only) |
| `src/survey/review.py` | 8 review, 12 audit | detections, manifest, clips (or audit snippets) | `data/survey/review/` |
| `src/survey/make_generation.py` | 9 train | train judgments, XC clips | `generations/gen_K/` |
| `src/survey/evaluate.py` | 9, 10 compare | test judgments or XC test labels, generations | `results/survey/`, `gen_K/{test,xc}_scores.csv` |
| `src/tools/make_demo.py` | presentation | review queues + packs (never shows a packed item), XC labels, result CSVs | `results/survey/review_packs/demo/` (gitignored): `DEMO.html`, demo `review.py` queue, `demo_config.yaml` (section `annotator_demo`), answer keys, `figures/<lang>/`; talk notes in `docs/presentation_2026-12.{en,fr}.md` |
| `src/tools/make_talk_kit.py` | presentation | review queues + packs, sound-atlas clusters, XC labels (training, test sample shown only), sites + positions (département only), file lists, generations, compare CSVs | `../presentation/` (gitignored, config `talk_kit`): `sons/` (WAV + spectrogram per example, `sons.csv` frozen picks), `carte/` (sites per département), `campagne/`, `xeno-canto/`, `figures/` |
| `src/tools/project_status.py` | all | queues, packs, generations, full-survey folders, result files | console: where each stage stands, stale outputs (`--problems`: only what needs action) |
| `src/tools/make_report.py` | all | result CSVs, judgments, packs, HISTORY.md, session log (full version) | `results/report/progress_{full,share}.pdf` (+ `.html`, `archive/`; gitignored), `metrics.csv`, `examples.csv`; `--figures DIR`: chart SVGs |
| `src/tools/check_commit.py` | git | staged changes (or `--all` tracked files), local reviewer table | nothing (refuses the commit); `--install` writes `.git/hooks/pre-commit` |
| `src/common/config.py` | all | `config/project.yaml` | – |
| `src/common/io.py`, `labels.py`, `stats.py` | all | – | shared helpers (CSV IO, Audacity labels, Wilson interval, Cohen's kappa) |
| `src/common/colours.py` | all figures and pages | – | class colours: drumming blue, song orange, call green (the dashboard CSS must match; a test checks) |

---

## Tests, commit guard, status, report and book

**Tests** (`code/tests/`, run from the repo root or `code/`):

```bash
pytest               # unit tests (synthetic data) + data tests (your local data): < 1 min, one summary line
pytest -m slow       # whole-repo privacy scan, pack pages, full-survey events rebuilt from raw
pytest -m browser    # dashboard and pack pages in headless Chrome (Windows chrome.exe from WSL)
pytest --lf          # only what failed last time
```

Tests are quiet: a passing run prints one line. A failing comparison gives a count and a
few differences, and writes the full list to `code/tests/_failures/<name>.txt`. The data
tier checks that committed results are reproduced (`compare.csv`, `compare_xc.csv`, gen 3's
training set with `make_generation.py --as-of`, `events.csv` from raw) and the
experiment-hygiene rules on the real files (train-site clips only, no XC test recordist in
training, queue ids unique, the test set never re-judged, the frozen heldout audit test
set, one row per clip file, no XC label `Other`, packs and reviewer codes).

**Commit guard**: `python src/tools/check_commit.py --install` (once) makes git run it
before every commit. It refuses audio, images, models, Claude files, microphone positions,
the dashboard and pack pages, the local reviewer table and received exports, and any added
line naming a reviewer (reported by code). `--all` audits every tracked file. A deliberate
exception: `git commit --no-verify`.

**Status**: `python src/tools/project_status.py` shows where each stage stands (generations,
full survey per drive, audit, packs) and which outputs are older than their inputs;
`--problems` prints only what needs action.

**Progress report**: `python src/tools/make_report.py` (run at the end of each work session)
builds `results/report/progress_full.pdf` (for you: site names, recent session notes) and
`progress_share.pdf` (to share: sites as "site 041 (25)", no notes; the build stops if a
site name is left). Both hold progress over time, models across generations, field
results, the team review and spectrogram examples, then HISTORY.md. `metrics.csv` keeps key
numbers per build date; `examples.csv` freezes the example gallery (`--force` redraws).

**Book**: `docs/book/` holds a handbook for whoever takes the project over, in English and
French (chapters in `en/`, `fr/`, figures from `make_report.py --figures`). It is written
and updated chapter by chapter with the `/book` skill of Claude Code, and built with
`python ~/.claude/skills/book/build_book.py` (from the repo root) into
`docs/book/build/book_{en,fr}.pdf`; `--stale` lists the chapters whose sources changed.

---

## Documentation site

Every module, function and class has a Google-style docstring (arguments, return values,
errors). To browse them as a website with search, from `code/`:

```bash
pdoc --docformat google src/common/*.py src/survey/*.py src/tools/*.py src/training/*.py
```

This opens http://localhost:8080; the page reloads when a file is saved, and Ctrl+C
stops the server. Add `-o docs/` to write a static HTML copy instead. Only Python files
are documented: the YAML, shell scripts and data are not.

---

## Good to know

- **Run from `code/`**: all default paths are relative to it.
- **Label files:** lines starting with `\` (Audacity frequency ranges) are skipped, and
  decimal commas are accepted. Keep the label names consistent, since they become class
  folders.
- **Frozen plans and queues:** `data/survey/plan/<drive>_*.csv` and
  `data/survey/review/<queue>_queue.csv` are reused as they are. Delete them on purpose
  to resample.
- **heldout sites** are only used by the test queue and `evaluate.py`;
  `make_generation.py` refuses their verdicts.
- **XC test recordists** (`data/xc_test/sample.csv`) are never annotated for training;
  `make_generation.py` refuses their clips.
- **Changing the detection model or overlap** invalidates `detections/raw/`: `detect.py`
  stops rather than mixing results (`--force` re-runs everything).
- **`confusion_matrix.py`** writes to its third argument, so give it a `.csv` path; it
  refuses anything else.
