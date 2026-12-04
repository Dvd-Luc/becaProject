---
title: "Configuration reference"
chapter: 'B'
status: written
sources:
  - code/config/project.yaml
---

All settings live in `code/config/project.yaml`. Paths are relative to `code/`. Command-
line options only override a setting or choose a subset. This appendix goes through the
sections in file order; the values are those of December 2026.

## How the config is read

Survey and tool scripts call `common/config.py: load()` and read their own section. The
training scripts of chapter 4 read nothing from it (the `learning_curve` section only
records what was used). `annotator.py` merges `viewer` with `annotator` (or the section
given by `--section`) and refuses unknown keys there.

::: warning
Settings that define frozen things (the site split, samples, test sets, queues) must not
change under them. The scripts check: a changed setting under a frozen file stops the run.
Change them only to start something new, and record it in HISTORY.md.
:::

## Section by section

**Top level**: `classes: [Drumming, Song, Call]`, the model's classes (everything else is
Noise); `label_map: {Other: Noise}`.

**`xc`** (Xeno-canto data): `audio_dir`, `metadata_csv`, the column names (`file_col`
`file-name`, `rec_col` `rec`, `q_col` `q`, `type_col` `type`), `labels_dir`
(`data/annotation_labels`), `clips_dir` (`outputs/clips`).

**`viewer`** (spectrograms in the annotator and the review window): `n_fft` 1024,
`hop_length` 256, `f_min` 0, `f_max` 10000 Hz, `view_seconds` 20, `db_range` 70, `cmap`,
`normalize_playback`, optional `backend`.

**`annotator`**: the training annotation folders and CSV, `status_file`, `group_cols`
(`[rec]`, for caps per recordist), `categories` (keys 1, 2, 3 ...), `exclude_csv` (the XC
test sample: its recordists are never queued).

**`xc_test`**: `dir` (`data/xc_test`), `seed` 21, `strata` (`drum` 25, `song` 30,
`random` 30, by XC `type` keyword), `max_per_recordist` 2, `max_length_s` 300,
`max_recordist_recordings` 10.

**`annotator_xc_test`**: as `annotator`, for the test sample: `labels_dir`
`data/xc_test/labels` (never the training folder), `only_csv: true`, `show_tags: false`
(blind).

**`learning_curve`** (a record, not read): 5 folds, fold seed 42, fractions 0.25 to 1.0,
subset seeds 0 to 2, output folders.

**`survey`**: `drives` (D1 to D4 and their mount points), `audio_globs` (`*/*.wav`,
`*/Data/*.wav`; the first folder is the site), `filename_pattern` (date and time),
`sampling` (seed 123, 3 periods, 20-minute clips, `file: random`), `split` (seed 7,
`fractions` train 0.75 / heldout 0.25, within each drive), `dir` (`data/survey`).

**`detection`** (the 20-minute clips): `model` (`models/final/gallinago_v0.tflite`), `dir`
(`data/survey/detections`), `raw_min_conf` 0.1, `min_conf` 0.5, `overlap` 0,
`merge_gap_s` 3, `max_events_per_clip` (none).

**`drive_detection`** (the full survey): `gen` 3, `dir` (`data/survey/full/gen_3`),
`raw_min_conf` 0.1, `min_conf` 0.5, `overlap` 0, `merge_gap_s` 3, `min_event_conf`
(Call 0.9, Song 0.7), `threads` 10 (about 1 GB of RAM each), `batch_size` 16,
`stall_min` 15.

**`review`**: `dir` (`data/survey/review`), `seed` 11, `context_s` 10;
train queue: `events_per_class` 100 over `conf_bins` 0.35 / 0.5 / 0.7 / 1.0,
`background_per_clip` 1; test queue: `test_bins` 0 / 0.1 / 0.35 / 0.5 / 0.7 / 1.0,
`test_per_bin` 80; audit: `audit_strata` (`site_bin`), `audit_per_site_bin` 3,
`audit_per_site` 5, `audit_bins` 0.5 / 0.7 / 0.9 / 1.0, `audit_per_stratum` 30,
`audit_boot` 1000; presence: `presence_labels` (Drumming, Song), `presence_per_site` 5.

**`review_packs`**: `dir` (frozen packs and logs), `out` (pages, gitignored), `per_pack`
200, `rate` 16000 Hz, `copies` 2, `boot` 1000, `show_references: false`, `recheck`
(`[Song]`), `recheck_xc: true`, `references` (none set).

**`viz`** (the dashboard): `sources` (the microphone GeoPackages, gitignored),
`departements`, `template`, `d3`, `d3_tile`, `schedule_start_min` 0 (the first file starts
at sunset), `round_coords` (none), `thresholds` (Drumming 0.7 when the page opens), `out`
(`results/survey/viz/full_gen3.html`, gitignored), `overlap: true`.

**`generations`**: `dir` (`generations`), `train_seed` 1, `max_windows_per_item` 3,
`audits` (2 and 3: each audited generation's raw folder), `eval_thresholds` 0.35 / 0.5 /
0.7, `audit_test` (floors Drumming 0.5, Song 0.5, Call 0.9; `as_of` 2026-11-25T17:53:57:
the frozen heldout audit test set).

**`report`**: `dir` (`results/report`), `examples_per_class` 2, `seed` 7,
`session_entries` 3, `session_log` (`../.claude/session-log.md`).

::: tip
Every key has a short comment in the file itself, often with the evidence behind the
value (for example the audit numbers behind `min_event_conf`). Read the file alongside
this appendix.
:::
