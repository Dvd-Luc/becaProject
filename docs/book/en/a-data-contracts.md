---
title: "Data contracts"
chapter: 'A'
status: written
sources:
  - code/src/survey/review.py
  - code/src/survey/detect.py
  - code/src/survey/detect_drive.py
  - code/src/survey/make_review_packs.py
---

The stages talk to each other through files, not through code. This appendix lists those
files: what each holds, who writes it and who reads it. Paths are relative to `code/`;
"frozen" means written once and then reused as it is. All CSVs are UTF-8 with a header
row.

## Label files

| File | Columns | Written by | Read by |
|---|---|---|---|
| `data/annotation_labels/<stem>.txt` | start, end, label (tab-separated, no header) | `annotator.py`, Audacity, `import_verdicts.py` (corrections) | `make_training_clips.py`, `label_stats.py`, `make_review_packs.py` |
| `data/annotation_labels/corrections.csv` | file, line (0-based), start, end, old, new, arbiter, time, reviewer, reviewer_verdict | `import_verdicts.py` | you |
| `data/xc_test/sample.csv` (frozen) | the XC metadata fields + stratum | `annotation_tools.py sample-test` | `annotator.py`, `evaluate.py`, `make_generation.py` |
| `data/xc_test/labels/<stem>.txt` | as the training labels | `annotator.py --section annotator_xc_test` | `evaluate.py --testset xc` |

An empty label file means "listened, no calls". Labels are Drumming, Song, Call, or Noise
and Unsure after corrections; never `Other`.

## Clips and folds

| File | Columns | Written by | Read by |
|---|---|---|---|
| `outputs/clips/<class>/*.wav` | 3 s clips | `make_training_clips.py` | `make_folds.py`, `make_generation.py` |
| `outputs/clips/metadata.csv` | recording, label, win_start, win_end, call_start, call_end, kind, clip | `make_training_clips.py` | `make_folds.py`, `label_stats.py`, `make_generation.py` (test recordists) |
| `outputs/.../fold_K/{train,val}/<class>/` | hard links to clips | `make_folds.py` | BirdNET |
| `.../fold_stats.csv` | fold, part, class, clips, recordists | `make_folds.py` | `plot_learning_curve.py`, you |

## Survey plans and detections

| File | Columns | Written by | Read by |
|---|---|---|---|
| `data/survey/plan/<drive>_sites.csv` (frozen) | site, drive, n_files, first_date, last_date, split | `sample_clips.py` | itself |
| `data/survey/sites.csv` | the same, every drive done | `sample_clips.py` | most survey scripts |
| `data/survey/manifest.csv` | clip_id, site, split, period, drive, rel_path, offset_s, duration_s, clip_path | `sample_clips.py` | `detect.py`, `review.py` |
| `<detection dir>/raw/<id>.BirdNET.results.csv` | Start (s), End (s), Scientific name, Common name, Confidence, File | BirdNET | `detect.py`, `make_generation.py` |
| `<detection dir>/raw/run_params.csv` | model, overlap, raw_min_conf | `detect.py`, `detect_drive.py` | themselves (consistency check) |
| `data/survey/detections/events.csv` | clip_id, site, split, period, drive, label, start_s, end_s, n_windows, max_conf, mean_conf | `detect.py` | `review.py` |
| `.../clip_summary.csv` | the clip's fields, label, n_events, n_windows, max_conf (zeros included) | `detect.py` | you |
| `data/survey/full/gen_K/files/<drive>_files.csv` (frozen) | file_id, site, split, drive, start, duration_s, rel_path | `detect_drive.py` | `detect_drive.py`, `audit_events.py`, `build_viz.py` |
| `data/survey/full/gen_K/events.csv` | file_id, site, split, drive, start, label, start_s, end_s, event_time, n_windows, max_conf, mean_conf | `detect_drive.py` | `audit_events.py`, `build_viz.py`, `make_report.py` |
| `data/survey/full/gen_K/file_summary.csv` | file_id, site, split, drive, start, duration_s, label, n_events, n_windows, max_conf | `detect_drive.py` | `build_viz.py`, `make_report.py` |

## Queues and judgments

Every review queue `<queue>` has two files in `data/survey/review/`:

| File | Columns | Written by | Read by |
|---|---|---|---|
| `<queue>_queue.csv` (frozen) | item_id, kind, clip_id, site, split, period, clip_path, start_s, end_s, predicted, max_conf, stratum (+ drive, rel_path, offset_s, snippet_s for audit and presence) | `review.py` (train, test), `audit_events.py` (audit, presence) | `review.py`, `make_generation.py`, `evaluate.py`, `audit_events.py`, packs |
| `<queue>_judgments.csv` (appended) | item_id, clip_id, start_s, end_s, kind, predicted, max_conf, verdict, time | `review.py`, `import_verdicts.py`, `audit_events.py` (copies) | the same |

The last verdict of an item wins. `time` is an ISO time, or `<origin>@<time>` for
verdicts written by tools (`copied:`, `pack:`, `disputed:`, `arbitrated:`).
Queues: `train`, `train_gen<K>`, `test`, `audit_<drive>` and `presence_<drive>` (gen 2),
`audit_gen<K>_<drive>` and `presence_gen<K>_<drive>` (later generations). Also:
`test_strata.csv` and `audit_<drive>_strata.csv` (stratum populations), and the frozen
heldout audit test set `audit_testset.csv` (item_id, drive, site, stratum, predicted,
verdict, weight, floor, max_conf, clip_path, start_s, end_s, offset_s) with
`audit_testset_settings.json`.

## Generations

| File | Holds | Written by | Read by |
|---|---|---|---|
| `generations/gen_K/model.tflite` (not in git) | the model, with `model_Labels.txt`, `model_Params.csv` | `make_generation.py` (BirdNET) | `evaluate.py`, `detect.py`, `detect_drive.py` |
| `generations/gen_K/info.csv` | key, value: built, judgments, as_of, n_judged, train_counts, ... | `make_generation.py` | `--as-of` rebuilds, the report |
| `generations/gen_K/survey_clips/metadata.csv` | file, class, item_id, kind, predicted, clip_id, site, start_s | `make_generation.py` | tests |
| `generations/gen_K/{test,xc,audit}_scores.csv` | scores of every test window | `evaluate.py` | `evaluate.py` (cache) |

## Packs and logs

| File (`data/survey/review/packs/`) | Columns | In git |
|---|---|---|
| `<pack_id>.csv` (frozen) | pack_id, reviewer, pack_item, source, item_id, queue, previous, linked, audio, cut_start, cut_len, start_s, end_s | yes |
| `arbitration/arbNN_<code>.csv` | the same + answer_a, reviewer_a, answer_b, reviewer_b | yes |
| `verdicts_log.csv` | imported, pack_id, pack_item, source, item_id, queue, linked, previous, verdict, stored, status, reviewer, time | yes |
| `agreement.csv` | pair, n, agree, agreement (+ CI), kappa (+ CI) | yes |
| `reviewers.csv` | code, name | **no** |
| `received/verdicts_*.csv` | pack_id, pack_item, verdict, reviewer, time (as exported) | **no** |

## Results

| File (`results/`) | Holds | Written by |
|---|---|---|
| `lc/learning_curve_{long,summary}.csv` | learning-curve metrics | `plot_learning_curve.py` |
| `survey/compare{,_xc,_audit}.csv` | generation comparisons | `evaluate.py` |
| `survey/audit_full_gen<K>{,_train,_heldout}{,_sites,_confusion}.csv` | audit precision, per site, confusion | `audit_events.py report` |
| `survey/presence_full_gen<K>.csv` | presence status per site × class | `audit_events.py report` |
| `report/metrics.csv`, `report/examples.csv` | key numbers per build, frozen examples | `make_report.py` |
