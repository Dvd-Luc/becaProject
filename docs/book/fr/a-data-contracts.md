---
title: "Contrats de données"
chapter: 'A'
status: written
sources:
  - code/src/survey/review.py
  - code/src/survey/detect.py
  - code/src/survey/detect_drive.py
  - code/src/survey/make_review_packs.py
---

Les étapes communiquent par des fichiers, pas par le code. Cette annexe liste ces
fichiers : ce que chacun contient, qui l'écrit et qui le lit. Les chemins sont relatifs à
`code/` ; « figé » veut dire écrit une fois puis réutilisé tel quel. Tous les CSV sont en
UTF-8 avec une ligne d'en-tête ; les noms de colonnes restent en anglais.

## Fichiers d'étiquettes

| Fichier | Colonnes | Écrit par | Lu par |
|---|---|---|---|
| `data/annotation_labels/<stem>.txt` | start, end, label (tabulations, sans en-tête) | `annotator.py`, Audacity, `import_verdicts.py` (corrections) | `make_training_clips.py`, `label_stats.py`, `make_review_packs.py` |
| `data/annotation_labels/corrections.csv` | file, line (à partir de 0), start, end, old, new, arbiter, time, reviewer, reviewer_verdict | `import_verdicts.py` | vous |
| `data/xc_test/sample.csv` (figé) | les champs des métadonnées XC + stratum | `annotation_tools.py sample-test` | `annotator.py`, `evaluate.py`, `make_generation.py` |
| `data/xc_test/labels/<stem>.txt` | comme les étiquettes d'entraînement | `annotator.py --section annotator_xc_test` | `evaluate.py --testset xc` |

Un fichier d'étiquettes vide veut dire « écouté, aucun son ». Les étiquettes sont
Drumming, Song, Call, ou Noise et Unsure après correction ; jamais `Other`.

## Extraits et plis

| Fichier | Colonnes | Écrit par | Lu par |
|---|---|---|---|
| `outputs/clips/<classe>/*.wav` | extraits de 3 s | `make_training_clips.py` | `make_folds.py`, `make_generation.py` |
| `outputs/clips/metadata.csv` | recording, label, win_start, win_end, call_start, call_end, kind, clip | `make_training_clips.py` | `make_folds.py`, `label_stats.py`, `make_generation.py` (auteurs du test) |
| `outputs/.../fold_K/{train,val}/<classe>/` | liens physiques vers les extraits | `make_folds.py` | BirdNET |
| `.../fold_stats.csv` | fold, part, class, clips, recordists | `make_folds.py` | `plot_learning_curve.py`, vous |

## Plans du suivi et détections

| Fichier | Colonnes | Écrit par | Lu par |
|---|---|---|---|
| `data/survey/plan/<disque>_sites.csv` (figé) | site, drive, n_files, first_date, last_date, split | `sample_clips.py` | lui-même |
| `data/survey/sites.csv` | idem, tous les disques traités | `sample_clips.py` | la plupart des scripts du suivi |
| `data/survey/manifest.csv` | clip_id, site, split, period, drive, rel_path, offset_s, duration_s, clip_path | `sample_clips.py` | `detect.py`, `review.py` |
| `<dossier détection>/raw/<id>.BirdNET.results.csv` | Start (s), End (s), Scientific name, Common name, Confidence, File | BirdNET | `detect.py`, `make_generation.py` |
| `<dossier détection>/raw/run_params.csv` | model, overlap, raw_min_conf | `detect.py`, `detect_drive.py` | eux-mêmes (contrôle de cohérence) |
| `data/survey/detections/events.csv` | clip_id, site, split, period, drive, label, start_s, end_s, n_windows, max_conf, mean_conf | `detect.py` | `review.py` |
| `.../clip_summary.csv` | les champs de l'extrait, label, n_events, n_windows, max_conf (zéros compris) | `detect.py` | vous |
| `data/survey/full/gen_K/files/<disque>_files.csv` (figé) | file_id, site, split, drive, start, duration_s, rel_path | `detect_drive.py` | `detect_drive.py`, `audit_events.py`, `build_viz.py` |
| `data/survey/full/gen_K/events.csv` | file_id, site, split, drive, start, label, start_s, end_s, event_time, n_windows, max_conf, mean_conf | `detect_drive.py` | `audit_events.py`, `build_viz.py`, `make_report.py` |
| `data/survey/full/gen_K/file_summary.csv` | file_id, site, split, drive, start, duration_s, label, n_events, n_windows, max_conf | `detect_drive.py` | `build_viz.py`, `make_report.py` |

## Files et verdicts

Chaque file de revue `<file>` a deux fichiers dans `data/survey/review/` :

| Fichier | Colonnes | Écrit par | Lu par |
|---|---|---|---|
| `<file>_queue.csv` (figé) | item_id, kind, clip_id, site, split, period, clip_path, start_s, end_s, predicted, max_conf, stratum (+ drive, rel_path, offset_s, snippet_s pour l'audit et la présence) | `review.py` (train, test), `audit_events.py` (audit, présence) | `review.py`, `make_generation.py`, `evaluate.py`, `audit_events.py`, les lots |
| `<file>_judgments.csv` (ajouts) | item_id, clip_id, start_s, end_s, kind, predicted, max_conf, verdict, time | `review.py`, `import_verdicts.py`, `audit_events.py` (copies) | les mêmes |

Le dernier verdict d'un élément l'emporte. `time` est une heure ISO, ou
`<origine>@<heure>` pour les verdicts écrits par un outil (`copied:`, `pack:`,
`disputed:`, `arbitrated:`). Files : `train`, `train_gen<K>`, `test`, `audit_<disque>` et
`presence_<disque>` (gen 2), `audit_gen<K>_<disque>` et `presence_gen<K>_<disque>`
(générations suivantes). Aussi : `test_strata.csv` et `audit_<disque>_strata.csv`
(populations des strates), et le jeu de test d'audit heldout figé `audit_testset.csv`
(item_id, drive, site, stratum, predicted, verdict, weight, floor, max_conf, clip_path,
start_s, end_s, offset_s) avec `audit_testset_settings.json`.

## Générations

| Fichier | Contient | Écrit par | Lu par |
|---|---|---|---|
| `generations/gen_K/model.tflite` (hors git) | le modèle, avec `model_Labels.txt`, `model_Params.csv` | `make_generation.py` (BirdNET) | `evaluate.py`, `detect.py`, `detect_drive.py` |
| `generations/gen_K/info.csv` | key, value : built, judgments, as_of, n_judged, train_counts, ... | `make_generation.py` | reconstructions `--as-of`, le rapport |
| `generations/gen_K/survey_clips/metadata.csv` | file, class, item_id, kind, predicted, clip_id, site, start_s | `make_generation.py` | les tests |
| `generations/gen_K/{test,xc,audit}_scores.csv` | scores de chaque fenêtre de test | `evaluate.py` | `evaluate.py` (cache) |

## Lots et journaux

| Fichier (`data/survey/review/packs/`) | Colonnes | Dans git |
|---|---|---|
| `<lot>.csv` (figé) | pack_id, reviewer, pack_item, source, item_id, queue, previous, linked, audio, cut_start, cut_len, start_s, end_s | oui |
| `arbitration/arbNN_<code>.csv` | idem + answer_a, reviewer_a, answer_b, reviewer_b | oui |
| `verdicts_log.csv` | imported, pack_id, pack_item, source, item_id, queue, linked, previous, verdict, stored, status, reviewer, time | oui |
| `agreement.csv` | pair, n, agree, agreement (+ IC), kappa (+ IC) | oui |
| `reviewers.csv` | code, name | **non** |
| `received/verdicts_*.csv` | pack_id, pack_item, verdict, reviewer, time (tels qu'exportés) | **non** |

## Résultats

| Fichier (`results/`) | Contient | Écrit par |
|---|---|---|
| `lc/learning_curve_{long,summary}.csv` | métriques de la courbe d'apprentissage | `plot_learning_curve.py` |
| `survey/compare{,_xc,_audit}.csv` | comparaisons des générations | `evaluate.py` |
| `survey/audit_full_gen<K>{,_train,_heldout}{,_sites,_confusion}.csv` | précision d'audit, par site, confusion | `audit_events.py report` |
| `survey/presence_full_gen<K>.csv` | statut de présence par site × classe | `audit_events.py report` |
| `report/metrics.csv`, `report/examples.csv` | chiffres clés par construction, exemples figés | `make_report.py` |
