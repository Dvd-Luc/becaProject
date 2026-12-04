---
title: "Référence de la configuration"
chapter: 'B'
status: written
sources:
  - code/config/project.yaml
---

Tous les réglages sont dans `code/config/project.yaml`. Les chemins sont relatifs à
`code/`. Les options de la ligne de commande ne font que remplacer un réglage ou choisir un
sous-ensemble. Cette annexe parcourt les sections dans l'ordre du fichier ; les valeurs
sont celles de décembre 2026.

## Comment la configuration est lue

Les scripts du suivi et les outils appellent `common/config.py: load()` et lisent leur
propre section. Les scripts d'entraînement du chapitre 4 n'y lisent rien (la section
`learning_curve` ne fait qu'enregistrer ce qui a été utilisé). `annotator.py` fusionne
`viewer` avec `annotator` (ou la section donnée par `--section`) et y refuse les clés
inconnues.

::: warning
Les réglages qui définissent des choses figées (le partage des sites, les échantillons,
les jeux de test, les files) ne doivent pas changer sous elles. Les scripts le vérifient :
un réglage modifié sous un fichier figé arrête le calcul. Ne les changez que pour démarrer
quelque chose de nouveau, et consignez-le dans HISTORY.md.
:::

## Section par section

**Premier niveau** : `classes: [Drumming, Song, Call]`, les classes du modèle (tout le
reste est Autre son) ; `label_map: {Other: Noise}`.

**`xc`** (données Xeno-canto) : `audio_dir`, `metadata_csv`, les noms de colonnes
(`file_col` `file-name`, `rec_col` `rec`, `q_col` `q`, `type_col` `type`), `labels_dir`
(`data/annotation_labels`), `clips_dir` (`outputs/clips`).

**`viewer`** (spectrogrammes de l'annotateur et de la fenêtre de revue) : `n_fft` 1024,
`hop_length` 256, `f_min` 0, `f_max` 10000 Hz, `view_seconds` 20, `db_range` 70, `cmap`,
`normalize_playback`, `backend` facultatif.

**`annotator`** : dossiers et CSV des annotations d'entraînement, `status_file`,
`group_cols` (`[rec]`, pour plafonner par auteur), `categories` (touches 1, 2, 3 ...),
`exclude_csv` (l'échantillon de test XC : ses auteurs ne sont jamais mis en file).

**`xc_test`** : `dir` (`data/xc_test`), `seed` 21, `strata` (`drum` 25, `song` 30, `random`
30, par mot-clé du `type` XC), `max_per_recordist` 2, `max_length_s` 300,
`max_recordist_recordings` 10.

**`annotator_xc_test`** : comme `annotator`, pour l'échantillon de test : `labels_dir`
`data/xc_test/labels` (jamais le dossier d'entraînement), `only_csv: true`,
`show_tags: false` (aveugle).

**`learning_curve`** (un registre, non lu) : 5 plis, graine 42, fractions de 0,25 à 1,0,
graines de sous-ensemble 0 à 2, dossiers de sortie.

**`survey`** : `drives` (D1 à D4 et leurs points de montage), `audio_globs` (`*/*.wav`,
`*/Data/*.wav` ; le premier dossier est le site), `filename_pattern` (date et heure),
`sampling` (graine 123, 3 périodes, extraits de 20 minutes, `file: random`), `split`
(graine 7, `fractions` train 0,75 / heldout 0,25, par disque), `dir` (`data/survey`).

**`detection`** (les extraits de 20 minutes) : `model`
(`models/final/gallinago_v0.tflite`), `dir` (`data/survey/detections`), `raw_min_conf`
0,1, `min_conf` 0,5, `overlap` 0, `merge_gap_s` 3, `max_events_per_clip` (aucun).

**`drive_detection`** (le suivi complet) : `gen` 3, `dir` (`data/survey/full/gen_3`),
`raw_min_conf` 0,1, `min_conf` 0,5, `overlap` 0, `merge_gap_s` 3, `min_event_conf`
(cri 0,9, chant 0,7), `threads` 10 (environ 1 Go de mémoire chacun), `batch_size` 16,
`stall_min` 15.

**`review`** : `dir` (`data/survey/review`), `seed` 11, `context_s` 10 ; file train :
`events_per_class` 100 sur `conf_bins` 0,35 / 0,5 / 0,7 / 1,0, `background_per_clip` 1 ;
file test : `test_bins` 0 / 0,1 / 0,35 / 0,5 / 0,7 / 1,0, `test_per_bin` 80 ; audit :
`audit_strata` (`site_bin`), `audit_per_site_bin` 3, `audit_per_site` 5, `audit_bins`
0,5 / 0,7 / 0,9 / 1,0, `audit_per_stratum` 30, `audit_boot` 1000 ; présence :
`presence_labels` (chevrotement, chant), `presence_per_site` 5.

**`review_packs`** : `dir` (lots figés et journaux), `out` (pages, ignorées par git),
`per_pack` 200, `rate` 16000 Hz, `copies` 2, `boot` 1000, `show_references: false`,
`recheck` (`[Song]`), `recheck_xc: true`, `references` (aucune fixée).

**`viz`** (le tableau de bord) : `sources` (les GeoPackage des micros, ignorés par git),
`departements`, `template`, `d3`, `d3_tile`, `schedule_start_min` 0 (le premier fichier
commence au coucher du soleil), `round_coords` (aucun), `thresholds` (chevrotement 0,7 à
l'ouverture de la page), `out` (`results/survey/viz/full_gen3.html`, ignoré par git),
`overlap: true`.

**`generations`** : `dir` (`generations`), `train_seed` 1, `max_windows_per_item` 3,
`audits` (2 et 3 : le dossier brut de chaque génération auditée), `eval_thresholds`
0,35 / 0,5 / 0,7, `audit_test` (seuils chevrotement 0,5, chant 0,5, cri 0,9 ; `as_of`
2026-11-25T17:53:57 : le jeu de test d'audit heldout figé).

**`report`** : `dir` (`results/report`), `examples_per_class` 2, `seed` 7,
`session_entries` 3, `session_log` (`../.claude/session-log.md`).

::: tip
Chaque clé a un court commentaire dans le fichier lui-même, souvent avec la preuve
derrière la valeur (par exemple les chiffres d'audit derrière `min_event_conf`). Lisez le
fichier en parallèle de cette annexe.
:::
