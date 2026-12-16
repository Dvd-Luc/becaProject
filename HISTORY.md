# Project history

What each model and dataset is, what it may be used for, and what each experiment
gave. The README explains how the pipeline works; this file records what was actually
done. Paths are relative to `code/`. Update it whenever a model, a dataset or a result
changes (the `/wrap-up` routine does this).

## Models

| Model | Trained on | Model file | Detections on the survey clips |
|---|---|---|---|
| **v0 = gen_0** | XC clips only: 3 s windows cut from the hand-annotated XC recordings (`outputs/clips`: Call 633, Drumming 473, Song 749, Noise 184) | `models/final/gallinago_v0.tflite`; `generations/gen_0/` only holds links to it | `data/survey/detections/` (all 264 clips; the default `detection.dir`) |
| **gen_1** | XC clips + 728 survey windows from 496 train-queue verdicts on v0's detections (597 Noise, 59 Call, 40 Song, 32 Drumming); same hyperparameters as v0, seed 1 | `generations/gen_1/model.tflite` | `generations/gen_1/detections/` (198 train-site clips only) |
| **gen_2** | gen_1's data + 250 verdicts on gen_1's own train-site events at ≥ 0.35 (queue `train_gen1`: 52 events not already judged + 198 background; 221 Noise, 19 Call, 4 Drumming, 6 Unsure) → 989 survey windows; totals Call 727, Drumming 510, Song 789, Noise 1002 (33 %); same hyperparameters, seed 1 | `generations/gen_2/model.tflite` | – |
| **gen_3** | gen_2's data + the full-survey audit and presence verdicts on gen_2's events, **train sites only** (690 audit + 68 presence; 175 heldout verdicts left out) → 2 233 survey windows (Drumming 281, Song 386, Call 521, Noise 1 045; field Drumming ×7 and Song ×10 vs gen_2); totals Call 1 154, Drumming 754, Song 1 135, Noise 1 229; same hyperparameters, seed 1 | `generations/gen_3/model.tflite` | full survey to be re-run with it |
| **gen_4** (adopted 2026-12-09) | gen_3's data + the team's consensus and arbitration on gen 3's audit (train sites only; 560 heldout verdicts left out), XC clips v2: 3 144 judged items → 4 635 survey windows (Call 1 574, Drumming 618, Song 849, Noise 1 594, water rails among the Noise); totals Call 2 207, Drumming 1 132, Song 1 639, Noise 1 758; same hyperparameters, seed 1 | `generations/gen_4/model.tflite` | full survey re-run with it (2026-12-10) → `data/survey/full/gen_4/`; audit to do |

## Datasets

| Dataset | What it is | Size | Use | Path |
|---|---|---|---|---|
| XC recordings | Xeno-canto *Gallinago gallinago*, quality A/B | 1536 recordings | source | `data/xc_gallinago_gallinago/` |
| XC training annotations | hand labels (Audacity format) | 115 recordings, 109 recordists | **training only** | `data/annotation_labels/` |
| XC training clips | 3 s windows cut from the annotations: **v1** the November cut (`--runs 2 --foreign-tol 1.5`, read back from its clips), **v2** = v1 + the label fixes (`update_clips.py`: label pass, team consensus and arbitration relabels; only the 21 changed recordings touched; rebuilt 2026-12-09 after the arbitration) | v1: Call 633, Drumming 473, Song 749, Noise 184; v2: 633 / 514 / 790 / 164 | **training only**: v1 gens 0–3, v2 gen 4 | `outputs/clips/`, `outputs/clips_v2/` |
| Survey clips | 3 clips of 20 min per site (one per third of the season) | 88 sites, 264 clips, ~88 h | source | `data/survey/clips/`, `manifest.csv` |
| Site split | per drive, seeded | **66 train / 22 heldout** sites | heldout sites never train anything | `data/survey/sites.csv` |
| Train queue | v0 detections (events over confidence bins) + 1 random background window per clip, train sites | 496 verdicts | **training** (gen_1, later gens) | `data/survey/review/train_*` |
| Survey test set | blind 3 s windows from heldout sites, stratified by v0 score, prediction hidden | 361 judged (16 Call, 2 Song, 0 Drumming) | **test only**: field AP, false alarms per hour | `data/survey/review/test_*` |
| XC test set | not-yet-annotated XC recordings by 60 recordists absent from all training data, annotated blind (no name or tag shown) | 78 recordings, 727 windows (250 Drumming, 216 Song, 75 Call) | **test only**: recall/AP on unseen recordists | `data/xc_test/` |
| Full survey, gen_2 | gen_2 on **every** recording, drive by drive (MeSU cluster, commit `7fd9141`, 64 cores, 2 s per audio-hour) | D1 + D2 + D4: 76 sites, 13 896 files (13 881 h), 9 019 kept events (Call ≥ 0.9, others ≥ 0.5). D1: 32 sites, 5 507 files, Call 1 401, Drumming 407, Song 367. D2: 15 sites, 2 637 files, Call 431, Drumming 2 404, Song 980. D3: 12 sites, 2 335 files (2 334 h), Call 753, Drumming 51, Song 129. D4: 29 sites, 5 752 files, Call 1 226, Drumming 755, Song 1 048. **All four drives: 88 sites, 16 231 files (16 215 h), 9 952 kept events** | **result** (detections) | `data/survey/full/gen_2/` |
| Full survey, gen_3 | gen_3 on every recording (MeSU cluster, same 16 231 files as gen_2) | 16 231 files (16 215 h); kept at Call ≥ 0.9, **Song ≥ 0.7**, Drumming ≥ 0.5: **10 966 events** (Call 4 058, Drumming 4 066, Song 2 842; Song was 6 021 at ≥ 0.5) | **result** (detections) | `data/survey/full/gen_3/` |
| Full survey, gen_4 | gen_4 on every recording (cluster, 2026-12-10, same 16 231 files as gen_3) | 16 231 files (16 215 h); same thresholds as gen_3 (Call ≥ 0.9, Song ≥ 0.7, Drumming ≥ 0.5): **12 620 events** (Call 5 466, Drumming 4 489, Song 2 665) at 87 of 88 sites; gen_3 → gen_4: Call +35 %, Drumming +10 %, Song −6 %. D1: Call 1 977, Drumming 716, Song 309. D2: 627 / 2 462 / 1 065. D3: 1 092 / 82 / 74. D4: 1 770 / 1 229 / 1 217. Not audited yet: the counts alone do not say whether the extra Call and Drumming events are true | **result** (detections) | `data/survey/full/gen_4/` |
| Audit gen 3 | random sample per class × site × bin, 8 per stratum, all four drives; verdicts of identical gen_2 audit events reused | 2 025 sampled; 991 judged so far (747 new + 244 reused) | precision of gen_3 events; **heldout = the number to report** | `data/survey/review/audit_gen3_*` |
| Team review packs (re-check) | after water rails were heard as Song: every gen 3 audit event (judged or not), the other survey Song verdicts (gen 2 audit, presence, train; not the test queue) and the XC Song annotations, each judged blind by **two different team members** (series A + B, consensus wins over your verdict, disagreements arbitrated by you); test sets not re-judged | 2 331 items (2 025 audit, 244 linked to their gen 2 event; 185 survey Song; 121 XC Song) in 24 packs of ~195 = 4 662 judgments; frozen 2026-12-01 (commit `0f529cb4`); by 2026-12-03: 9 packs back, 284 items with two answers, agreement 96 % [93, 98] / kappa 0.94 [0.91, 0.97], 12 disputed; **2026-12-09: all 24 packs back and imported**, 2 331 / 2 331 items with two answers, agreement 91 % [90, 92] / kappa 0.88 [0.87, 0.90] (4 reviewers), 1 857 consensus verdicts appended (your Song verdicts: 50 of 523 → Noise, mostly water rails; 634 water-rail answers in all), 4 XC labels corrected; **2026-12-09: the 202 disagreements arbitrated and imported** (arbiter R01, the supervisor, who is also a pack reviewer: R01 had answered 118 of the 202 items and kept their own answer on 92 (78 % [70, 85]), sided with the other reviewer on 21, a third answer on 5, so those rulings are not independent; the export was signed "test" and re-signed R01 in the received copy): Call 60, Song 54, Noise 35 + water rail 32, Unsure 11, Drumming 10; 5 XC annotations arbitrated (2 → Drumming, 2 → Unsure, 1 kept Drumming); reviewers stored as codes R01, R02… (names local only) | corrects training labels and audit precision; trains gen 4 (`generations.audits`, train sites only) | `data/survey/review/packs/` |
| Third opinion on the packs | packs A01–A12 (every item once) done again, blind, by a person who had judged none of them (R07), after the packs were settled | 2 283 of 2 331 items, 2026-12-11 → 12-15, imported 2026-12-16; agreement with the final labels 97 % [96, 98] / kappa 0.96 [0.95, 0.97], with the two-listener consensus 98.5 %, with the arbitrated labels 80 % (148 / 186). Contests 38 arbitrated items (19 train sites, 6 XC, 13 test sites; in 34 of them R07 and one of the first two listeners agree against the arbiter): the 25 train / XC ones go back to the arbiter (page `arb02_r01` built 2026-12-16, answer pending), the 13 test-site ones are only listed | **measures the labels; changes none** (no verdict, no XC label, no test set); the arbiter's second decisions will | `data/survey/review/packs/arbiter_disagreements.csv`, `agreement.csv` (pairs "(third)") |
| Audit gen 4 | random sample of gen 4's kept events per class × site × bin, 3 per stratum, all four drives, frozen 2026-12-16; verdicts of identical earlier audit events reused | 813 events (D1 297, D2 121, D3 105, D4 290): 302 reused, **511 to judge** (403 train sites, 108 test sites); audio cut on the cluster. Judged blind by two people each, as gen 3's: 530 events (the 511 + 19 judged by one person only) in 6 packs, C01–C03 and D01–D03, frozen 2026-12-16 | precision of gen 4's events (**heldout = the number to report**); train-site verdicts are the new material for gen 5 | `data/survey/review/audit_gen4_*` |
| Audit sample D4 | random sample of D4's full-survey events, 30 per class × `max_conf` bin (0.5 / 0.7 / 0.9 / 1.0), judged blind; train and heldout sites | 270 events | **precision of the full-survey events**; only train-site verdicts may ever train | `data/survey/review/audit_D4_*` |
| Audit samples D1, D2, D3 | random sample per class × site × `max_conf` bin (3 per stratum for D1, 5 for D2 and D3), judged blind; presence candidates cut at the same time | D1 253 + 4 presence, D2 191, D3 143 (presence queues of D2, D3 empty) | as D4 | `data/survey/review/{audit,presence}_D{1,2,3}_*` |
| Heldout audit events | the audit events of heldout sites that gen_2 keeps at the test floors (Drumming 0.5, Song 0.5, Call 0.9), cut into their 3 s windows; **frozen 2026-12-04** as at gen 3's evaluation (verdicts up to 2026-11-25T17:53:57), so the later Song floor (0.7) and the team's consensus do not change it | 150 events, 17 sites (Call 50 true / 2 false, Drumming 32 / 20, Song 32 / 14) | **test only**: how a generation filters gen_2's events (`evaluate.py --testset audit`) | `data/survey/review/audit_testset.csv` (+ `_settings.json`) |
| Heldout audit events, gen 3 | the audit events of gen 3's full survey at heldout sites, at the survey floors (Drumming 0.5, Song 0.7, Call 0.9), every one judged blind by two team members (consensus or arbitration); **defined 2026-12-09, before gen 4 was trained**: verdicts as of 2026-12-09T16:52:54 (`audit_gen3_<drive>` queues, heldout rows) | 295 events at 20 sites; Drumming 55 true / 24 false, Song 66 / 25, Call 121 / 4 (1 Unsure, left out); reported only: Song 0.5–0.7, 21 / 67 | **test only**: gen 4's rule 4 (how a generation filters gen 3's events) | `data/survey/review/audit_gen3_*` (frozen file written by `evaluate.py` on first use) |

Snipe song and drumming are rare at the survey sites: drumming was confirmed at 2 of
66 train sites and song at 4. Field recall for these classes therefore cannot be
measured; the XC test set measures it instead, and the survey test set measures field
false alarms (which need no snipe present).

## Results

**Survey test set, gens 0–2** (`results/survey/compare.csv`; 95 % CI from a stratified bootstrap):

| Metric | gen_0 | gen_1 | gen_2 |
|---|---|---|---|
| AP Call (16 pos.) | 0.954 [0.861, 1.000] | 0.981 [0.925, 1.000] | 0.989 [0.957, 1.000] |
| AP any (18 pos.) | 0.790 [0.614, 0.985] | 0.714 [0.482, 0.985] | 0.759 [0.518, 1.000] |
| False alarms / h, any class, t = 0.5 | 17.5 [16.8, 18.0] | 0.28 [0.00, 0.73] | 0.05 [0.00, 0.15] |
| False alarms / h, Drumming, t = 0.5 | 15.4 [14.1, 16.7] | 0.23 [0.00, 0.68] | 0.00 [0.00, 0.00] |
| False alarms / h, any class, t = 0.35 | 102.1 [101.6, 102.6] | 0.78 [0.10, 1.63] | 0.43 [0.05, 0.88] |

(Song AP rests on 2 positive windows and is not interpretable.)

**XC test set, gens 0–2** (`results/survey/compare_xc.csv`; bootstrap over recordists):

| Class | AP gen_0 | AP gen_1 | AP gen_2 | gen_1 − gen_0 | gen_2 − gen_1 |
|---|---|---|---|---|---|
| Call | 0.989 | 0.984 | 0.985 | −0.005 [−0.020, +0.005] | +0.001 [−0.006, +0.006] |
| Drumming | 0.934 | 0.930 | 0.937 | −0.004 [−0.017, +0.009] | +0.007 [−0.006, +0.021] |
| Song | 0.903 | 0.942 | 0.916 | +0.039 [+0.004, +0.105] | −0.026 [−0.088, +0.004] |

**Full-survey audit, D4, gen_2 events at ≥ 0.5** (`results/survey/audit_full_gen2.csv`; 270 blind verdicts, 8 Unsure; precision weighted by stratum population, 95 % CI from a site bootstrap):

| Class | Events | Precision | 0.5–0.7 | 0.7–0.9 | 0.9–1.0 |
|---|---|---|---|---|---|
| Call | 2 605 | 0.750 [0.612, 0.912] | 0.462 | 0.654 | 0.967 |
| Drumming | 755 | 0.951 [0.751, 1.000] | 0.933 | 0.967 | 1.000 |
| Song | 1 048 | 0.987 [0.923, 1.000] | 0.967 | 1.000 | 1.000 |

All errors were events judged Noise (no confusion between snipe classes). 13 of the 24
Call errors came from one recorder (068 Bouverans). 90 % of Drumming and 79 % of Song
events are at Granges-Narboz (recorders 044 and 046 train, 045 heldout), so the sample
mostly measures that place. Outside it, 3 of the 5 Drumming events judged were Noise.
Decisions: Call threshold raised to 0.9; site-by-site presence check of Drumming and
Song outside the hotspot; next audits sampled per site; gen 3 decided after D1–D3.

**Presence per site, D4** (`results/survey/presence_full_gen2.csv`; audit verdicts + 72
blind verdicts on the best events of each site not yet confirmed, up to 5 per site × class):

| Class | Sites with events | Present | Not confirmed |
|---|---|---|---|
| Drumming | 18 / 29 | 12 | 6 (047, 053, 058, 062, 065, 067) |
| Song | 24 / 29 | 21 | 3 (053, 056, 062) |

Snipe are far more widespread than the 20-min clips showed (drumming then confirmed at
2 of 66 train sites). Many sites rest on one or two low-score events (best score 0.5–0.65),
which supports keeping 0.5 for Drumming and Song. "Not confirmed" means that the best events
were something else, not that the class is absent. Site-level maps should filter
`events.csv` with this table.

**Full-survey audit, D1 + D2 + D4, kept gen_2 events** (`results/survey/audit_full_gen2.csv`, commit `88a6bde`; 714 blind verdicts, 20 Unsure; weighted by stratum population, site bootstrap):

| Class | Kept events | Precision |
|---|---|---|
| Call (≥ 0.9) | 3 058 | 0.952 [0.910, 0.988] |
| Drumming | 3 566 | 0.896 [0.713, 0.960] |
| Song | 2 395 | 0.946 [0.914, 0.976] |
| All kept | 9 019 | 0.928 [0.860, 0.959] |

Drumming depends on the region. Correct / judged (unweighted), per `max_conf` bin:

| Drumming | 0.5–0.7 | 0.7–0.9 | ≥ 0.9 |
|---|---|---|---|
| D4 (Doubs / Jura) | 28/30 | 29/30 | 30/30 |
| D1 (Massif Central) | 19/56 | 22/27 | 4/4 |
| D2 (Massif Central) | 12/35 | 11/22 | 12/12 |

The pooled Drumming value looks good because D2's two big sites, 011 Egliseneuve-d'Entraigues
(1 252 events) and 039 Saint-Jean-Lachalm (986), are correct and carry most of the weight. The
errors cluster at a few sites: 038 Costaros 0/10, 040 Les Vastres 0/10, 017 Rentières 0/5,
014 Olby 0/4, 037 Landos 1/7, 001 Tanavelle 1/6. By ear they are mostly **horse neighing**. A
higher Drumming threshold would not fix it (D2 0.7–0.9: half wrong) and would lose presence
evidence: 6 of 30 Drumming sites and 19 of 44 Song sites are confirmed only by events < 0.7.
All errors are Noise except 2 Call → Drumming and 2 Song → Drumming. Three small strata got
only Unsure verdicts and are left out of the weights.

Presence per site, D1 + D2 + D4: Drumming present at 30 sites, not confirmed at 25; Song
present at 44, not confirmed at 8.

The survey test set gave gen_2 0.00 Drumming false alarms / h, but its 20-min clips missed
the horse sites: for Drumming in the field, the heldout audit verdicts are now the check.

Gen 3 material (train-site verdicts only): Drumming → Noise 81, Song → Noise 41,
Call → Noise 33. The 19 heldout Drumming errors stay out of training. Plan: decide after
the D3 audit; check a gen 3 on the gen_2 events (heldout audit verdicts) and the XC test,
then re-run the full survey with it.

**Full-survey audit, all four drives** (`audit_full_gen2.csv`; 857 blind verdicts, 25 Unsure):
kept events 0.927 [0.865, 0.957], Call (≥ 0.9) 0.956 [0.919, 0.985], Drumming 0.894
[0.713, 0.954], Song 0.931 [0.901, 0.972]. D3 adds Drumming errors at 078 La Planée (0/6),
072 Bouverans and 075 Frasne, and Song at 074 Bonnevaux (0/10). Presence: Drumming present
at 33 sites, not confirmed at 29; Song present at 52, not confirmed at 9.

**Recording schedule** (checked against computed sunsets at each position): every evening
is two one-hour files from **sunset to sunset + 2 h**; the first file starts at sunset
(median +1 min) in the recorder's own clock. Most clocks stayed on UTC+1 after the
29 March time change, some follow legal time. The page earlier assumed −1 h → +1 h; fixed
(`viz.schedule_start_min: 0`). Median kept event: Call 33, Song 37, Drumming 45 min after
sunset. Data note: 027 Anzat-le-Luguet is named `_15_` but lies in Puy-de-Dôme (63).

**Gen 3 plan** (rules fixed before any gen 3 result). Training: every earlier train queue +
the train-site audit and presence verdicts (690 + 68; 175 heldout left out): Drumming 244
field windows (gen_2: 37), 227 new Noise windows (mostly horses). Adopt gen 3 for a full
re-run only if: (1) XC test AP of no class significantly lower than gen_2; (2) survey test
set false alarms / h not higher; (3) heldout audit events: ≥ 90 % of the true events of
each class kept, and ≥ half of the 20 false Drumming events removed, at the fixed floors
(0.5, Call 0.9). Gen_2 reference on (3): keeps all by construction (rescore = survey
scores), precision of kept Call 0.988, Drumming 0.648 [0.02, 0.98], Song 0.883.

**Gen 3 evaluated** (`compare_xc.csv`, `compare.csv`, `compare_audit.csv`; rules fixed before training):

| Test | gen_2 | gen_3 | Rule |
|---|---|---|---|
| XC AP Call / Drumming / Song | 0.985 / 0.937 / 0.916 | 0.985 / 0.945 / **0.950** (Song +0.034 [+0.003, +0.095]) | met |
| Survey test, false alarms / h ≥ 0.5, any class | 0.05 [0.00, 0.15] | **0.20** [0.05, 0.40] (diff +0.15 [0.00, +0.30]) | **not met** |
| Heldout audit: true events kept, Call / Drumming / Song | 1 / 1 / 1 (reference) | 0.978 / 1.000 / 0.990 | met (≥ 0.90) |
| Heldout audit: false Drumming removed | 0 / 20 | **18 / 20** | met (≥ half) |
| Heldout audit: precision of kept Drumming / all | 0.648 / 0.892 | **0.990** / 0.959 | – |
| Heldout audit: false Song removed | 0 / 14 | 2 / 14 | – |

**Deviation from rule 2, recorded:** gen_3 scores 4 of the 333 judged-Noise survey test
windows ≥ 0.5 instead of 1 (2 Call, 2 Song, at heldout sites Cussac PNRVA and 074
Bonnevaux). At the survey's thresholds (Call 0.9) only the 2 Song windows would be kept.
The difference interval includes 0. **Gen 3 is adopted anyway** (your decision): it removes
the horse Drumming false alarms at new sites without losing true events, and recognises
Song better on unseen recordists. With 10× more field Song it says "Song" more readily, and
song-like noises heard only at heldout sites (Bonnevaux scored 0/10 in the D3 audit) were
never available to learn from: that is the cost of an honest test on new sites. **Watch:**
Song precision in the gen 3 audit, especially at heldout sites.

**Full-survey audit, gen_3 (final: 2 025 of 2 025 judged, team consensus + arbitration, 2026-12-09)**
(`audit_full_gen3{,_train,_heldout}.csv`; weighted, site bootstrap):

| Precision | Song 0.5–0.7 | Song 0.7–0.9 | Song ≥ 0.9 | Drumming 0.5–0.7 | Drumming ≥ 0.7 | Call ≥ 0.9 | **All kept** |
|---|---|---|---|---|---|---|---|
| train sites (1 640) | 0.31 [0.15, 0.47] | 0.81 [0.61, 0.91] | 1.00 | 0.75 [0.48, 0.85] | 0.99–1.00 | 0.98 | 0.936 [0.889, 0.957] |
| **heldout sites (385)** | 0.22 [0.06, 0.43] | 0.79 [0.37, 0.81] | 0.99 | 0.71 [0.19, 0.86] | 0.98–1.00 | 0.95 | **0.917 [0.836, 0.952]** |

Gen_3's ×2.4 Song increase was mostly noise between 0.5 and 0.7 (≈ 2 150 false events
estimated, at many sites). **Decision (from train-site verdicts only, on the interim 991
verdicts): Song kept from 0.7** (`min_event_conf: {Call: 0.9, Song: 0.7}`). Drumming stays at
0.5 (the horse confusion is gone). With every event judged by two team members, kept Song
precision falls to 0.884 [0.741, 0.950] train / 0.868 [0.438, 0.880] heldout (interim: 0.927 /
0.897): the team heard water rails among the songs (Song → Noise). All kept events: 0.933
[0.896, 0.952] (interim 0.947; gen_2: 0.927). Errors are almost all → Noise; snipe classes are
rarely confused (≤ 4 verdicts each way). The 0.7 Song floor stays: it was set on the interim
train verdicts and is not re-tuned on these numbers.

**Gen 4 plan** (rules fixed 2026-12-09, before training; nothing of gen 4 seen). Training
(`make_generation.py --gen 4 --dry-run`): XC clips v2 (2 101: Call 633, Drumming 514, Song
790, Noise 164) + every train-site survey verdict, now including the team's consensus and
arbitration on gen 3's audit (3 144 judged items, 49 Unsure; 560 heldout verdicts left out)
→ 4 635 survey windows (Call 1 574, Drumming 618, Song 849, Noise 1 594, water rails among
the Noise); 6 736 clips in all (gen 3: 4 272). Same hyperparameters, seed 1. Adopt gen 4 for
a full-survey re-run only if, against gen 3:
1. XC test: no class's AP significantly lower (difference CI entirely below 0 fails);
2. survey test set: false alarms / h (any class, ≥ 0.5) not significantly higher
   (difference CI entirely above 0 fails; gen 3's rule 2 was judged on the point estimate);
3. gen 2 heldout audit (150 events, frozen 2026-12-04): ≥ 90 % of the true events of each
   class kept at its floors;
4. gen 3 heldout audit (new, above): at the survey floors, ≥ 90 % of the true events of each
   class kept (Drumming 55, Song 66, Call 121), and ≥ half of the false Song (25) and of the
   false Drumming (24) events removed.
Reported, no rule: Song 0.5–0.7 at heldout sites (21 true / 67 false: does gen 4 lift true
songs over 0.7?), the XC mixture metrics.

**Gen 4 trained** (2026-12-09T16:55, `generations/gen_4/info.csv`; 6 736 clips, ~4 min) and
**evaluated** against gen 3 (`results/survey/gen4/compare{_xc,,_audit,_audit3}.csv`, 1 000
bootstrap draws; rules fixed before training):

| Rule | gen_3 | gen_4 | |
|---|---|---|---|
| 1. XC AP Call / Drumming / Song | 0.985 / 0.945 / 0.950 | 0.977 / 0.938 / 0.949 (diffs −0.008 [−0.025, +0.008], −0.007 [−0.014, +0.003], −0.001 [−0.018, +0.021]) | met |
| 2. Survey test, false alarms / h ≥ 0.5, any class | 0.20 [0.05, 0.40] | 0.15 [0.00, 0.30] (diff −0.05 [−0.20, +0.10]) | met |
| 3. Gen 2 heldout audit, true events kept Call / Drumming / Song | 0.978 / 1.000 / 0.990 | 0.999 / 1.000 / 0.977 | met (≥ 0.90) |
| 4. Gen 3 heldout audit, true events kept Call / Drumming / Song | 1 / 1 / 1 (reference) | 1.000 / 0.929 / **0.909** [0.851, 0.981] (lost 0 / 5 of 55 / 5 of 66) | met (≥ 0.90) |
| 4. Gen 3 heldout audit, false removed Drumming / Song | 0 / 0 | **16 / 24**, **22 / 25** | met (≥ half) |
| Gen 3 heldout audit, precision of kept Drumming / Song / all | 0.900 / 0.868 / 0.917 | 0.964 / **0.987** / 0.958 [0.924, 0.990] | – |
| Gen 2 heldout audit, false Drumming / Song removed | 18 / 20, 2 / 14 | 14 / 20, 4 / 14 | – |
| XC mixtures (Drumming+Song, t 0.5): Song in mix / Drumming in mix | 0.63 / 0.27 | 0.54 / 0.29 | – (CIs overlap) |

All four rules are met. At the new sites gen 4 removes most false Song events (water rails
among them) and two thirds of the false Drumming, for 10 true events lost (5 Drumming, 5
Song); Song's true-kept share is just over the 0.90 bar and its interval dips below it.
Survey test Song AP fell 0.32 → 0.01, but it rests on 2 positive windows (not
interpretable, as before). Song 0.5–0.7 at heldout sites (reported, no rule): not computed
yet (outside the frozen set). **Gen 4 adopted** (2026-12-09, your decision): `drive_detection.gen: 4`, `dir: data/survey/full/gen_4`; the full survey is re-run with it on the cluster (done 2026-12-10: 12 620 kept events), then audited (`audit_gen4_<drive>` queues, not sampled yet). The thresholds stay (Drumming 0.5, Song 0.7, Call 0.9) until gen 4's own audit. Gen 3's audit report can still be rebuilt: `audit_events.py report --gen 3`.

**Song–Drumming overlap, gen_3, survey thresholds** (dashboard panel "Song & Drumming together",
computed in the page; kept events at Drumming 0.5, Song 0.7, Call 0.9; all sites):

| Same site-evening | Ratio observed / expected [95 % CI, sites resampled] | p |
|---|---|---|
| Drumming + Song | **1.19 [1.11, 1.36]** (223 evenings vs 187.3 expected) | < 0.001 |
| Drumming + Call | 1.07 [1.02, 1.13] | 0.004 |
| Song + Call | 1.06 [1.00, 1.13] | 0.007 |

Expected = Σ over site × 2-week strata of nA·nB/n (hypergeometric z-test; matches a brute-force
permutation within 0.2 evening). Drumming + Song exceeds Drumming + Call by +0.12 [+0.04, +0.28]
(paired site bootstrap): Song and Drumming share evenings more than Call does. Within an evening,
Song is **not** closer to Drumming than expected (median gap 3.8 min vs 4.7 [3.6, 6.1] with another
evening's Song times at the same site, p = 0.07); Call is (5.8 vs 8.4 [7.1, 10.1] min, p = 0.001).
Same picture with Drumming at 0.7. Method note: a first null that rotated times uniformly over the
2 h window gave 100 % false positives in simulations with a shared time-of-night peak; the
evening-swap null gave 7 % at the 5 % level and full power for a real coupling. False detections
can only dilute these associations; one bird or two cannot be told apart.
Period sensitivity (Drumming + Song ratio; difference vs Drumming + Call): 1 week 1.15, +0.10
[+0.03, +0.23]; 2 weeks 1.19, +0.12; 4 weeks 1.28, +0.13 [+0.02, +0.31]; whole season 2.01 for
Drumming + Song but also 1.97 for Drumming + Call (difference +0.04 [−0.19, +0.51]): over the
whole season every pair looks linked because all classes peak in the same weeks, so the
period has to stay short (1–4 weeks) for the comparison to mean something.

**Site by site** (same page, survey thresholds, 2-week periods, 2026-11-30): 49 sites have both
Drumming and Song; 27 are tested (both confirmed by listening, neither mostly false). Per site,
an exact test of shared evenings (hypergeometric per period, combined; checked against 20,000
shuffles) with Benjamini–Hochberg q: 4 sites have more shared evenings than chance at q < 0.1
(5 at uncorrected p < 0.05), and 19 of 26 with a defined ratio are above 1. The Drumming + Call
control reaches q < 0.1 at no site, but at one of the 4 sites Call shares evenings just as much
(both ratios 7.0), so only 3 are clearly Song-specific. Close in time per site (≥ 5 evenings
with both): 9 sites, 2 at p < 0.05. Repeated display (Drumming and Song each on two evenings
≥ 7 days apart, after EOAC atlas code 4): 19 of the 27 tested sites, 3 of the 4 significant ones.
Most sites have too few shared evenings for a per-site test to have power; the pooled test stays
the main evidence, and the per-site table describes where display is settled.

Data note: D1 site 032 Cussac holds two extra folders (`Porzana porzana` 186,
`Zapornia pusilla` 63 WAVs): 16–30 s clips from an earlier BirdNET crake extraction,
cut from the site's own recordings. The survey globs skip them, as they should.

**Sound atlas, judged material** (2026-12-04; `sound_atlas.py`, BirdNET base-model embeddings of
6,283 judged windows: train queues, gen 2 + gen 3 audit and presence, XC clips; test sets excluded;
`results/survey/atlas/`). Search by example works: seeded with each of the 38 train-site items both
team reviewers called a water rail, the 20 most similar items hold on average 3.2 confirmed rails
(chance 0.5, ~7×); a floor, since only 284 items have two team answers yet. Of the 50 items closest to
one rail, 30 are still labelled Song: the first songs to re-check. HDBSCAN on the 740 judged false
positives finds the known confusers without being told: 66 Drumming at the horse sites (Les Vastres,
Tanavelle, Recoules-d'Aubrac), 69 mostly Call led by 068 Bouverans, 9 Song all at 074 Bonnevaux, and a
broad Song group of 177 at 41 sites.
2026-12-07: the groups were named by ear (`sound_atlas.py listen`, train-site items only, names kept
per item in `cluster_names.csv`): Insecte (8), Rale d'eau (177), Canard (69, mostly predicted Call),
Cheval (66); the 9 Bonnevaux items are heldout-only and stay unheard. One Canard item was a snipe Call
judged Noise (gen 2 audit, 008 Saint-Alyre; corrected with `review.py --item`). With that single
verdict changed (739 false positives) HDBSCAN redrew the groups: Cheval 22, a new unnamed Drumming
group of 10 (Bannans, Frasne), Canard 64, Rale d'eau 173; the names follow their items, but cluster
edges are fragile. Map layouts keep this share of each item's 10 nearest neighbours: t-SNE 49 % (2D) /
52 % (3D), UMAP 39 / 43 %, PCA 7 / 12 % (its axes keep 12.8 / 17.7 % of the variance); in UMAP each XC
recording forms its own island (clips of one recording sound alike: why folds split by recordist).

**Reading:** training on field verdicts (gen_1) removed almost all field false alarms
(about 60× fewer at 0.5) without losing recognition on unseen XC recordists, and
improved Song. Gen_1 is much more conservative: on the train sites it gives 81 events
at ≥ 0.5 where v0 gave 3709 at ≥ 0.35 (124 at ≥ 0.35).

Gen_2 (one more round on gen_1's own events) is a small step: field false alarms fall
further (any class at 0.5: 0.28 → 0.05 / h) and XC recognition holds for Call and
Drumming; Song on the XC test is back between gen_0 and gen_1 (−0.026 vs gen_1, CI
touches 0). The gains are now within the noise of these test sets: the training
signal from field verdicts is nearly exhausted at these sites.

**Drumming + Song mixtures, XC test, gens 2–3** (`results/survey/compare_xc_mixtures.csv`,
t = 0.5, bootstrap over recordists): 41 windows are labelled both Drumming and Song
(190 Drumming only, 153 Song only).

| Gen 3 (gen 2 alike) | Share [95 % CI] |
|---|---|
| Drumming found in mixed windows | 0.27 [0.12, 0.54] (alone: 0.85 [0.75, 0.94]) |
| Song found in mixed windows | 0.63 [0.37, 0.78] (alone: 0.90 [0.82, 0.95]) |
| Both found | **0.02** [0.00, 0.05] |
| Other class falsely found on single-class windows | 0.00 both ways |

The models report one class per window. In mixtures they mostly drop Drumming. Every
training clip carries one class: the November cut rejected windows where another class
covers more than 1.5 s, and labelled the others with their own class only (corrected
2026-12-08: read back from the clips, `--foreign-tol 1.5`, not 0.1). So mixtures were never
learned as such. Plan (2026-12-07):
1. Second labelling pass on the XC training recordings (suspected habit: Drumming
   labelled when both were audible).
2. XC test v2 only if ≥ 10 % of Drumming boxes gain Song.
3. Blind mixture review of survey windows.
4. Multi-label training (`Drumming,Song`), chosen by recordist-grouped CV against
   guards fixed in advance (cross-class false alarms ≤ 2 %, no single-class recall
   loss).
5. Gen 5 = gen 4 + mixtures.

**Label pass, XC training recordings (2026-12-08)** (`results/mixtures/label_pass.csv`,
`data/mixture_pass/changes.csv`, bootstrap over recordists): all 49 recordings with
Drumming or Song (43 recordists) heard again; 19 changed. Changes: 48 boxes added
(26 Drumming, 21 Song, 1 Unsure), 6 Song boxes widened, 1 Drumming and 1 Noise box
deleted.

| Boxes from before the pass | Gained the other class [95 % CI] |
|---|---|
| Drumming boxes that gained Song | 11 / 238 = **0.046** [0.000, 0.093] (by seconds 0.039) |
| Song boxes that gained Drumming | 8 / 120 = 0.067 [0.033, 0.114] (by seconds 0.013) |

The suspected habit is small and under the 10 % gate fixed before the pass, so the XC
test set stays v1 (no v2). Most new Drumming boxes (16 of 26) are drumming that had no
label at all, not drumming hidden under Song. Their windows may have been cut as Noise
clips, and the deleted Drumming box still has 2 Drumming clips. Both are fixed when the
clips of the changed recordings are updated (step 4), never by a full re-cut.

**Decision (2026-12-08): no model trained on mixtures** (plan steps 3–5 dropped).
- A bout lasts longer than 3 s, so the sound the model drops in a mixed window shows in
  the neighbouring windows.
- Presence, shared evenings (ratio 1.19 above) and closeness in time come from the separate
  Drumming and Song detections.
- No classifier can tell one bird from two.
- **Known limitation:** Drumming windows are slightly undercounted where Song overlaps them;
  activity counts at such sites are a lower bound.
- `evaluate.py` keeps reporting the mixed-window metrics (gen 4 included).

**XC training clips v2** (`update_clips.py`, `outputs/clips_v2/changes.csv`; built 2026-12-08,
rebuilt 2026-12-09 with `--force` after the arbitration): the label pass and the team's
consensus and arbitration relabels applied to the clips of the 21 changed recordings only.
The rest are hard links to v1, which is unchanged.

| Class | v1 | removed | added | v2 |
|---|---|---|---|---|
| Call | 633 | 0 | 0 | 633 |
| Drumming | 473 | 19 | 60 | 514 |
| Song | 749 | 59 | 100 | 790 |
| Noise | 184 | 22 | 2 | 164 |

Removed:
- 24 box changed (mostly widened Song boxes);
- 4 box deleted;
- 12 box relabelled (team consensus and arbitration: Song → Drumming, Noise, Unsure);
- 16 new foreign overlap, plus 22 clips of the same boxes cut again;
- 22 Noise windows lying on newly labelled sounds, i.e. 12 % of the XC Noise clips, mostly
  drumming that had no label.

New boxes were cut with the November options read back from v1: `--runs 2 --foreign-tol 1.5`,
tau 1.0, noise margin 0.5. Gen 4 trains on v2 (`generations.base_clips`); v2 is frozen once gen 4 is built
(later relabels go to a v3).

## Timeline

- **2026-11-09 → 11-12**: XC download, annotation tools, first annotations.
- **2026-11-17**: training pipeline (clips, recordist-grouped folds, learning curve) → v0. Survey sampling of 88 sites (66 train / 22 heldout), v0 detections, review GUI; 361 test and 496 train verdicts; gen_1 trained.
- **2026-11-18**: gen_0 vs gen_1 on the survey test set (too few positives to conclude). XC test set drawn, annotated blind and evaluated. Output cleanup (old learning-curve models deleted).
- **2026-11-19**: field false-alarm metric added (gen_1: about 60× fewer). gen_1 run on the train sites; review queue `train_gen1` rebuilt at gen_0's settings (events ≥ 0.35) and judged (250); gen_2 trained and evaluated on both test sets.
- **2026-11-20 → 11-23**: full survey moved to the MeSU cluster (Slurm job per drive). D4 done with gen_2 (5 752 files, 4 408 events at ≥ 0.5). Audit tool added and the D4 audit sample frozen (270 events, snippets cut).
- **2026-11-23 → 11-25**: D4 audit judged; Call threshold raised to 0.9; presence check; local visualisation page. D1 and D2 run on the cluster (13 896 files in all), D3 submitted. Audit sampled per class × site × bin from D1 on; D1/D2 judged (444 + 4). Drumming false alarms, mostly horse neighing, at a few Massif Central sites. D3 run and audited (143); recording schedule corrected on the page (sunset → +2 h); page: IGN base maps, départements, zoom. Gen 3 material and the heldout audit test set added; gen 3 trained and evaluated, adopted despite rule 2 (2 Song windows); full survey to be re-run with it.
- **2026-11-26**: gen_3 full survey on MeSU (16 231 files; jobs ran in parallel, events rebuilt on the laptop). Gen 3 audit sampled (2 025, 8 per stratum, 244 gen_2 verdicts reused), 991 judged: Song kept from 0.7.
- **2026-11-27 → 11-30**: dashboard: page thresholds, audio examples, phone layout, season overview, reliability panel and likely-true rates, review list, Song–Drumming overlap test, export & report (FR/EN).
- **2026-11-30**: dashboard in French by default (FR | EN switch), "likely true" renamed "estimated real detections", info bubbles as bullets naming each test; overlap comparison period selectable (1/2/4 weeks, season). Review packs: the 1,034 unjudged gen 3 audit events can be judged blind by the team in offline pages (`make_review_packs.py`), verdicts imported as `pack:<reviewer>` (`import_verdicts.py`).
- **2026-12-01**: dashboard tweaks (Drumming threshold 0.7 by default, verdict counts per class, panel order, merged presence/activity panel, season-overview selection and zoom; site audio examples below the threshold hidden). Water rails heard among the songs: team re-check of the Song labels and the whole gen 3 audit, two blind judgments per item in open packs (`make_review_packs.py` series A/B, sign-up sheet `suivi_lots.xlsx`, `--refill`, arbitration; `import_verdicts.py` consensus, same-name check, agreement/kappa). 24 packs frozen and shared.
- **2026-12-02**: pack pages without reference examples, shared as one zip per pack. `make_generation.py`: gen K also trains on the audit of every gen < K (`generations.audits`), so gen 4 will use the team's answers on gen 3's audit (train sites only); `--gen 3 --dry-run` reproduces gen 3 exactly.
- **2026-12-03**: first answers back (9 of 24 packs): 284 items with two answers, agreement 96 % [93, 98 %], kappa 0.94 [0.91, 0.97]; 11 of 64 of your Song labels judged another sound by both reviewers, 1 XC Song label → Drumming. Reviewer names kept out of git (codes). Talk material: `docs/presentation_2026-12.{en,fr}.md`, `make_demo.py`.
- **2026-12-04**: project upkeep while packs come back: pytest suite (unit / data / browser tiers), shared helpers in `src/common/`, pre-commit privacy guard, `project_status.py`, progress report PDFs (`make_report.py`), project book (`docs/book/`), `make_generation.py --as-of` (gen 3's training set reproduced exactly). Fixes found by the tests: (1) the heldout audit test set had drifted (it followed the survey's new Song floor and the pack consensus on one linked event: Song 32/14 → 19/5); it is now frozen as at gen 3's evaluation and reproduces `compare_audit.csv` exactly; (2) `outputs/clips/metadata.csv` listed 104 duplicated rows (the same window drawn twice; the files were right) and 6 `Other` rows without files: cleaned to one row per clip file (2 039; training data unchanged) and `make_training_clips.py` now skips a window drawn twice; (3) the last XC `Other` label (Enkelbeckasin-spel-Timaden2010-04-20, 21.8–31.4 s) relabelled Noise (`corrections.csv`), no clip cut. Sound atlas (`sound_atlas.py`): embeddings of the judged material, search by example (~7× enrichment for water rails), clusters of false positives, local map; detections drive by drive next.
- **2026-12-07**: sound atlas: clusters named by ear (`listen`), one gen 2 audit verdict corrected (Noise → Call) with `review.py --item`, atlas verdicts refreshed on re-embed, map in t-SNE / PCA / UMAP, 2D and 3D. Pack A11 received; imports held until every pack is back. Later: the Canard cluster re-heard, 9 sounds re-judged blind Noise → Call (13 items, all train sites; one-way corrections, so train-site precision drifts slightly up, heldout untouched); `review.py --item` now passes a verdict on to linked items (a copied gen 3 verdict and its gen 2 source); `audit_events.py report --dry-run` fixed. Mixtures: the models find both Drumming and Song in 2 % of the XC test windows holding both (table above); plan for a label pass and multi-label training.
- **2026-12-08**: mixture label pass done (49 XC training recordings, `annotator.py --only`): 4.6 % [0, 9.3 %] of Drumming boxes gained Song, under the 10 % gate, so no XC test v2; 16 previously unlabelled drumming stretches found. No model trained on mixtures (decision above). XC training clips v2 built from the label fixes (`update_clips.py`), for gen 4; the November cut's options read back from its clips (`--foreign-tol 1.5`).
- **2026-12-09**: last 9 review packs back (B02–B10): all 24 imported together (`import_verdicts.py`), agreement 91 % / kappa 0.88, 202 disagreements to arbitrate; XC labels changed, so `update_clips.py --force` is due before gen 4. Talk kit (`make_talk_kit.py`, `../presentation/`): generation figures and leakage checks (no field or XC leak; Call 0.9 threshold set on train + test sites of D4, same decision on train sites alone; test sites often within 1–2 km of a train site). Per threshold (gens 0–3, `evaluate.py` at 0.5 / 0.7 / 0.9): no field false alarm ≥ 0.9 for any gen, none ≥ 0.7 from gen 1 to 2 (gen 3: 0.10 / h); XC recall of gen 3 at the survey thresholds: Call (0.9) 59 %, Drumming (0.5) 75 %, Song (0.7) 72 %. Class colours unified (`common/colours.py`).
- **2026-12-09 (later)**: arbitration of the 202 disagreements imported (arbiter R01; 118 of them R01 had answered, own answer kept on 92): every pack item has its final verdict; full-survey audit of gen 3 final (2 025 / 2 025): all kept 0.933 [0.896, 0.952], heldout 0.917 [0.836, 0.952], kept Song 0.88 (water rails); XC clips v2 rebuilt with the arbitration relabels (2 101 clips, 21 recordings). Sound atlas map v2 (`sound_atlas.py map` → `data/survey/atlas/map.html`): judged ⇄ detections switch, colours by context and acoustic measures (peak frequency, bandwidth, pulse rate, entropy, contrast, level), filters, a click panel with audio, spectrogram, the 10 nearest items and commands; media are small files next to the page (16 kbps MP3, 16-grey PNG); full event clips only for queued events (`clips`). Judged atlas: 5 593 items.
- **2026-12-10**: gen_4 full survey on the cluster (16 231 files, 16 215 h): 12 620 kept events (Call 5 466, Drumming 4 489, Song 2 665; gen_3: 10 966) at the same thresholds. Checked before the commit: one raw result per listed recording, same file lists as gen_3, `events.csv` and `file_summary.csv` rebuilt identically from `raw/`. Next: gen 4's audit (`audit_gen4_<drive>` queues), no precision known until then.
- **2026-12-16**: packs A01–A12 done again by a new listener (R07): logged as third opinions (`import_verdicts.py`), no label changed; 97 % agreement with the final labels, 38 arbitrated items contested, 25 of them back to the arbiter in a second-look page (`--arbitration --second-look`). An independent check of the arbitration, whose arbiter had already answered 118 of the 202 items. No gen 5 yet: without gen 4's audit it would train on the same 3 144 judged items as gen 4. Gen 4 audit sample frozen (813 events, 511 to judge), cut on the cluster, and packed for the team: 530 events in 6 packs (C01–C03, D01–D03), two people each, answers pending. Dashboard output renamed `full_gen4.html`.
