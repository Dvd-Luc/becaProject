---
title: "Training and validating BirdNET"
chapter: 4
status: written
sources:
  - code/src/training/make_folds.py
  - code/src/training/run_learning_curve.py
  - code/src/training/plot_learning_curve.py
  - code/src/training/birdnet_training.sh
---

With the clips of chapter 3 you can train a BirdNET classifier. The question is how well
it will do on recordings it has never heard. A careless validation answers a different,
easier question: clips of one recording look alike, so a model validated on clips from
recordings it trained on scores far too well. This chapter validates the honest way,
grouping by recordist, and draws a learning curve to see whether more annotation would
pay.

In this chapter you will:

- split the clips into folds that never share a recordist,
- train one model per fold with `birdnet_analyzer`,
- run the learning curve and read it.

## Folds grouped by recordist

A recordist brings the same microphone, the same sites and often the same birds to all
their recordings. `make_folds.py` therefore keeps every clip of a recordist on the same
side of each split: validation then measures how the model does on sources it has never
heard.

```bash | Five folds (from code/)
python src/training/make_folds.py --clips-csv outputs/clips/metadata.csv \
    --xc-csv data/xc_gallinago_gallinago/metadata.csv \
    --out-dir outputs/folds --folds 5
```

Recordists are assigned to folds one by one, largest share of the rare classes first,
each to the fold where it keeps every class closest to one fifth:

```python | Balanced assignment of recordists (make_folds.py: assign_groups)
order = sorted(groups, key=lambda group: (-share(group), rng.random()))   # ①
load = [Counter() for _ in range(n_folds)]
fold_of = {}
for group in order:
    def cost(fold):                                                     # ②
        return sum(((load[fold][cls] + groups[group][cls]) / totals[cls]
                    - 1 / n_folds) ** 2
                   - (load[fold][cls] / totals[cls] - 1 / n_folds) ** 2
                   for cls in totals)
    best = min(range(n_folds), key=cost)
    fold_of[group] = best                                               # ③
    load[best].update(groups[group])
```

① Recordists that hold much of a rare class are placed first, while every fold still has
room; `--seed` only breaks ties, so the same seed gives the same folds.

② The cost of putting this recordist in a fold: how far each class's share moves from the
ideal 1/5.

③ One fold per recordist: a recordist can never be in both training and validation.

The clips are hard-linked into `fold_K/train/<class>/` and `fold_K/val/<class>/`, so no
disk space is duplicated, and `fold_stats.csv` counts clips and recordists per fold,
part and class. A test checks the grouping (chapter 12).

## Training with birdnet_analyzer

```bash | One model per fold, then predictions (from code/)
# models/fold_K.tflite
bash src/training/birdnet_training.sh
# models/preds/fold_K/
bash src/training/model_analysis.sh
python src/tools/confusion_matrix.py outputs/folds models/preds \
    results/confusion_matrices.csv
```

`birdnet_training.sh` trains `python -m birdnet_analyzer.train` on each
`fold_K/train` and validates it on `fold_K/val`; `model_analysis.sh` scores each
validation set with its fold's model; `confusion_matrix.py` counts what each class was
taken for.

::: note
The two shell scripts hard-code `outputs/folds/fold_0` ... `fold_4` and `models/`: run
them from `code/` after a 5-fold `make_folds.py`. The hyperparameters BirdNET used are
saved beside each model (`_Params.csv`); later generations reuse v0's (chapter 6).
:::

## The learning curve

Would annotating more XC recordings help? The learning curve trains on growing
fractions of the training recordists of each fold and watches the validation score.

```bash | Learning curve (from code/)
python src/training/run_learning_curve.py \
    --clips-csv outputs/clips/metadata.csv \
    --xc-csv data/xc_gallinago_gallinago/metadata.csv
python src/training/plot_learning_curve.py --models-dir models/lc \
    --work-dir outputs/lc --out-dir results/lc
```

By default it runs fractions 0.25, 0.5, 0.75 and 1.0, subset seeds 0, 1 and 2, and
5 folds: one model per combination (one seed only for 1.0, where the subset is the whole
pool). The validation recordists stay the same for every fraction, and for one subset
seed the subsets are nested (the 25 % set lies inside the 50 % set), so the curve
compares like with like. The run resumes: existing folds and models are skipped.

| File | Holds |
|---|---|
| `outputs/lc/frac_X/seed_S/fold_stats.csv` | clips and recordists per fold of that run |
| `models/lc/frac_X/seed_S/fold_K.tflite` | the model, with BirdNET's metrics beside it |
| `results/lc/learning_curve_summary.csv` | mean and SD over folds, per class, metric and fraction |
| `results/lc/learning_curve_<metric>.png` | one panel per class: folds as dots, mean ± SD |

## Reading the curves

Area under the precision-recall curve (AUPRC) on the validation recordists, mean over the
5 folds (`learning_curve_summary.csv`):

| Training recordists (mean) | 20 | 41 | 62 | 82 |
|---|---|---|---|---|
| Call | 0.906 | 0.946 | 0.956 | 0.959 |
| Drumming | 0.775 | 0.904 | 0.928 | 0.937 |
| Song | 0.906 | 0.950 | 0.947 | 0.944 |

Drumming gains most from more recordists; all three curves are nearly flat over the last
quarter. More XC annotation would bring little: the real problem lay elsewhere, in the
field, where the model had never heard wind, cattle and horses (chapter 6).

The model trained on all clips, `models/final/gallinago_v0.tflite`, is the survey's first
model, generation 0.

::: tip
The spread between folds is the spread between validation recordists. A wide spread
(Drumming at 25 %: SD 0.14) says the score depends on whom you test on: trust the
trend, not the third decimal.
:::

## Summary

- Folds never share a recordist, so validation measures new sources.
- One BirdNET classifier per fold; nested subsets for the learning curve.
- The curve flattens: more XC annotation would add little; field training did.
- `models/final/gallinago_v0.tflite` is generation 0.

## Going further

- `--help` of `make_folds.py`, `run_learning_curve.py`, `plot_learning_curve.py`.
- Chapter 6 for training on field verdicts; chapter 7 for the XC test on unseen
  recordists.
