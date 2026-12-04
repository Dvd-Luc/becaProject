---
title: "Measuring honestly"
chapter: 7
status: written
sources:
  - code/src/survey/evaluate.py
  - code/src/tools/annotation_tools.py
---

Chapter 6 produced a new generation. Is it better? "Better" hides three different
questions, and no single test set answers all of them: snipe Song and Drumming are rare at
the survey sites, so a field test set holds too few of them to measure recall, while
Xeno-canto recordings are full of snipe but sound nothing like the field. The project
therefore keeps **three test sets**, each frozen, each never used for training, and
`evaluate.py` scores every generation on exactly the same items.

In this chapter you will:

- learn which question each test set answers, and why it is built the way it is,
- run a comparison of generations and read its output,
- see how the results are weighted and how their intervals are computed,
- learn the rule that matters most: decide what "better" means before you look.

## Three test sets, three questions

| Test set | Items | Question | Script option |
|---|---|---|---|
| Survey test | 361 judged 3 s windows from the 22 heldout sites | How many false alarms in the field? | `--testset survey` (default) |
| XC test | 78 Xeno-canto recordings by 60 recordists never used for training | Does it recognise the classes on new recordists? | `--testset xc` |
| Heldout audit | 150 gen 2 audit events from 17 heldout sites | Which of gen 2's field events does it keep, and are they right? | `--testset audit` |

::: note
Field recall cannot be measured: when the test windows were drawn, Drumming was confirmed
at 2 of the 66 train sites and Song at 4 (HISTORY.md). The XC test measures recognition
instead, the survey test measures false alarms (which need no snipe present), and the
heldout audit measures what happens to real field detections.
:::

## The blind survey test set

`review.py --queue test` (chapter 6) drew it from the heldout sites: 3 s windows on
BirdNET's grid, stratified by v0's best score in the window (`review.test_bins`: 0, 0.1,
0.35, 0.5, 0.7, 1.0; `review.test_per_bin`: 80 per bin), judged without seeing the
prediction. Low-score windows are far more numerous than high-score ones, so each judged
window stands for many: its stratum's population divided by the windows judged in it.

```python | Each judged window stands for its stratum (evaluate.py: load_survey)
population = {row["stratum"]: int(row["population"])
              for row in read_dicts(review_dir / "test_strata.csv")}
n_judged = Counter(item["stratum"] for item in items)
weights = np.array([population[item["stratum"]] / n_judged[item["stratum"]]
                    for item in items])                                  # ①
...
hours = sum(population.values()) * WIN / 3600                           # ②
```

① Without these weights, the rare high-score windows would count as much as the mass of
quiet ones, and every rate would be badly biased.

② All heldout windows, judged or not, give the hours of audio behind the test set (about
22 h): false alarms are counted per hour of that audio.

Per class, and for "any snipe sound", `evaluate.py` reports the average precision (AP),
precision and recall at `generations.eval_thresholds` (0.35, 0.5, 0.7), and
**false alarms per hour**: weighted windows judged *not* to be a class that score at
least *t* for it. The intervals come from a bootstrap that resamples windows within their
stratum.

![False alarms per hour at a score of 0.5, any class, on the survey test set](../figures/false_alarms.svg)

Field training is what made the model usable: false alarms at 0.5 fell from 17.5 per hour
(v0) to 0.28 (gen 1), 0.05 (gen 2) and 0.20 (gen 3).

::: warning
The survey test set has 16 Call windows, 2 Song and no Drumming. Its Song AP rests on two
windows and means nothing; read only Call and the false alarms from it.
:::

## The XC test set: unseen recordists

A model can learn a recordist's microphone and site instead of the bird. To measure
recognition on sources it has never heard, the XC test set takes recordings that were not
yet annotated, by recordists who appear nowhere in the training annotations.

```bash | Drawing and annotating the XC test sample (from code/)
python src/tools/annotation_tools.py sample-test \
    --csv data/xc_gallinago_gallinago/metadata.csv \
    --labels-dir data/annotation_labels --dry-run           # show the draw
python src/tools/annotation_tools.py sample-test \
    --csv data/xc_gallinago_gallinago/metadata.csv \
    --labels-dir data/annotation_labels                     # freeze it
python src/tools/annotator.py --section annotator_xc_test   # annotate it
```

The draw (config section `xc_test`) fills three strata by XC `type` tag: `drum` (up to
25), `song` (30) and `random` (30). The tags are often wrong, so they only enrich the
sample; the truth is your annotation. At most `max_per_recordist` (2) recordings come from
one recordist, and recordists with more than `max_recordist_recordings` (10) unannotated
recordings are skipped, because every recording of a test recordist is lost for training.
The sample and its settings are frozen in `data/xc_test/sample.csv` and
`sample_settings.json`: a changed setting stops the run, `--force` redraws.

Each annotated recording is cut into a grid of 3 s windows. A window is positive for a
class when a label of that class covers enough of it:

```python | When a window is positive for a class (evaluate.py: load_xc)
for start, end, label in labels:
    shared = overlap(win_start, win_start + WIN, start, end)
    if shared >= min(TAU, end - start) - 1e-9:          # ①
        positive.add(label)
    elif shared > 0:                                    # ②
        partial.add(label)
```

① The rule of `make_training_clips.py`: at least 1 s of the call (`TAU`), or the whole
call when it is shorter.

② A smaller overlap is ambiguous: the window is left out for that class only, neither
positive nor negative.

The windows are not weighted, and the bootstrap resamples **recordists** with all their
windows, since the windows of one recording are not independent.

![Average precision on the XC test set per class, with 95 % intervals over recordists](../figures/xc_ap.svg)

On 727 windows (250 Drumming, 216 Song, 75 Call positives), gen 3 kept Call and Drumming
level with gen 2 and improved Song by +0.034 [+0.003, +0.095].

::: warning
The XC test recordings never go to `data/annotation_labels/`: they are annotated into
`data/xc_test/labels/`. The normal annotator skips every test recordist
(`annotator.exclude_csv`), and `make_generation.py` refuses XC clips from one. Keep it
that way, or the test stops measuring anything.
:::

## Heldout audit events

The full-survey audit (chapter 9) judged a random sample of gen 2's events at every site.
Its heldout events are a third test set: real field detections, judged blind, that no
model trained on. A generation **keeps** an event if its best window inside the event
reaches the event's floor; per class it reports the share of true events kept, the share
of false events removed and the precision of the events kept. Gen 2 is the reference:
it keeps all of them by construction, and its rescored scores equal the survey's (the run
prints this check).

This set is frozen, and the reason is a lesson. At first it was rebuilt at every run from
the survey's current floors and the latest verdicts. When the survey's Song floor was
raised to 0.7 and the team's consensus re-judged one event, the test set silently changed
(Song: 32 true / 14 false events became 19 / 5), and earlier results no longer
reproduced. It is now frozen on first use:

```python | The heldout audit set is frozen (evaluate.py: load_audit)
if frozen_path.exists() and not args.force:
    frozen = (json.loads(settings_path.read_text(encoding="utf-8"))
              if settings_path.exists() else {})
    if {key: frozen.get(key) for key in settings} != settings:      # ①
        raise SystemExit(...)
    rows = read_dicts(frozen_path)                                    # ②
else:
    rows = freeze_audit_test(review_dir, settings)                    # ③
```

① The settings (`generations.audit_test`: floors Drumming 0.5, Song 0.5, Call 0.9, and
`as_of`, the time of gen 3's evaluation) must match those it was frozen with.

② Every run then reads the same 150 events, verdicts and weights from
`data/survey/review/audit_testset.csv`.

③ Only the first run, or `--force`, draws it from the gen 2 audit queues, keeping
verdicts given up to `as_of`.

Gen 3 kept 97.8 % of the true Call events, all true Drumming and 99 % of true Song, and
removed 18 of the 20 false Drumming events (mostly horses): the precision of the kept
Drumming events rose from 0.648 to 0.990.

::: warning
`evaluate.py --testset audit --force` makes a **new** test set. Do it only on purpose,
re-run every generation on it, and record the change in HISTORY.md.
:::

## Running a comparison

```bash | Comparing generations 2 and 3 on the three test sets (from code/)
python src/survey/evaluate.py --gens 2 3 --dry-run        # write nothing
python src/survey/evaluate.py --gens 2 3                  # survey test set
python src/survey/evaluate.py --gens 2 3 --testset xc
python src/survey/evaluate.py --gens 2 3 --testset audit
```

The first listed generation is the reference: every other one gets a **paired
difference** to it, computed on the same bootstrap samples, with its own interval. If
that interval excludes 0, the change is probably real.

| File | Holds | Written by | Read by |
|---|---|---|---|
| `results/survey/compare.csv` | gen, class, metric, n_pos, value, lo, hi, diff_vs_gen*N*, diff_lo, diff_hi | `evaluate.py` | you, HISTORY.md, the report |
| `results/survey/compare_xc.csv` | the same, XC test set | `evaluate.py --testset xc` | the same |
| `results/survey/compare_audit.csv` | gen, class, metric, n_true, n_false, value, lo, hi, diff... | `evaluate.py --testset audit` | the same |
| `generations/gen_K/{test,xc,audit}_scores.csv` | the model's scores of every test window | `evaluate.py` (BirdNET) | later runs (cache) |

::: tip
Scores are cached per generation, so adding a generation later costs one BirdNET run on
the test windows and nothing else: just add it after `--gens`. Delete a cache file to
re-score.
:::

## Rules fixed before results

A test set is only honest if you decide what "better" means **before** you see the
numbers. Gen 3's rules were written into HISTORY.md before training it: adopt it only if
(1) no class has a significantly lower XC AP than gen 2, (2) survey false alarms per hour
are not higher, (3) on the heldout audit, at least 90 % of each class's true events are
kept and at least half of the 20 false Drumming events are removed.

Gen 3 met rules 1 and 3 and missed rule 2 (0.20 false alarms per hour against 0.05; the
difference interval includes 0). It was adopted anyway, and the deviation and its reasons
are recorded in HISTORY.md. That is the point of fixing rules first: a deviation becomes a
visible, argued decision instead of a quiet reinterpretation.

## Summary

- Three frozen test sets answer three questions: field false alarms (survey test),
  recognition on unseen recordists (XC test), and what happens to real field events
  (heldout audit).
- Survey windows are weighted by stratum; XC windows are not, and their bootstrap
  resamples recordists; the audit bootstrap resamples sites.
- Generations are compared on identical items, with paired differences and intervals.
- Write the adoption rules into HISTORY.md before training the next generation.

## Going further

- `python src/survey/evaluate.py --help` and
  `python src/tools/annotation_tools.py --help`.
- Chapter 6 builds the generations; chapter 9 explains the audit the third test set comes
  from; chapter 12 shows the tests that check these results still reproduce.
