---
title: "Auditing detections"
chapter: 9
status: written
sources:
  - code/src/survey/audit_events.py
---

The full survey (chapter 8) produced about eleven thousand events. Some are wrong, and
nobody can listen to them all. The audit listens to a random sample, chosen so that the
answers can be scaled back up to every event: how many of the Drumming events are really
Drumming, at which scores, at which sites. A second step, the presence check, asks a
simpler question site by site: is the class there at all?

In this chapter you will:

- draw a stratified random sample of events and freeze it,
- cut the audio snippets and judge them blind,
- turn verdicts into weighted precision with site-bootstrap intervals,
- run the presence check, site by site.

## Strata and sample sizes

Events differ a lot from one class, site and score to another, so the sample is
**stratified**: events are grouped, and a fixed number is drawn at random in each group.

```bash | Drawing a drive's audit sample (from code/)
# strata, populations
python src/survey/audit_events.py sample --drive D1 --dry-run
python src/survey/audit_events.py sample --drive D1  # draw and freeze
```

`review.audit_strata` chooses the groups. The default, `site_bin`, crosses class × site ×
score bin (`review.audit_bins`: 0.5, 0.7, 0.9, 1.0), with `audit_per_site_bin` events
each, so every site is heard at low and high scores. `bin` (class × bin) was used for the
first drive, D4; `--per-stratum N` overrides the number for one drive. A stratum smaller
than that is taken whole. The draw is seeded by `review.seed` and the drive.

The sample and the stratum populations are frozen in `audit_<drive>_queue.csv` and
`audit_<drive>_strata.csv`. If the events change under a frozen sample (another
threshold, another model), the script stops; `--force` redraws, and only while nothing is
judged yet.

::: note
Each generation has its own audit queues: `audit_<drive>` for gen 2,
`audit_gen<K>_<drive>` after it. From gen 3 on, a sampled event that an earlier
generation's audit already judged (same file and class, start within 1.5 s) gets that
verdict copied, marked `copied:<queue>@<time>`: the same audio, already judged blind.
:::

## Cutting snippets

```bash | Cutting the audio of the queued events (wherever the audio is)
# test
python src/survey/audit_events.py cut --drive D1 --root /mnt/d --limit 3
python src/survey/audit_events.py cut --drive D1 --root /mnt/d
```

Each event is written as a small WAV snippet with `review.context_s` (10 s) on each side,
in `drive_detection.dir/audit/snippets/`. Run it where the audio is: on the laptop with
the drive plugged in, or on the cluster with `--root $SCRATCH/beca/audio/<drive>`. The
first cut also takes the presence candidates (below), so a drive is needed only once.

## Judging blind

```bash | Judging the audit sample (from code/)
python src/survey/review.py --queue audit --drive D1
```

The window shows neither the predicted class nor the score: you say what you hear, with
the same keys as in chapter 6. The verdicts go to `audit_<drive>_judgments.csv`.

::: warning
The audit covers train **and** heldout sites. Its heldout verdicts measure; only its
train-site verdicts may ever train a model, and `make_generation.py` enforces it
(chapter 6). The heldout gen 2 events also form the third test set (chapter 7).
:::

## Weighted precision and the site bootstrap

An event is correct when the verdict is its predicted class; Unsure is left out. Each
stratum counts for its population, not for the number of events judged in it:

```python | Population-weighted precision (audit_events.py: precision)
correct, judged = Counter(), Counter()
for item in items:
    key = (item["drive"], item["stratum"])
    judged[key] += 1
    correct[key] += item["verdict"] == item["predicted"]
used = [key for key in keys if judged[key]]                             # ①
total = sum(population[key] for key in used)
return sum(population[key] * correct[key] / judged[key]                 # ②
           for key in used) / total, missing
```

① Strata with no usable verdict are left out of the weights, and counted as `missing`.

② A stratum of 1,000 events with 8 judged counts 1,000 times its precision: the result
estimates the precision of *all* the events, not of the sample.

The 95 % interval comes from a bootstrap that resamples **sites** within each drive
(`review.audit_boot`, 1,000 draws): errors cluster at sites (most false Drumming of gen 2
was horse neighing at a few sites; 13 of the first 24 Call errors came from one
recorder), so sites, not events, are the independent units.

```bash | The report (from code/)
python src/survey/audit_events.py report                  # all sites
python src/survey/audit_events.py report --split heldout  # heldout sites only
```

It writes precision per class × bin, per class, per class over the events the survey
keeps ("kept") and over all events (`results/survey/audit_full_gen<K>.csv`), plus judged
and correct per site (Wilson intervals), the confusion between predicted class and
verdict, and the presence status of every site.

![Gen 3 audit: precision per class and score bin, train sites hollow, heldout filled](../figures/audit_precision.svg)

For gen 3, the precision of all kept events was 0.947 [0.915, 0.963], and 0.937
[0.871, 0.964] at heldout sites. Song between 0.5 and 0.7 was mostly noise (0.39 at
train sites), which is why the survey keeps Song from 0.7 (chapter 8).

::: tip
Once a generation has trained on audit verdicts of the train sites, its train-site
precision is optimistic: it has heard those sounds. Report the heldout number
(`--split heldout`).
:::

## Presence per site

Precision says how often an event is right. It does not say whether the bird is at a
given site: a site may rest on one or two events. The presence check settles that, for
the classes in `review.presence_labels` (Drumming, Song):

```bash | The presence check (from code/)
python src/survey/audit_events.py presence --drive D1 --dry-run
python src/survey/audit_events.py presence --drive D1
python src/survey/review.py --queue presence --drive D1
```

For each site and class with events but no confirming verdict yet, the best events not
judged yet are queued, up to `presence_per_site` (5) per site. A site becomes
**present** (at least one event confirmed), **not confirmed** (every judged event was
something else) or **not judged**. A site and class confirmed by an earlier generation
stays present and is never queued again. The statuses are in
`results/survey/presence_full_gen<K>.csv`.

| File | Holds | Written by | Read by |
|---|---|---|---|
| `audit_<drive>_queue.csv` (or `audit_gen<K>_...`) | the frozen sample, with snippet offsets | `audit_events.py sample` | `review.py`, `report`, packs |
| `audit_<drive>_strata.csv` | kind, stratum, population, sampled | `sample` | `report`, the dashboard |
| `presence_<drive>_queue.csv` | the frozen presence check | `presence` | `review.py`, `report` |
| `audit_full_gen<K>*.csv` | precision, per-site counts, confusion | `report` | HISTORY.md, dashboard, report |

## Summary

- The audit is a stratified random sample of events, frozen per drive and generation.
- Snippets are cut once where the audio is; judging is blind.
- Precision is weighted by stratum population, with intervals from a site bootstrap.
- The presence check confirms each class site by site.

## Going further

- `python src/survey/audit_events.py --help`; README step 12.
- Chapter 10 adds a second pair of ears to these verdicts; chapter 11 shows precision and
  presence on the dashboard.
