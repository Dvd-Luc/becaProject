---
title: "Two pairs of ears"
chapter: 10
status: written
sources:
  - code/src/survey/make_review_packs.py
  - code/src/survey/import_verdicts.py
  - code/src/survey/viz_assets/review_pack.html
---

Every verdict so far came from one person. In December 2026 water rails were heard among
the events labelled Song: a confusion one listener can repeat a hundred times without
noticing. The answer was a second, independent listening by the team: every audit event of
the current generation, the earlier Song verdicts and the XC Song annotations, each judged
blind by **two different people**, with nothing to install. This chapter builds those
review packs and brings the answers back.

In this chapter you will:

- build the packs and understand how two series share their items,
- see what a reviewer sees, and what stays hidden,
- import answers: consensus, disputes and arbitration,
- measure agreement between reviewers,
- keep reviewer names out of git.

## What goes in the packs

| Source | Items | Why |
|---|---|---|
| `audit` | every event of the current generation's audit queues, judged or not | precision with two judgments |
| `recheck` | survey items you labelled Song in the other queues (never the test queue) | the water rail doubt |
| `xc` | the XC annotations labelled Song (label span ± `review.context_s`) | the training labels themselves |

The three are shuffled together, so a reviewer cannot tell them apart. In all, 2,331
items (2,025 audit, 185 survey Song, 121 XC Song) went into 24 packs of about 195: 4,662
judgments.

## Packs, series and conflicts

```bash | Building the packs (from code/)
python src/survey/make_review_packs.py --dry-run  # packs, sizes, shared items
python src/survey/make_review_packs.py            # freeze packs, write pages
```

Two series (`review_packs.copies`: 2) each hold every item once: A01, A02, ... and B01,
B02, .... Both are cut from one shuffled order, series B shifted by half a pack:

```python | Two series from one shuffled order (make_review_packs.py: build_series)
keys = sorted(keys)
random.Random(seed).shuffle(keys)                                   # ①
n_packs = ceil(len(keys) / per_pack)
for k in range(copies):
    letter = chr(ord(first_letter) + k)
    shift = round(k * per_pack / copies) % max(1, len(keys))        # ②
    order = keys[shift:] + keys[:shift]
    for j in range(n_packs):
        chunk = order[j * per_pack:(j + 1) * per_pack]
        random.Random(f"{seed}-{letter}{j + 1:02d}").shuffle(chunk)  # ③
        packs[f"{letter}{j + 1:02d}"] = chunk
```

① One seeded shuffle (`review.seed`): the packs can be rebuilt exactly.

② Series B starts half a pack later, so each B pack shares about half its items with
exactly two A packs, and two packs of one series never share anything.

③ Each pack is shuffled again, so the shared items are not in the same order.

Each page names the two packs it shares items with, and the sign-up sheet
(`suivi_lots.xlsx`) flags a reviewer who takes both. The packs are frozen in
`review_packs.dir/<pack_id>.csv`; `--force` cuts them again, and only while no answer
has come back.

## What a reviewer sees

Each pack is **one HTML file**, audio inside, that opens offline by double-click on a
computer or a phone. It shows the clip, its spectrogram and the span to judge, under a
pack item number. The answers are Drumming, Song, Call, Other sound, Water rail and
Unsure, with keys `1` to `6`; the page saves them in the browser and exports a small CSV.

::: warning
The pages are blind on purpose: never the item id, site, date, predicted class, score or
your earlier verdict, and never a position. The mapping from pack item to event stays in
the frozen CSV on your computer. A test checks the 24 shared pages (chapter 12).
:::

## Importing answers

```bash | Importing returned exports (from code/)
cp verdicts_A01.csv data/survey/review/packs/received/
python src/survey/import_verdicts.py \
    data/survey/review/packs/received/verdicts_*.csv --dry-run
python src/survey/import_verdicts.py \
    data/survey/review/packs/received/verdicts_*.csv
```

Each line is checked against its frozen pack and written to the import log
(`verdicts_log.csv`). The first answer of an item waits. The second, from another person,
settles it:

```python | Consensus or dispute (import_verdicts.py: main)
values = {stored_of(answer["verdict"]) for answer in mine}          # ①
if len(values) == 1:
    entry["status"], consensus = "agreed", values.pop()             # ②
    ...  # appended to the item and its linked event: pack:<A>+<B>@<time>
else:
    entry["status"] = "disputed"                                    # ③
    ...  # Unsure appended: disputed:<A>+<B>@<time>
```

① A water rail is stored as Noise ("other sound"): the class list does not grow.

② Agreement wins, whatever your earlier verdict was. For an XC item, a changed label is
rewritten in its label file and logged in `corrections.csv`.

③ A disagreement makes the item Unsure, so every script leaves it out until it is
arbitrated.

A second answer signed with the first answer's name (case and accents ignored) is logged
as `same reviewer` and not counted. Re-importing the same files adds nothing.

::: note
A verdict copied from gen 2 (chapter 9) is the same audio: the gen 2 event is *linked*
to the gen 3 item and receives the same consensus.
:::

## Refills and arbitration

```bash | At the end (from code/)
python src/survey/make_review_packs.py --refill --dry-run
python src/survey/make_review_packs.py --refill
python src/survey/make_review_packs.py --arbitration --arbiter "NAME"
```

`--refill` puts the items that still lack two different answers, once all their packs are
back, into new packs (C01, ...), each naming who must not take it. `--arbitration` gathers
the disputes into one page for the arbiter, **not** blind: it shows both answers. Its
export goes through `import_verdicts.py` like the others and is stored as
`arbitrated:<code>@<time>`.

## Agreement between reviewers

Each import prints, and writes to `packs/agreement.csv`, the agreement per pair of
reviewers and overall: the share of agreeing answers (Wilson 95 % interval) and Cohen's
kappa, agreement corrected for chance (bootstrap over items, `review_packs.boot` draws).
After the first 9 packs: 284 items with two answers, 96 % agreement [93, 98], kappa 0.94
[0.91, 0.97], 12 disputes. And 11 of 64 of your Song labels were heard as another sound by
both reviewers.

## Reviewer codes and privacy

Reviewer names never enter git. Each typed name gets a code (R01, R02, ...) in
`packs/reviewers.csv`, which is gitignored like `packs/received/` (the exports as they
came in). Every committed file holds codes; only the pages, the sign-up sheet and the
console show names. The commit guard refuses a name that slips through (chapter 12).

| File | Holds | In git |
|---|---|---|
| `packs/<pack_id>.csv` | the frozen pack: item, queue, linked event, audio cut | yes |
| `packs/verdicts_log.csv` | every imported answer, status, reviewer code | yes |
| `packs/agreement.csv` | agreement and kappa per pair | yes |
| `packs/reviewers.csv` | code ↔ name | **no** |
| `packs/received/` | the exports as received | **no** |
| `results/survey/review_packs/*.html` | the shared pages | **no** (audio inside) |

## Summary

- Every item is judged blind by two different people, in two shifted series of packs.
- Agreement wins over your earlier verdict; disagreement becomes Unsure until arbitrated.
- Agreement and kappa measure how reproducible the verdicts are.
- Names stay on the laptop; git only ever sees codes.

## Going further

- `--help` of `make_review_packs.py` and `import_verdicts.py`; README step 12, "Review
  packs".
- Chapter 9 for the audit queues the packs re-judge; chapter 12 for the tests that
  re-run this whole import in a sandbox.
