# Snipe survey: team / lab presentation (Dec 2026), English

Speaker notes for a ~20 min talk to the team and lab. Same slides, numbers and demo steps as the
French version: **[version française](presentation_2026-12.fr.md)**. Each slide links to its
French counterpart (« FR »), so you can switch language mid-talk.

Numbers come from `HISTORY.md` and `code/results/survey/*.csv` on 2026-12-03. Re-check slide 8
on the day (see [On the day](#on-the-day)).

**Before the talk, read [Two rules for this talk](#two-rules-for-this-talk).** Part of the
audience is judging the review packs right now.

---

## Frame (~20 min)

| # | Slide | Time | Demo |
|---|---|---|---|
| 1 | One-line message | 1 min | |
| 2 | Question and data | 2 min | |
| 3 | Starting model: Xeno-canto | 2.5 min | **annotator.py** |
| 4 | Listening to the model's errors | 3 min | **review.py** |
| 5 | The full survey | 1.5 min | |
| 6 | How much can we trust it? | 3 min | |
| 7 | What the snipe do | 2.5 min | |
| 8 | Two ears per sound: the team re-check | 3 min | **pack page** |
| 9 | Next | 1 min | |
| | Thanks + questions | ~1 min | |

<a id="s1"></a>
### 1. One-line message (1 min) · [FR](presentation_2026-12.fr.md#s1)

**Say:** *"We listened to 16,000 hours of evening recordings from 88 sites with a model that
learnt from our own corrections, and we measured how far each detection can be trusted."*

- Visual: one spectrogram of snipe drumming (`spectrograms.png`, left panel) as a backdrop.

<a id="s2"></a>
### 2. Question and data (2 min) · [FR](presentation_2026-12.fr.md#s2)

- Where and when do Common Snipe display (drumming, song) and call, across the survey sites?
- **88 sites, 4 drives**, recorders running **sunset → sunset + 2 h** (two 1-hour files per evening).
- **16,231 files = 16,215 h** of audio: too much to listen to.
- Three target sounds: **drumming** (the tail feathers in display flight), **song** (the
  "chip-per" from the ground or a post), **call** (flight call).
- Visual: `spectrograms.png` (drumming / another sound taken for drumming / call).

<a id="s3"></a>
### 3. Starting model: Xeno-canto (2.5 min, with demo 1) · [FR](presentation_2026-12.fr.md#s3)

- BirdNET (pre-trained on birds worldwide) + our own classifier on top.
- Training material: **115 Xeno-canto recordings by 109 recordists**, annotated by hand →
  3 s clips: Call 633, Drumming 473, Song 749, Noise 184.
- Cross-validation **grouped by recordist**: the model is always tested on recordists it never heard.
- → **Demo 1 (annotator.py)**: how a recording is annotated. See [Demo 1](#demo-1-annotatorpy).

<a id="s4"></a>
### 4. Listening to the model's errors (3 min, with demo 2) · [FR](presentation_2026-12.fr.md#s4)

- v0 in the field: **17.5 false alarms per hour** (score ≥ 0.5). Xeno-canto is clean; the marsh at
  night is not.
- Fix: **listen to what the model flags, say what it really is, retrain**. Each round =
  one "generation".
- Sites are split once, **66 train / 22 heldout**: verdicts from train sites train the
  model; heldout sites only ever test it.
- Result (survey test set, heldout sites): **17.5 → 0.28 → 0.05** false alarms / h (gens 0, 1, 2),
  0.20 for gen 3. Recognition on unseen Xeno-canto recordists holds (AP Call 0.98,
  Drumming 0.94, Song 0.95 for gen 3).
- Visual: `generations.png`.
- → **Demo 2 (review.py)**: judging detections blind. See [Demo 2](#demo-2-reviewpy).
- Caveat: snipe are rare in the 20-min test clips (16 call windows, 2 song, 0 drumming), so the field
  test set measures **false alarms**; the Xeno-canto test set measures **recognition**.

<a id="s5"></a>
### 5. The full survey (1.5 min) · [FR](presentation_2026-12.fr.md#s5)

- Every recording, on the **MeSU cluster** (Sorbonne): about **2 s of computing per hour of audio**.
- Gen 3 keeps **10,966 events**: Call 4,058 (score ≥ 0.9), Drumming 4,066 (≥ 0.5), Song 2,842 (≥ 0.7).
- Visual: the dashboard's season overview (screenshot; see [Visuals](#visuals-to-add)).

<a id="s6"></a>
### 6. How much can we trust it? (3 min) · [FR](presentation_2026-12.fr.md#s6)

- **Blind audit**: a random sample per class × site × score bin, judged without seeing the
  prediction. Precision weighted by how many events each stratum holds; 95 % CI from resampling **sites**.
- The horse story (gen 2): Drumming precision was fine in Doubs/Jura but **horse neighing**
  fooled the model at some Massif Central sites. Train-site verdicts → gen 3. At **heldout** sites:
  precision of kept Drumming **0.65 → 0.99**, 18 of 20 false events removed, true events kept.
- Gen 3 says "Song" more readily: below 0.7 most Song events were wrong (precision 0.39 train,
  0.18 heldout) → **Song kept from 0.7** (decided on train-site verdicts only).
- All kept events: **0.947 [0.915, 0.963]** (heldout sites alone: 0.937 [0.871, 0.964]).
- Visuals: `spectrograms.png` (horse vs drumming), `audit_bins.png`.
- Caveat: gen 3 audit numbers are interim (about 1,000 of 2,025 sampled events judged by me);
  the team re-check (slide 8) completes them.

<a id="s7"></a>
### 7. What the snipe do (2.5 min) · [FR](presentation_2026-12.fr.md#s7)

- **Presence** (confirmed by listening, gen 3): Drumming at **35 sites** (27 not confirmed),
  Song at **50 sites** (2 not confirmed). "Not confirmed" means the best events were something
  else, **not** that the bird is absent.
- **Timing**: median kept event 33 min (Call), 37 min (Song), 45 min (Drumming) after sunset.
- **Song and drumming on the same evening** more than chance: observed / expected
  **1.19 [1.11, 1.36]**, and more than Drumming + Call (+0.12 [+0.04, +0.28]). Within an evening,
  song is not closer in time to drumming than expected.
- Site by site: 27 sites testable, 4 significant (q < 0.1), 3 clearly song-specific; repeated
  display (two evenings ≥ 7 days apart, EOAC atlas code 4) at 19 of 27.
- Visuals: dashboard "Song & Drumming together" forest plot, sunset panel.

<a id="s8"></a>
### 8. Two ears per sound: the team re-check (3 min, with demo 3) · [FR](presentation_2026-12.fr.md#s8)

- Why: some "songs" were questioned, so every Song label and every gen 3 audit event gets
  **two independent blind answers** from the team (2,331 items, 24 packs of ~195, ~1 h 30 each).
- Design: two series A/B; packs of a series share no item; your own earlier verdict doesn't
  count; **when two people agree, their answer wins**; disagreements are settled by arbitration.
- Fill in on the day: packs back ___ / 24, agreement ___ % [CI], kappa ___ (see [On the day](#on-the-day)).
- → **Demo 3 (pack page)**: see [Demo 3](#demo-3-review-pack-page).
- Say it neutrally: *"we want two independent ears on every sound"*; don't say which way the
  doubts go (it would prime the people still judging).

<a id="s9"></a>
### 9. Next (1 min) · [FR](presentation_2026-12.fr.md#s9)

- **Gen 4** trains on the team's answers (gen 3 audit events at train sites + corrected labels).
- Its adoption rules are written **before** training (as for gen 3): recognition not lower on the
  Xeno-canto test, field false alarms not higher, true heldout events kept.
- Then: corrected precision per class and site, and the dashboard shared with the team.
- **Thanks** to the reviewers (name them).

---

## Two rules for this talk

1. **Never show a packed item.** Several people in the room are judging the packs blind. The
   demos use only items that are in no pack, not linked to one, and from recordings that hold
   none (built by `make_demo.py`). Don't open a real pack page (A01…B12) on the projector.
2. **The demos never write to the real data.** The demo commands below write into
   `code/results/survey/review_packs/demo/` only. Don't run `review.py` or `annotator.py`
   without the demo options.

Also: no map with exact positions on a slide (snipe breeding sites). Use the dashboard map
without base map, or at département scale, and keep the slides off the web.

---

## Demo script

**Setup (once, the day before, from `code/`):**

```bash
source ../.becavenv/bin/activate
python src/tools/make_demo.py --figures --lang en      # demo page, queue, annotator section, figures
python src/tools/make_demo.py --figures --lang fr      # French figures too
```

- Everything lands in `code/results/survey/review_packs/demo/` (gitignored).
- Keep `answers.csv` and `annotator_answers.csv` (the answer keys) open on **your** screen only.
- After a rehearsal, run `python src/tools/make_demo.py --force` to clear the demo verdicts and
  labels (same items, same order).
- Rehearse each demo once, with sound through the room's speakers.

### Demo 1: annotator.py

```bash
python src/tools/annotator.py --config results/survey/review_packs/demo/demo_config.yaml --section annotator_demo
```

1. Opens `XC792404` (drumming, 45 s, Harald Pfleger, Xeno-canto, CC licence: credit on the slide).
2. Space: play the visible part. **Say:** *"Each recording is annotated by hand: the span and what it is."*
3. Drag over a drumming bout (the first is at about 2.8–4.2 s), press **1** (Drumming). It turns into a label.
4. Mouse wheel: zoom; `[` `]`: contrast; right-click a label to adjust it.
5. **s**: saves (to the demo folder) and opens `XC465999` (calls, 16 s, Bodo Sonnenburg).
   Drag over one call (about 1.3–1.5 s) and press **3** (Call).
6. Close the window. **Say:** *"These labels become 3 s training clips."*

- Keys: 1 Drumming, 2 Song, 3 Call, 4 Other; Space play; s save + next; x "no calls"; b back.
- Fallback: a screenshot of the window with labels (take it during the rehearsal).

### Demo 2: review.py

```bash
python src/survey/review.py --queue audit --drive DEMO --dir results/survey/review_packs/demo/review --n 4
```

1. Seven blind items (only `--n 4` shown). The window title shows the site name (commune +
   recorder), never a position. **Don't run it with `--list` on the projector**: the list shows the
   predicted classes.
2. Space: play the event; **c**: with context. **Say:** *"I don't see what the model predicted: I say what I hear."*
3. Answer: **1** Drumming, **2** Song, **3** Call, **0** Noise, **u** unsure, **b** back.
4. Answer key (your screen only), items 1–4 of the queue:
   1 drumming (true, 0.73) · 2 call (true, 0.94) · 3 call judged noise (0.56) · 4 drumming judged noise (0.66).
5. Close (q). **Say:** *"Each answer is saved at once; on train sites it trains the next model, on heldout sites it only tests it."*

- Fallback: a screenshot of the window during an item.

### Demo 3: review pack page

Open `code/results/survey/review_packs/demo/DEMO.html` in a **private window** (nothing is kept).

1. It opens in French, like the team's pages; show the **FR | EN** switch (top right).
2. Point at: the name box (always the same name), « Comment faire » (the instructions), the spectrogram,
   the **white box** (the sound to judge), the six answers (including **Râle d'eau** / water rail).
3. Play the box (Space). Answer with keys 1–6. Show ← to go back and change an answer.
4. Answer key (your screen only): DEMO-001 call · 002 drumming · 003 drumming · 004 drumming judged
   noise (horse-like) · 005 drumming judged noise · 006 call. **DEMO-004** and **DEMO-006** are the clearest.
5. Show **Exporter mes verdicts**: it downloads `verdicts_DEMO.csv`. **Don't import it** (DEMO is no real pack).
6. **Say:** *"No site, no date, no prediction, no earlier answer: just the sound. Two people judge each one."*

- Fallback: a screenshot of the page (`make_demo.py` builds it, take one during the rehearsal).

---

## Visuals to add

| Visual | Shows | Source |
|---|---|---|
| `generations.png` | false alarms / h (log) and Xeno-canto AP, gens 0–3, with CIs | `make_demo.py --figures` (from `demo/eval/`, `evaluate.py` gens 0–3) |
| `audit_bins.png` | gen 3 precision per class × score bin, train vs heldout; why Song starts at 0.7 | `make_demo.py --figures` |
| `spectrograms.png` | drumming, another sound taken for drumming, call | `make_demo.py --figures` (`--spec-items` to choose other items) |
| Feedback loop | the generations as a cycle | the diagram below |
| Season overview | evenings with detections per site, season curve | dashboard `full_gen3.html`, screenshot |
| Overlap forest plot | Song × Drumming site by site | dashboard, panel "Song & Drumming together" |
| Reliability panel | raw vs estimated real detections | dashboard, panel "How reliable" |
| Map | presence per site | dashboard, **without base map / département scale only** |

Figures in French: `figures/fr/` (`--lang fr`, decimal commas).

```mermaid
flowchart LR
  XC[Xeno-canto<br/>hand annotations] --> M0[model gen 0]
  M0 --> D[detections at<br/>train sites]
  D --> V[blind verdicts<br/>by ear]
  V --> M1[next generation]
  M1 --> D
  M1 --> S[full survey<br/>16,215 h]
  S --> A[random blind audit<br/>precision + CI]
  A --> V
  H[heldout sites] -. test only .-> T[test sets]
```

---

## On the day

From `code/`, with the exports received so far copied into `data/survey/review/packs/received/`:

```bash
python src/survey/import_verdicts.py data/survey/review/packs/received/verdicts_*.csv --dry-run
```

- Gives packs back, items with two answers, agreement per pair and overall (Wilson CI) and
  Cohen's kappa (bootstrap CI): copy them onto slide 8. `--dry-run` writes nothing.
- If nothing is back yet, say "in progress: 24 packs out".

---

## Glossary EN → FR

| English | Français |
|---|---|
| drumming | chevrotement |
| song | chant |
| call | cri |
| water rail | râle d'eau |
| another sound / noise | autre son / bruit |
| unsure | incertain |
| heldout sites | sites de test (mis de côté) |
| train sites | sites d'entraînement |
| precision (share of true detections) | précision (part de vraies détections) |
| recall | rappel |
| false alarms per hour | fausses alarmes par heure |
| average precision (AP) | précision moyenne (AP) |
| score bin | classe de score |
| blind | à l'aveugle |
| audit (random sample) | audit (échantillon aléatoire) |
| confidence interval | intervalle de confiance (IC) |
| generation (of the model) | génération (du modèle) |
| agreement, kappa | accord, kappa |
| consensus, arbitration | consensus, arbitrage |
| review pack | lot d'écoute |
| repeated display (atlas code 4) | parades répétées (code atlas 4) |
