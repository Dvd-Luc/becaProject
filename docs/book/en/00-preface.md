---
title: "Preface"
chapter: 0
status: written
sources: []      # an overview: README.md and HISTORY.md change every session, so not tracked
---

This book is the handbook of becaProject: a research pipeline that finds Common Snipe
(*Gallinago gallinago*, "bécassine des marais") in a season of field recordings. Recorders
at 88 sites listened for two hours every evening from March to June; that is about 16,200
hours of audio, far too much to hear. A BirdNET classifier, retrained for three snipe sounds
(**Drumming**, **Song** and **Call**), listens instead, and people check what it says.

You are taking the project over, or joining it. You need to run every stage, understand
why it is built the way it is, and change it without breaking the results that already
exist. This book walks you through it in the order the work was done.

In this preface you will:

- see the whole pipeline on one page,
- learn the conventions the chapters use,
- meet the three rules that protect the results.

## The pipeline on one page

The stages are coupled through files, not through code: each script reads the files the
previous one wrote and writes its own, so you can rerun any stage alone.

| Stage | Script | What it produces | Chapter |
|---|---|---|---|
| Fetch | `recording_fetch_xc.py` | Xeno-canto recordings + metadata | 3 |
| Annotate | `annotator.py` | Audacity label files | 3 |
| Clips | `make_training_clips.py` | 3 s training clips per class | 3 |
| Folds | `make_folds.py` | cross-validation folds grouped by recordist | 4 |
| Survey | `sample_clips.py` | per-drive plans, train / heldout sites, 20 min clips | 5 |
| Detect | `detect.py` | BirdNET windows, events, summaries | 5 |
| Review | `review.py` | verdicts on detections | 6 |
| Generations | `make_generation.py` | a model retrained on field verdicts | 6 |
| Evaluate | `evaluate.py` | comparisons on three test sets | 7 |
| Full survey | `detect_drive.py` | every recording analysed (cluster) | 8 |
| Audit | `audit_events.py` | precision of the full-survey events | 9 |
| Team review | `make_review_packs.py`, `import_verdicts.py` | two blind answers per item | 10 |
| Dashboard | `build_viz.py` | one local page to explore the season | 11 |

Chapter 1 explains the bird and the survey, chapter 2 sets up your machine, and chapter 12
shows the tools that keep the project healthy (tests, the commit guard, the status tool
and the progress report). Appendix A lists every file format, appendix B the
configuration.

## Conventions

- **Commands** are run from `code/`, with the virtual environment active
  (`source ../.becavenv/bin/activate`). Every path in a command or in the configuration
  is relative to `code/`.
- **Try first**: most scripts take `--dry-run`, which shows what would happen and writes
  nothing. Run it before the real command.
- **Resuming**: scripts skip outputs that already exist; `--force` redoes them. Samples
  and plans are frozen to CSV on first use and reused as they are.
- **Numbers** come from `HISTORY.md` on the day the chapter was written. HISTORY.md is the
  record of what was done; when a number here and there differ, HISTORY.md wins.
- **Boxes**: a *Note* gives background, a *Tip* a faster or safer way, a *Warning*
  something that would damage results or privacy.
- The book exists in English and French; both say the same thing.

## Three rules that protect the results

::: warning
**Microphone positions never leave this computer.** The recorders sit on snipe breeding
sites. Positions are never printed, committed or uploaded: the geodata folder, the
dashboard and the review pages are kept out of git.
:::

::: warning
**Heldout sites and test sets stay blind.** Sites are split once into *train* and
*heldout*. Only verdicts from train sites may train a model; heldout sites and the test
sets only measure. Test items are never re-judged once results have been seen.
:::

::: warning
**Reviewer names never reach git.** Team members appear as codes (R01, R02 ...); the table
that maps codes to names stays on the laptop.
:::

The commit guard of chapter 12 refuses a commit that breaks the first or the third rule;
the tests check the second.

## Where else to look

- `README.md`: the reference, stage by stage, with every option.
- `HISTORY.md`: what each model and dataset is, and every result so far.
- Each script's `--help`: its manual (usage, what it reads and writes).
- The progress report (`results/report/progress_full.pdf`): where things stand today.

## Keeping this book current

Each chapter lists the files it explains. When one of them changes, the chapter is
flagged as *stale* at the end of a work session, and `/book <chapter>` in Claude Code
updates it, first in English, then in French.

## Summary

- The pipeline is a chain of scripts linked by files; you can rerun any stage alone.
- Run commands from `code/`, try `--dry-run` first, and trust HISTORY.md for numbers.
- Never move positions or names out of the laptop, and never let heldout data train.
