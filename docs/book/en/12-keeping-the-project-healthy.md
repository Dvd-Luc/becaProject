---
title: "Keeping the project healthy"
chapter: 12
status: written
sources:
  - code/tests/conftest.py
  - code/src/tools/check_commit.py
  - code/src/tools/project_status.py
  - code/src/tools/make_report.py
---

A research pipeline decays quietly: a threshold changes and a test set drifts, a helper is
copied and the copies diverge, a name slips into a commit. Four tools catch these before
they cost you a result: the tests, the commit guard, the status tool and the progress
report. None of them is clever; they work because they run every time.

In this chapter you will:

- run the three tiers of tests and read their output,
- install the commit guard and know what it refuses,
- ask the status tool where each stage stands,
- build the progress report, in a full and a shareable version,
- see how the project is run day to day with Claude Code.

## The test tiers

```bash | Running the tests (from the repository root)
# unit + data tiers: under a minute
pytest
# whole-repo privacy scan, pack pages, events rebuilt from raw
pytest -m slow
# dashboard and pack pages in headless Chrome
pytest -m browser
# only what failed last time
pytest --lf
```

| Tier | Data | Checks, for example |
|---|---|---|
| unit | synthetic, in a temporary sandbox | event merging, fold grouping, weighted AP, review-pack import (consensus, disputes, names), the frozen audit set rules |
| data | your local data (skipped when missing) | committed comparisons reproduced, gen 3's training set rebuilt with `--as-of`, train-site clips only, no XC test recordist in training, the test queue never re-judged |
| slow | local data, long | the whole repository passes the commit guard; the 24 shared pack pages hold nothing identifying |
| browser | headless Chrome (Windows `chrome.exe` from WSL) | the dashboard loads, switches language and exports; its exact test matches scipy |

The tests are quiet: when everything passes, the whole output is one line. A failing
comparison gives a count and at most five differences, and writes the full list to
`code/tests/_failures/<name>.txt`.

The sandbox is what makes the unit tests safe: a fixture copies the configuration with
every data folder moved into a temporary directory, so a test can run the real scripts
end to end without touching your data.

```python | A configuration that points into a temporary folder (conftest.py)
for section, body in cfg.items():
    for key, value in body.items():
        if key in PATH_KEYS and isinstance(value, str) ...:              # ①
            body[key] = str(tmp_path / section / key)                    # ②
```

① Every key that names a folder or a data file (`dir`, `labels_dir`, `metadata_csv`,
...); the dashboard's template and libraries stay where they are.

② Each one is moved under the test's own temporary folder (a file keeps its name).

::: tip
A check you run twice belongs in `code/tests/`, not in a scratch script: next time it
runs by itself. `code/tests/data/` holds the checks on real data, `code/tests/browser/`
the page checks (with `chrome.py: run_probe`, which loads a page headless and returns
what a small JavaScript probe collected).
:::

## The commit guard

```bash | Installing the guard (once, from code/)
python src/tools/check_commit.py --install  # writes .git/hooks/pre-commit
python src/tools/check_commit.py --all      # audit every tracked file
```

A git hook is a script git runs itself, here before every commit, whoever commits. The
guard refuses audio, images and models, Claude files, `code/data/geo/` (except the public
département outlines), the dashboard and pack pages, report PDFs, the reviewer table and
received exports; it also searches the **added lines** for a reviewer's name (case, accents
and word order ignored, reported by code only) and for coordinate columns. It is silent
when all is fine. A deliberate exception: `git commit --no-verify`.

## Where does each stage stand?

```bash | The status tool (from code/)
python src/tools/project_status.py             # every section
python src/tools/project_status.py --problems  # only what needs action
```

It reads, never writes: models and caches per generation, files analysed per drive, audit
and presence progress, packs back and items settled, local-only files. It also lists
outputs older than their inputs, for example the audit report older than the newest
verdicts ("run `audit_events.py report`"), or the dashboard older than its template.
`--problems` prints nothing when nothing needs doing.

## The progress report

```bash | Building the report (from code/)
python src/tools/make_report.py --dry-run
python src/tools/make_report.py
```

It writes two PDFs in `results/report/`: `progress_full.pdf` for you (site names, the
latest session notes) and `progress_share.pdf` to share, where every site and commune name
becomes "site 041 (25)" and the build stops if one is left. Both hold where things stand,
verdicts over time, training sets and test results per generation, audit precision, the
season, the team review, spectrogram examples and HISTORY.md. `metrics.csv` keeps a few
key numbers per build date, so the report shows their progression; `examples.csv` freezes
the example gallery. Both CSVs are committed, the PDFs are not.

::: note
`make_report.py --figures DIR` writes the charts as SVG files: this book's figures come
from it.
:::

## Working with Claude Code

The project has been run with Claude Code, an AI assistant working in the terminal. You
do not need it, but if you use it, these pieces matter:

- `CLAUDE.md` (repository root, not in git) is read at the start of every session: what
  the project is, the rules, the stages in brief. Stage details are in `.claude/notes/`,
  read when a stage is touched.
- **Skills** are folders of instructions started by a command: `/resume` (start of
  session: last log entries, git, status), `/wrap-up` (end of session: dated log entry,
  HISTORY.md, the report, stale book chapters), `/commit` (flagged commits, tests first),
  `/new-script`, `/run-stage`, and `/book` (this book).
- The session log `.claude/session-log.md` and HISTORY.md together tell what happened
  and why.

::: warning
`CLAUDE.md`, `.claude/` and the skills in `~/.claude/` are local, not in git. If you take
the project over on another computer, copy them, or start from HISTORY.md, the README and
this book.
:::

## Summary

- `pytest` in under a minute, one line when all is well; `-m slow` and `-m browser` for
  the long checks.
- The commit guard keeps names, positions and heavy files out of git.
- `project_status.py --problems` says what is stale; `make_report.py` shows progress.
- HISTORY.md is the record; the report and this book are built from the repository.

## Going further

- `--help` of `check_commit.py`, `project_status.py`, `make_report.py`; the docstring of
  `code/tests/conftest.py`; README, "Tests, commit guard, status, report and book".
