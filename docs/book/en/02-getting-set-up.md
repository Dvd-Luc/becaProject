---
title: "Getting set up"
chapter: 2
status: written
sources:
  - code/src/common/config.py
  - code/cluster/requirements.txt
  - pyproject.toml
---

Before you run anything, you need three things in place: a Python environment with
BirdNET, the project's configuration and its one rule about folders, and the tools that
protect the project from mistakes. If you will process whole drives, you also need
access to the MeSU computing cluster.

In this chapter you will:

- create the virtual environment and check it works,
- learn what lives in git and what never does,
- understand the configuration file and why every command runs from `code/`,
- run the tests and install the commit guard,
- prepare your access to the MeSU cluster.

## The virtual environment

The project uses one Python 3.12 virtual environment, `.becavenv/`, at the root of the
repository. It holds `birdnet_analyzer` 2.4, which the scripts call as
`python -m birdnet_analyzer.train` and `python -m birdnet_analyzer.analyze`, plus the
scientific stack and the tooling.

```bash | Creating the environment (from the repository root)
python3 -m venv .becavenv && source .becavenv/bin/activate
pip install birdnet-analyzer==2.4.* numpy soundfile matplotlib pyyaml \
    requests sounddevice pdoc
pip install pytest ruff pandas jinja2 markdown-it-py mdit-py-plugins \
    weasyprint pypdfium2 openpyxl
```

Activate it in every new terminal with `source .becavenv/bin/activate`. Downloading from
Xeno-canto also needs an API key from your account page there:
`export XC_API_KEY="your_key"`.

## What lives in git, and what never does

| In git | Never in git |
|---|---|
| code, configuration, docs, this book | audio (`*.wav`, `*.mp3`, `*.flac`) and images |
| label files, review queues and verdicts | models (`*.tflite`) |
| result CSVs (comparisons, audits, metrics) | microphone positions (`code/data/geo/`) |
| frozen plans and test sets | the dashboard and the review pack pages |
| | the reviewer name table and received exports |

::: warning
Models are not in git: back up `models/final/` and `generations/` yourself. Losing
`gen_K/model.tflite` means retraining, and a retrained model is not the same model.
:::

## One configuration, one section per stage

All settings live in `code/config/project.yaml`, one section per stage (`survey`,
`detection`, `review`, `generations`, `drive_detection`, `review_packs`, `viz`, ...).
Appendix B describes every section. Scripts read it through one small function:

```python | The whole configuration, read once (src/common/config.py: load)
def load(path="config/project.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))   # ①
```

① The default path, and every path *inside* the file, is relative to the folder you run
the script from. That folder is always `code/`.

Command-line options only override a setting or choose a subset (a drive, a split, a
generation). The training scripts of chapter 4 are the exception: they take everything as
options.

::: warning
`annotator.py` refuses unknown keys in its sections (`viewer`, `annotator`,
`annotator_xc_test`). A key you add there must also be added to its `Config` class.
:::

## Run everything from code/

```bash | The start of every session
cd becaProject
source .becavenv/bin/activate
cd code
```

Three conventions hold for every script:

- `--dry-run` shows what would happen and writes nothing. Run it first.
- Outputs that exist are skipped, so a stopped run can be started again; `--force`
  redoes them.
- Samples, plans and test sets are frozen to CSV on first use and reused as they are.
  If their settings change, the script stops rather than mixing old and new.

Every script explains itself: `python src/survey/detect.py --help` prints its docstring,
with examples and the files it writes.

## Tests, lint and the commit guard

```bash | Checking the project (from the repository root)
# one summary line when all is well
pytest
# style and common bugs
ruff check code/src code/tests
# once: guard every commit
python code/src/tools/check_commit.py --install
```

`pytest` runs in under a minute and prints a single line when everything passes. The
commit guard makes git refuse a commit that would publish a reviewer's name,
coordinates, audio or other private files. Chapter 12 explains both.

## Access to the MeSU cluster

On the laptop a whole drive takes days; on one 64-core node of Sorbonne University's
MeSU cluster it takes a few hours. The cluster is a separate computer, so it needs its
own copy of the code, the model, a Python environment and the audio.

```bash | One-time setup (laptop, then cluster login node)
# on the laptop, if you have no key
ssh-keygen
ssh-copy-id <user>@login.mesu.sorbonne-universite.fr
ssh <user>@login.mesu.sorbonne-universite.fr
# on the cluster
git clone <repository URL> $HOME/becaProject
module load python/3.12
python -m venv $HOME/becavenv && source $HOME/becavenv/bin/activate
pip install -r $HOME/becaProject/code/cluster/requirements.txt
mkdir -p $HOME/becaProject/code/logs $SCRATCH/beca/audio
```

`cluster/requirements.txt` pins the versions used on the laptop, so both machines
compute the same results. Chapter 8 covers copying a drive and running the jobs.

::: note
The login node is for setup, copies and submitting jobs only: heavy processes there are
killed. Real work runs as Slurm jobs (chapter 8).
:::

## Summary

- One virtual environment, `.becavenv/`, at the repository root.
- Code, configuration and CSV results are in git; audio, images, models, positions and
  names never are.
- One configuration file, one section per stage; run every command from `code/`.
- `pytest` and the commit guard protect the project; the cluster needs its own setup.

## Going further

- README, "Setup" and "Configuration"; appendix B for every configuration key.
- Chapter 8 for running on the cluster; chapter 12 for the tests and the guard.
