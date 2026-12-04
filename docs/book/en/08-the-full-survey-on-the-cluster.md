---
title: "The full survey on the cluster"
chapter: 8
status: written
sources:
  - code/src/survey/detect_drive.py
  - code/cluster/detect_drive.sbatch
---

Up to now the models only heard samples: 264 clips of 20 minutes. Once a generation is
good enough, it runs on **every** recording: about 16,200 one-hour files on four drives.
That is inference, not an experiment, but it is long: days per drive on a laptop, a few
hours on one node of the MeSU cluster. This chapter runs it both ways and brings the
results back into one pair of tables.

In this chapter you will:

- run a generation on a whole drive, read in place,
- understand the frozen file list and why a run can stop and resume at any time,
- copy a drive to the cluster and run it as a Slurm job,
- rebuild the event tables and their per-class thresholds.

## Every recording, read in place

```bash | A whole drive on the laptop (from code/, the drive plugged in)
# files, hours, done / to do
python src/survey/detect_drive.py --drive D1 --dry-run
python src/survey/detect_drive.py --drive D1 --limit 20  # speed test
python src/survey/detect_drive.py --drive D1             # the whole drive
```

Nothing is copied: BirdNET reads the WAV files on the drive and only CSVs are written to
the computer. The model is `generations/gen_K/model.tflite` with K =
`drive_detection.gen` (3 today); results go to `drive_detection.dir`
(`data/survey/full/gen_3/`), so each generation's survey stays apart.

::: tip
BirdNET runs on the CPU only, up to `threads` files at once, each worker taking about
1 GB of RAM. Tune `threads` and `batch_size` after the `--limit 20` test. If a worker dies
for lack of memory, BirdNET waits forever: after `stall_min` minutes without a finished
file the run stops, and you lower `--threads` and run again.
:::

## Frozen file lists

On the first run of a drive, its recordings are listed with the same globs and file-name
pattern as `sample_clips.py`, with each file's duration read from its header and its
site's split copied from `sites.csv`. The list is frozen in
`files/<drive>_files.csv` and reused. If the sites found belong to another drive in
`sites.csv`, the run stops: the wrong drive is plugged in.

A file with a raw result is skipped, so you can stop at any time (Ctrl-C, unplug the
drive) and run the same command again. Files that failed are listed and retried on the
next run.

## Running on MeSU

The cluster needs its own copies (chapter 2 set up the code and the environment). Per
drive, copy the audio from the laptop, then submit a job from the cluster:

```bash | One drive on the cluster
# on the laptop, the drive plugged in (resumable: run again if cut)
rsync -av --partial --prune-empty-dirs --include='*/' --include='*.wav' \
    --exclude='*' <drive root>/ \
    <user>@login.mesu.sorbonne-universite.fr:/scratch/<user>/beca/audio/D4/
# on the cluster, in $HOME/becaProject/code
sbatch --export=ALL,DRIVE=D4,EXTRA="--limit 64" cluster/detect_drive.sbatch
# whole drive
sbatch --export=ALL,DRIVE=D4 cluster/detect_drive.sbatch
# follow it
myqueue; tail -f logs/beca_detect_<jobid>.out
```

One job is one drive on one whole thin node: 64 cores, 23 hours of walltime, running
`detect_drive.py --root $SCRATCH/beca/audio/$DRIVE --threads 64`. Submit the short
`--limit 64` job first: its log gives the speed. A job that hits the walltime, or starts
before the upload has finished, is simply submitted again; it resumes where it stopped.
On MeSU the survey ran at about 2 s per hour of audio; all of it used about 1,300 of the
project's 30,000 yearly core-hours.

```bash | Bringing the results back (on the laptop, from code/)
REMOTE=<user>@login.mesu.sorbonne-universite.fr
rsync -av $REMOTE:becaProject/code/data/survey/full/gen_3/ \
    data/survey/full/gen_3/
python src/survey/detect_drive.py --post-only
```

::: warning
`$SCRATCH` is purged after three months and never backed up. Delete
`$SCRATCH/beca/audio/<drive>` once its results are back; the originals stay on the
drives. Code changes go laptop → git → `git pull` on the cluster; the job log prints the
commit it ran.
:::

## Tables and per-class thresholds

Every run rebuilds `events.csv` and `file_summary.csv` from every drive done so far.
Windows at or above `drive_detection.min_conf` (0.5) are merged as in chapter 5; then a
class listed in `min_event_conf` keeps an event only if its best window reaches that
class's score:

```python | Per-class floors on events (detect.py: post)
for label, label_windows in windows.items():
    for event in merge_windows(label_windows, gap):
        if max(event["confs"]) >= min_event_conf.get(label, min_conf):   # ①
            clip_events.append((label, event))
```

① The windows are still merged from 0.5; only the event's best window is compared with
the class floor. Today the floors are Call 0.9 (from the first audit, where Call events
below 0.9 were often wrong) and Song 0.7 (from the gen 3 audit); Drumming keeps 0.5
(chapter 9).

| File (`drive_detection.dir`) | Holds |
|---|---|
| `files/<drive>_files.csv` | the frozen file list: file_id, site, split, drive, start, duration_s, rel_path |
| `raw/<file_id>.BirdNET.results.csv` | every window ≥ `raw_min_conf` |
| `raw/run_params.csv` | model, overlap and `raw_min_conf` of the raw results |
| `events.csv` | one row per kept event, with its absolute `event_time` (file start + start_s) |
| `file_summary.csv` | one row per file × class, zeros and file duration included |

The gen 3 survey covers 16,231 files (16,215 h) and keeps 10,966 events: Call 4,058,
Drumming 4,066, Song 2,842 (HISTORY.md).

::: note
`--post-only` rebuilds the tables from the saved scores, so a new threshold never needs
the drives or the cluster. A changed model, overlap or `raw_min_conf` would not match the
saved scores: the script stops, and `--force` (or another `drive_detection.dir`) is the
way out.
:::

## Summary

- `detect_drive.py` runs a generation on every recording of one drive, read in place.
- File lists are frozen per drive; runs resume file by file.
- On MeSU one Slurm job runs one drive on a 64-core node in a few hours.
- `--post-only` rebuilds events with per-class floors from the saved scores.

## Going further

- `python src/survey/detect_drive.py --help`; the comments at the top of
  `cluster/detect_drive.sbatch`; README step 11.
- Chapter 9 audits these events; chapter 11 shows them on the dashboard.
