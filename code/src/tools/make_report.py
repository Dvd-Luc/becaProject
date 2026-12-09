"""Build the project progress report: a full PDF for you and a shareable one.

    python src/tools/make_report.py --dry-run          # what would be built, write nothing
    python src/tools/make_report.py                    # both PDFs (run by /wrap-up)
    python src/tools/make_report.py --force            # also redraw the frozen example gallery
    python src/tools/make_report.py --figures ../docs/book/figures    # only the chart SVGs (for the book)

Reads the committed results and local data: judgment files (verdicts over time),
generations/gen_K/info.csv, results/survey/compare*.csv and audit_full_gen<K>*.csv, the
current full survey (events.csv, file_summary.csv), the review-pack log and agreement,
HISTORY.md, and (full version only) the last entries of the session log. Sections: where
we are (project_status.py), progress over time, models across generations, field
results, team review, examples (spectrograms of judged audit events), history.

Two versions from one build:
    full    for you: site names, the last report.session_entries session-log entries
    share   for others: every site / commune name replaced by "site 041 (25)" (recorder,
            département); no session log. The build stops if a site name is left in it.
Neither holds positions (no map) or reviewer names (codes only).

metrics.csv keeps a few key numbers per build date (the rows of today are replaced), so
the report shows how they moved between wrap-ups. The examples are drawn once (seeded by
report.seed) and frozen in examples.csv; --force redraws them.

Writes, under report.dir (results/report/):
    progress_full.html, progress_full.pdf       (gitignored)
    progress_share.html, progress_share.pdf     (gitignored)
    archive/progress_{full,share}_<date>.pdf    dated copies (gitignored)
    metrics.csv                                 date, commit, metric, value (commit as [DATA])
    examples.csv                                the frozen example gallery (commit as [DATA])
With --figures DIR: DIR/<name>.svg for every chart (shareable: no site names), nothing else.

Run from code/.
"""
import argparse
import ast
import base64
import io
import random
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from jinja2 import Template  # noqa: E402
from markdown_it import MarkdownIt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "survey"))
from build_viz import dept_of, short_name  # noqa: E402
from project_status import status_rows  # noqa: E402
from review import audit_queue_name, judged_at  # noqa: E402

from common.colours import CLASS_COLOURS  # noqa: E402
from common.config import load  # noqa: E402
from common.io import read_dicts, write_dicts  # noqa: E402
from tools.annotator import compute_spectrogram  # noqa: E402

TEMPLATE = Path(__file__).resolve().parent / "report_assets" / "report.html"
CLASSES = ["Drumming", "Song", "Call"]
COLOR = {**CLASS_COLOURS, "Noise": "#c9c8c1"}                                            # shared class colours
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#85847e", "#e6e5e0"
METRIC_HEADER = ["date", "commit", "metric", "value"]
EXAMPLE_HEADER = ["kind", "label", "item_id", "queue", "clip_path", "start_s", "end_s", "max_conf", "predicted",
                  "verdict", "site", "gen"]
PACK_TIME = ("pack:", "disputed:", "arbitrated:")
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c9c8c1", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "svg.fonttype": "none",
                     "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left"})


# ---------------------------------------------------------------- small helpers
def git_commit():
    """Short commit of HEAD, with '+' when the work tree has changes.

    Returns:
        str: e.g. "0b2ac651+".
    """
    try:
        head = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
        return head + ("+" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def svg_img(fig):
    """A figure as an inline SVG <img>, closed after.

    Args:
        fig (matplotlib.figure.Figure): Figure.

    Returns:
        str: <img src="data:image/svg+xml;base64,...">.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/svg+xml;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def table_html(header, rows, numeric=()):
    """A plain HTML table.

    Args:
        header (list[str]): Column titles.
        rows (list[list]): Cell values.
        numeric (Iterable[int]): Indices of right-aligned columns.

    Returns:
        str: HTML.
    """
    def cell(tag, k, value):
        """One cell.

        Args:
            tag (str): th or td.
            k (int): Column index.
            value: Cell value.

        Returns:
            str: HTML.
        """
        cls = ' class="num"' if k in numeric else ""
        return f"<{tag}{cls}>{value}</{tag}>"
    head = "".join(cell("th", k, h) for k, h in enumerate(header))
    body = "".join("<tr>" + "".join(cell("td", k, v) for k, v in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def label_ends(ax, series, fmt="{:.0f}"):
    """Direct labels at the right end of line series.

    Args:
        ax (matplotlib.axes.Axes): Axes.
        series (list[tuple[str, x, y, str]]): (name, last x, last y, colour).
        fmt (str): Value format.
    """
    for name, x, y, color in series:
        ax.annotate(f"{name} {fmt.format(y)}", (x, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK, path_effects=None)
        ax.plot([x], [y], "o", ms=3, color=color)


def date_axis(ax):
    """At most 6 date ticks, written "25 Nov".

    Args:
        ax (matplotlib.axes.Axes): Axes with dates on x.
    """
    import matplotlib.dates as mdates
    locator = mdates.AutoDateLocator(maxticks=6)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


# ---------------------------------------------------------------- data
def judgment_rows(cfg):
    """Every verdict ever written, with its source and date (copies of earlier verdicts left out).

    Args:
        cfg (dict): Project config.

    Returns:
        pandas.DataFrame: queue, source, day (datetime64), verdict.
    """
    rows = []
    for path in sorted(Path(cfg["review"]["dir"]).glob("*_judgments.csv")):
        queue = path.name[:-len("_judgments.csv")]
        for r in read_dicts(path):
            if r["time"].startswith(("copied:", "linked:")):         # the same judgment, stored twice
                continue
            source = ("team packs (consensus)" if r["time"].startswith(PACK_TIME)
                      else "full-survey audit (you)" if queue.startswith(("audit", "presence"))
                      else "survey clips review (you)")
            rows.append({"queue": queue, "source": source, "day": judged_at(r["time"])[:10], "verdict": r["verdict"]})
    frame = pd.DataFrame(rows)
    if len(frame):
        frame["day"] = pd.to_datetime(frame["day"])
    return frame


def train_counts(cfg):
    """Training clips per class of every generation (gen 0 = the XC clips).

    Args:
        cfg (dict): Project config.

    Returns:
        dict[str, dict[str, int]]: "gen 0".. -> class -> clips.
    """
    out = {}
    clip_files = Counter(path.parent.name for path in Path(cfg["xc"]["clips_dir"]).glob("*/*.wav"))
    if clip_files:
        out["gen 0 (XC)"] = dict(clip_files)          # files, as make_generation.py counts them
    for gen_dir in sorted(Path(cfg["generations"]["dir"]).glob("gen_*"), key=lambda p: int(p.name[4:])):
        info_path = gen_dir / "info.csv"
        if info_path.exists():
            info = {r["key"]: r["value"] for r in read_dicts(info_path)}
            if "train_counts" in info:
                out[f"gen {gen_dir.name[4:]}"] = ast.literal_eval(info["train_counts"])
    return out


def compare(name):
    """A committed comparison file, or an empty frame.

    Args:
        name (str): File name in results/survey.

    Returns:
        pandas.DataFrame: Its rows (value, lo, hi as floats).
    """
    path = Path("results/survey") / name
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    return frame


# ---------------------------------------------------------------- figures
def fig_verdicts(judgments):
    """Cumulative verdicts by date and source.

    Args:
        judgments (pandas.DataFrame): judgment_rows() output.

    Returns:
        matplotlib.figure.Figure | None: The figure (None without verdicts).
    """
    if not len(judgments):
        return None
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    styles = {"survey clips review (you)": (INK3, ":"), "full-survey audit (you)": (INK2, "--"),
              "team packs (consensus)": (INK, "-")}
    ends = []
    for source, (color, style) in styles.items():
        days = judgments[judgments["source"] == source].groupby("day").size().cumsum()
        if len(days):
            ax.step(days.index, days.values, where="post", color=color, linestyle=style, linewidth=1.6)
            ends.append((source, days.index[-1], days.values[-1], color))
    label_ends(ax, ends)
    ax.set_ylabel("verdicts (cumulative)")
    ax.set_ylim(bottom=0)
    ax.set_title("Verdicts given, by source")
    date_axis(ax)
    ax.margins(x=0.02)
    ax.set_xlim(right=ax.get_xlim()[1] + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.35)
    return fig


def fig_training(counts):
    """Training clips per class for each generation (stacked, labelled).

    Args:
        counts (dict): train_counts() output.

    Returns:
        matplotlib.figure.Figure | None: The figure.
    """
    if not counts:
        return None
    gens = list(counts)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(gens) + 0.7))
    left = np.zeros(len(gens))
    for label in CLASSES + ["Noise"]:
        values = np.array([counts[g].get(label, 0) for g in gens], dtype=float)
        ax.barh(gens, values, left=left, color=COLOR[label], edgecolor="white", linewidth=1.2, height=0.62, label=label)
        for k, value in enumerate(values):
            if value > 150:
                ax.text(left[k] + value / 2, k, f"{value:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if label != "Noise" else INK)
        left += values
    for k, total in enumerate(left):
        ax.text(total + 30, k, f"{total:.0f}", va="center", fontsize=7, color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("3 s training clips")
    ax.set_title("Training set of each generation (XC clips + judged field windows)")
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.32), fontsize=7)
    return fig


def fig_dots(frame, metric, title, ylabel, per_class=True, fmt="{:.3f}"):
    """Value with 95 % CI per generation, one panel per class (or one panel for 'any').

    Args:
        frame (pandas.DataFrame): compare*.csv rows.
        metric (str): Metric to plot.
        title (str): Figure title.
        ylabel (str): Y label.
        per_class (bool): One panel per class; else the 'any' rows.
        fmt (str): Value label format.

    Returns:
        matplotlib.figure.Figure | None: The figure.
    """
    if not len(frame):
        return None
    rows = frame[frame["metric"] == metric]
    groups = CLASSES if per_class else ["any"]
    rows = rows[rows["class"].isin(groups)]
    if not len(rows):
        return None
    fig, axes = plt.subplots(1, len(groups), figsize=(6.4, 1.9), sharey=per_class, squeeze=False)
    for ax, group in zip(axes[0], groups, strict=True):
        part = rows[rows["class"] == group].sort_values("gen")
        color = COLOR.get(group, INK)
        x = np.arange(len(part))
        ax.errorbar(x, part["value"], yerr=[part["value"] - part["lo"], part["hi"] - part["value"]], fmt="o", ms=4,
                    color=color, ecolor=color, elinewidth=1.2, capsize=0)
        for k, value in enumerate(part["value"]):
            ax.annotate(fmt.format(value), (k, value), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=6.5, color=INK)
        ax.set_xticks(x, [f"gen {g}" for g in part["gen"]])
        ax.set_xlim(-0.5, len(part) - 0.2)
        ax.set_title(group if per_class else title)
    axes[0][0].set_ylabel(ylabel)
    if per_class:
        fig.suptitle(title, x=0.01, ha="left", fontsize=8, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_audit_precision(gen):
    """Audit precision per class and score bin: train vs heldout sites of a generation.

    Args:
        gen (int): Generation (audit_full_gen<K>_{train,heldout}.csv).

    Returns:
        matplotlib.figure.Figure | None: The figure.
    """
    frames = {}
    for split in ("train", "heldout"):
        path = Path("results/survey") / f"audit_full_gen{gen}_{split}.csv"
        if path.exists():
            frame = pd.read_csv(path)
            frames[split] = frame[frame["scope"] == "class|bin"]
    if not frames:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.0), sharey=True)
    for ax, label in zip(axes, CLASSES, strict=True):
        for offset, (split, frame) in zip((-0.12, 0.12), frames.items(), strict=False):
            part = frame[frame["label"] == label]
            x = np.arange(len(part)) + offset
            face = COLOR[label] if split == "heldout" else "white"
            ax.errorbar(x, part["precision"], yerr=[part["precision"] - part["ci_low"], part["ci_high"] - part["precision"]],
                        fmt="o", ms=4, color=COLOR[label], mfc=face, ecolor=COLOR[label], elinewidth=1, capsize=0,
                        label=f"{split} sites")
            ax.set_xticks(np.arange(len(part)), list(part["bin"]))
        ax.set_title(label)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("precision (weighted, 95 % CI)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.suptitle(f"Gen {gen} full-survey audit: share of events that are the class, by score bin "
                 "(hollow = train sites, filled = heldout)", x=0.01, ha="left", fontsize=8, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_events_by_drive(events):
    """Kept events per class and drive.

    Args:
        events (pandas.DataFrame): events.csv rows.

    Returns:
        matplotlib.figure.Figure | None: The figure.
    """
    if not len(events):
        return None
    table = events.groupby(["drive", "label"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    width = 0.26
    for k, label in enumerate(CLASSES):
        x = np.arange(len(table)) + (k - 1) * (width + 0.02)
        ax.bar(x, table[label], width=width, color=COLOR[label], label=label)
        for xi, value in zip(x, table[label], strict=True):
            ax.text(xi, value, f"{value}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(np.arange(len(table)), table.index)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("kept events")
    ax.set_title("Kept events of the current full survey, per drive")
    ax.legend(ncol=3, frameon=False, fontsize=7, loc="upper right")
    return fig


def fig_weekly(events, files):
    """Pooled weekly detection rate per class (kept events per recorded hour).

    Args:
        events (pandas.DataFrame): events.csv rows (event_time).
        files (pandas.DataFrame): one row per analysed file (start, duration_s).

    Returns:
        matplotlib.figure.Figure | None: The figure.
    """
    if not len(events) or not len(files):
        return None
    hours = files.assign(week=pd.to_datetime(files["start"]).dt.to_period("W").dt.start_time).groupby("week")["duration_s"].sum() / 3600
    weeks = events.assign(week=pd.to_datetime(events["event_time"]).dt.to_period("W").dt.start_time)
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    for label in CLASSES:
        rate = (weeks[weeks["label"] == label].groupby("week").size().reindex(hours.index, fill_value=0) / hours)
        rate = rate[hours > 20]                      # weeks with too little recording left out
        ax.plot(rate.index, rate.values, color=COLOR[label], linewidth=1.6, label=label)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_ylabel("kept events per hour")
    ax.set_title("Season: weekly detection rate, all sites pooled (weeks with > 20 h recorded)")
    ax.set_ylim(bottom=0)
    date_axis(ax)
    return fig


def fig_metrics(metrics):
    """A few key numbers across report dates (shown from the third report on).

    Args:
        metrics (pandas.DataFrame): metrics.csv rows.

    Returns:
        matplotlib.figure.Figure | None: The figure.
    """
    wanted = ["items_settled", "precision_kept_heldout", "team_agreement"]
    part = metrics[metrics["metric"].isin(wanted)]
    if part["date"].nunique() < 3:
        return None
    fig, axes = plt.subplots(1, len(wanted), figsize=(6.4, 1.8))
    for ax, name in zip(axes, wanted, strict=True):
        series = part[part["metric"] == name].sort_values("date")
        ax.plot(pd.to_datetime(series["date"]), series["value"].astype(float), "o-", color=INK2, ms=3, linewidth=1.2)
        ax.set_title(name.replace("_", " "))
        ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- examples
def example_candidates(cfg):
    """Judged audit / presence events with their snippets, of every audited generation.

    Args:
        cfg (dict): Project config.

    Returns:
        list[dict]: Queue rows plus verdict, queue and gen, snippet present.
    """
    review_dir = Path(cfg["review"]["dir"])
    out = []
    for gen in sorted({int(g) for g in (cfg["generations"].get("audits") or {})}):
        for drive in cfg["survey"]["drives"]:
            for kind in ("audit", "presence"):
                name = audit_queue_name(kind, drive, gen)
                queue_path, judgments_path = review_dir / f"{name}_queue.csv", review_dir / f"{name}_judgments.csv"
                if not (queue_path.exists() and judgments_path.exists()):
                    continue
                last = {r["item_id"]: r["verdict"] for r in read_dicts(judgments_path)}
                for r in read_dicts(queue_path):
                    if r["item_id"] in last and Path(r["clip_path"]).exists():
                        out.append({**r, "verdict": last[r["item_id"]], "queue": name, "gen": gen})
    return out


def water_rail_items(cfg):
    """Pack items both reviewers called a water rail.

    Args:
        cfg (dict): Project config.

    Returns:
        set[str]: "queue:item_id" keys.
    """
    path = Path(cfg["review_packs"]["dir"]) / "verdicts_log.csv"
    if not path.exists():
        return set()
    answers = {}
    for r in read_dicts(path):
        if r["status"] in ("waiting", "agreed"):
            answers.setdefault(f"{r['queue']}:{r['item_id']}", []).append(r["verdict"])
    return {key for key, said in answers.items() if len(said) >= 2 and set(said) == {"WaterRail"}}


def draw_examples(cfg, per_class):
    """Draw the example gallery (seeded): per class, true events at high and mid score, false alarms.

    Args:
        cfg (dict): Project config (report.seed).
        per_class (int): Examples of each kind per class.

    Returns:
        list[dict]: Rows keyed by EXAMPLE_HEADER.
    """
    seed = cfg["report"].get("seed", 7)
    candidates = sorted(example_candidates(cfg), key=lambda r: (r["gen"], r["item_id"]))
    rails = water_rail_items(cfg)
    kinds = {"true, score >= 0.9": lambda r, c: r["verdict"] == c == r["predicted"] and float(r["max_conf"]) >= 0.9,
             "true, score < 0.9": lambda r, c: r["verdict"] == c == r["predicted"] and float(r["max_conf"]) < 0.9,
             "false alarm": lambda r, c: r["predicted"] == c and r["verdict"] == "Noise"
             and f"{r['queue']}:{r['item_id']}" not in rails}
    chosen = []
    for label in CLASSES:
        for kind, test in kinds.items():
            pool = [r for r in candidates if test(r, label)]
            for r in random.Random(f"{seed}-{label}-{kind}").sample(pool, min(per_class, len(pool))):
                chosen.append((kind, label, r))
    pool = [r for r in candidates if f"{r['queue']}:{r['item_id']}" in rails]
    for r in random.Random(f"{seed}-rail").sample(pool, min(per_class, len(pool))):
        chosen.append(("water rail (team)", r["predicted"], r))
    return [{**{k: r[k] for k in EXAMPLE_HEADER if k in r and k not in ("kind", "label")}, "kind": kind, "label": label}
            for kind, label, r in chosen]


def spectrogram_img(cfg, example):
    """Spectrogram of an example's snippet around the event, as an inline PNG.

    Args:
        cfg (dict): Project config (viewer settings).
        example (dict): examples.csv row.

    Returns:
        str: <img> tag ("" when the snippet is missing).
    """
    path = Path(example["clip_path"])
    if not path.exists():
        return ""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    start, end = float(example["start_s"]), float(example["end_s"])
    lo, hi = max(0.0, start - 2.0), min(len(audio) / rate, max(end + 2.0, start + 6.0))
    viewer = cfg["viewer"]
    spec, f_lo, f_hi = compute_spectrogram(audio[int(lo * rate):int(hi * rate)], rate, viewer["n_fft"],
                                           viewer["hop_length"], 0, min(8000, rate / 2))
    fig, ax = plt.subplots(figsize=(3.1, 1.25))
    top = np.percentile(spec, 99.5)
    ax.imshow(spec, origin="lower", aspect="auto", cmap="Greys", vmin=top - 60, vmax=top,
              extent=[lo, hi, f_lo / 1000, f_hi / 1000])
    ax.plot([start, end], [f_hi / 1000 * 0.97] * 2, color=COLOR.get(example["label"], INK), linewidth=3,
            solid_capstyle="butt")
    ax.grid(False)
    ax.set_xlabel("s", fontsize=6, labelpad=1)
    ax.set_ylabel("kHz", fontsize=6, labelpad=1)
    ax.tick_params(labelsize=5.5, length=2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


# ---------------------------------------------------------------- site names (shareable version)
def site_codes(sites):
    """Shareable code of each site: recorder number and département.

    Args:
        sites (list[str]): Site names.

    Returns:
        dict[str, tuple[str, str]]: site -> (commune as written in short_name(), code such as "site 041 (25)").
    """
    out, unnumbered = {}, 0
    for site in sorted(sites):
        commune, _, recorder = short_name(site).partition(" · ")
        if recorder:
            out[site] = (commune, f"site {recorder} ({dept_of(site)})")
        else:
            unnumbered += 1
            out[site] = (re.sub(r"^BECA[ _]", "", commune), f"site X{unnumbered}")
    return out


def words_pattern(text):
    """Regex matching a name whatever its separators (space, _, -, ').

    Args:
        text (str): Name.

    Returns:
        str: Pattern.
    """
    return r"[\s_\-']+".join(re.escape(word) for word in re.split(r"[\s_\-']+", text) if word)


def masker(sites):
    """A function replacing every site and commune name by its shareable code.

    Args:
        sites (list[str]): Site names.

    Returns:
        tuple[Callable[[str], str], list[str]]: (mask(text), communes that must not remain).
    """
    codes = site_codes(sites)
    by_commune = {}
    for site, (commune, code) in codes.items():
        by_commune.setdefault(commune, []).append((site, code))
    rules = [(re.compile(re.escape(site), re.I), code) for site, (_, code) in codes.items()]
    for commune, entries in sorted(by_commune.items(), key=lambda item: -len(item[0])):
        words = words_pattern(commune)
        for _site, code in entries:
            recorder = code.split()[1]
            rules.append((re.compile(rf"\b{words}\s*·\s*{re.escape(recorder)}\b", re.I), code))
            rules.append((re.compile(rf"\b{re.escape(recorder)}\s+{words}\b", re.I), code))
        generic = entries[0][1] if len(entries) == 1 else f"sites of dépt {dept_of(entries[0][0]) or '?'}"
        rules.append((re.compile(rf"\b{words}\b", re.I), generic))

    def mask(text):
        """Replace the names in a text.

        Args:
            text (str): Any text or HTML.

        Returns:
            str: The text with codes instead of names.
        """
        for pattern, code in rules:
            text = pattern.sub(code, text)
        return text
    return mask, sorted(by_commune)


def left_names(html_text, communes):
    """Communes still named in a page (accents and separators ignored).

    Args:
        html_text (str): Page.
        communes (list[str]): Commune names.

    Returns:
        list[str]: The communes found.
    """
    def norm(text):
        """Lower-case ASCII words.

        Args:
            text (str): Text.

        Returns:
            str: Padded words.
        """
        ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
        return " " + " ".join(re.findall(r"[a-z0-9]+", ascii_text)) + " "
    page = norm(re.sub(r"data:image/[^\"']+", "", html_text))
    return [commune for commune in communes if norm(commune) in page]


# ---------------------------------------------------------------- sections
def metrics_today(cfg, judgments, status):
    """Key numbers of this build.

    Args:
        cfg (dict): Project config.
        judgments (pandas.DataFrame): judgment_rows() output.
        status (list[dict]): status_rows() output.

    Returns:
        dict[str, float | int]: metric -> value.
    """
    gen = int(cfg["drive_detection"]["gen"])
    out = {"current_gen": gen}
    if len(judgments):
        for source, n in judgments.groupby("source").size().items():
            out["verdicts_" + source.split()[0].replace("-", "_")] = int(n)
    for r in status:
        if r["item"] == "items settled":
            out["items_settled"] = int(r["value"].split("/")[0])
        if r["item"] == "packs back":
            out["packs_back"] = int(r["value"].split("/")[0])
    agreement = Path(cfg["review_packs"]["dir"]) / "agreement.csv"
    if agreement.exists():
        overall = [r for r in read_dicts(agreement) if r["pair"] == "all"]
        if overall:
            out["team_agreement"], out["team_kappa"] = float(overall[0]["agreement"]), float(overall[0]["kappa"])
    for split, suffix in (("all", ""), ("heldout", "_heldout")):
        path = Path("results/survey") / f"audit_full_gen{gen}{suffix}.csv"
        if path.exists():
            kept = [r for r in read_dicts(path) if r["scope"] == "all kept"]
            if kept:
                out[f"precision_kept_{split}"] = float(kept[0]["precision"])
    events = Path(cfg["drive_detection"]["dir"]) / "events.csv"
    if events.exists():
        for label, n in Counter(r["label"] for r in read_dicts(events)).items():
            out[f"kept_events_{label}"] = n
    return out


def update_metrics(path, values, commit, dry_run):
    """Replace today's rows of metrics.csv.

    Args:
        path (Path): metrics.csv.
        values (dict): metric -> value.
        commit (str): Commit of this build.
        dry_run (bool): Write nothing.

    Returns:
        pandas.DataFrame: Every metric row after the update.
    """
    today = date.today().isoformat()
    rows = [r for r in read_dicts(path) if r["date"] != today] if path.exists() else []
    rows += [{"date": today, "commit": commit, "metric": k, "value": v} for k, v in values.items()]
    if not dry_run:
        write_dicts(path, METRIC_HEADER, rows)
    return pd.DataFrame(rows, columns=METRIC_HEADER)


def packs_section(cfg, status):
    """Tables of the team review: progress, agreement, your earlier verdicts vs the final ones.

    Args:
        cfg (dict): Project config.
        status (list[dict]): status_rows() output.

    Returns:
        str: HTML.
    """
    packs_dir = Path(cfg["review_packs"]["dir"])
    parts = [table_html(["", "State"], [[r["item"], r["value"]] for r in status if r["section"] == "packs"])]
    agreement = packs_dir / "agreement.csv"
    if agreement.exists():
        rows = [[r["pair"], r["n"], f"{float(r['agreement']):.0%} [{float(r['agreement_lo']):.0%}, {float(r['agreement_hi']):.0%}]",
                 f"{float(r['kappa']):.2f} [{float(r['kappa_lo']):.2f}, {float(r['kappa_hi']):.2f}]"] for r in read_dicts(agreement)]
        parts.append("<h3>Agreement between reviewers (codes)</h3>"
                     + table_html(["Pair", "Items", "Agreement (Wilson 95 %)", "Cohen's kappa (bootstrap 95 %)"], rows, (1,)))
    log = packs_dir / "verdicts_log.csv"
    if log.exists():
        final = {}
        for r in read_dicts(log):
            if r["status"] in ("agreed", "arbitrated"):
                final[f"{r['queue']}:{r['item_id']}"] = (r["previous"] or "-", r["stored"])
        changes = Counter(final.values())
        if changes:
            befores = sorted({b for b, _ in changes})
            afters = sorted({a for _, a in changes})
            rows = [[before] + [changes.get((before, after), "") for after in afters] for before in befores]
            parts.append("<h3>Your earlier verdict (rows) → final team verdict (columns), settled items</h3>"
                         + table_html(["Your verdict"] + afters, rows, range(1, len(afters) + 1)))
    return "".join(parts)


def presence_table(cfg):
    """Sites per presence status and class (current generation).

    Args:
        cfg (dict): Project config.

    Returns:
        str: HTML ("" when missing).
    """
    path = Path("results/survey") / f"presence_full_gen{cfg['drive_detection']['gen']}.csv"
    if not path.exists():
        return ""
    counts = Counter((r["label"], r["status"]) for r in read_dicts(path))
    statuses = sorted({status for _, status in counts})
    rows = [[label] + [counts[(label, status)] for status in statuses] for label in CLASSES
            if any(counts[(label, s)] for s in statuses)]
    return table_html(["Class"] + statuses, rows, range(1, len(statuses) + 1))


def audit_compare_table():
    """compare_audit.csv as a table (kept true events, removed false ones, precision of kept).

    Returns:
        str: HTML ("" when missing).
    """
    frame = compare("compare_audit.csv")
    if not len(frame):
        return ""
    value = {(r["class"], r["gen"], r["metric"]): f"{r['value']:.3f} [{r['lo']:.2f}, {r['hi']:.2f}]" for _, r in frame.iterrows()}
    sizes = {(r["class"], r["gen"]): f"{r['n_true']} / {r['n_false']}" for _, r in frame.iterrows()}
    rows = [[cls, f"gen {gen}", sizes[(cls, gen)]] + [value.get((cls, gen, m), "") for m in
                                                      ("true_kept", "false_removed", "precision_kept")]
            for cls, gen in sizes]
    return table_html(["Class", "Gen", "Events true / false", "True kept", "False removed", "Precision of kept"],
                      rows, (2,))


def session_entries(path, n):
    """The last n entries of the session log, as Markdown.

    Args:
        path (Path): Session log.
        n (int): Entries.

    Returns:
        tuple[str, str]: (entries, the "Next" block of the last one).
    """
    if not path.exists():
        return "", ""
    text = path.read_text(encoding="utf-8")
    entries = re.split(r"(?m)^(?=## )", text)[1:]
    last = entries[-1] if entries else ""
    match = re.search(r"\*\*Next\*\*\n(.*?)(?:\n\*\*|\Z)", last, re.S)
    return "".join(entries[-n:]), (match.group(1).strip() if match else "")


# ---------------------------------------------------------------- build
def build(cfg, args):
    """Build the figures, tables and pages; write them unless --dry-run.

    Args:
        cfg (dict): Project config.
        args (argparse.Namespace): Options.
    """
    report_cfg = cfg["report"]
    out_dir = Path(report_cfg["dir"])
    commit, built = git_commit(), date.today().isoformat()
    judgments = judgment_rows(cfg)
    survey_dir = Path(cfg["drive_detection"]["dir"])
    events = pd.read_csv(survey_dir / "events.csv") if (survey_dir / "events.csv").exists() else pd.DataFrame()
    files = pd.DataFrame()
    if (survey_dir / "file_summary.csv").exists():
        files = pd.read_csv(survey_dir / "file_summary.csv", usecols=["file_id", "start", "duration_s"]).drop_duplicates("file_id")
    gen = int(cfg["drive_detection"]["gen"])

    charts = {"verdicts": (fig_verdicts(judgments), "Every verdict written, by date; copies of earlier verdicts left out."),
              "training": (fig_training(train_counts(cfg)), "gen 0 = the XC clips today; later generations add the judged field windows of train sites only."),
              "xc_ap": (fig_dots(compare("compare_xc.csv"), "AP", "XC test set (unseen recordists): average precision", "AP"),
                        "Bootstrap over recordists, 95 % CI (compare_xc.csv)."),
              "false_alarms": (fig_dots(compare("compare.csv"), "false_alarms_per_h@0.5", "Survey test: false alarms / h at 0.5, any class",
                                        "per hour", per_class=False, fmt="{:.2f}"),
                               "Blind heldout survey windows, stratified bootstrap 95 % CI (compare.csv)."),
              "audit_precision": (fig_audit_precision(gen), f"audit_full_gen{gen}_{{train,heldout}}.csv; strata weighted by population, site bootstrap."),
              "events_by_drive": (fig_events_by_drive(events), "Thresholds of the survey (drive_detection.min_conf / min_event_conf)."),
              "weekly": (fig_weekly(events, files), "Kept events per recorded hour, by week (all sites pooled).")}
    if args.figures:
        target = Path(args.figures)
        target.mkdir(parents=True, exist_ok=True)
        for name, (fig, _) in charts.items():
            if fig is not None:
                fig.savefig(target / f"{name}.svg", bbox_inches="tight")
                plt.close(fig)
        print(f"wrote {sum(f is not None for f, _ in charts.values())} figures to {target}")
        return

    status = status_rows(cfg, ["generations", "survey", "audit", "packs", "stale"])
    metrics = update_metrics(out_dir / "metrics.csv", metrics_today(cfg, judgments, status), commit, args.dry_run)
    examples_path = out_dir / "examples.csv"
    if examples_path.exists() and not args.force:
        examples = read_dicts(examples_path)
    else:
        examples = draw_examples(cfg, int(report_cfg.get("examples_per_class", 2)))
        if not args.dry_run:
            write_dicts(examples_path, EXAMPLE_HEADER, examples)
    images = [spectrogram_img(cfg, ex) for ex in examples]
    missing = sum(not img for img in images)
    if missing:
        print(f"warning: {missing} example snippets missing (audit snippets not on this computer)")

    md = MarkdownIt("commonmark").enable("table")
    history = md.render(Path("../HISTORY.md").read_text(encoding="utf-8")) if Path("../HISTORY.md").exists() else ""
    log_text, next_text = session_entries(Path(report_cfg.get("session_log", "../.claude/session-log.md")),
                                          int(report_cfg.get("session_entries", 3)))
    imgs = {name: (svg_img(fig) if fig is not None else None, caption) for name, (fig, caption) in charts.items()}
    figure = lambda names: [{"img": imgs[n][0], "caption": imgs[n][1]} for n in names if imgs[n][0]]  # noqa: E731
    metric_rows = metrics[metrics["metric"].isin(["items_settled", "packs_back", "team_agreement", "precision_kept_heldout",
                                                   "precision_kept_all"])]
    metric_html = ""
    if len(metric_rows):
        pivot = metric_rows.pivot_table(index="date", columns="metric", values="value", aggfunc="last")
        metric_html = table_html(["Date"] + list(pivot.columns),
                                 [[d] + [f"{float(v):.3g}" if pd.notna(v) else "" for v in row] for d, row in pivot.iterrows()],
                                 range(1, len(pivot.columns) + 1))
    progress = figure(["verdicts"])
    metrics_fig = fig_metrics(metrics)
    if metrics_fig is not None:
        progress.append({"img": svg_img(metrics_fig), "caption": "Key numbers at each report build (metrics.csv)."})
    sites = [r["site"] for r in read_dicts(Path(cfg["survey"]["dir"]) / "sites.csv")] if (Path(cfg["survey"]["dir"]) / "sites.csv").exists() else []
    mask, communes = masker(sites)
    template = Template(TEMPLATE.read_text(encoding="utf-8"))
    pages = {}
    for version in ("full", "share"):
        share = version == "share"
        gallery = []
        for ex, img in zip(examples, images, strict=True):
            if not img:
                continue
            where = site_codes([ex["site"]])[ex["site"]][1] if share else short_name(ex["site"])
            mark = "✓" if ex["verdict"] == ex["label"] else "✗"
            gallery.append({"img": img, "caption": f"{ex['label']} {mark} {ex['kind']} · judged {ex['verdict']} · "
                                                   f"score {float(ex['max_conf']):.2f} · gen {ex['gen']} · {where}"})
        page = template.render(
            title="Snipe project: progress report", built=built, commit=commit, share=share,
            version_label="shareable version" if share else "full version (keep local)",
            tags=[f"current generation: gen {gen}"], status=status,
            next_steps=md.render(next_text) if next_text and not share else "",
            progress_figures=progress, metrics_table=metric_html,
            model_figures=figure(["training", "xc_ap", "false_alarms"]), audit_table=audit_compare_table(),
            field_figures=figure(["audit_precision", "events_by_drive", "weekly"]), presence_table=presence_table(cfg),
            packs_tables=packs_section(cfg, status), examples=gallery, history=mask(history) if share else history,
            session_log="" if share else md.render(log_text))
        if share:
            page = mask(page)
            left = left_names(page, communes)
            if left:
                raise SystemExit(f"shareable report still names {len(left)} sites ({', '.join(left[:3])}): fix masker()")
        pages[version] = page
    if args.dry_run:
        print(f"would write {out_dir}/progress_full.pdf and progress_share.pdf ({len(examples)} examples, "
              f"{sum(v[0] is not None for v in imgs.values())} figures); nothing written (--dry-run)")
        return
    from weasyprint import HTML
    (out_dir / "archive").mkdir(parents=True, exist_ok=True)
    for version, page in pages.items():
        (out_dir / f"progress_{version}.html").write_text(page, encoding="utf-8")
        pdf = out_dir / f"progress_{version}.pdf"
        HTML(string=page, base_url=str(out_dir)).write_pdf(pdf)
        shutil.copy2(pdf, out_dir / "archive" / f"progress_{version}_{built}.pdf")
    print(f"wrote {out_dir / 'progress_full.pdf'} (keep local) and {out_dir / 'progress_share.pdf'} (shareable)")


def main():
    """CLI entry point: build the progress report (or only the chart SVGs)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--dry-run", action="store_true", help="build in memory, write nothing")
    parser.add_argument("--force", action="store_true", help="redraw the frozen example gallery")
    parser.add_argument("--figures", metavar="DIR", help="only write the chart SVGs to DIR")
    args = parser.parse_args()
    cfg = load(args.config)
    if "report" not in cfg:
        raise SystemExit("no 'report' section in the config (see the docstring)")
    build(cfg, args)


if __name__ == "__main__":
    main()
