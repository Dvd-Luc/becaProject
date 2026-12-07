"""Refuse commits that would put private or heavy files into git (pre-commit hook).

    python src/tools/check_commit.py --install    # once: git runs it before every commit
    python src/tools/check_commit.py              # check the staged changes (what the hook does)
    python src/tools/check_commit.py --all        # check every tracked file (audit of the repo)

Refused:
  * paths: audio, images and models; CLAUDE.md and .claude/; code/data/geo/* except
    departements.geojson; the viz pages, review pack pages, report PDFs / pages, book
    builds, the sound atlas store and map; the local reviewer table
    (<review_packs.dir>/reviewers.csv) and received/ exports; logs/
  * text naming a reviewer of <review_packs.dir>/reviewers.csv (whole words; case,
    accents and word order ignored); the problem is reported with the reviewer's code.
    A reviewer whose name is part of the committer's own git user.name (you, as arbiter)
    is not searched
  * coordinates: CSV columns x93, y93, lat, lon, latitude, longitude, or GeoJSON
    "coordinates", except in the public files of PUBLIC_COORDS (Xeno-canto metadata,
    the département outlines)
Warned (not refused): files over 5 MB.

Only added lines are searched for the staged check, so older content does not block a
commit. Silent when everything is fine; otherwise prints one line per problem and exits 1.
A deliberate exception: git commit --no-verify.

Writes:
    .git/hooks/pre-commit     (--install only) a two-line script calling this file

Run from anywhere inside the repository.
"""
import argparse
import csv
import io
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import yaml

REFUSED_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".png", ".jpg", ".jpeg", ".tflite", ".h5", ".onnx", ".pt"}
REFUSED_PREFIXES = ("code/results/survey/viz/", "code/results/survey/review_packs/", "code/logs/",
                    "docs/book/build/", ".claude/", "code/results/report/archive/",
                    "code/data/survey/atlas/", "code/results/survey/atlas/map.html")
REPORT_PAGES = re.compile(r"^code/results/report/.*\.(pdf|html)$")
GEO_DIR, GEO_PUBLIC = "code/data/geo/", {"code/data/geo/departements.geojson"}
PUBLIC_COORDS = {"code/data/xc_gallinago_gallinago/metadata.csv", "code/data/xc_test/sample.csv",
                 "code/data/geo/departements.geojson"}
COORD_COLUMNS = {"x93", "y93", "lat", "lon", "latitude", "longitude"}
BIG_BYTES = 5 * 1024 * 1024
HOOK = "#!/bin/sh\n# installed by code/src/tools/check_commit.py --install\nexec \"{python}\" \"{script}\"\n"


def git(repo, *args):
    """Output of a git command.

    Args:
        repo (Path): Repository root.
        *args (str): git arguments.

    Returns:
        str: Standard output.
    """
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True,
                          encoding="utf-8", errors="replace").stdout


def normalise(text):
    """Lower-case ASCII words of a text, separated by single spaces.

    Args:
        text (str): Any text.

    Returns:
        str: " word word ... " (padded, so whole words can be searched as " word ").
    """
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " " + " ".join(re.findall(r"[a-z0-9]+", ascii_text)) + " "


def name_patterns(repo):
    """Reviewer names to look for, from the local reviewer table.

    Args:
        repo (Path): Repository root.

    Returns:
        list[tuple[str, list[str]]]: (code, normalised forms: the name and, for two or more
            words, the words reversed); the committer's own name is left out.
    """
    cfg = yaml.safe_load((repo / "code" / "config" / "project.yaml").read_text(encoding="utf-8"))
    path = repo / "code" / cfg["review_packs"]["dir"] / "reviewers.csv"
    if not path.exists():
        return []
    try:
        own = set(normalise(git(repo, "config", "user.name")).split())
    except subprocess.CalledProcessError:
        own = set()
    patterns = []
    for row in csv.DictReader(path.open(encoding="utf-8")):
        words = normalise(row["name"]).split()
        if words and not set(words) <= own:            # the committer's own name is not private here
            forms = {" ".join(words), " ".join(reversed(words))}
            patterns.append((row["code"], [f" {form} " for form in forms]))
    return patterns


def local_only(repo):
    """Paths of the review-pack files that stay on this machine (from the config).

    Args:
        repo (Path): Repository root.

    Returns:
        tuple[str, str]: (reviewer table path, received exports folder prefix), repo-relative.
    """
    cfg = yaml.safe_load((repo / "code" / "config" / "project.yaml").read_text(encoding="utf-8"))
    packs = Path("code") / cfg["review_packs"]["dir"]
    return (packs / "reviewers.csv").as_posix(), (packs / "received").as_posix() + "/"


def path_problems(path, local=()):
    """Reasons a path may not be committed.

    Args:
        path (str): Path relative to the repository root.
        local (tuple[str, str]): local_only() paths (reviewer table, received exports folder).

    Returns:
        list[str]: Problems (empty when the path is fine).
    """
    name = Path(path).name
    if Path(path).suffix.lower() in REFUSED_SUFFIXES:
        return ["audio, image or model file"]
    if local and (path == local[0] or path.startswith(local[1])):
        return ["local-only review-pack file (reviewer names)"]
    if name == "CLAUDE.md" or path.startswith(REFUSED_PREFIXES) or REPORT_PAGES.match(path):
        return ["private or generated file (see check_commit.py)"]
    if path.startswith(GEO_DIR) and path not in GEO_PUBLIC:
        return ["microphone positions (code/data/geo)"]
    return []


def coordinate_problems(path, text, header_only):
    """Coordinate columns or GeoJSON coordinates in a file.

    Args:
        path (str): Path relative to the repository root.
        text (str): File content, or its added lines.
        header_only (bool): Only the first line is a CSV header (whole file given).

    Returns:
        list[str]: Problems.
    """
    if path in PUBLIC_COORDS:
        return []
    if path.endswith((".geojson", ".json")) and '"coordinates"' in text:
        return ["GeoJSON coordinates"]
    if path.endswith(".csv") and text.strip():
        lines = text.splitlines()[:1] if header_only else text.splitlines()
        for line in lines:
            columns = {col.strip().lower() for col in next(csv.reader(io.StringIO(line)), [])}
            if columns & COORD_COLUMNS and len(columns) > 1:
                return [f"coordinate columns {sorted(columns & COORD_COLUMNS)}"]
    return []


def text_problems(path, text, patterns):
    """Reviewer names in a text (the path itself included).

    Args:
        path (str): Path relative to the repository root.
        text (str): Content to search.
        patterns (list): name_patterns() result.

    Returns:
        list[str]: Problems, naming reviewer codes only.
    """
    haystack = normalise(path + "\n" + text)
    return [f"reviewer name ({code})" for code, forms in patterns if any(form in haystack for form in forms)]


def staged_changes(repo):
    """Staged files with their added lines.

    Args:
        repo (Path): Repository root.

    Returns:
        list[tuple[str, str]]: (path, added text) for added, copied, modified or renamed files.
    """
    paths = [p for p in git(repo, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split("\0") if p]
    out = []
    for path in paths:
        diff = git(repo, "diff", "--cached", "-U0", "--no-color", "--no-ext-diff", "--", path)
        added = [line[1:] for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")]
        out.append((path, "\n".join(added)))
    return out


def tracked_files(repo):
    """Every tracked file with its content.

    Args:
        repo (Path): Repository root.

    Returns:
        list[tuple[str, str]]: (path, text; "" for binary or missing files).
    """
    out = []
    for path in filter(None, git(repo, "ls-files", "-z").split("\0")):
        full = repo / path
        try:
            text = full.read_bytes()
            text = "" if b"\0" in text[:8192] else text.decode("utf-8", errors="replace")
        except OSError:
            text = ""
        out.append((path, text))
    return out


def check(repo, files, whole_files):
    """Problems and warnings for a set of files.

    Args:
        repo (Path): Repository root.
        files (list[tuple[str, str]]): (path, text to search).
        whole_files (bool): Texts are whole files (CSV header = first line), not added lines.

    Returns:
        tuple[list[str], list[str]]: (problems, warnings), one line each.
    """
    patterns, local = name_patterns(repo), local_only(repo)
    problems, warnings = [], []
    for path, text in files:
        for reason in (path_problems(path, local) + coordinate_problems(path, text, whole_files)
                       + text_problems(path, text, patterns)):
            problems.append(f"{path}: {reason}")
        full = repo / path
        if full.exists() and full.stat().st_size > BIG_BYTES:
            warnings.append(f"{path}: {full.stat().st_size / 1e6:.0f} MB")
    return problems, warnings


def install(repo, force):
    """Write .git/hooks/pre-commit calling this script with the current Python.

    Args:
        repo (Path): Repository root.
        force (bool): Replace a different existing hook.

    Raises:
        SystemExit: If another pre-commit hook exists and force is False.
    """
    hook = Path(git(repo, "rev-parse", "--git-path", "hooks/pre-commit").strip())
    hook = hook if hook.is_absolute() else repo / hook
    text = HOOK.format(python=os.path.normpath(sys.executable), script=Path(__file__).resolve())    # venv kept
    if hook.exists() and "check_commit.py" not in hook.read_text(encoding="utf-8", errors="replace") and not force:
        raise SystemExit(f"{hook} exists and is not this check: --force to replace it")
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(text, encoding="utf-8")
    hook.chmod(0o755)
    print(f"installed {hook}")


def main():
    """CLI entry point: check the staged changes (or every tracked file), or install the hook."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--all", action="store_true", help="check every tracked file, not the staged changes")
    parser.add_argument("--install", action="store_true", help="install as .git/hooks/pre-commit")
    parser.add_argument("--force", action="store_true", help="with --install: replace another pre-commit hook")
    parser.add_argument("--repo", help="repository (default: the one holding the current directory, as git hooks run)")
    args = parser.parse_args()
    repo = Path(args.repo or Path.cwd())
    repo = Path(git(repo, "rev-parse", "--show-toplevel").strip())
    if args.install:
        install(repo, args.force)
        return
    files = tracked_files(repo) if args.all else staged_changes(repo)
    problems, warnings = check(repo, files, whole_files=args.all)
    for line in warnings:
        print(f"warning: large file {line}")
    if problems:
        for line in problems:
            print(f"refused: {line}")
        raise SystemExit(f"{len(problems)} problems: fix them (git restore --staged <file>), "
                         "or git commit --no-verify if this is deliberate")


if __name__ == "__main__":
    main()
