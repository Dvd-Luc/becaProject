"""Shared fixtures and helpers of the test suite.

    pytest                  # unit + data tiers; one summary line when everything passes
    pytest -m browser       # dashboard and pack pages in headless Chrome
    pytest -m slow          # the long data checks
    pytest --lf             # only the tests that failed last time

Tiers (markers, set in pyproject.toml):
    (none)    synthetic data, fast; never touches the real data
    data      reads the local data (code/data, generations/, results/); skipped when missing
    browser   headless Chrome (Windows chrome.exe from WSL); skipped when missing
    slow      longer than ~30 s

Quiet unless wrong: tests never print. A failing comparison gives a count and at most 5
differences in its message; the full diff goes to code/tests/_failures/<name>.txt.

Run from the repo root or code/.
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

os.environ.setdefault("MPLBACKEND", "Agg")      # GUI scripts are imported, never shown
CODE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = CODE_DIR / "src"
FAILURES_DIR = Path(__file__).resolve().parent / "_failures"
for folder in (SRC_DIR, SRC_DIR / "survey", SRC_DIR / "training", SRC_DIR / "tools",
               Path(__file__).resolve().parent / "browser"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

PATH_KEYS = {"audio_dir", "labels_dir", "clips_dir", "dir", "work_dir", "models_dir", "results_dir",
             "metadata_csv", "status_file", "exclude_csv", "out"}
ASSET_SECTIONS = {"viz"}             # template / d3 paths stay; only viz.out moves


# ---------------------------------------------------------------- files
def write_csv(path, header, rows):
    """Write a CSV file (dict rows or list rows), creating parent folders.

    Args:
        path (Path): Output file.
        header (list[str]): Column names.
        rows (list[dict] | list[list]): Rows.

    Returns:
        Path: The file written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as out:
        if rows and isinstance(rows[0], dict):
            writer = csv.DictWriter(out, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
        else:
            writer = csv.writer(out)
            writer.writerow(header)
            writer.writerows(rows)
    return path


def read_csv(path):
    """Rows of a CSV file as dicts.

    Args:
        path (Path): CSV file.

    Returns:
        list[dict[str, str]]: Rows.
    """
    with open(path, newline="", encoding="utf-8") as src:
        return list(csv.DictReader(src))


def make_wav(path, seconds, rate=16000, freq=None, seed=0):
    """Write a short mono WAV: low noise, plus a tone if freq is given.

    Args:
        path (Path): Output file.
        seconds (float): Length.
        rate (int): Sample rate.
        freq (float | None): Tone frequency in Hz.
        seed (int): Noise seed.

    Returns:
        Path: The file written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * rate)
    audio = 0.01 * np.random.default_rng(seed).standard_normal(n)
    if freq:
        audio += 0.3 * np.sin(2 * np.pi * freq * np.arange(n) / rate)
    sf.write(path, audio.astype(np.float32), rate)
    return path


def raw_birdnet_csv(path, windows):
    """Write a BirdNET raw result file.

    Args:
        path (Path): Output file (<id>.BirdNET.results.csv).
        windows (list[tuple[float, float, str, float]]): (start s, end s, label, confidence).

    Returns:
        Path: The file written.
    """
    header = ["Start (s)", "End (s)", "Scientific name", "Common name", "Confidence", "File"]
    return write_csv(path, header, [[start, end, label, label, conf, "x.wav"]
                                    for start, end, label, conf in windows])


# ---------------------------------------------------------------- running scripts
def run_script(script, *args, cwd=CODE_DIR, check=True):
    """Run a project script with the test's Python, output captured.

    Args:
        script (str): Path relative to code/, e.g. "src/survey/detect.py".
        *args (str): Command-line arguments.
        cwd (Path): Working directory (code/, as the scripts expect).
        check (bool): Fail the test (with the last lines of output) on a non-zero exit.

    Returns:
        subprocess.CompletedProcess: With stdout / stderr as text.
    """
    done = subprocess.run([sys.executable, str(CODE_DIR / script), *map(str, args)], cwd=cwd,
                          capture_output=True, text=True)
    if check and done.returncode != 0:
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-15:])
        raise AssertionError(f"{script} exited {done.returncode}:\n{tail}")
    return done


# ---------------------------------------------------------------- comparisons
def report_failure(name, lines):
    """Write a full failure report to code/tests/_failures/<name>.txt.

    Args:
        name (str): Report name (the test's).
        lines (list[str]): Report lines.

    Returns:
        Path: The report file.
    """
    FAILURES_DIR.mkdir(exist_ok=True)
    path = FAILURES_DIR / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def assert_same_rows(actual, expected, name, keys=None, columns=None):
    """Assert that two lists of dict rows hold the same values.

    On failure the message gives the number of differences and at most 5 of them; the full
    list goes to _failures/<name>.txt.

    Args:
        actual (list[dict]): Rows produced by the test.
        expected (list[dict]): Reference rows.
        name (str): Name of the failure report.
        keys (list[str] | None): Columns identifying a row (None: compare row by row in order).
        columns (list[str] | None): Columns compared (None: the expected rows' columns).

    Raises:
        AssertionError: If rows are missing, extra or differ.
    """
    columns = columns or (list(expected[0]) if expected else [])
    def key_of(index, row):
        """Identity of a row.

        Args:
            index (int): Row position.
            row (dict): Row.

        Returns:
            tuple: Key values, or the position.
        """
        return tuple(row.get(col, "") for col in keys) if keys else (index,)
    got = {key_of(i, row): row for i, row in enumerate(actual)}
    want = {key_of(i, row): row for i, row in enumerate(expected)}
    diffs = [f"missing {key}" for key in want if key not in got]
    diffs += [f"extra {key}" for key in got if key not in want]
    for key in want:
        if key in got:
            for col in columns:
                if str(got[key].get(col, "")) != str(want[key].get(col, "")):
                    diffs.append(f"{key} {col}: got {got[key].get(col, '')!r}, expected {want[key].get(col, '')!r}")
    if diffs:
        path = report_failure(name, diffs)
        raise AssertionError(f"{len(diffs)} differences, e.g.\n  " + "\n  ".join(diffs[:5]) + f"\nfull list: {path}")


def need(*paths):
    """Skip the calling test when one of the files is missing (data tier).

    Args:
        *paths (str | Path): Paths relative to code/ (or absolute).

    Returns:
        list[Path]: The paths, absolute.
    """
    out = [path if Path(path).is_absolute() else CODE_DIR / path for path in map(Path, paths)]
    missing = [str(path) for path in out if not path.exists()]
    if missing:
        pytest.skip(f"missing {missing[0]}")
    return out


# ---------------------------------------------------------------- fixtures
@pytest.fixture
def sandbox_cfg(tmp_path):
    """The project config with every data / output path moved into a temporary folder.

    Args:
        tmp_path (Path): pytest's temporary folder.

    Returns:
        tuple[dict, Path]: (config, path of the sandbox config file).
    """
    return make_sandbox_cfg(tmp_path)


def make_sandbox_cfg(tmp_path):
    """The project config with every data / output path moved into tmp_path (see sandbox_cfg).

    Args:
        tmp_path (Path): Folder holding the sandbox.

    Returns:
        tuple[dict, Path]: (config, path of the sandbox config file).
    """
    cfg = yaml.safe_load((CODE_DIR / "config" / "project.yaml").read_text(encoding="utf-8"))
    for section, body in cfg.items():
        if not isinstance(body, dict):
            continue
        for key, value in body.items():
            if key in PATH_KEYS and isinstance(value, str) and (section not in ASSET_SECTIONS or key == "out"):
                name = Path(value).name if key.endswith(("csv", "file")) or key == "out" else ""
                body[key] = str(tmp_path / section / key / name) if name else str(tmp_path / section / key)
    if isinstance(cfg.get("generations", {}).get("audits"), dict):
        cfg["generations"]["audits"] = {gen: str(tmp_path / "audits" / f"gen_{gen}" / "raw")
                                        for gen in cfg["generations"]["audits"]}
    path = tmp_path / "project.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return cfg, path


def pytest_collection_modifyitems(config, items):
    """Mark the tests of tests/data and tests/browser with their tier; skip browser tests without a browser.

    Args:
        config (pytest.Config): pytest config (unused).
        items (list[pytest.Item]): Collected tests.
    """
    from chrome import browser
    no_browser = pytest.mark.skip(reason="no chrome.exe / msedge.exe / chromium found")
    for item in items:
        parts = Path(str(item.fspath)).resolve().relative_to(Path(__file__).resolve().parent).parts
        if "data" in parts:
            item.add_marker(pytest.mark.data)
        if "browser" in parts:
            item.add_marker(pytest.mark.browser)
            if not browser():
                item.add_marker(no_browser)
