"""Shared helpers in src/common: CSV IO, Audacity label parsing, Wilson interval, Cohen's kappa."""
import ast
import math

import numpy as np
import pytest
from conftest import SRC_DIR, read_csv, write_csv

from common.io import read_dicts, write_dicts, write_rows
from common.labels import read_labels
from common.stats import kappa, wilson

SHARED = {"read_dicts", "write_dicts", "write_rows", "read_labels", "wilson", "kappa"}
WRAPPERS = {("annotator.py", "read_labels")}          # same parsing, dicts sorted by start


def test_helpers_defined_once():
    """No script re-defines a helper of src/common (annotator's read_labels wraps it)."""
    copies = []
    for path in SRC_DIR.glob("*/*.py"):
        if path.parent.name == "common":
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and node.name in SHARED and (path.name, node.name) not in WRAPPERS:
                copies.append(f"{path.name}: {node.name}")
    assert not copies, f"use src/common instead: {copies}"


def test_read_dicts(tmp_path):
    """read_dicts returns one dict per row, keyed by the header, accents kept."""
    path = write_csv(tmp_path / "t.csv", ["a", "b"], [["1", "Séguret"], ["2", ""]])
    assert read_dicts(path) == [{"a": "1", "b": "Séguret"}, {"a": "2", "b": ""}]


def test_write_round_trip(tmp_path):
    """write_dicts / write_rows create parent folders and write rows read back unchanged."""
    rows = [{"x": "1", "y": "a,b"}, {"x": "2", "y": "é"}]
    write_dicts(tmp_path / "deep" / "dicts.csv", ["x", "y"], rows)
    write_rows(tmp_path / "deep" / "rows.csv", ["x", "y"], [["1", "a,b"], ["2", "é"]])
    assert read_csv(tmp_path / "deep" / "dicts.csv") == rows == read_csv(tmp_path / "deep" / "rows.csv")


LABEL_TEXT = ("0.5\t1,5\tSong\n"          # decimal comma
              "\\\t1000\t5000\n"         # frequency line: skipped
              "\n"                        # blank: skipped
              "2.0\t2.5\n"                # too few fields: skipped
              "3.0\t4.0\t Drumming \n")   # label text stripped


def test_read_labels(tmp_path):
    """Audacity labels: decimal commas read, frequency lines, blanks and short lines skipped."""
    path = tmp_path / "rec.txt"
    path.write_text(LABEL_TEXT, encoding="utf-8")
    assert read_labels(path) == [(0.5, 1.5, "Song"), (3.0, 4.0, "Drumming")]
    path.write_text("", encoding="utf-8")
    assert read_labels(path) == []                       # empty file: listened, no calls


def test_annotator_labels_match(tmp_path):
    """The annotator reads the same labels, as dicts sorted by start."""
    from annotator import read_labels as annotator_labels
    path = tmp_path / "rec.txt"
    path.write_text("3.0\t4.0\tDrumming\n" + LABEL_TEXT, encoding="utf-8")
    assert [(lab["start"], lab["end"], lab["cat"]) for lab in annotator_labels(path)] == [
        (0.5, 1.5, "Song"), (3.0, 4.0, "Drumming"), (3.0, 4.0, "Drumming")]


def test_wilson_known_values():
    """Wilson 95 % interval: 8/10 -> [0.490, 0.943]; 0/0 -> nan; 0/n starts at 0."""
    low, high = wilson(8, 10)
    assert (round(low, 3), round(high, 3)) == (0.490, 0.943)
    assert all(math.isnan(v) for v in wilson(0, 0))
    assert wilson(0, 20)[0] == pytest.approx(0.0, abs=1e-12)


def test_kappa_textbook():
    """Cohen's kappa: perfect agreement 1, a textbook 2x2 table gives 0.4."""
    same = np.array([0, 1, 2, 1])
    assert kappa(same, same) == pytest.approx(1.0)
    # 50 items: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> po 0.7, pe 0.5, kappa 0.4
    first = np.array([1] * 25 + [0] * 25)
    second = np.array([1] * 20 + [0] * 5 + [1] * 10 + [0] * 15)
    assert kappa(first, second) == pytest.approx(0.4)
