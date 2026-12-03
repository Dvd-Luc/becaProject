"""Audacity label files: one region per line, start <TAB> end <TAB> label."""
from pathlib import Path


def read_labels(path):
    """Parse an Audacity label export.

    Lines starting with a backslash (frequency ranges), blank lines and lines with fewer
    than three fields are skipped; decimal commas are accepted. An empty file gives no
    labels ("listened, no calls").

    Args:
        path (str | Path): Label file.

    Returns:
        list[tuple[float, float, str]]: (start s, end s, label text), in file order.
    """
    labels = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("\\"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        labels.append((float(parts[0].replace(",", ".")), float(parts[1].replace(",", ".")), parts[2].strip()))
    return labels
