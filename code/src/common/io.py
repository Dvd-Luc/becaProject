"""CSV helpers shared by the pipeline scripts (UTF-8, header row, parent folders created)."""
import csv
from pathlib import Path


def read_dicts(path):
    """Rows of a CSV file as dicts.

    Args:
        path (str | Path): CSV file with a header row.

    Returns:
        list[dict[str, str]]: One dict per row, keyed by column name.
    """
    with open(path, newline="", encoding="utf-8") as src:
        return list(csv.DictReader(src))


def write_dicts(path, header, rows):
    """Write dict rows to a CSV file, creating parent folders.

    Args:
        path (str | Path): Output CSV file.
        header (list[str]): Column names (and order).
        rows (list[dict]): Rows keyed by column name.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def write_rows(path, header, rows):
    """Write list rows to a CSV file with a header row, creating parent folders.

    Args:
        path (str | Path): Output CSV file.
        header (list[str]): Column names.
        rows (list[list]): Rows, in header order.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def append_dicts(path, header, rows):
    """Append dict rows to a CSV file (header written on first use), creating parent folders.

    Args:
        path (str | Path): CSV file (an append-only log).
        header (list[str]): Column names (and order).
        rows (list[dict]): Rows keyed by column name.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=header)
        if new:
            writer.writeheader()
        writer.writerows(rows)
