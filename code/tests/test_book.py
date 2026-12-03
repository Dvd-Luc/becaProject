"""The /book skill's build_book.py: --stale is silent after --mark and flags a changed source (and the translation)."""
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path.home() / ".claude" / "skills" / "book" / "build_book.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the /book skill is not installed here")


def book(tmp_path, *args):
    """Run build_book.py in a throwaway repository root.

    Args:
        tmp_path (Path): Root holding docs/book.
        *args (str): Options.

    Returns:
        str: Printed output.
    """
    done = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-500:]
    return done.stdout


@pytest.fixture
def mini_book(tmp_path):
    """A two-language book with one written chapter explaining one source file.

    Args:
        tmp_path (Path): Temporary folder.

    Returns:
        Path: The root.
    """
    (tmp_path / "src.py").write_text("x = 1\n", encoding="utf-8")
    root = tmp_path / "docs" / "book"
    (root / "en").mkdir(parents=True)
    (root / "fr").mkdir()
    (root / "book.yaml").write_text("title: T\nlanguages: [en, fr]\nchapters: [01-one]\n", encoding="utf-8")
    for lang in ("en", "fr"):
        (root / lang / "01-one.md").write_text(
            "---\ntitle: One\nchapter: 1\nstatus: written\nsources:\n  - src.py\n---\n\n## A\n\n::: note\nhi\n:::\n\n"
            "```python | A listing\nx = 1  # ①\n```\n", encoding="utf-8")
    book(tmp_path, "--mark", "01-one")
    return tmp_path


def test_stale_after_source_change(mini_book):
    """Silent right after --mark; a changed source flags both languages."""
    assert book(mini_book, "--stale") == ""
    (mini_book / "src.py").write_text("x = 2\n", encoding="utf-8")
    out = book(mini_book, "--stale")
    assert "en 01-one: src.py changed" in out and "fr 01-one: src.py changed" in out


def test_translation_stale_after_first_language_change(mini_book):
    """Editing the English chapter flags only the French translation."""
    path = mini_book / "docs" / "book" / "en" / "01-one.md"
    path.write_text(path.read_text(encoding="utf-8") + "\nMore.\n", encoding="utf-8")
    assert book(mini_book, "--stale").strip() == "fr 01-one: the en chapter changed since this translation"


def test_html_build(mini_book):
    """The HTML build numbers the listing and renders the note box."""
    book(mini_book, "--lang", "en", "--no-pdf")
    page = (mini_book / "docs" / "book" / "build" / "book_en.html").read_text(encoding="utf-8")
    assert "Example 1-1. A listing" in page and 'class="box note"' in page
