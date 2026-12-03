"""Every script answers --help (its docstring), so imports and argument parsing work."""
from pathlib import Path

import pytest
from conftest import CODE_DIR, run_script

SCRIPTS = sorted(str(path.relative_to(CODE_DIR)) for path in (CODE_DIR / "src").glob("*/*.py")
                 if path.parent.name != "common" and "def main" in path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("script", SCRIPTS, ids=[Path(s).stem for s in SCRIPTS])
def test_help(script):
    """--help exits 0 and prints the usage."""
    assert "usage:" in run_script(script, "--help").stdout
