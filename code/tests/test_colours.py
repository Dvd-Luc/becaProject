"""Class colours: one table (src/common/colours.py) for every script and the dashboard page."""
import ast
import re

from conftest import SRC_DIR

from common.colours import CLASS_COLOURS


def test_no_script_defines_its_own_class_colours():
    """No dict literal outside src/common maps a snipe class to a colour code."""
    copies = []
    for path in SRC_DIR.glob("*/*.py"):
        if path.parent.name == "common":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Dict):
                continue
            pairs = [(key.value, value.value) for key, value in zip(node.keys, node.values, strict=True)
                     if isinstance(key, ast.Constant) and isinstance(value, ast.Constant)
                     and key.value in CLASS_COLOURS and str(value.value).startswith("#")]
            if pairs:
                copies.append(f"{path.name}: {pairs}")
    assert not copies, f"use common.colours.CLASS_COLOURS: {copies}"


def test_dashboard_css_matches_shared_colours():
    """The dashboard's light-theme --c0 / --c1 / --c2 (first definitions) are drumming, song and call."""
    css = (SRC_DIR / "survey" / "viz_assets" / "viz_page.html").read_text(encoding="utf-8")
    slots = {}
    for slot, colour in re.findall(r"--(c[0-2]):\s*(#[0-9a-fA-F]{6})", css):
        slots.setdefault(slot, colour)              # later definitions: the dark theme's own steps
    assert [slots["c0"], slots["c1"], slots["c2"]] == [CLASS_COLOURS[label] for label in ("Drumming", "Song", "Call")]
