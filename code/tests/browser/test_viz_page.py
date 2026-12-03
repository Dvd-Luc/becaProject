"""Dashboard (viz_page.html) in headless Chrome: a fresh build loads cleanly, switches language, exports;
its exact shared-evening test matches scipy."""
import shutil

import numpy as np
import pytest
import yaml
from chrome import run_probe
from conftest import CODE_DIR, need, run_script
from scipy.stats import hypergeom

pytestmark = pytest.mark.browser
TEMPLATE = CODE_DIR / "src" / "survey" / "viz_assets" / "viz_page.html"
PANELS = ["map-title", "site-title", "overview-title", "presence-title", "night-title", "rel-title", "overlap-title"]


@pytest.fixture(scope="module")
def built_page(tmp_path_factory):
    """The dashboard built now from the current template and data, into a temporary folder.

    The page holds microphone positions: it stays local and is deleted after the tests.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Module-level temporary folders.

    Yields:
        Path: The page.
    """
    need("config/project.yaml")
    cfg = yaml.safe_load((CODE_DIR / "config" / "project.yaml").read_text(encoding="utf-8"))
    need(cfg["drive_detection"]["dir"] + "/events.csv")
    folder = tmp_path_factory.mktemp("viz")
    cfg["viz"]["out"] = str(folder / "page.html")
    cfg_path = folder / "project.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    run_script("src/survey/build_viz.py", "--config", cfg_path)
    yield folder / "page.html"
    shutil.rmtree(folder, ignore_errors=True)


def test_page_loads_switches_language_and_exports(built_page, tmp_path):
    """No JS error; every panel titled; FR -> EN changes the titles; a CSV export is not empty."""
    body = f"""
      const titles = () => {PANELS}.map(id => (document.getElementById(id) || {{}}).textContent || "");
      out.lang0 = document.documentElement.lang; out.fr = titles();
      out.svgs = document.querySelectorAll("svg").length;
      const csv = Array.from(document.querySelectorAll("details.export .menu button")).find(b => /CSV/.test(b.textContent));
      if (csv) csv.click();
      document.querySelector("#lang button:nth-child(2)").click();
      out.later = () => {{ out.lang1 = document.documentElement.lang; out.en = titles();
        document.querySelector("#lang button:nth-child(1)").click(); }};
    """
    result = run_probe(built_page, body, tmp_path, wait_ms=6000, later_ms=1500, budget_ms=40000)
    assert result["errs"] == []
    assert (result["lang0"], result["lang1"]) == ("fr", "en")
    assert all(result["fr"]) and all(result["en"]) and result["fr"] != result["en"]
    assert result["svgs"] > 5
    assert result["downloads"] and len(result["downloads"][0][1].splitlines()) > 1


def js_source(text, start_marker):
    """Source of one function (or one-line const) of the page script.

    Args:
        text (str): Template text.
        start_marker (str): Its first characters, e.g. "function sharedNull(" or "const LOG_FACT".

    Returns:
        str: The source, braces matched for functions.
    """
    start = text.index(start_marker)
    if not start_marker.startswith("function"):
        return text[start:text.index("\n", start)]
    depth, pos = 0, text.index("{", start)
    while True:
        depth += {"{": 1, "}": -1}.get(text[pos], 0)
        if depth == 0:
            return text[start:pos + 1]
        pos += 1


def python_shared_null(strata):
    """Reference: exact null of shared evenings, P(shared >= observed), quantiles, with scipy.

    Args:
        strata (list[dict]): n, cnt {D, S}, both {"D|S"} per period.

    Returns:
        dict: O, E, p, low, high.
    """
    dist = np.array([1.0])
    for s in strata:
        dist = np.convolve(dist, hypergeom(s["n"], s["cnt"]["D"], s["cnt"]["S"]).pmf(
            np.arange(min(s["cnt"]["D"], s["cnt"]["S"]) + 1)))
    observed = sum(s["both"].get("D|S", 0) for s in strata)
    cumulative = np.cumsum(dist)
    return {"O": observed, "E": sum(s["cnt"]["D"] * s["cnt"]["S"] / s["n"] for s in strata),
            "p": min(1.0, dist[observed:].sum()),
            "low": int(np.argmax(cumulative >= 0.025 - 1e-12)), "high": int(np.argmax(cumulative >= 0.975 - 1e-12))}


CASES = [[{"n": 14, "cnt": {"D": 5, "S": 4}, "both": {"D|S": 3}}],
         [{"n": 14, "cnt": {"D": 5, "S": 4}, "both": {"D|S": 1}}, {"n": 10, "cnt": {"D": 7, "S": 6}, "both": {"D|S": 5}}],
         [{"n": 28, "cnt": {"D": 2, "S": 20}, "both": {"D|S": 2}}, {"n": 3, "cnt": {"D": 3, "S": 1}, "both": {"D|S": 1}}]]


def test_shared_null_matches_scipy(tmp_path):
    """sharedNull() of the page (hypergeometric per period, convolved) equals the scipy computation."""
    text = TEMPLATE.read_text(encoding="utf-8")
    code = "\n".join(js_source(text, marker) for marker in ("const LOG_FACT", "const logFact", "const logChoose",
                                                            "function hypergeom(", "function convolve(",
                                                            "function sharedNull("))
    page = tmp_path / "shared_null.html"
    page.write_text(f"<!doctype html><html><head></head><body><script>{code}\nwindow.CASES = {CASES};</script></body></html>",
                    encoding="utf-8")
    result = run_probe(page, 'out.res = window.CASES.map(c => sharedNull(c, "D", "S"));', tmp_path, wait_ms=100)
    assert result["errs"] == []
    for case, got in zip(CASES, result["res"], strict=True):
        want = python_shared_null(case)
        assert (got["O"], got["low"], got["high"]) == (want["O"], want["low"], want["high"])
        assert got["E"] == pytest.approx(want["E"]) and got["p"] == pytest.approx(want["p"], abs=1e-9)
