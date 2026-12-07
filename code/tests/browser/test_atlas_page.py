"""Sound atlas map page in headless Chrome: no JS error, every point drawn inside the plot, in 2D and 3D."""
from argparse import Namespace

import numpy as np
import pytest
from chrome import run_probe
from conftest import CODE_DIR, make_sandbox_cfg
from sound_atlas import INDEX_HEADER, run_map, save_store

pytestmark = pytest.mark.browser


def test_map_points_inside_plot(tmp_path, monkeypatch):
    """A map of 60 synthetic items draws 60 points, nearly all within the chart, in 2D, all 60 on the 3D canvas, and back."""
    cfg, _ = make_sandbox_cfg(tmp_path)
    cfg["atlas"]["dir"], cfg["viz"]["d3"] = str(tmp_path / "atlas"), str(CODE_DIR / cfg["viz"]["d3"])
    cfg["atlas"]["map"] = {"methods": ["pca"], "dims": [2, 3], "default": "pca-2"}
    rng = np.random.default_rng(0)
    rows = [{**dict.fromkeys(INDEX_HEADER, ""), "window_id": f"w{k}", "scope": "judged", "item_id": f"i{k}",
             "label": ["Song", "Drumming", "Noise"][k % 3], "source": "audit", "site": "S", "split": "train"}
            for k in range(60)]
    save_store(tmp_path / "atlas" / "judged", rows, rng.standard_normal((60, 1024)), {"model": "fake"})
    monkeypatch.chdir(tmp_path)
    run_map(cfg, Namespace(scope="judged", search=None, force=False))
    body = """
      const inside = () => {
        const box = document.getElementById("chart").getBoundingClientRect();
        return Array.from(document.querySelectorAll("circle")).filter(e => +e.getAttribute("cx") >= 0
          && +e.getAttribute("cx") <= box.width && +e.getAttribute("cy") >= 0 && +e.getAttribute("cy") <= box.height).length;
      };
      out.n = document.querySelectorAll("circle").length;
      out.ring = !!document.querySelector("#legend .ring");
      out.inside = inside();
      out.variance = document.getElementById("quality").textContent.includes("of the variance");
      document.querySelector('#dims button[data-v="3"]').click();
      out.drawn3d = window.__atlas.drawn3d;
      out.svgHidden = getComputedStyle(document.getElementById("chart")).display === "none";
      document.querySelector('#dims button[data-v="2"]').click();
      out.insideAgain = inside();
    """
    result = run_probe(tmp_path / "results" / "survey" / "atlas" / "map.html", body, tmp_path)
    assert result["errs"] == [] and result["n"] == 60 and result["inside"] >= 57 and result["ring"]     # frame: 99 %
    assert result["variance"] and result["drawn3d"] == 60 and result["svgHidden"] and result["insideAgain"] >= 57
