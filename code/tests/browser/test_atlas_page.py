"""Sound atlas map page in headless Chrome: points drawn in 2D and 3D, colours, filters, the click panel, scope switch."""
from argparse import Namespace

import numpy as np
import pytest
from chrome import run_probe
from conftest import CODE_DIR, make_sandbox_cfg, make_wav
from sound_atlas import INDEX_HEADER, run_map, save_store

pytestmark = pytest.mark.browser


def store_rows(tmp_path, scope, n, label):
    """Index rows of n synthetic items with audio (every 5th at a heldout site).

    Args:
        tmp_path (Path): Temporary folder.
        scope (str): "judged" or "detections".
        n (int): Items.
        label (Callable[[int], str]): Verdict of item k.

    Returns:
        list[dict]: Rows keyed by INDEX_HEADER.
    """
    rows = []
    for k in range(n):
        audio = make_wav(tmp_path / "audio" / scope / f"a{k}.wav", 6, freq=500 + 50 * k)
        rows.append({**dict.fromkeys(INDEX_HEADER, ""), "window_id": f"{scope}{k}", "scope": scope,
                     "item_id": f"{scope[0]}{k}", "label": label(k), "predicted": ["Song", "Drumming", "Call"][k % 3],
                     "source": "audit" if scope == "judged" else "event", "site": f"S{k % 4}", "max_conf": "0.7",
                     "split": "heldout" if k % 5 == 4 else "train", "audio_path": str(audio), "read_s": "1.0"})
    return rows


def test_map_page_works(tmp_path, monkeypatch):
    """60 judged items and 30 detections: every point drawn inside the frame in 2D and 3D; a number colour shows a
    colour bar; a filter hides points; a clicked train item lists 10 neighbours with audio, spectrogram and a queue
    command, a heldout item has neither; the detections map lists the nearest judged items."""
    cfg, _ = make_sandbox_cfg(tmp_path)
    cfg["atlas"]["dir"], cfg["viz"]["d3"] = str(tmp_path / "atlas"), str(CODE_DIR / cfg["viz"]["d3"])
    cfg["atlas"]["map"] = {"methods": ["pca"], "dims": [2, 3], "default": "pca-2"}
    rng = np.random.default_rng(0)
    save_store(tmp_path / "atlas" / "judged", store_rows(tmp_path, "judged", 60, lambda k: ["Song", "Drumming", "Noise"][k % 3]),
               rng.standard_normal((60, 1024)), {"model": "fake"})
    save_store(tmp_path / "atlas" / "detections" / "D9", store_rows(tmp_path, "detections", 30, lambda k: ""),
               rng.standard_normal((30, 1024)), {"model": "fake"})
    monkeypatch.chdir(tmp_path)
    run_map(cfg, Namespace(scope="all", search=None, force=False, dry_run=False))
    body = """
      const A = window.__atlas, chart = document.getElementById("chart");
      out.n = A.points().length; out.drawn = A.drawn2d; out.inside = A.inside2d;
      out.variance = document.getElementById("quality").textContent.includes("of the variance");
      out.axes = document.getElementById("axes").textContent.includes("axis 1 follows");
      document.querySelector('#dims button[data-v="3"]').click();
      out.drawn3d = A.drawn3d; out.hidden2d = getComputedStyle(chart).display === "none";
      document.querySelector('#dims button[data-v="2"]').click();
      const colour = document.getElementById("colour");
      colour.value = "score"; colour.dispatchEvent(new Event("change"));
      out.bar = !!document.querySelector("#legend .bar");
      const heldout = document.querySelector('#filters input[data-key="split"][data-value="heldout"]');
      heldout.click(); out.filtered = A.drawn2d; heldout.click();
      A.select("j0");
      const panel = document.getElementById("panel");
      out.panel = !panel.hidden; out.rows = panel.querySelectorAll("ol li").length;
      out.audio = (panel.querySelector("audio") || {}).getAttribute?.("src") || "";
      out.spec = !!panel.querySelector("img.spec");
      out.queue = [...panel.querySelectorAll(".cmd input")].some(i => i.value.includes("--queue"));
      out.rejudge = [...panel.querySelectorAll(".cmd input")].some(i => i.value.includes("review.py --item j0"));
      out.ringed = A.drawn2d;
      A.select("j4");
      out.heldoutAudio = !!panel.querySelector("audio");
      out.heldoutQueue = [...panel.querySelectorAll(".cmd input")].some(i => i.value.includes("--queue"));
      A.select(null);
      document.querySelector('#scope button[data-v="detections"]').click();
      out.detections = A.points().length; out.drawnDetections = A.drawn2d;
      A.select("d0");
      out.lists = panel.querySelectorAll("ol").length;
      out.judgedAudio = [...panel.querySelectorAll("ol")[1].querySelectorAll("button.play")].some(b => !b.disabled);
    """
    result = run_probe(tmp_path / "atlas" / "map.html", body, tmp_path)
    assert result["errs"] == []
    assert result["n"] == 60 and result["drawn"] == 60 and result["inside"] >= 57 and result["variance"] and result["axes"]
    assert result["drawn3d"] == 60 and result["hidden2d"] and result["bar"] and result["filtered"] == 48
    assert result["panel"] and result["rows"] == 10 and result["audio"] == "media/judged/j0.mp3" and result["spec"]
    assert result["queue"] and result["rejudge"] and not result["heldoutAudio"] and not result["heldoutQueue"]
    assert result["detections"] == 30 and result["drawnDetections"] == 30 and result["lists"] == 2 and result["judgedAudio"]
