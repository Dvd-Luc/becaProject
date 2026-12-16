"""Pack page (review_pack.html) in headless Chrome: keys give verdicts, the export is what the import reads."""
import base64

import pytest
from chrome import run_probe
from conftest import make_wav
from import_verdicts import read_exports
from make_review_packs import TEMPLATE, write_page

pytestmark = pytest.mark.browser


@pytest.fixture
def pack_page(tmp_path):
    """A 3-item pack page built from the real template (synthetic audio, nothing identifying).

    Args:
        tmp_path (Path): Temporary folder.

    Returns:
        Path: The page.
    """
    audio = base64.b64encode(make_wav(tmp_path / "tone.wav", 2, freq=1500).read_bytes()).decode()
    data = {"id": "T01", "reviewer": "", "rate": 16000, "built": "2026-12-03", "mode": "review", "avoid": ["B01"],
            "notFor": [], "refs": [],
            "items": [{"n": f"{k:03d}", "s0": 0.5, "s1": 1.5, "audio": audio} for k in (1, 2, 3)]}
    return write_page(TEMPLATE.read_text(encoding="utf-8"), tmp_path, "T01", data)


def test_keys_judge_and_export(pack_page, tmp_path):
    """Keys 1 and 5 store Drumming and WaterRail; the export CSV is read by import_verdicts.read_exports."""
    body = """
      const name = document.getElementById("name"); name.value = "Test Person";
      name.dispatchEvent(new Event("input")); name.dispatchEvent(new Event("change"));
      const key = (k) => document.dispatchEvent(new KeyboardEvent("keydown", {key: k, bubbles: true}));
      key("1"); key("5");
      out.meta = document.getElementById("meta").textContent;
      document.getElementById("export").click();
      out.later = () => { out.message = document.getElementById("exported").textContent; };
    """
    result = run_probe(pack_page, body, tmp_path, stub_audio=True)
    assert result["errs"] == [] and "T01" in result["meta"]
    (name, text), = result["downloads"]
    assert name == "verdicts_T01.csv"
    export = tmp_path / name
    export.write_text(text, encoding="utf-8")
    lines, warnings = read_exports([export])
    assert not warnings
    assert {key: line["verdict"] for key, line in lines.items()} == {("T01", "001", "test_person"): "Drumming",
                                                                     ("T01", "002", "test_person"): "WaterRail"}
    assert {line["reviewer"] for line in lines.values()} == {"Test Person"}


def test_page_blind(pack_page, tmp_path):
    """The page shows no class, score or earlier verdict of an item, in French and in English."""
    body = """
      out.fr = document.body.innerText;
      document.querySelectorAll("button").forEach(b => { if (b.textContent.trim() === "EN") b.click(); });
      out.later = () => { out.en = document.body.innerText; out.lang = document.documentElement.lang; };
    """
    result = run_probe(pack_page, body, tmp_path, stub_audio=True)
    assert result["errs"] == []
    for text in (result["fr"], result["en"]):
        assert "max_conf" not in text and "predicted" not in text and "B01" in text      # avoid line shown


def test_second_look_shows_three_answers(tmp_path):
    """A second-look page shows the three named answers and its own title, in French and in English."""
    audio = base64.b64encode(make_wav(tmp_path / "tone.wav", 2, freq=1500).read_bytes()).decode()
    given = [["Ann", "Song"], ["Ben", "WaterRail"], ["Eva", "WaterRail"]]
    data = {"id": "arb02_r01", "reviewer": "Ann", "rate": 16000, "built": "2026-12-16", "mode": "arbitration", "avoid": [],
            "notFor": [], "refs": [], "items": [{"n": "ARB02-001", "s0": 0.5, "s1": 1.5, "audio": audio, "given": given}]}
    page = write_page(TEMPLATE.read_text(encoding="utf-8"), tmp_path, "arb02_r01", data)
    body = """
      out.fr = [document.getElementById("arb").textContent, document.querySelector("h1").textContent];
      document.querySelectorAll("button").forEach(b => { if (b.textContent.trim() === "EN") b.click(); });
      out.later = () => { out.en = [document.getElementById("arb").textContent, document.querySelector("h1").textContent]; };
    """
    result = run_probe(page, body, tmp_path, stub_audio=True)
    assert result["errs"] == []
    assert result["fr"][0] == "Ann : Chant · Ben : Râle d'eau · Eva : Râle d'eau. Votre décision finale ?"
    assert "second regard" in result["fr"][1] and "second look" in result["en"][1]
    assert result["en"][0] == "Ann: Song · Ben: Water rail · Eva: Water rail. Your final answer?"
