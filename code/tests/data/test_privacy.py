"""Nothing private leaves the laptop: tracked files, pack pages (shared with the team), report for sharing."""
import json
import re

import pytest
from conftest import CODE_DIR, read_csv, run_script

from common.config import load

CFG = load(CODE_DIR / "config" / "project.yaml")
PAGE_ITEM_KEYS = ["audio", "n", "s0", "s1"]           # all a pack page may know about an item
LEAK_WORDS = ("Beca", "SMMICRO", "MIC0", "x93", "y93", "clip_path", ".wav")      # identifying text, whole page
LEAK_FIELDS = ("previous", "predicted", "max_conf", "site", "item_id", "verdict")  # never in the embedded data


@pytest.mark.slow
def test_tracked_files_pass_commit_check():
    """check_commit.py --all finds no reviewer name, coordinates or private path in git."""
    done = run_script("src/tools/check_commit.py", "--all", check=False)
    assert done.returncode == 0, "\n".join(line for line in done.stdout.splitlines() if line.startswith("refused"))[:800]


def site_names():
    """Site names of every review queue.

    Returns:
        set[str]: Site names.
    """
    review_dir = CODE_DIR / CFG["review"]["dir"]
    return {row["site"] for path in review_dir.glob("*_queue.csv") for row in read_csv(path) if row.get("site")}


@pytest.mark.slow
def test_pack_pages_hold_no_identifying_data():
    """Shared pack pages embed only audio and span times: no site, item id, class, score or position."""
    pages = sorted((CODE_DIR / CFG["review_packs"]["out"]).glob("[A-Z][0-9][0-9].html"))
    if not pages:
        pytest.skip("no pack pages built here")
    sites = site_names()
    packs_dir = CODE_DIR / CFG["review_packs"]["dir"]
    problems = []
    for page in pages:
        html = page.read_text(encoding="utf-8")
        start = html.index("const PACK = ") + len("const PACK = ")
        data, _ = json.JSONDecoder().raw_decode(html, start)
        text = re.sub(r'"audio":"[^"]*"', '"audio":""', html)
        rows = read_csv(packs_dir / f"{page.stem}.csv")
        keys = sorted({key for item in data["items"] for key in item})
        hits = [word for word in LEAK_WORDS if word in text] + [s for s in sites if s and s in text]
        data_text = json.dumps({**data, "items": [{**item, "audio": ""} for item in data["items"]]})
        hits += [field for field in LEAK_FIELDS if f'"{field}"' in data_text]
        hits += [row["item_id"] for row in rows if row["item_id"] in text]
        if hits or keys != PAGE_ITEM_KEYS or len(data["items"]) != len(rows):
            problems.append(f"{page.name}: {hits[:3]} keys {keys} items {len(data['items'])}/{len(rows)}")
    assert not problems, problems[:5]


def test_shareable_report_names_no_site():
    """The shareable progress report holds no site or commune name."""
    from make_report import left_names, masker
    page = CODE_DIR / CFG["report"]["dir"] / "progress_share.html"
    sites_path = CODE_DIR / CFG["survey"]["dir"] / "sites.csv"
    if not page.exists() or not sites_path.exists():
        pytest.skip("no shareable report built here")
    _, communes = masker([row["site"] for row in read_csv(sites_path)])
    assert left_names(page.read_text(encoding="utf-8"), communes) == []
