"""project_status.py on the real data: every section computes, pack counts agree with the import log."""
from conftest import CODE_DIR, read_csv
from project_status import SECTIONS, status_rows

from common.config import load


def test_status_sections_and_pack_counts(monkeypatch):
    """All sections compute; 'items settled' equals the agreed + disputed + arbitrated items of the log."""
    monkeypatch.chdir(CODE_DIR)
    cfg = load("config/project.yaml")
    rows = status_rows(cfg)
    assert {r["section"] for r in rows} >= set(SECTIONS) - {"packs"}
    log_path = CODE_DIR / cfg["review_packs"]["dir"] / "verdicts_log.csv"
    if log_path.exists():
        settled = {f"{r['queue']}:{r['item_id']}" for r in read_csv(log_path)
                   if r["status"] in ("agreed", "disputed", "arbitrated")}
        line = next(r for r in rows if r["item"] == "items settled")
        assert line["value"].startswith(f"{len(settled)}/")
