"""--dry-run writes nothing, on the real data."""
from pathlib import Path

from conftest import CODE_DIR, need, run_script

from common.config import load

CFG = load(CODE_DIR / "config" / "project.yaml")


def test_audit_report_dry_run_writes_nothing(tmp_path):
    """audit_events.py report --gen <latest audited> --dry-run prints the results and what would change, writes nothing."""
    need(Path(CFG["review"]["dir"]) / "audit_D1_queue.csv", Path(CFG["survey"]["dir"]) / "sites.csv")
    out_dir = tmp_path / "results"
    gen = max(int(key) for key in CFG["generations"]["audits"])        # the latest audited generation
    result = run_script("src/survey/audit_events.py", "report", "--gen", gen, "--dry-run", "--out", str(out_dir))
    assert "nothing written (--dry-run)" in result.stdout
    assert "presence_full_gen" in result.stdout and ": new" in result.stdout
    assert not out_dir.exists() or not any(out_dir.iterdir())
