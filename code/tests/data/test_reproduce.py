"""Committed results are reproduced from the local data (cached scores, frozen verdicts, raw BirdNET output)."""
import ast
import re

import pytest
from conftest import CODE_DIR, assert_same_rows, need, read_csv, run_script

from common.config import load

CFG = load(CODE_DIR / "config" / "project.yaml")


@pytest.mark.parametrize("testset, name", [("survey", "compare.csv"), ("xc", "compare_xc.csv")])
def test_evaluate_reproduces_committed(tmp_path, testset, name):
    """evaluate.py --gens 2 3 rebuilds the committed comparison exactly (cached scores, seeded bootstrap)."""
    (expected,) = need(f"results/survey/{name}")
    need("generations/gen_2/test_scores.csv", "generations/gen_3/test_scores.csv")
    run_script("src/survey/evaluate.py", "--gens", "2", "3", "--testset", testset, "--out", tmp_path)
    assert_same_rows(read_csv(tmp_path / name), read_csv(expected), f"evaluate_{testset}",
                     keys=["gen", "class", "metric"])


def test_evaluate_audit_reproduces_committed(tmp_path):
    """evaluate.py --testset audit rebuilds compare_audit.csv from the frozen heldout audit test set."""
    (expected,) = need("results/survey/compare_audit.csv")
    run_script("src/survey/evaluate.py", "--gens", "2", "3", "--testset", "audit", "--out", tmp_path)
    assert_same_rows(read_csv(tmp_path / "compare_audit.csv"), read_csv(expected), "evaluate_audit",
                     keys=["gen", "class", "metric"])


def test_gen2_audit_rescore_equals_survey_scores(tmp_path):
    """Gen 2 rescored on its own heldout audit events keeps them all (rescore = max_conf)."""
    need("generations/gen_2/audit_scores.csv")
    run_script("src/survey/evaluate.py", "--gens", "2", "--testset", "audit", "--out", tmp_path)
    rows = [row for row in read_csv(tmp_path / "compare_audit.csv") if row["metric"] == "true_kept"]
    assert rows and all(float(row["value"]) == 1.0 for row in rows)


def test_gen3_training_set_as_of_build():
    """make_generation.py --gen 3 --dry-run --as-of <built> gives gen_3/info.csv (queues, items, counts)."""
    (info_path,) = need("generations/gen_3/info.csv")
    info = {row["key"]: row["value"] for row in read_csv(info_path)}
    out = run_script("src/survey/make_generation.py", "--gen", "3", "--dry-run", "--as-of", info["built"]).stdout
    used = re.search(r"train queues used: (.*?)(?: \(verdicts as of|$)", out, re.M).group(1)
    assert used == info["judgments"].replace("; ", ", ")
    assert f"{info['n_judged']} judged items" in out
    rows = re.findall(r"^(\w+)\s+(\d+)\s+(\d+)$", out, re.M)            # class, XC, survey
    table = {cls: int(xc) + int(survey) for cls, xc, survey in rows}
    assert table == ast.literal_eval(info["train_counts"])


@pytest.mark.slow
def test_full_survey_events_rebuilt_from_raw():
    """detect.post() on gen_3/raw rebuilds the committed events.csv (thresholds unchanged)."""
    from detect import post, raw_path
    from detect_drive import KEYS
    out_dir = CODE_DIR / CFG["drive_detection"]["dir"]
    (events_path,) = need(out_dir / "events.csv")
    files = [row for path in sorted((out_dir / "files").glob("*_files.csv")) for row in read_csv(path)]
    done = [row for row in files if raw_path(out_dir / "raw", row["file_id"]).exists()]
    if len(done) < len(files) // 2:
        pytest.skip("raw results of the full survey not on this machine")
    events, _ = post(done, out_dir / "raw", CFG["drive_detection"], list(CFG["classes"]), keys=KEYS)
    header = KEYS + ["label", "start_s", "end_s", "n_windows", "max_conf", "mean_conf"]
    rebuilt = [dict(zip(header, map(str, row), strict=True)) for row in events]
    columns = ["file_id", "label", "start_s", "end_s", "n_windows", "max_conf", "mean_conf"]
    assert_same_rows(rebuilt, read_csv(events_path), "full_survey_events", keys=["file_id", "label", "start_s"],
                     columns=columns)


def test_audit_test_set_refuses_changed_settings(tmp_path):
    """Changing generations.audit_test (e.g. the survey's new Song floor) under the frozen set stops the run."""
    import yaml
    need("data/survey/review/audit_testset.csv")
    cfg = yaml.safe_load((CODE_DIR / "config" / "project.yaml").read_text(encoding="utf-8"))
    cfg["generations"]["audit_test"]["floors"]["Song"] = 0.7
    cfg_path = tmp_path / "project.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    done = run_script("src/survey/evaluate.py", "--gens", "2", "--testset", "audit", "--dry-run",
                      "--config", cfg_path, check=False)
    assert done.returncode != 0 and "was frozen with" in done.stderr
