"""make_report.py: site names masked in the shareable version, metrics kept per build date."""
from datetime import date

from conftest import read_csv, write_csv
from make_report import left_names, masker, site_codes, update_metrics

SITES = ["2026_Beca_SMMICRO_044_25_Granges_Narboz", "2026_Beca_SMMICRO_046_25_Granges_Narboz",
         "BECA_SMMICRO_038_43_Costaros", "2026_Beca_SMMICRO_041_25_Sainte_Colombe", "BECA_Coualle Basse",
         "BECA_SMMICRO_002_48_Recoules-d'Aubrac"]


def test_site_codes():
    """Sites get 'site <recorder> (<dept>)'; sites without a recorder number get X1, X2 ..."""
    codes = site_codes(SITES)
    assert codes["BECA_SMMICRO_038_43_Costaros"] == ("Costaros", "site 038 (43)")
    assert codes["BECA_Coualle Basse"][1] == "site X1"


def test_masker_replaces_every_form():
    """Full names, 'recorder commune', 'commune · recorder' and bare communes are all replaced."""
    mask, communes = masker(SITES)
    text = ("Errors: 038 Costaros 0/10. Most events at Granges-Narboz; BECA_SMMICRO_038_43_Costaros again; "
            "Sainte Colombe · 041 and sainte-colombe; Coualle Basse; Recoules-d'Aubrac.")
    masked = mask(text)
    assert "site 038 (43) 0/10" in masked and "sites of dépt 25" in masked and "site X1" in masked
    assert "site 041 (25) and site 041 (25)" in masked
    assert left_names(masked, communes) == []
    assert left_names(text, communes)                    # the check does see unmasked names


def test_metrics_replace_todays_rows(tmp_path):
    """A second build on the same day replaces that day's metrics and keeps earlier days."""
    path = write_csv(tmp_path / "metrics.csv", ["date", "commit", "metric", "value"],
                     [["2026-11-30", "abc", "items_settled", "10"], [date.today().isoformat(), "abc", "items_settled", "50"]])
    update_metrics(path, {"items_settled": 60}, "def", dry_run=False)
    rows = read_csv(path)
    assert [(r["date"] == date.today().isoformat(), r["value"]) for r in rows] == [(False, "10"), (True, "60")]
