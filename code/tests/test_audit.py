"""audit_events.py: strata, bins, weighted precision, bootstrap, frozen-sample check; queue names."""
import math

import numpy as np
import pytest
from audit_events import (
    bin_names,
    bin_of,
    bootstrap,
    check_frozen,
    precision,
    stratify,
    stratum_parts,
)
from review import audit_queue_name

BINS = [0.5, 0.7, 0.9, 1.0]


def test_bins_round_trip():
    """Bin names, bin lookup (last bin closed) and stratum names agree."""
    assert bin_names(BINS) == ["0.5-0.7", "0.7-0.9", "0.9-1.0"]
    assert [bin_of(c, BINS) for c in (0.5, 0.69, 0.7, 0.95, 1.0, 0.49, 1.01)] == [0, 0, 1, 2, 2, None, None]
    assert stratum_parts("Song|0.7-0.9", BINS) == ("Song", "", "0.7-0.9")
    assert stratum_parts("Song|044_Granges", BINS) == ("Song", "044_Granges", "")
    assert stratum_parts("Song|044_Granges|0.9-1.0", BINS) == ("Song", "044_Granges", "0.9-1.0")


def events():
    """Five events of two sites.

    Returns:
        list[dict]: events.csv-like rows.
    """
    return [{"label": "Song", "site": "A", "max_conf": "0.55"}, {"label": "Song", "site": "A", "max_conf": "0.95"},
            {"label": "Song", "site": "B", "max_conf": "0.60"}, {"label": "Call", "site": "B", "max_conf": "0.91"},
            {"label": "Other", "site": "B", "max_conf": "0.99"}]


def test_stratify_kinds(capsys):
    """bin strata are all present (even empty); site and site_bin strata only when filled."""
    by_bin = stratify(events(), ["Song", "Call"], "bin", BINS)
    assert len(by_bin) == 6 and len(by_bin["Song|0.5-0.7"]) == 2 and by_bin["Call|0.5-0.7"] == []
    assert sorted(stratify(events(), ["Song", "Call"], "site", BINS)) == ["Call|B", "Song|A", "Song|B"]
    assert sorted(stratify(events(), ["Song", "Call"], "site_bin", BINS)) == [
        "Call|B|0.9-1.0", "Song|A|0.5-0.7", "Song|A|0.9-1.0", "Song|B|0.5-0.7"]
    assert "1 events outside" in capsys.readouterr().out


def judged(drive, stratum, site, verdicts, predicted="Song"):
    """Judged items of one stratum.

    Args:
        drive (str): Drive.
        stratum (str): Stratum name.
        site (str): Site.
        verdicts (list[str]): Verdicts.
        predicted (str): Predicted class.

    Returns:
        list[dict]: Items.
    """
    return [{"drive": drive, "stratum": stratum, "site": site, "verdict": v, "predicted": predicted} for v in verdicts]


def test_precision_weighted_by_population():
    """Precision = sum(population x stratum precision) / population of judged strata."""
    items = judged("D1", "Song|lo", "A", ["Song", "Noise"]) + judged("D1", "Song|hi", "A", ["Song"] * 4)
    population = {("D1", "Song|lo"): 300, ("D1", "Song|hi"): 100, ("D1", "Song|empty"): 50}
    value, missing = precision(items, list(population), population)
    assert value == pytest.approx((300 * 0.5 + 100 * 1.0) / 400) and missing == 1


def test_bootstrap_seeded():
    """The site bootstrap gives the same interval with the same seed, around the estimate."""
    items = (judged("D1", "Song|x", "A", ["Song"] * 5) + judged("D1", "Song|x", "B", ["Noise", "Song"])
             + judged("D1", "Song|x", "C", ["Song", "Song", "Noise"]))
    population = {("D1", "Song|x"): 100}
    first = bootstrap(items, list(population), population, 300, np.random.default_rng(5))
    second = bootstrap(items, list(population), population, 300, np.random.default_rng(5))
    assert first == second and first[0] <= 0.8 <= first[1]
    assert all(math.isnan(v) for v in bootstrap([], list(population), population, 10, np.random.default_rng(5)))


def frozen_cfg():
    """Config with a Call floor of 0.9.

    Returns:
        dict: Minimal config for check_frozen.
    """
    return {"drive_detection": {"min_conf": 0.5, "min_event_conf": {"Call": 0.9}}}


def test_check_frozen_stops_on_change():
    """A frozen sample whose stratum populations changed stops the run."""
    frozen = [{"stratum": "Song|0.5-0.7", "population": "2"}]
    check_frozen(frozen_cfg(), "D1", {"Song|0.5-0.7": [{}, {}]}, frozen, BINS)
    with pytest.raises(SystemExit):
        check_frozen(frozen_cfg(), "D1", {"Song|0.5-0.7": [{}]}, frozen, BINS)


def test_check_frozen_ignores_strata_below_floor():
    """Call bins wholly under the 0.9 floor are expected to be empty now: not compared."""
    frozen = [{"stratum": "Call|0.5-0.7", "population": "40"}, {"stratum": "Call|0.7-0.9", "population": "12"}]
    check_frozen(frozen_cfg(), "D1", {}, frozen, BINS)


def test_audit_queue_names():
    """Gen 2 queues are audit_<drive>; later gens audit_gen<K>_<drive>."""
    assert audit_queue_name("audit", "D1", 2) == "audit_D1"
    assert audit_queue_name("presence", "D4", 3) == "presence_gen3_D4"
