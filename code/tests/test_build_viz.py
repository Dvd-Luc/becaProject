"""build_viz.py: site names, départements, page thresholds, evening reconstruction."""
import pytest
from build_viz import dept_of, evening_starts, in_ring, short_name, start_thresholds


def test_short_name_and_dept():
    """Site names give 'commune · recorder' labels and their département code."""
    assert short_name("2026_Beca_SMMICRO_041_25_Sainte_Colombe") == "Sainte Colombe · 041"
    assert short_name("BECA_SMMINI01_15_Coltines") == "Coltines · MINI01"
    assert short_name("Coualle_Basse") == "Coualle Basse"
    assert dept_of("2026_Beca_SMMICRO_049_25_Houtaud") == "25" and dept_of("Coualle_Basse") == ""


def test_in_ring():
    """Ray casting: inside the unit square, outside beyond it."""
    square = [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert in_ring(0.5, 0.5, square) and not in_ring(1.5, 0.5, square)


def test_start_thresholds():
    """viz.thresholds overrides the survey floors; unknown classes or values stop the build."""
    floors = {"Drumming": 0.5, "Song": 0.7, "Call": 0.9}
    assert start_thresholds({"thresholds": {"Drumming": 0.7}}, floors, [0.5, 0.7, 0.9]) == {
        "Drumming": 0.7, "Song": 0.7, "Call": 0.9}
    with pytest.raises(SystemExit):
        start_thresholds({"thresholds": {"Drumming": 0.6}}, floors, [0.5, 0.7, 0.9])
    with pytest.raises(SystemExit):
        start_thresholds({"thresholds": {"Rail": 0.7}}, floors, [0.5, 0.7, 0.9])


def files_table(entries):
    """files/<drive>_files.csv rows.

    Args:
        entries (list[tuple[str, str, float]]): (file_id, start "YYYY-mm-dd HH:MM:SS", duration s).

    Returns:
        dict[str, dict]: file_id -> row.
    """
    return {file_id: {"site": "S", "start": start, "duration_s": str(duration)} for file_id, start, duration in entries}


def test_evenings_two_files_and_tests_left_out():
    """Two files make an evening starting at the first; morning and short files are set-up tests."""
    files = files_table([("a1", "2026-04-01 20:00:00", 3600), ("a2", "2026-04-01 21:00:00", 3600),
                         ("t1", "2026-04-01 10:00:00", 3600), ("t2", "2026-04-02 20:00:00", 600)])
    first, kept, counts = evening_starts(files, set(files))
    assert str(first[("S", "2026-04-01")]) == "2026-04-01 20:00:00" and set(kept) == {"a1", "a2"}
    assert counts["files left out: before noon"] == 1 and counts["files left out: shorter than 30 min"] == 1


def test_single_file_evening_placed_by_neighbours():
    """A lone file is file 1 near the neighbours' start, file 2 about an hour later, else left out."""
    files = files_table([("n1", "2026-04-01 20:00:00", 3600), ("n2", "2026-04-01 21:00:00", 3600),
                         ("f1", "2026-04-02 20:05:00", 3600),        # ~ neighbours' start: file 1
                         ("f2", "2026-04-03 21:02:00", 3600),        # ~ +60 min: file 2
                         ("off", "2026-04-04 23:30:00", 3600)])      # off schedule
    first, kept, counts = evening_starts(files, set(files))
    assert str(first[("S", "2026-04-02")]) == "2026-04-02 20:05:00"
    assert str(first[("S", "2026-04-03")]) == "2026-04-03 20:02:00"
    assert "off" not in kept and counts["evenings left out: 1 file off schedule"] == 1
