"""check_commit.py in a throwaway git repository: names, coordinates and private paths are refused."""
import subprocess

import pytest
from conftest import CODE_DIR, run_script, write_csv

SCRIPT = "src/tools/check_commit.py"


def git(repo, *args, check=True):
    """Run git in the throwaway repository.

    Args:
        repo (Path): Repository.
        *args (str): git arguments.
        check (bool): Raise on failure.

    Returns:
        subprocess.CompletedProcess: Result, output captured.
    """
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=check)


@pytest.fixture
def repo(tmp_path):
    """A git repository with a config and a local reviewer table (one committed file).

    Args:
        tmp_path (Path): Temporary folder.

    Returns:
        Path: Repository root.
    """
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Dvd-Luc")
    git(tmp_path, "config", "user.email", "test@example.org")
    (tmp_path / "code" / "config").mkdir(parents=True)
    (tmp_path / "code" / "config" / "project.yaml").write_text("review_packs: {dir: packs}\n", encoding="utf-8")
    write_csv(tmp_path / "code" / "packs" / "reviewers.csv", ["code", "name"],
              [["R01", "Chloé Dupont"], ["R02", "Bob"], ["R03", "Luc"]])
    (tmp_path / ".gitignore").write_text("code/packs/reviewers.csv\n", encoding="utf-8")
    git(tmp_path, "add", ".gitignore", "code/config/project.yaml")
    git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def stage(repo, path, text):
    """Write and stage a file.

    Args:
        repo (Path): Repository.
        path (str): Path in the repository.
        text (str | bytes): Content.
    """
    full = repo / path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    git(repo, "add", "-f", path)


def check_staged(repo):
    """Run the staged check.

    Args:
        repo (Path): Repository.

    Returns:
        subprocess.CompletedProcess: Result.
    """
    return run_script(SCRIPT, "--repo", repo, check=False)


def test_clean_change_is_silent(repo):
    """A harmless change passes with no output at all."""
    stage(repo, "code/notes.md", "Song kept from 0.7 (R01 + R02 agreed).\n")
    done = check_staged(repo)
    assert done.returncode == 0 and done.stdout == "" and done.stderr == ""


@pytest.mark.parametrize("text, code", [("judged by CHLOE dupont\n", "R01"), ("Dupont, Chloé\n", "R01"),
                                        ("pack B01: bob\n", "R02")])
def test_reviewer_names_refused_by_code(repo, text, code):
    """Any spelling or order of a reviewer's name is refused, reported by code, never by name."""
    stage(repo, "code/notes.md", text)
    done = check_staged(repo)
    assert done.returncode == 1 and f"reviewer name ({code})" in done.stdout
    assert "chlo" not in done.stdout.lower() and "bob" not in done.stdout.lower()


def test_partial_words_and_own_name_pass(repo):
    """Names inside longer words ('Bobby') and the committer's own name ('Luc' in Dvd-Luc) pass."""
    stage(repo, "README.md", "git clone https://github.com/Dvd-Luc/x.git; ask Bobby\n")
    assert check_staged(repo).returncode == 0


def test_coordinates_refused_except_public(repo):
    """Coordinate columns are refused, except in the public Xeno-canto metadata."""
    stage(repo, "code/data/sites_out.csv", "site,x93,y93\nA,1,2\n")
    assert "coordinate columns" in check_staged(repo).stdout
    git(repo, "reset", "-q")
    stage(repo, "code/data/xc_gallinago_gallinago/metadata.csv", "file-name,lat,lon\nx.mp3,1,2\n")
    assert check_staged(repo).returncode == 0


@pytest.mark.parametrize("path", ["code/data/clip.wav", "code/results/x.png", "code/data/geo/mics.gpkg",
                                  "CLAUDE.md", ".claude/session-log.md", "code/packs/reviewers.csv",
                                  "code/packs/received/verdicts_A01.csv",
                                  "code/results/report/progress_full.pdf",
                                  "code/data/survey/atlas/judged/index.csv", "code/results/survey/atlas/map.html"])
def test_private_paths_refused(repo, path):
    """Audio, images, positions, Claude files, the reviewer table, exports and report pages are refused."""
    stage(repo, path, b"x")
    assert check_staged(repo).returncode == 1


def test_public_outline_allowed(repo):
    """The département outlines may be committed (with their GeoJSON coordinates)."""
    stage(repo, "code/data/geo/departements.geojson", '{"coordinates": [[1, 2]]}')
    assert check_staged(repo).returncode == 0


def test_installed_hook_blocks_commit(repo):
    """After --install, git commit itself refuses a bad change and accepts a clean one."""
    run_script(SCRIPT, "--repo", repo, "--install")
    stage(repo, "code/notes.md", "answers from Bob\n")
    assert git(repo, "commit", "-q", "-m", "bad", check=False).returncode != 0
    stage(repo, "code/notes.md", "answers from R02\n")
    assert git(repo, "commit", "-q", "-m", "good", check=False).returncode == 0


def test_script_is_in_this_repo():
    """The hook installed in the real repository calls this script."""
    assert (CODE_DIR / SCRIPT).exists()
