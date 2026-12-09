"""sound_atlas.py with a fake embedder: test sets excluded, resume, search, train-only queues, clusters, wiring,
acoustic measures, map media (train / XC only, small), queue clips, map data."""
import json
from argparse import Namespace
from datetime import datetime

import numpy as np
import pytest
import sound_atlas
import soundfile as sf
import yaml
from conftest import CODE_DIR, make_sandbox_cfg, make_wav, read_csv, run_script, write_csv
from sound_atlas import (
    INDEX_HEADER,
    ClusterListener,
    cluster_names,
    embed_into,
    false_positive_clusters,
    judged_windows,
    listen_plan,
    load_scope,
    read_names,
    run_clusters,
    run_search,
    save_store,
)

QUEUE = ["item_id", "kind", "clip_id", "site", "split", "period", "clip_path", "start_s", "end_s",
         "predicted", "max_conf", "stratum", "drive", "rel_path", "offset_s", "snippet_s"]
JUDGE = ["item_id", "clip_id", "start_s", "end_s", "kind", "predicted", "max_conf", "verdict", "time"]
BASES = {"rail": 0, "horse": 1, "snipe": 2}


class FakeEmbedder:
    """Embeddings from the file name: rail_*, horse_*, snipe_* point to three directions."""

    settings = {"model": "fake", "version": 1}

    def __call__(self, windows):
        """Vectors for (path, start) windows.

        Args:
            windows (list[tuple[str, float]]): Windows.

        Returns:
            numpy.ndarray: (n, 1024).
        """
        out = np.zeros((len(windows), 1024), dtype=np.float32)
        for k, (path, start) in enumerate(windows):
            kind = next((name for name in BASES if name in str(path).rsplit("/", 1)[-1]), "snipe")
            out[k, BASES[kind]] = 1.0
            out[k, 10 + int(start) % 50] = 0.05            # a little spread
        return out


def queue_row(item_id, audio, split, predicted="Drumming", kind="audit"):
    """An audit queue row (snippet 0-23 s, event 10-13 s, file offset 100 s).

    Args:
        item_id (str): Item id.
        audio (Path): Snippet.
        split (str): train / heldout.
        predicted (str): Predicted class.
        kind (str): Queue kind.

    Returns:
        dict: Queue row.
    """
    return {"item_id": item_id, "kind": kind, "clip_id": f"f_{item_id}", "site": f"site_{split}", "split": split,
            "period": "", "clip_path": str(audio), "start_s": "10.0", "end_s": "13.0", "predicted": predicted,
            "max_conf": "0.8", "stratum": "", "drive": "D9", "rel_path": "", "offset_s": "100.0", "snippet_s": "23"}


@pytest.fixture
def atlas_sandbox(tmp_path, monkeypatch):
    """A gen 2 audit queue (rails, horses, one heldout, one test-set item) and one XC clip.

    Args:
        tmp_path (Path): Temporary folder.
        monkeypatch (pytest.MonkeyPatch): To work in tmp_path (results/ are relative).

    Returns:
        tuple[dict, Path]: (config, config path).
    """
    cfg, cfg_path = make_sandbox_cfg(tmp_path)
    review_dir = tmp_path / "review"
    cfg["review"]["dir"], cfg["atlas"]["dir"] = str(review_dir), str(tmp_path / "atlas")
    cfg["generations"]["audits"] = {2: str(tmp_path / "raw2")}
    cfg["survey"]["drives"] = {"D9": "/nowhere"}
    cfg["xc"]["clips_dir"] = str(tmp_path / "clips")
    cfg["viz"]["d3"] = str(CODE_DIR / cfg["viz"]["d3"])
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    rows = []
    for k in range(10):
        rows.append(queue_row(f"r{k}", make_wav(tmp_path / "snips" / f"rail_{k}.wav", 23), "train", "Song"))
        rows.append(queue_row(f"h{k}", make_wav(tmp_path / "snips" / f"horse_{k}.wav", 23), "train", "Drumming"))
    rows.append(queue_row("hx", make_wav(tmp_path / "snips" / "rail_heldout.wav", 23), "heldout", "Song"))
    rows.append(queue_row("tst", make_wav(tmp_path / "snips" / "rail_test.wav", 23), "heldout", "Song"))
    write_csv(review_dir / "audit_D9_queue.csv", QUEUE, rows)
    write_csv(review_dir / "audit_D9_judgments.csv", JUDGE,
              [{**{key: row[key] for key in JUDGE if key in row}, "verdict": "Noise", "time": "2026-11-20T10:00:00"}
               for row in rows])
    write_csv(review_dir / "audit_testset.csv", ["item_id"], [["tst"]])
    make_wav(tmp_path / "clips" / "Drumming" / "snipe_xc.wav", 3)
    monkeypatch.chdir(tmp_path)
    return cfg, cfg_path


def args(**values):
    """A search Namespace with defaults.

    Args:
        **values: Overrides.

    Returns:
        argparse.Namespace: Arguments.
    """
    base = {"query": None, "scope": "all", "n": 50, "name": "t", "queue": False, "force": False}
    return Namespace(**{**base, **values})


def test_test_sets_excluded_and_windows_placed(atlas_sandbox):
    """The frozen test-set item never enters the atlas; windows are read at file time - snippet offset."""
    cfg, _ = atlas_sandbox
    rows = judged_windows(cfg)
    ids = {row["item_id"] for row in rows}
    assert "tst" not in ids and {"r0", "h0", "hx"} <= ids and any(row["source"] == "xc" for row in rows)
    r0 = next(row for row in rows if row["item_id"] == "r0")
    assert (r0["start_s"], r0["read_s"], r0["event_start_s"]) == ("111.0", "11.000", "110.0")


def test_embed_resumes_and_checks_settings(atlas_sandbox, tmp_path):
    """A second run embeds nothing; other embedder settings stop the run unless forced."""
    cfg, _ = atlas_sandbox
    folder, wanted = tmp_path / "atlas" / "judged", judged_windows(cfg)
    assert embed_into(folder, wanted, FakeEmbedder(), FakeEmbedder.settings) == (0, len(wanted), 0)
    assert embed_into(folder, wanted, FakeEmbedder(), FakeEmbedder.settings) == (len(wanted), 0, 0)
    with pytest.raises(SystemExit):
        embed_into(folder, wanted, FakeEmbedder(), {"model": "other"})
    assert embed_into(folder, wanted, FakeEmbedder(), {"model": "other"}, force=True) == (0, len(wanted), 0)


def test_embed_refreshes_corrected_verdicts(atlas_sandbox, tmp_path):
    """A verdict corrected after embedding reaches the atlas on the next embed run, with no re-embedding."""
    cfg, _ = atlas_sandbox
    folder = tmp_path / "atlas" / "judged"
    embed_into(folder, judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    before = np.load(folder / "embeddings.npy")
    judgments = read_csv(tmp_path / "review" / "audit_D9_judgments.csv")
    write_csv(tmp_path / "review" / "audit_D9_judgments.csv", JUDGE,
              judgments + [{**next(row for row in judgments if row["item_id"] == "r0"), "verdict": "Call",
                            "time": "2026-12-07T12:00:00"}])
    wanted = judged_windows(cfg)
    n_r0 = sum(row["item_id"] == "r0" for row in wanted)
    assert embed_into(folder, wanted, None, FakeEmbedder.settings) == (len(wanted), 0, n_r0)   # embedder unused
    rows, _ = load_scope(cfg, "judged")
    assert {row["label"] for row in rows if row["item_id"] == "r0"} == {"Call"}
    assert np.array_equal(np.load(folder / "embeddings.npy"), before)


def test_search_finds_similar_items(atlas_sandbox, tmp_path):
    """A rail seed ranks the other rails first; the seed itself is left out."""
    cfg, _ = atlas_sandbox
    embed_into(tmp_path / "atlas" / "judged", judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    run_search(cfg, args(query="r0", name="rails"), FakeEmbedder)
    result = read_csv(tmp_path / "results" / "survey" / "atlas" / "search_rails.csv")
    assert (result[0]["rank"], result[0]["item_id"]) == ("0", "r0")          # the seed is rank 0
    top = [row["item_id"] for row in result[1:11]]
    assert "r0" not in top and all(item.startswith("r") or item == "hx" for item in top)


def test_figure_explains_a_search(atlas_sandbox, tmp_path):
    """figure --search writes one image (map, similarity, spectrograms) for a seeded search."""
    from sound_atlas import run_figure
    cfg, _ = atlas_sandbox
    embed_into(tmp_path / "atlas" / "judged", judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    run_search(cfg, args(query="r0", name="rails", scope="judged"), FakeEmbedder)
    run_figure(cfg, Namespace(search="rails", scope="judged"))
    assert (tmp_path / "results" / "survey" / "atlas" / "search_rails.png").stat().st_size > 10_000


def detections_store(cfg, tmp_path):
    """A detections store of one drive: rail-like events at a train and a heldout site.

    Args:
        cfg (dict): Config.
        tmp_path (Path): Temporary folder.
    """
    rows, vectors = [], []
    for k, split in enumerate(["train", "train", "heldout"]):
        clip = make_wav(tmp_path / "atlas" / "detections" / "D9" / "clips" / f"rail_ev{k}.wav", 9)
        rows.append({**dict.fromkeys(INDEX_HEADER, ""), "window_id": f"det:ev{k}:600", "scope": "detections",
                     "source": "event", "item_id": f"ev{k}", "site": f"s_{split}", "split": split, "predicted": "Song",
                     "max_conf": "0.7", "gen": "2", "audio_path": str(clip), "read_s": "600", "start_s": "600",
                     "clip_path": str(clip), "clip_start_s": "597.000", "file_id": f"file{k}",
                     "event_start_s": "600.0", "event_end_s": "603.0"})
        vectors.append(FakeEmbedder()([(str(clip), 0)])[0])
    save_store(tmp_path / "atlas" / "detections" / "D9", rows, np.stack(vectors), FakeEmbedder.settings)


def test_queue_train_sites_only(atlas_sandbox, tmp_path):
    """--queue keeps train-site detections only, with the span relative to the event clip."""
    cfg, _ = atlas_sandbox
    embed_into(tmp_path / "atlas" / "judged", judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    detections_store(cfg, tmp_path)
    run_search(cfg, args(query="r0", name="rails", scope="detections", queue=True), FakeEmbedder)
    queue = read_csv(tmp_path / "review" / "atlas_rails_queue.csv")
    assert [row["clip_id"] for row in queue] == ["file0", "file1"]
    assert {(row["kind"], row["start_s"], row["end_s"], row["offset_s"]) for row in queue} == {
        ("atlas", "3.0", "6.0", "597.000")}


@pytest.mark.parametrize("values", [{"scope": "judged", "queue": True},                     # judged: verdicts known
                                    {"query": "hx", "scope": "detections", "queue": True}])  # heldout seed
def test_queue_refused(atlas_sandbox, tmp_path, values):
    """No queue from the judged scope, and never from a heldout seed."""
    cfg, _ = atlas_sandbox
    embed_into(tmp_path / "atlas" / "judged", judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    detections_store(cfg, tmp_path)
    with pytest.raises(SystemExit):
        run_search(cfg, args(**{"query": "r0", "name": "x", **values}), FakeEmbedder)


def test_clusters_separate_confusers(atlas_sandbox, tmp_path):
    """Judged false positives of two kinds (rails, horses) form two clusters."""
    cfg, _ = atlas_sandbox
    embed_into(tmp_path / "atlas" / "judged", judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    rows, embeddings = load_scope(cfg, "judged")
    items, labels, reps = false_positive_clusters(rows, embeddings, ["Drumming", "Song", "Call"], 1, min_size=5)
    by_kind = {}
    for item, label in zip(items, labels, strict=True):
        by_kind.setdefault("rail" if "rail" in item["audio_path"] else "horse", set()).add(label)
    assert len(set(labels) - {-1}) == 2 and by_kind["rail"].isdisjoint(by_kind["horse"]) and reps


def test_listen_names_train_items_only(atlas_sandbox, tmp_path):
    """listen never shows a heldout item; a typed name is saved for every item shown and reaches clusters.csv."""
    cfg, _ = atlas_sandbox
    embed_into(tmp_path / "atlas" / "judged", judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    run_clusters(cfg, Namespace(min_size=5))
    out_dir = tmp_path / "results" / "survey" / "atlas"
    reps = [row for row in read_csv(out_dir / "cluster_items.csv") if row["representative"] == "1"]
    assert reps and all(row["split"] == "train" for row in reps)
    plan = listen_plan(cfg, 1)
    assert all(item["split"] == "train" for entry in plan for item in entry["items"])
    assert sum(entry["n_heldout"] for entry in plan) == 1                       # hx, a heldout rail
    names_path = out_dir / "cluster_names.csv"
    gui = ClusterListener(cfg, plan, {}, names_path)
    kind = "rail" if "rail" in plan[0]["items"][0]["audio_path"] else "horse"
    for key in ["m", "enter", *kind, "enter"]:                                 # 5 more items, then the name
        gui._on_key(Namespace(key=key))
    saved = read_csv(names_path)
    assert len(saved) == 10 and {row["name"] for row in saved} == {kind}
    assert all(kind in next(item["audio_path"] for item in plan[0]["items"] if item["item_id"] == row["item_id"])
               for row in saved)
    assert gui.index == 1                                                       # moved to the next cluster
    gui.plt.close(gui.fig)
    run_clusters(cfg, Namespace(min_size=5))
    named = {row["name"] for row in read_csv(out_dir / "clusters.csv")}
    assert named == {kind, ""}


def test_cluster_names_follow_items(tmp_path):
    """The last name of an item wins, and a renumbered cluster keeps the name of its items."""
    path = tmp_path / "cluster_names.csv"
    write_csv(path, ["item_id", "cluster", "name", "named_at"],
              [["a", "4", "dog", "t1"], ["a", "4", "horse", "t2"], ["b", "4", "horse", "t2"], ["c", "1", "wind", "t2"]])
    names = read_names(path)
    assert names == {"a": "horse", "b": "horse", "c": "wind"}
    assert cluster_names({"a": 0, "b": 0, "c": 7, "d": 7, "e": -1}, names) == {0: "horse", 7: "wind"}
    assert cluster_names({"a": 2, "c": 2}, names) == {2: "horse / wind"}         # a tie shows both


def test_review_and_generation_read_atlas_queue(atlas_sandbox, tmp_path):
    """review.py lists an atlas queue; make_generation.py trains on its train-site verdicts."""
    cfg, cfg_path = atlas_sandbox
    embed_into(tmp_path / "atlas" / "judged", judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    detections_store(cfg, tmp_path)
    run_search(cfg, args(query="r0", name="rails", scope="detections", queue=True), FakeEmbedder)
    listed = run_script("src/survey/review.py", "--queue", "atlas", "--name", "rails", "--list", "--config", cfg_path)
    assert "atlas_rails" in listed.stdout
    queue = read_csv(tmp_path / "review" / "atlas_rails_queue.csv")
    write_csv(tmp_path / "review" / "atlas_rails_judgments.csv", JUDGE,
              [{**{key: row[key] for key in JUDGE if key in row}, "verdict": "Noise", "time": "2026-12-05T10:00:00"}
               for row in queue])
    clip = make_wav(tmp_path / "survey_clips" / "c1.wav", 20)
    train = [{**queue_row("t1", clip, "train", kind="event"), "offset_s": "", "clip_id": "c1"}]
    write_csv(tmp_path / "review" / "train_queue.csv", QUEUE, train)
    write_csv(tmp_path / "review" / "train_judgments.csv", JUDGE,
              [{**{key: train[0][key] for key in JUDGE if key in train[0]}, "verdict": "Song", "time": "2026-11-20"}])
    xc_dir = tmp_path / "xc_clips"
    make_wav(xc_dir / "Song" / "a.wav", 3)
    write_csv(xc_dir / "metadata.csv", ["recording"], [["XC1.mp3"]])
    out = run_script("src/survey/make_generation.py", "--gen", "3", "--dry-run", "--config", cfg_path,
                     "--base-clips", xc_dir).stdout
    assert "atlas_rails (2)" in out


@pytest.mark.slow
def test_real_birdnet_embeddings(tmp_path):
    """BirdNET's base model gives one 1,024-number embedding per 3 s window."""
    from sound_atlas import BirdnetEmbedder
    wav = make_wav(tmp_path / "tone.wav", 6, rate=48000, freq=2000)
    vectors = BirdnetEmbedder(2)([(str(wav), 0.0), (str(wav), 3.0)])
    assert vectors.shape == (2, 1024) and np.isfinite(vectors).all()


def test_review_item_rejudges_train_items_only(tmp_path):
    """review.py --item finds the item's queue; the test queue and heldout items are refused."""
    from review import find_item
    review_dir = tmp_path / "review"
    write_csv(review_dir / "audit_D2_queue.csv", QUEUE,
              [queue_row("a1", tmp_path / "a1.wav", "train", "Call"), queue_row("a2", tmp_path / "a2.wav", "heldout")])
    write_csv(review_dir / "test_queue.csv", QUEUE, [{**queue_row("t1", tmp_path / "t1.wav", "heldout"), "kind": "test"}])
    queue, row = find_item(review_dir, "a1")
    assert queue == "audit_D2" and row["predicted"] == "Call"
    for item_id in ("a2", "t1", "nowhere"):
        with pytest.raises(SystemExit):
            find_item(review_dir, item_id)


def unit_vectors(n, seed=0):
    """n random unit vectors in 1,024 dimensions, in three groups.

    Args:
        n (int): Number of vectors.
        seed (int): Seed.

    Returns:
        numpy.ndarray: (n, 1024).
    """
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((3, 1024)) * 3
    vectors = centres[np.arange(n) % 3] + rng.standard_normal((n, 1024))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.mark.parametrize("method", ["pca", "tsne", pytest.param("umap", marks=pytest.mark.slow)])
def test_projection_shapes_and_seed(method):
    """Each method gives (n, dims) coordinates, the same twice with the same seed; PCA also gives its variance.

    UMAP is in the slow tier: numba compiles it on first use (~30 s).
    """
    if method == "umap":
        pytest.importorskip("umap")
    vectors = unit_vectors(60)
    for dims in (2, 3):
        settings = sound_atlas.layout_settings(method, dims, 7, len(vectors), {})
        coords, variance = sound_atlas.projection(vectors, settings)
        assert coords.shape == (60, dims)
        assert (len(variance) == dims and 0 < sum(variance) < 1) if method == "pca" else variance == []
    assert np.allclose(coords, sound_atlas.projection(vectors, settings)[0])           # 3D, again: same seed


def test_neighbours_kept_bounds():
    """A layout equal to the data keeps every neighbourhood; a random layout keeps about k / n."""
    vectors = unit_vectors(300)
    assert sound_atlas.neighbours_kept(vectors, vectors) == 1.0
    assert sound_atlas.neighbours_kept(vectors, np.random.default_rng(1).standard_normal((300, 2))) < 0.15


def test_layout_cache(tmp_path, monkeypatch):
    """A layout is computed once for the same items, and again when an item is added."""
    cfg = {"atlas": {"dir": str(tmp_path / "atlas"), "seed": 3, "map": {}}}
    vectors = unit_vectors(60)
    items = [{"item_id": f"i{k}"} for k in range(60)]
    calls = []
    real = sound_atlas.projection
    monkeypatch.setattr(sound_atlas, "projection", lambda v, s: calls.append(len(v)) or real(v, s))
    first = sound_atlas.cached_layout(cfg, "judged", items, vectors, "pca", 2)
    second = sound_atlas.cached_layout(cfg, "judged", items, vectors, "pca", 2)
    assert calls == [60] and not first[3] and second[3] and np.allclose(first[0], second[0])
    assert np.abs(first[0]).max() == pytest.approx(1.0)
    more = np.vstack([vectors, unit_vectors(1, seed=5)])
    sound_atlas.cached_layout(cfg, "judged", items + [{"item_id": "new"}], more, "pca", 2)
    assert calls == [60, 61]


# ---------------------------------------------------------------- measures, time, neighbours, axis meanings
def tone(freq, seconds=3.0, rate=48000, am_hz=None, noise=0.01, seed=0):
    """A tone (optionally amplitude-modulated) in a little noise.

    Args:
        freq (float | None): Tone frequency in Hz (None: noise only, at amplitude 0.3).
        seconds (float): Length.
        rate (int): Sample rate.
        am_hz (float | None): Amplitude modulation rate.
        noise (float): Noise standard deviation.
        seed (int): Noise seed.

    Returns:
        numpy.ndarray: Samples.
    """
    t = np.arange(int(seconds * rate)) / rate
    rng = np.random.default_rng(seed)
    if freq is None:
        return 0.3 * rng.standard_normal(len(t))
    signal = 0.3 * np.sin(2 * np.pi * freq * t)
    if am_hz:
        signal *= 0.5 * (1 + np.sin(2 * np.pi * am_hz * t))
    return signal + noise * rng.standard_normal(len(t))


def test_window_measures_on_synthetic_sounds():
    """A 2 kHz tone peaks at 2 kHz and is tonal; white noise is flat and wide; a 10 Hz tremolo pulses at 10 Hz."""
    measure = sound_atlas.window_measures
    pure, white, pulsed = measure(tone(2000), 48000), measure(tone(None), 48000), measure(tone(3000, am_hz=10), 48000)
    assert abs(float(pure["peak_hz"]) - 2000) <= 30 and float(pure["entropy"]) < 0.3
    assert float(white["entropy"]) > 0.9 and float(white["bandwidth_hz"]) > 8000
    assert abs(float(pulsed["pulse_hz"]) - 10) <= 0.5
    assert float(pulsed["contrast_db"]) > float(pure["contrast_db"]) + 10          # a tremolo stands out more
    assert set(measure(np.zeros(144000), 48000).values()) == {""}                  # silence (padding): no value


def test_measure_into_resumes_and_reuses_embedding_reads(tmp_path):
    """Windows measured while embedding are not read again; a second run measures nothing; new settings re-measure."""
    rows = [{"window_id": f"w{k}", "audio_path": f"a{k}.wav", "read_s": "3.0"} for k in range(3)]
    calls = []
    reader = lambda path, start: calls.append(path) or tone(1000)                       # noqa: E731
    known = {("a0.wav", 3.0): sound_atlas.window_measures(tone(4000), 48000)}
    assert sound_atlas.measure_into(tmp_path, rows, reader, known) == (0, 3)
    assert calls == ["a1.wav", "a2.wav"]
    assert abs(float(sound_atlas.read_measures(tmp_path)["w0"]["peak_hz"]) - 4000) <= 30
    assert sound_atlas.measure_into(tmp_path, rows, reader) == (3, 0) and len(calls) == 2
    (tmp_path / "measures.json").write_text(json.dumps({"version": 0}), encoding="utf-8")
    assert sound_atlas.measure_into(tmp_path, rows, reader) == (0, 3)


def test_item_time_from_ids():
    """Survey clips add their offset (last number of the id), audit files do not; XC uses the recordist's date."""
    clip = {"source": "event", "file_id": "2026_Beca_SMMICRO_068_25_Site_20260519_200800_323", "event_start_s": "162.0"}
    audit = {"source": "audit", "file_id": "BECA_SMMICRO_017_63_Site_MIC017_20260405_192000", "event_start_s": "96.0"}
    xc = {"source": "xc", "audio_path": "outputs/clips/Song/rec_0000.00s.wav"}
    assert sound_atlas.item_time(clip, {}) == (datetime(2026, 5, 19, 20, 16, 5), True)       # 20:08:00 + 323 + 162 s
    assert sound_atlas.item_time(audit, {}) == (datetime(2026, 4, 5, 19, 21, 36), True)
    assert sound_atlas.item_time(xc, {"rec_0000.00s.wav": ("2025-06-03", "21:03")}) == (datetime(2025, 6, 3, 21, 3), True)
    assert sound_atlas.item_time(xc, {"rec_0000.00s.wav": ("2025-06-03", "?")}) == (datetime(2025, 6, 3), False)
    assert sound_atlas.item_time({**audit, "file_id": "no_time"}, {}) == (None, False)
    codes = sound_atlas.time_codes([datetime(1996, 5, 1), datetime(1900, 1, 1, 0, 2), None, datetime(1850, 1, 1)])
    assert codes[1:] == [2, 0xFFFFFFFF, 0xFFFFFFFF] and 0 < codes[0] < 0xFFFFFFFF      # old XC recordings fit


def test_nearest_items_and_disagreement():
    """Neighbours come from the item's own group, never the item itself; a mislabelled item disagrees with them all."""
    vectors = unit_vectors(90)
    index, similarity = sound_atlas.nearest_items(vectors, 10, chunk=16)
    assert index.shape == (90, 10) and not (index == np.arange(90)[:, None]).any()
    assert (index % 3 == (np.arange(90) % 3)[:, None]).all() and (np.diff(similarity, axis=1) <= 1e-6).all()
    labels = [["Song", "Noise", "Drumming"][k % 3] for k in range(90)]
    labels[0], labels[1] = "Noise", "Unsure"                                      # item 0 mislabelled, 1 unsure
    share = sound_atlas.neighbour_disagreement(labels, index)
    assert share[0] == 1.0 and np.isnan(share[1]) and np.nanmax(np.delete(share, 0)) <= 0.1
    judged_index, _ = sound_atlas.nearest_items(vectors[:5], 3, others=vectors)   # another set: the item itself first
    assert (judged_index[:, 0] == np.arange(5)).all()


def test_axis_meanings_find_a_planted_variable():
    """The variable an axis was built from comes first for that axis, with its sign."""
    rng = np.random.default_rng(2)
    pitch, other = rng.uniform(500, 4000, 200), rng.standard_normal(200)
    coords = np.column_stack([-pitch / 4000 + 0.05 * rng.standard_normal(200), rng.standard_normal(200)])
    meanings = sound_atlas.axis_meanings(coords, {"peak_hz": pitch, "entropy": other, "hour": np.full(200, np.nan)})
    assert meanings[0][0][0] == "peak_hz" and meanings[0][0][1] < -0.9 and meanings[0][0][2] == 200
    assert all(name != "hour" for axis in meanings for name, _, _ in axis)       # unknown everywhere: left out


# ---------------------------------------------------------------- map media, detections, queue clips, page data
def test_media_train_and_xc_only_and_small(atlas_sandbox, tmp_path):
    """Every train-site / XC item gets a ~16 kbps MP3 and a small PNG; heldout items none; a second run writes nothing."""
    cfg, _ = atlas_sandbox
    embed_into(tmp_path / "atlas" / "judged", judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    items, _ = sound_atlas.item_table(*load_scope(cfg, "judged"))
    counts = sound_atlas.build_media(cfg, "judged", items)
    assert counts["written"] == 21 and counts["missing"] == 0                     # 20 train + 1 XC, not hx
    mp3, png = sound_atlas.media_paths(cfg, "judged", "r0")
    assert 7000 < mp3.stat().st_size < 13000 and png.stat().st_size < 6000          # 5 s at 16 kbps ~ 10 KB
    assert sf.info(str(mp3)).duration == pytest.approx(5.0, abs=0.2)
    assert not sound_atlas.media_paths(cfg, "judged", "hx")[0].exists()
    assert sound_atlas.build_media(cfg, "judged", items)["written"] == 0
    cfg["atlas"]["media"] = {**cfg["atlas"].get("media", {}), "mp3_kbps": 32}       # other settings: all rewritten
    assert sound_atlas.build_media(cfg, "judged", items)["written"] == 21
    assert mp3.stat().st_size > 15000


def drive_sandbox(cfg, tmp_path):
    """A plugged-in drive D9 with three rail-like events (two train sites, one heldout) in drive_detection.dir.

    Args:
        cfg (dict): Config (drive_detection.dir is moved into tmp_path).
        tmp_path (Path): Temporary folder.

    Returns:
        Path: The drive root.
    """
    root, out_dir = tmp_path / "drive", tmp_path / "drive_detection"
    cfg["drive_detection"]["dir"] = str(out_dir)
    files, events = [], []
    for k, split in enumerate(["train", "train", "heldout"]):
        file_id = f"S{k}_MIC00{k}_20260405_19{k}000"
        make_wav(root / f"S{k}" / f"rail_{k}.wav", 30, rate=48000, freq=2000)
        files.append({"file_id": file_id, "rel_path": f"S{k}/rail_{k}.wav"})
        events.append({"file_id": file_id, "site": f"S{k}", "split": split, "drive": "D9", "start": "", "label": "Song",
                       "start_s": "9.0", "end_s": "12.0", "event_time": "", "n_windows": "1", "max_conf": "0.7",
                       "mean_conf": "0.7"})
    write_csv(out_dir / "files" / "D9_files.csv", ["file_id", "rel_path"], files)
    write_csv(out_dir / "events.csv", list(events[0]), events)
    return root


def test_detections_embed_writes_media_not_event_clips(atlas_sandbox, tmp_path):
    """embed --source detections measures every window and writes map media for train-site events only, no event clip;
    a queue's event clips are cut later, from the plugged-in drive, and only once."""
    cfg, _ = atlas_sandbox
    root = drive_sandbox(cfg, tmp_path)
    reader = lambda path, start: sf.read(path, start=int(start * 48000), frames=144000)[0]   # noqa: E731
    run_args = Namespace(source="detections", drive="D9", root=str(root), limit=None, force=False, dry_run=False)
    sound_atlas.run_embed(cfg, run_args, FakeEmbedder, reader)
    store = tmp_path / "atlas" / "detections" / "D9"
    assert len(sound_atlas.read_measures(store)) == 3 and not (store / "clips").exists()
    events = [row["item_id"] for row in read_csv(store / "index.csv")]
    has_media = [sound_atlas.media_paths(cfg, "detections", event)[0].exists() for event in events]
    assert has_media == [True, True, False]                                       # the heldout event: none
    embed_into(tmp_path / "atlas" / "judged", judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    run_search(cfg, args(query="r0", name="rails", scope="detections", queue=True), FakeEmbedder)
    assert sound_atlas.queue_clips(cfg, "rails", None, None, dry_run=True) == (0, {"D9": 2})
    assert sound_atlas.queue_clips(cfg, "rails", "D9", root) == (2, {})
    queue = read_csv(tmp_path / "review" / "atlas_rails_queue.csv")
    assert all(sf.info(row["clip_path"]).duration == pytest.approx(9.0, abs=0.3) for row in queue)   # event +- 3 s
    assert sound_atlas.queue_clips(cfg, "rails", "D9", root) == (0, {})


def test_map_page_data(atlas_sandbox, tmp_path):
    """map writes one small page (no audio inside), the item table with measures and layouts, and media flags."""
    cfg, _ = atlas_sandbox
    cfg["atlas"]["map"] = {"methods": ["pca"], "dims": [2, 3], "default": "pca-2"}
    folder = tmp_path / "atlas" / "judged"
    embed_into(folder, judged_windows(cfg), FakeEmbedder(), FakeEmbedder.settings)
    sound_atlas.measure_into(folder, judged_windows(cfg), lambda path, start: tone(1000 + 100 * len(str(path))))
    sound_atlas.run_map(cfg, Namespace(scope="all", search=None, force=False, dry_run=False))
    page = (tmp_path / "atlas" / "map.html").read_text(encoding="utf-8")
    assert "data:audio" not in page and len(page) < 600_000
    data = json.loads(page.split("const DATA = ", 1)[1].split(";\n(function", 1)[0])
    judged = data["scopes"]["judged"]
    assert list(data["scopes"]) == ["judged"] and judged["n"] == 22 and judged["k"] == 10
    assert "axes" in judged["layout_info"]["pca-3"] and set(judged["numbers"]) >= {"peak_hz", "disagree", "hour"}
    table = {row["item_id"]: row for row in read_csv(tmp_path / "atlas" / "items_judged.csv")}
    assert table["r0"]["peak_hz"] and table["r0"]["pca3d_z"] and table["hx"]["split"] == "heldout"
    ids = sound_atlas.pack_ids([{"item_id": "audit_S1_x", "site": "S1"}, {"item_id": "xc:Song/a.wav", "site": ""}])
    assert ids["prefixes"] == ["audit_"] and ids["rest"] == ["_x", "xc:Song/a.wav"]
