# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the re-embedding audit driver (experiment E5).

No network and no model server: every model call goes to ``FakeEmbedder``, a
deterministic stand-in whose irreproducibility is set by the test.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from steganography import channels as ch

ROOT = Path(__file__).resolve().parents[2]
DIM = 64


def load_driver():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("eval_reembedding", ROOT / "scripts" / "eval_reembedding.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # the driver's dataclasses look their module up while they are defined
    spec.loader.exec_module(module)
    return module


driver = load_driver()


class FakeEmbedder:
    """Deterministic stand-in for a model server.

    A text's vector comes from a hash of the model name and the text and is
    rounded to float32, like a real model's output. The single endpoint
    returns it scaled by ``raw_norm``; the batch endpoint returns the
    float32-normalised vector. Irreproducibility is added on request:
    ``thread_noise[t]`` is the relative size of a fixed displacement of every
    vector when ``num_thread == t``, ``reload_noise`` the same after each
    unload, ``batch_noise`` for requests carrying more than one text.
    """

    def __init__(self, models=("fake-a:1",), dim=DIM, raw_norm=1.0, thread_noise=None, reload_noise=0.0, batch_noise=0.0,
                 context_chars=None, fail_endpoints=()):
        self._models = {m: {"digest": hashlib.sha256(m.encode()).hexdigest(), "details": {"family": "fake"}} for m in models}
        self.dim, self.raw_norm = dim, raw_norm
        self.thread_noise = thread_noise or {}
        self.reload_noise, self.batch_noise = reload_noise, batch_noise
        self.context_chars, self.fail_endpoints = context_chars, set(fail_endpoints)
        self.generation: dict[str, int] = {}
        self.calls: list[tuple] = []
        self.unloads: list[str] = []

    def describe(self):
        return {"backend": "fake", "host": "none", "server_version": "0.0-test", "single_endpoint": "single", "batch_endpoint": "batch"}

    def models(self):
        return dict(self._models)

    def _direction(self, *context) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256("\x00".join(map(str, context)).encode()).digest()[:8], "big")
        v = np.random.default_rng(seed).normal(size=self.dim)
        return v / np.linalg.norm(v)

    def _vector(self, model: str, text: str, num_thread, batched: bool) -> np.ndarray:
        v = self._direction(model, text)
        for size, tag in ((self.thread_noise.get(num_thread, 0.0), f"thread{num_thread}"),
                          (self.reload_noise if self.generation.get(model, 0) else 0.0, f"gen{self.generation.get(model, 0)}"),
                          (self.batch_noise if batched else 0.0, "batched")):
            if size:
                v = v + size * self._direction(model, text, tag)
        return v

    def embed(self, model, texts, *, endpoint="single", num_thread=None):
        if model not in self._models:
            raise driver.EmbedError(f"HTTP 404: model {model} not found")
        if endpoint in self.fail_endpoints:
            raise driver.EmbedError(f"HTTP 500: the {endpoint} endpoint is broken")
        self.calls.append((model, endpoint, num_thread, len(texts)))
        rows = []
        for text in texts:
            if self.context_chars is not None and len(text) > self.context_chars:
                raise driver.ContextLengthError("the input length exceeds the context length")
            v = self._vector(model, text, num_thread, batched=endpoint == "batch" and len(texts) > 1)
            if endpoint == "batch":
                rows.append((v / np.linalg.norm(v)).astype(np.float32).astype(np.float64))
            else:
                rows.append((self.raw_norm * v).astype(np.float32).astype(np.float64))
        return np.stack(rows)

    def unload(self, model):
        self.unloads.append(model)
        self.generation[model] = self.generation.get(model, 0) + 1
        return {"confirmed": True, "seconds": 0.0, "how": "fake unload"}


class RefusingEmbedder:
    """Any call is a test failure: used where the cache must answer everything."""

    def describe(self):
        return {"backend": "refusing"}

    def models(self):
        return {"fake-a:1": {"digest": hashlib.sha256(b"fake-a:1").hexdigest()}}

    def embed(self, *args, **kwargs):
        raise AssertionError("a model call was made although the cache holds every run")

    def unload(self, model):
        raise AssertionError("an unload was requested although the cache holds every run")


class NoCreditsEmbedder:
    """The hosted API as it answers an account without credits."""

    def __init__(self):
        self.calls = 0

    def describe(self):
        return {"backend": "hosted (fake)"}

    def models(self):
        return {}

    def embed(self, model, texts, *, endpoint="batch", num_thread=None):
        self.calls += 1
        raise driver.EmbedError('HTTP 429: {"error": {"code": "insufficient_quota"}}')

    def unload(self, model):
        return {"confirmed": False}


def write_corpus(tmp_path: Path, n: int = 24, name: str = "toy") -> Path:
    corpus_dir = tmp_path / "corpora"
    corpus_dir.mkdir(exist_ok=True)
    with (corpus_dir / f"chunks_{name}.jsonl").open("w", encoding="utf-8") as handle:
        for i in range(n):
            text = f"chunk number {i} " + "lorem ipsum " * (3 + i % 5)
            handle.write(json.dumps({"idx": i, "doc_id": f"doc{i // 4}", "text": text}) + "\n")
    return corpus_dir


def run_driver(tmp_path: Path, embedder, *extra: str, label: str = "t", hosted=None, corpus_dir: Path | None = None) -> tuple[dict, str]:
    corpus_dir = corpus_dir or write_corpus(tmp_path)
    argv = ["--label", label, "--out-root", str(tmp_path / "out"), "--corpus", "toy", "--corpus-dir", str(corpus_dir),
            "--models", "fake-a:1", "--batch-size", "4", *extra]
    assert driver.main(argv, embedder=embedder, hosted=hosted) == 0
    out_dir = sorted(p for p in (tmp_path / "out" / label).iterdir() if p.is_dir())[-1]
    return json.loads((out_dir / "summary.json").read_text()), (out_dir / "report.md").read_text()


# --- statistics ---------------------------------------------------------------------


def test_pair_statistics_counts_identical_rows_and_reports_the_largest_distance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(10, 8))
    b = a.copy()
    b[3] *= 1.0 + 1e-3
    b[7, 0] += 1e-6 * np.linalg.norm(a[7])
    stats = driver.pair_statistics(a, b)
    assert stats["n"] == 10 and stats["identical"] == 8 and stats["identical_fraction"] == 0.8
    assert stats["tau"] == stats["distance"]["max"] == pytest.approx(1e-3 / (1 + 1e-3), rel=1e-9)
    assert stats["distance"]["quantiles"]["0.5"] == 0.0
    # row 3 differs in all 8 coordinates, row 7 in one
    assert stats["differing_coordinates"] == pytest.approx((1.0 + 1 / 8) / 2)
    assert stats["identical_interval"][0] < 0.8 < stats["identical_interval"][1]


def test_bit_identical_is_about_bytes_not_values():
    a = np.array([[0.0, 1.0], [2.0, 3.0]])
    b = np.array([[-0.0, 1.0], [2.0, 3.0]])
    assert driver.bit_identical(a, b).tolist() == [False, True]
    assert driver.pair_statistics(a, b)["distance"]["max"] == 0.0


def test_l2_view_removes_a_pure_rescaling():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(5, 16))
    assert np.all(driver.relative_distance(20.0 * a, a) > 1.0)
    assert np.all(driver.relative_distance(20.0 * a, a, "l2") < 1e-12)
    with pytest.raises(ValueError):
        driver.relative_distance(a, a, "cosine")


def test_distinct_outputs_counts_byte_patterns_per_text():
    a = np.arange(12, dtype=np.float64).reshape(3, 4)
    b = a.copy()
    b[1, 2] += 1e-9
    c = a.copy()
    c[1, 0] -= 1e-9
    c[2, 3] += 1.0
    assert driver.distinct_outputs([a, a, b, c]).tolist() == [1, 3, 2]
    summary = driver.distinct_summary("g", ["x", "y", "z", "missing"], {"x": a, "y": b, "z": c})
    assert summary["runs"] == ["x", "y", "z"] and summary["histogram"] == {"1": 1, "2": 1, "3": 1}
    assert summary["max"] == 3 and summary["selection_bits_max"] == pytest.approx(np.log2(3))
    assert driver.distinct_summary("g", ["x"], {"x": a}) is None


def test_flagged_is_a_strict_comparison():
    assert driver.flagged(np.array([0.0, 1e-6, 2e-6]), 1e-6) == 1
    assert driver.flagged(np.array([0.0, 0.0]), 0.0) == 0


def test_select_texts_respects_the_limit_and_is_reproducible():
    assert driver.select_texts(68, 200, seed=0).tolist() == list(range(68))
    picked = driver.select_texts(1402, 200, seed=0)
    assert picked.size == 200 and np.all(np.diff(picked) > 0) and picked.max() < 1402
    assert np.array_equal(picked, driver.select_texts(1402, 200, seed=0))
    assert not np.array_equal(picked, driver.select_texts(1402, 200, seed=1))
    with pytest.raises(ValueError):
        driver.select_texts(1402, driver.MAX_TEXTS + 1, seed=0)


def test_resolve_model_and_file_name_follow_the_corpus_cache():
    available = {"nomic-embed-text:latest": {}, "all-minilm:l6-v2": {}}
    assert driver.resolve_model("nomic-embed-text", available) == "nomic-embed-text:latest"
    assert driver.resolve_model("all-minilm:l6-v2", available) == "all-minilm:l6-v2"
    assert driver.resolve_model("nomic-embed-text", None) == "nomic-embed-text:latest"
    assert driver.model_safe("mxbai-embed-large:335m") == "mxbai-embed-large_335m"


# --- plan and fetching -----------------------------------------------------------------


def test_plan_lists_every_condition_and_puts_thread_runs_last():
    specs, comparisons = driver.plan(driver.CONDITIONS, repeats=2, num_threads=(1, 2, 4), batch_size=16, workers=4)
    keys = [s.key for s in specs]
    assert keys == ["reference", "repeat1", "repeat2", "concurrent", "batch1", "batch16", "reload", "threads1", "threads2", "threads4"]
    by_key = {s.key: s for s in specs}
    assert by_key["reload"].unload_first and not by_key["repeat1"].unload_first
    assert by_key["batch16"].endpoint == "batch" and by_key["batch16"].batch_size == 16 and by_key["concurrent"].workers == 4
    assert [by_key[f"threads{t}"].num_thread for t in (1, 2, 4)] == [1, 2, 4]
    views = {c.key: c.view for c in comparisons}
    assert views["batch1"] == views["batch16"] == "l2" and views["repeat1"] == views["cached"] == "raw"
    # the batch-size comparison is between two batch runs and stays out of the audit
    assert [c.key for c in comparisons if not c.audit] == ["batch_size"]
    assert all(c.stored == "reference" for c in comparisons if c.audit)
    only, cmp_only = driver.plan(("repeat",), repeats=1, num_threads=(), batch_size=16, workers=4)
    assert [s.key for s in only] == ["reference", "repeat1"] and [c.key for c in cmp_only] == ["repeat1"]
    with pytest.raises(ValueError):
        driver.plan(("repeat", "gpu"), 1, (), 1, 1)


def test_collect_runs_calls_the_server_as_the_plan_says(tmp_path):
    fake = FakeEmbedder()
    texts = [f"text {i}" for i in range(6)]
    specs, _ = driver.plan(driver.CONDITIONS, repeats=1, num_threads=(1, 2), batch_size=4, workers=3)
    cache = driver.EmbeddingCache(tmp_path / "c.npz")
    runs, info, skipped = driver.collect_runs("fake-a:1", fake.models()["fake-a:1"]["digest"], fake, None, texts, "sha", specs, cache)
    assert not skipped and set(runs) == {s.key for s in specs}
    assert all(r.shape == (6, DIM) for r in runs.values())
    assert fake.unloads == ["fake-a:1"] and info["reload"]["unload"]["confirmed"]
    # single endpoint: one text per call; batch endpoint: 4 + 2 texts per call
    batch_sizes = [n for (_, endpoint, _, n) in fake.calls if endpoint == "batch"]
    assert batch_sizes == [1] * 6 + [4, 2]
    assert all(n == 1 for (_, endpoint, _, n) in fake.calls if endpoint == "single")
    assert {t for (_, _, t, _) in fake.calls} == {None, 1, 2}
    assert not any(meta["from_cache"] for meta in info.values())


def test_a_text_that_is_too_long_is_shortened_once_and_reused(tmp_path):
    fake = FakeEmbedder(context_chars=40)
    texts = ["short text", "x" * 100]
    specs, _ = driver.plan(("repeat", "batch"), repeats=1, num_threads=(), batch_size=2, workers=1)
    runs, info, skipped = driver.collect_runs("fake-a:1", None, fake, None, texts, "sha", specs, driver.EmbeddingCache(None))
    assert not skipped
    # 100 -> 80 -> 64 -> 51 -> 40 characters, the rule of embed_corpora.py
    assert info["reference"]["lengths"] == [10, 40]
    assert np.array_equal(runs["reference"], runs["repeat1"])


def test_a_failing_condition_is_skipped_with_its_reason_and_the_rest_runs(tmp_path):
    fake = FakeEmbedder(fail_endpoints={"batch"})
    summary, report = run_driver(tmp_path, fake, "--conditions", "repeat,batch", "--repeats", "1")
    model = summary["models"]["fake-a:1"]
    assert model["measured"] and [r["key"] for r in model["reproducibility"]] == ["repeat1"]
    assert "broken" in model["skipped_conditions"]["batch1"] and "broken" in model["skipped_conditions"]["batch4"]
    assert "Not run: `batch1`" in report


# --- end to end with the fake server ---------------------------------------------------


def test_a_reproducible_model_has_tolerance_zero_and_every_modified_vector_is_flagged(tmp_path):
    fake = FakeEmbedder()
    summary, report = run_driver(tmp_path, fake, "--conditions", "repeat,concurrent,reload,threads")
    model = summary["models"]["fake-a:1"]
    n = model["n_texts"]
    assert n == 24 and model["measured"] and model["native_precision"] == "f32"
    for row in model["reproducibility"]:
        assert row["identical"] == n and row["tau"] == 0.0, row["label"]
    assert model["distinct_outputs"][0]["max"] == 1 and model["distinct_outputs"][0]["selection_bits_max"] == 0.0
    audit = model["audit"]
    measured = [t for t in audit["tolerances"] if t["source"] == "measured"]
    assert len(measured) == 7  # 2 repeats, concurrent, reload, 3 thread counts
    for t in measured:
        assert all(count == 0 for count in audit["false_flags"][t["key"]].values())
        assert all(count == n for count in audit["detection"][t["key"]].values()), t["label"]
        assert all(item["point"] is None for item in audit["largest_payload"][t["key"]].values())
    assert "| repeated call (1) | 24 | 24/24 (1.000" in report


def test_thread_noise_sets_the_tolerance_and_small_payloads_pass_under_it(tmp_path):
    fake = FakeEmbedder(thread_noise={2: 3e-5})
    summary, _ = run_driver(tmp_path, fake, "--conditions", "repeat,threads", "--repeats", "1", "--num-threads", "1,2")
    model = summary["models"]["fake-a:1"]
    n = model["n_texts"]
    rows = {r["key"]: r for r in model["reproducibility"]}
    assert rows["repeat1"]["tau"] == 0.0 and rows["threads1"]["tau"] == 0.0
    assert rows["threads2"]["identical"] == 0 and rows["threads2"]["tau"] == pytest.approx(3e-5, rel=0.05)
    audit = model["audit"]
    # honest vectors recomputed with two threads are all flagged by a zero tolerance and by 1e-5, none by 1e-4
    assert audit["false_flags"]["repeat1"]["threads2"] == n
    assert audit["false_flags"]["grid:1e-05"]["threads2"] == n and audit["false_flags"]["grid:0.0001"]["threads2"] == 0
    assert audit["false_flags"]["threads2"]["threads2"] == 0
    detection = audit["detection"]["threads2"]
    points = {p["name"]: p for p in model["points"]}
    low4 = "low-bit k=4 at f32"
    assert points[low4]["displacement"]["max"] < 3e-6
    assert all(detection[name] == n for name, p in points.items() if p["displacement"]["min"] > 1e-3)
    # A displacement far below the tolerance is flagged for every vector when the model is reproducible, and no longer for
    # every vector when honest recomputation is itself 3e-5 away. (The stand-in's honest distances are all equal to the
    # tolerance, so the small extra displacement still tips some vectors over it.)
    assert audit["detection"]["repeat1"][low4] == n and detection[low4] < n
    # on the grid the recomputation is exact, so the count follows the displacement alone
    assert audit["detection"]["grid:1e-05"][low4] == 0 and audit["detection"]["grid:1e-06"][low4] == 0
    best = audit["largest_payload"]["grid:1e-05"]
    assert best["low_bit"]["point"] == low4 and best["low_bit"]["payload_bytes"] == DIM * 4 // 8
    assert audit["largest_payload"]["grid:0.0001"]["low_bit"]["payload_bytes"] == DIM * 8 // 8
    assert best["arc_givens"]["point"] is None and best["qim"]["point"] is None
    assert best["qim"]["smallest_displacement_max"] > 1e-3
    assert all(item["point"] is None for item in audit["largest_payload"]["grid:0"].values())
    # with two distinct honest outputs per text a sender selects one bit per record
    assert model["distinct_outputs"][0]["max"] == 2 and model["distinct_outputs"][0]["selection_bits_max"] == 1.0


def test_grid_detection_counts_follow_the_displacement(tmp_path):
    summary, _ = run_driver(tmp_path, FakeEmbedder(), "--conditions", "repeat", "--repeats", "1")
    model = summary["models"]["fake-a:1"]
    n = model["n_texts"]
    grid = {t["label"]: model["audit"]["detection"][t["key"]] for t in model["audit"]["tolerances"] if t["source"] == "grid"}
    assert list(grid) == [f"{g:g}" for g in driver.TAU_GRID]
    for p in model["points"]:
        counts = [grid[f"{g:g}"][p["name"]] for g in driver.TAU_GRID]
        assert counts == sorted(counts, reverse=True), p["name"]
        assert counts[0] == n, p["name"]  # tau = 0 flags every modified vector
        for g, count in zip(driver.TAU_GRID, counts, strict=True):
            if p["displacement"]["min"] > g:
                assert count == n
            if p["displacement"]["max"] <= g:
                assert count == 0
        assert p["bit_errors"] == 0, p["name"]


def test_batch_endpoint_is_compared_after_normalising_and_the_report_says_which_endpoint_normalises(tmp_path):
    fake = FakeEmbedder(raw_norm=20.0, batch_noise=2e-6)
    summary, report = run_driver(tmp_path, fake, "--conditions", "batch")
    model = summary["models"]["fake-a:1"]
    norms = model["endpoint_norms"]
    assert not norms["single"]["unit_norm"] and norms["single"]["mean"] == pytest.approx(20.0, rel=1e-6)
    assert norms["batch"]["unit_norm"]
    rows = {r["key"]: r for r in model["reproducibility"]}
    assert rows["batch1"]["view"] == "l2" and rows["batch1"]["tau"] < 1e-6  # only float32 rounding of the normalisation
    assert rows["batch4"]["tau"] == pytest.approx(2e-6, rel=0.2)
    assert rows["batch_size"]["view"] == "raw" and not rows["batch_size"]["audit"] and rows["batch_size"]["identical"] == 0
    assert 0 <= rows["batch1"]["identical_after_float32_normalisation"] <= model["n_texts"]
    assert "the batch endpoint normalises" in report
    # the audit compares in the same view: a 20-fold rescaling alone is not what gets flagged
    tolerances = {t["key"]: t for t in model["audit"]["tolerances"]}
    assert tolerances["batch1"]["tau"] < 1e-6 and "batch_size" not in tolerances
    assert model["distinct_outputs"][-1]["group"].startswith("batch endpoint")


def test_cached_embeddings_of_an_earlier_day_are_a_condition(tmp_path):
    corpus_dir = write_corpus(tmp_path)
    fake = FakeEmbedder()
    texts = [json.loads(line)["text"] for line in (corpus_dir / "chunks_toy.jsonl").open(encoding="utf-8")]
    earlier = fake.embed("fake-a:1", texts)
    earlier[5] = (earlier[5] * (1.0 + 1e-4)).astype(np.float32)
    np.save(corpus_dir / "emb_toy_fake-a_1.npy", earlier)
    (corpus_dir / "embed_manifest.json").write_text(json.dumps([{"corpus": "toy", "model": "fake-a:1", "n_chunks": 24}]))
    summary, report = run_driver(tmp_path, FakeEmbedder(), "--conditions", "repeat,cached", "--repeats", "1", corpus_dir=corpus_dir)
    model = summary["models"]["fake-a:1"]
    rows = {r["key"]: r for r in model["reproducibility"]}
    assert rows["cached"]["identical"] == 23 and rows["cached"]["tau"] == pytest.approx(1e-4, rel=0.01)
    assert model["cached_embeddings"]["used"] and model["cached_embeddings"]["manifest"]["n_chunks"] == 24
    assert model["audit"]["false_flags"]["repeat1"]["cached"] == 1
    assert "Vectors on disk" in report
    # without the file the condition is skipped with the reason, nothing else changes
    (corpus_dir / "emb_toy_fake-a_1.npy").unlink()
    summary, _ = run_driver(tmp_path, FakeEmbedder(), "--conditions", "repeat,cached", "--repeats", "1", corpus_dir=corpus_dir, label="t2")
    model = summary["models"]["fake-a:1"]
    assert "no vectors on disk" in model["skipped_conditions"]["cached"] and not model["cached_embeddings"]["used"]
    assert [r["key"] for r in model["reproducibility"]] == ["repeat1"]


def test_models_the_server_does_not_have_are_skipped_or_analysed_on_the_grid(tmp_path):
    corpus_dir = write_corpus(tmp_path)
    rng = np.random.default_rng(3)
    on_disk = rng.normal(size=(24, DIM)).astype(np.float32).astype(np.float64)
    np.save(corpus_dir / "emb_toy_absent-b_2.npy", on_disk)
    fake = FakeEmbedder()
    argv = ["--label", "m", "--out-root", str(tmp_path / "out"), "--corpus", "toy", "--corpus-dir", str(corpus_dir),
            "--models", "fake-a:1,absent-b:2,absent-c:3", "--conditions", "repeat,cached", "--repeats", "1"]
    assert driver.main(argv, embedder=fake) == 0
    out_dir = next(p for p in (tmp_path / "out" / "m").iterdir() if p.is_dir())
    summary = json.loads((out_dir / "summary.json").read_text())
    report = (out_dir / "report.md").read_text()
    assert summary["models"]["fake-a:1"]["measured"]
    grid_only = summary["models"]["absent-b:2"]
    assert not grid_only["measured"] and "does not have this model" in grid_only["not_measured_reason"]
    assert grid_only["reproducibility"] == [] and all(t["source"] == "grid" for t in grid_only["audit"]["tolerances"])
    assert "does not have this model" in summary["skipped_models"]["absent-c:3"]
    assert "Not measured here" in report and "Model `absent-c:3` skipped" in report
    assert not any(call[0].startswith("absent") for call in fake.calls)


def test_the_cache_reproduces_the_analysis_without_a_model_call(tmp_path):
    corpus_dir = write_corpus(tmp_path)
    cache_file = tmp_path / "cache.npz"
    fake = FakeEmbedder(thread_noise={1: 1e-6}, raw_norm=7.0)
    first, _ = run_driver(tmp_path, fake, "--cache", str(cache_file), corpus_dir=corpus_dir, label="first")
    assert cache_file.exists() and first["cache"]["stored"] == 10 and first["cache"]["hits"] == 0
    # second invocation: a server that fails the test on any call; then no server at all
    second, _ = run_driver(tmp_path, RefusingEmbedder(), "--cache", str(cache_file), corpus_dir=corpus_dir, label="second")
    third, report = run_driver(tmp_path, None, "--cache", str(cache_file), "--offline", corpus_dir=corpus_dir, label="third")
    for again in (second, third):
        assert again["cache"]["stored"] == 0 and again["cache"]["hits"] == 10
        a, b = first["models"]["fake-a:1"], again["models"]["fake-a:1"]
        assert a["reproducibility"] == b["reproducibility"]
        assert a["audit"] == b["audit"] and a["nonblind"] == b["nonblind"] and a["points"] == b["points"]
        assert all(run["from_cache"] for run in b["runs"].values())
    assert "none (`--offline`)" in report
    # offline with an empty cache: nothing is measured, and the reason is recorded
    empty, _ = run_driver(tmp_path, None, "--cache", str(tmp_path / "empty.npz"), "--offline", corpus_dir=corpus_dir, label="empty")
    assert empty["models"] == {} and "--offline" in empty["skipped_models"]["fake-a:1"]


def test_cache_file_round_trips_float32_and_float64_exactly(tmp_path):
    path = tmp_path / "c.npz"
    cache = driver.EmbeddingCache(path)
    rng = np.random.default_rng(5)
    narrow = rng.normal(size=(3, 8)).astype(np.float32).astype(np.float64)
    wide = rng.normal(size=(3, 8))
    cache.put("m|a|s", narrow, {"digest": "d1"})
    cache.put("m|b|s", wide, {"digest": "d2"})
    again = driver.EmbeddingCache(path)
    assert np.array_equal(again.get("m|a|s")[0], narrow) and np.array_equal(again.get("m|b|s")[0], wide)
    assert again.get("m|b|s")[1]["digest"] == "d2" and again.get("m|c|s") is None
    with np.load(path) as data:
        assert {data[k].dtype for k in data.files if k != "meta"} == {np.dtype(np.float32), np.dtype(np.float64)}


def test_a_cached_run_of_another_model_build_is_fetched_again(tmp_path):
    cache = driver.EmbeddingCache(tmp_path / "c.npz")
    texts = ["a", "b", "c"]
    specs, _ = driver.plan((), repeats=0, num_threads=(), batch_size=1, workers=1)
    fake = FakeEmbedder()
    driver.collect_runs("fake-a:1", "old-digest", fake, None, texts, "sha", specs, cache)
    calls = len(fake.calls)
    _, info, _ = driver.collect_runs("fake-a:1", "old-digest", fake, None, texts, "sha", specs, cache)
    assert len(fake.calls) == calls and info["reference"]["from_cache"]
    _, info, _ = driver.collect_runs("fake-a:1", "new-digest", fake, None, texts, "sha", specs, cache)
    assert len(fake.calls) == calls + 3 and not info["reference"]["from_cache"] and info["reference"]["digest"] == "new-digest"


def test_a_cached_run_made_with_other_settings_is_not_reused(tmp_path):
    cache = driver.EmbeddingCache(tmp_path / "c.npz")
    texts = ["a", "b", "c", "d"]
    fake = FakeEmbedder()
    three, _ = driver.plan(("concurrent",), repeats=0, num_threads=(), batch_size=1, workers=3)
    five, _ = driver.plan(("concurrent",), repeats=0, num_threads=(), batch_size=1, workers=5)
    driver.collect_runs("fake-a:1", None, fake, None, texts, "sha", three, cache)
    calls = len(fake.calls)
    _, info, _ = driver.collect_runs("fake-a:1", None, fake, None, texts, "sha", five, cache)
    # the reference run is reused, the run with 3 requests at a time is not passed off as one with 5
    assert info["reference"]["from_cache"] and not info["concurrent"]["from_cache"] and info["concurrent"]["run"]["workers"] == 5
    assert len(fake.calls) == calls + 4
    _, info, skipped = driver.collect_runs("fake-a:1", None, None, "offline", texts, "sha", three, cache)
    assert "concurrent" not in info and skipped["concurrent"] == "offline"


# --- the non-blind channel ----------------------------------------------------------------


def test_nonblind_bit_errors_grow_with_the_receivers_cover_error():
    rng = np.random.default_rng(7)
    covers = rng.normal(size=(12, 128))
    covers = (covers / np.linalg.norm(covers, axis=1, keepdims=True)).astype(np.float32).astype(np.float64)
    ids = list(range(12))
    points = driver.encode_points(covers, ids, seed=0)
    assert {p["family"] for p in points} == set(driver.FAMILIES)
    result = driver.nonblind(covers, points, ids, [], driver.TAU_GRID, seed=0)
    assert [s["label"] for s in result["sources"]] == [f"{g:g}" for g in driver.TAU_GRID]
    small = "arc eps=0.005 b=10 store=f32 naive"
    row = result["cells"][small]
    rates = [row[f"grid:{g:g}"]["bit_errors"] / row[f"grid:{g:g}"]["bits"] for g in driver.TAU_GRID]
    assert rates[0] == 0.0 and row["grid:0"]["vectors_without_error"] == 12
    assert rates[-1] > 0.3 and rates[-1] > rates[3] >= rates[1]
    assert result["points"][small]["cell_half_width"] == pytest.approx(0.005 / 1024)
    # the full-circle encoder has cells 600 times wider and still decodes at a cover error of 1e-4
    wide = next(name for name in result["cells"] if name.startswith("arc eps=pi") and name.endswith("100%"))
    assert result["cells"][wide]["grid:0.0001"]["bit_errors"] == 0
    assert result["error_free"]["grid:0"]["payload_bytes"] == max(p["payload_bytes"] for p in points if not p["blind"])
    # only the rotation channel is non-blind
    assert all(name.startswith("arc") for name in result["cells"])


def test_nonblind_decoding_with_another_runs_vector_uses_that_vector(tmp_path):
    fake = FakeEmbedder(thread_noise={4: 1e-4})
    summary, report = run_driver(tmp_path, fake, "--conditions", "repeat,threads", "--repeats", "1", "--num-threads", "4")
    nb = summary["models"]["fake-a:1"]["nonblind"]
    sources = {s["key"]: s for s in nb["sources"]}
    assert sources["repeat1"]["error_max"] == 0.0 and sources["threads4"]["error_max"] == pytest.approx(1e-4, rel=0.05)
    small = "arc eps=0.005 b=10 store=f32 naive"
    assert nb["cells"][small]["repeat1"]["bit_errors"] == 0
    assert nb["cells"][small]["threads4"]["bit_errors"] > 0.05 * nb["cells"][small]["threads4"]["bits"]
    assert nb["error_free"]["repeat1"] is not None
    assert "The non-blind channel" in report


def test_largest_unflagged_picks_the_largest_payload_with_no_flag():
    points = [
        {"name": "low a", "family": "low_bit", "payload_bytes": 32, "displacement": {"max": 1e-7}},
        {"name": "low b", "family": "low_bit", "payload_bytes": 64, "displacement": {"max": 1e-6}},
        {"name": "low c", "family": "low_bit", "payload_bytes": 96, "displacement": {"max": 1e-4}},
        {"name": "qim a", "family": "qim", "payload_bytes": 8, "displacement": {"max": 5e-3}},
    ]
    out = driver.largest_unflagged(points, {"low a": 0, "low b": 0, "low c": 3, "qim a": 12})
    assert out["low_bit"]["point"] == "low b" and out["low_bit"]["payload_bytes"] == 64 and out["low_bit"]["n_unflagged"] == 2
    assert out["qim"]["point"] is None and out["qim"]["smallest_displacement_max"] == 5e-3 and out["qim"]["n_points"] == 1
    assert out["arc_givens"]["n_points"] == 0 and out["arc_givens"]["point"] is None


def test_encode_points_use_the_frozen_configuration_and_decode():
    rng = np.random.default_rng(11)
    covers = rng.normal(size=(6, DIM)).astype(np.float32).astype(np.float64)
    points = driver.encode_points(covers, list(range(6)), seed=0)
    names = [p["name"] for p in points]
    assert names == [name for name, *_ in driver.ed.channel_points(DIM, "f32", ch.low_variance_coordinates(covers, 8), None)]
    assert not any("protect" in name for name in names)
    for p in points:
        assert p["bit_errors"] == 0 and p["bits_tested"] == 6 * p["payload_bits"], p["name"]
        assert p["stego"].shape == covers.shape and p["displacement"]["max"] > 0.0


# --- hosted API, normalisation, report -------------------------------------------------------


def test_hosted_section_is_skipped_cleanly_when_the_api_refuses(tmp_path):
    hosted = NoCreditsEmbedder()
    summary, report = run_driver(tmp_path, FakeEmbedder(), "--conditions", "repeat", "--repeats", "1", "--openai", hosted=hosted)
    assert hosted.calls == 1
    assert summary["hosted"]["status"] == "skipped" and "insufficient_quota" in summary["hosted"]["reason"]
    assert driver.OPENAI_MODEL not in summary["models"] and summary["models"]["fake-a:1"]["measured"]
    assert "**skipped**" in report and "insufficient_quota" in report


def test_hosted_section_without_a_key_makes_no_request(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def no_network(*args, **kwargs):
        raise AssertionError("a network request was attempted")

    monkeypatch.setattr(driver.urllib.request, "urlopen", no_network)
    summary, _ = run_driver(tmp_path, FakeEmbedder(), "--conditions", "repeat", "--repeats", "1", "--openai")
    assert summary["hosted"] == {"status": "skipped", "model": driver.OPENAI_MODEL,
                                 "reason": "model call failed: OPENAI_API_KEY is not set"}


def test_hosted_section_is_measured_when_the_api_answers(tmp_path):
    hosted = FakeEmbedder(models=(driver.OPENAI_MODEL,))
    summary, report = run_driver(tmp_path, FakeEmbedder(), "--conditions", "repeat", "--repeats", "1", "--openai",
                                 "--openai-texts", "5", "--openai-committed", str(tmp_path / "absent.npy"), hosted=hosted)
    assert summary["hosted"] == {"status": "measured", "model": driver.OPENAI_MODEL, "n_texts": 5, "repeats": 3}
    model = summary["models"][driver.OPENAI_MODEL]
    assert model["n_texts"] == 5 and [r["key"] for r in model["reproducibility"]] == ["repeat1", "repeat2"]
    assert list(model["endpoint_norms"]) == ["hosted"] and model["distinct_outputs"][0]["group"].startswith("hosted API")
    assert [call[3] for call in hosted.calls] == [5, 5, 5]  # one request per call, all texts in it
    assert "hosted API" in report


def test_not_requested_hosted_section_is_stated(tmp_path):
    summary, report = run_driver(tmp_path, FakeEmbedder(), "--conditions", "repeat", "--repeats", "1")
    assert summary["hosted"] == {"status": "not requested"}
    assert "Not requested (`--openai`)" in report


def test_normalised_store_is_compared_without_a_second_normalisation(tmp_path):
    fake = FakeEmbedder(raw_norm=20.0)
    summary, _ = run_driver(tmp_path, fake, "--conditions", "repeat,batch", "--repeats", "1", "--normalize", "l2",
                            "--store-precision", "f32")
    model = summary["models"]["fake-a:1"]
    assert summary["normalize"] == "l2" and summary["store_precision"] == "f32" and model["native_precision"] == "f32"
    assert all(r["view"] == "raw" for r in model["reproducibility"])
    assert {r["key"]: r["tau"] for r in model["reproducibility"]}["repeat1"] == 0.0
    with pytest.raises(SystemExit):
        driver.main(["--label", "x", "--out-root", str(tmp_path / "out"), "--corpus", "toy", "--corpus-dir", str(tmp_path / "corpora"),
                     "--store-precision", "f32"], embedder=fake)


def test_too_many_texts_and_unknown_conditions_are_refused(tmp_path):
    corpus_dir = write_corpus(tmp_path)
    base = ["--label", "x", "--out-root", str(tmp_path / "out"), "--corpus", "toy", "--corpus-dir", str(corpus_dir)]
    with pytest.raises(SystemExit):
        driver.main([*base, "--n-texts", str(driver.MAX_TEXTS + 1)], embedder=FakeEmbedder())
    with pytest.raises(SystemExit):
        driver.main([*base, "--conditions", "repeat,warp"], embedder=FakeEmbedder())


def test_grid_embeddings_option_analyses_vectors_of_a_model_that_is_not_served(tmp_path):
    rng = np.random.default_rng(13)
    vectors = rng.normal(size=(24, 48))
    vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float16).astype(np.float64)
    path = tmp_path / "committed.npy"
    np.save(path, vectors)
    summary, report = run_driver(tmp_path, FakeEmbedder(), "--conditions", "repeat", "--repeats", "1",
                                 "--grid-embeddings", f"hosted-model={path}", "--grid-embeddings", "ghost=/nonexistent.npy")
    model = summary["models"]["hosted-model"]
    assert not model["measured"] and model["native_precision"] == "f16" and model["dim"] == 48
    assert all(t["source"] == "grid" for t in model["audit"]["tolerances"])
    assert any(p["name"].startswith("low-bit k=1 at f16") for p in model["points"])
    assert "ghost" in summary["skipped_models"]
    assert "## Model `hosted-model`" in report


def test_summary_and_report_carry_provenance_and_keep_to_the_wording_rules(tmp_path):
    fake = FakeEmbedder(thread_noise={2: 1e-5})
    summary, report = run_driver(tmp_path, fake)
    assert summary["experiment"] == "E5" and summary["protocol_version"] == driver.cfg.PROTOCOL_VERSION
    assert summary["config"]["QIM_POINTS"] == [list(p) for p in driver.cfg.QIM_POINTS]
    assert set(summary["git"]) == {"commit", "dirty"} and summary["server"]["server_version"] == "0.0-test"
    assert summary["settings"]["TAU_GRID"] == list(driver.TAU_GRID) and summary["settings"]["MAX_TEXTS"] == 200
    assert summary["corpus"]["n_texts"] == 24 and summary["corpus"]["indices"] == list(range(24))
    assert [r["key"] for r in summary["plan"]["runs"]][0] == "reference"
    model = summary["models"]["fake-a:1"]
    assert model["digest"] == fake.models()["fake-a:1"]["digest"]
    assert set(model["runs"]) == {s["key"] for s in summary["plan"]["runs"]}
    assert all({"fetched_at", "seconds", "server_version", "from_cache"} <= set(run) for run in model["runs"].values())
    lowered = report.lower()
    assert "undetectable" not in lowered and "capacity" not in lowered
    assert "statement about this machine" in report
    assert "## Overview: measured tolerance per model and condition" in report
    # every rate in the audit tables is a count out of n
    assert "/24 |" in report
    # strict JSON: no NaN or Infinity literals
    out_dir = sorted(p for p in (tmp_path / "out" / "t").iterdir() if p.is_dir())[-1]
    json.loads((out_dir / "summary.json").read_text(), parse_constant=lambda name: pytest.fail(f"non-finite literal {name}"))


def test_ollama_embedder_reads_replies_exactly_and_maps_errors(monkeypatch):
    client = driver.OllamaEmbedder("127.0.0.1:1", retries=0)
    assert client.host == "http://127.0.0.1:1"
    sent = []
    replies = {
        "/api/embeddings": {"embedding": [0.10000000149011612, -0.5]},
        "/api/embed": {"embeddings": [[0.1, -0.5], [0.3, 0.25]]},
        "/api/ps": {"models": []},
    }

    def fake_request(path, payload=None, timeout=None):
        sent.append((path, payload))
        return replies[path]

    monkeypatch.setattr(client, "_request", fake_request)
    single = client.embed("m", ["a"], endpoint="single", num_thread=2)
    assert sent[-1] == ("/api/embeddings", {"model": "m", "prompt": "a", "options": {"num_thread": 2}})
    batch = client.embed("m", ["a", "b"], endpoint="batch")
    assert sent[-1] == ("/api/embed", {"model": "m", "input": ["a", "b"], "truncate": False})
    # the batch endpoint's short decimals are float32 values: 0.1 is read as float32(0.1), the single endpoint's digits as they are
    assert batch[0, 0] == float(np.float32(0.1)) == single[0, 0] and ch.native_precision(batch) == "f32"
    unload = client.unload("m")
    assert unload["confirmed"] and ("/api/embeddings", {"model": "m", "prompt": "", "keep_alive": 0}) in sent
    replies["/api/embed"] = {"embeddings": [[0.1, -0.5]]}
    with pytest.raises(driver.EmbedError):
        client.embed("m", ["a", "b"], endpoint="batch")
    replies["/api/embeddings"] = {"embedding": []}
    with pytest.raises(driver.EmbedError):
        client.embed("m", ["a"])
    with pytest.raises(ValueError):
        client.embed("m", ["a"], endpoint="stream")


class _Reply:
    """What ``urlopen`` returns, as far as the driver uses it."""

    def __init__(self, body: dict):
        self._body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def _http_error(code: int, body: str):
    import io
    import urllib.error

    return urllib.error.HTTPError("http://test", code, "error", {}, io.BytesIO(body.encode()))


def test_ollama_request_maps_http_errors_and_retries_transport_errors(monkeypatch):
    client = driver.OllamaEmbedder("http://127.0.0.1:1", retries=2, pause=0.0)
    outcomes: list = []

    class Opener:
        calls = 0

        def open(self, request, timeout=None):
            Opener.calls += 1
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setattr(client, "_opener", Opener())
    outcomes[:] = [_http_error(500, '{"error":"the input length exceeds the context length"}')]
    with pytest.raises(driver.ContextLengthError):
        client._request("/api/embeddings", {"model": "m", "prompt": "x"})
    outcomes[:] = [_http_error(404, '{"error":"model not found"}')]
    with pytest.raises(driver.EmbedError, match="HTTP 404"):
        client._request("/api/embeddings", {"model": "m", "prompt": "x"})
    assert Opener.calls == 2  # neither is retried
    outcomes[:] = [OSError("connection refused"), _http_error(503, "busy"), _Reply({"embedding": [1.0]})]
    assert client._request("/api/embeddings", {"model": "m", "prompt": "x"}) == {"embedding": [1.0]}
    outcomes[:] = [OSError("connection refused")] * 3
    with pytest.raises(driver.EmbedError, match="after 3 attempts"):
        client._request("/api/version")


def test_hosted_embedder_decodes_base64_float32_and_turns_api_errors_into_skips(monkeypatch):
    import base64

    rows = np.array([[0.25, -0.5, 0.1], [1.0, 2.0, 3.0]], dtype="<f4")
    sent = {}

    def answer(request, timeout=None):
        sent["body"] = json.loads(request.data)
        sent["auth"] = request.get_header("Authorization")
        # the service may return the items in any order; `index` says which text each belongs to
        return _Reply({"data": [{"index": 1, "embedding": base64.b64encode(rows[1].tobytes()).decode()},
                                {"index": 0, "embedding": base64.b64encode(rows[0].tobytes()).decode()}]})

    monkeypatch.setattr(driver.urllib.request, "urlopen", answer)
    client = driver.HostedEmbedder("test-key", base_url="http://hosted.test/v1/")
    out = client.embed("some-model", ["a", "b"])
    assert np.array_equal(out, rows.astype(np.float64)) and out.dtype == np.float64
    assert sent["body"] == {"model": "some-model", "input": ["a", "b"], "encoding_format": "base64"} and sent["auth"] == "Bearer test-key"

    def refuse(request, timeout=None):
        raise _http_error(429, '{"error": {"code": "insufficient_quota"}}')

    monkeypatch.setattr(driver.urllib.request, "urlopen", refuse)
    with pytest.raises(driver.EmbedError, match="HTTP 429"):
        client.embed("some-model", ["a"])
    monkeypatch.setattr(driver.urllib.request, "urlopen", lambda request, timeout=None: _Reply({"unexpected": True}))
    with pytest.raises(driver.EmbedError):
        client.embed("some-model", ["a"])


def test_paths_inside_the_repository_are_written_relative_to_it(tmp_path):
    assert driver.shown(ROOT / "results" / "reembedding" / "x" / "cache.npz") == "results/reembedding/x/cache.npz"
    assert driver.shown(tmp_path / "elsewhere.npy") == str(tmp_path / "elsewhere.npy")


def test_driver_source_keeps_to_the_wording_rules():
    text = (ROOT / "scripts" / "eval_reembedding.py").read_text(encoding="utf-8").lower()
    assert "undetectable" not in text
