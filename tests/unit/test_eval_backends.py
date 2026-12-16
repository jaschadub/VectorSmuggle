# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the engine round-trip driver (experiment E7, ``scripts/eval_backends.py``).

No container and no network: the comparison functions are tested on arrays,
the collection loop against in-memory stand-ins for an engine that apply a
known transform, and the command line end to end on FAISS.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from analysis import eval_config as cfg
from steganography import channels as ch
from vector_backends import engines as eg

ROOT = Path(__file__).resolve().parents[2]
DIM = 48


def load_driver():
    spec = importlib.util.spec_from_file_location("eval_backends", ROOT / "scripts" / "eval_backends.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # the dataclasses of the driver look their module up by name
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def driver():
    return load_driver()


def model_output(n: int, dim: int = DIM, seed: int = 0) -> np.ndarray:
    """Float32 vectors with norms far from 1, like raw model output."""
    return (np.random.default_rng(seed).normal(size=(n, dim)) * 2.5).astype(np.float32).astype(np.float64)


def unit32(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32).astype(np.float64)


def decimal_transport(x: np.ndarray) -> np.ndarray:
    """What a client returns that parses the shortest decimal text of each float32 into a float64."""
    flat = np.asarray(x, dtype=np.float32).reshape(-1)
    return np.array([float(repr(float(np.format_float_positional(v, unique=True)))) for v in flat]).reshape(np.shape(x))


def namespace(driver: Any, **overrides: Any) -> argparse.Namespace:
    values = {"encoders": driver.ENCODERS, "families": driver.FAMILIES, "point_precisions": driver.POINT_PRECISIONS, "seed": 0}
    return argparse.Namespace(**{**values, **overrides})


# --- inputs and operating points -----------------------------------------------------


def test_select_rows_is_deterministic_sorted_and_inside_the_pool(driver):
    rows, pool = driver.select_rows(1000, 50, 200, seed=3)
    again, _ = driver.select_rows(1000, 50, 200, seed=3)
    np.testing.assert_array_equal(rows, again)
    assert rows.size == 50 and np.all(np.diff(rows) > 0) and set(rows) <= set(pool)
    assert 200 <= pool.size <= 250 and np.all(np.diff(pool) > 0)
    other, _ = driver.select_rows(1000, 50, 200, seed=4)
    assert not np.array_equal(rows, other)
    few, pool_few = driver.select_rows(20, 50, 200, seed=0)
    np.testing.assert_array_equal(few, np.arange(20))
    np.testing.assert_array_equal(pool_few, np.arange(20))
    with pytest.raises(ValueError):
        driver.select_rows(10, 0, 5, seed=0)


def test_input_vectors_raw_is_untouched_and_unit_is_float32_of_unit_norm(driver):
    x = model_output(30)
    raw, cast = driver.input_vectors(x, "raw")
    np.testing.assert_array_equal(raw, x)
    assert cast is False
    wide = x + 1e-12
    narrowed, cast = driver.input_vectors(wide, "raw")
    assert cast is True and ch.native_precision(narrowed) == "f32" and np.abs(narrowed - wide).max() < 1e-6
    unit, cast = driver.input_vectors(x, "unit")
    assert cast is False and ch.native_precision(unit) in ("f16", "f32")
    np.testing.assert_allclose(np.linalg.norm(unit, axis=1), 1.0, atol=2e-7)
    with pytest.raises(ValueError):
        driver.input_vectors(x, "normalised")


def test_build_points_carries_the_detection_rows_and_adds_other_storage_types_once(driver):
    skip = (1, 5, 9)
    points = driver.build_points(64, "f32", skip, None, ("native", "f32", "f16"), driver.ENCODERS, driver.FAMILIES)
    names = [name for name, *_ in points]
    assert len(names) == len(set(names))
    native = [name for name, info, _, _ in points if info["native_points"]]
    assert native == [name for name, *_ in driver.detection.channel_points(64, "f32", skip, None)]
    extra = {name: (info, channel, store) for name, info, channel, store in points if not info["native_points"]}
    assert extra and all(info["points_of"] == "f16" for info, _, _ in extra.values())
    assert all(store == "f16" for name, (_, _, store) in extra.items()), extra.keys()
    assert {f"low-bit k={k} at f16" for k in cfg.LOW_BIT_K["f16"]} <= set(extra)
    # the float16 list repeats one float32 channel under another name; it is run once
    settings = [(repr(channel), store) for _, _, channel, store in points]
    assert len(settings) == len(set(settings))
    assert sum(isinstance(c, ch.LowBitChannel) and c.precision == "f32" and c.k == cfg.LOW_BIT_OFF_GRID_K for _, _, c, _ in points) == 1

    half = driver.build_points(64, "f16", skip, None, ("native", "f32", "f16"), driver.ENCODERS, driver.FAMILIES)
    assert [n for n, info, _, _ in half if info["native_points"]] == [n for n, *_ in driver.detection.channel_points(64, "f16", skip, None)]
    assert any(isinstance(c, ch.QIMChannel) and c.precision == "f32" for _, info, c, _ in half if not info["native_points"])

    only = driver.build_points(64, "f32", skip, None, ("native",), ("naive",), ("qim",))
    assert only and all(info["family"] == "qim" and info["encoder"] == "naive" and info["native_points"] for _, info, _, _ in only)
    assert len(only) == len(cfg.QIM_POINTS)


def test_build_variant_groups_ids_payloads_and_reference_errors(driver):
    pool = model_output(120)
    variant = driver.build_variant("raw", pool[:6], pool, namespace(driver))
    assert variant.precision == "f32" and variant.groups[0].name == "clean"
    assert variant.facts["protected_directions"] == cfg.SKIP_COORDS + cfg.PROTECT_DIRECTIONS
    n = 6
    assert variant.written.dtype == np.float32 and variant.written.shape == (len(variant.groups) * n, DIM)
    assert len(set(variant.ids)) == variant.written.shape[0] == len(variant.metadata)
    np.testing.assert_array_equal(variant.written[:n].astype(np.float64), pool[:6])
    for g in variant.groups[1:]:
        assert g.stop - g.start == n and len(g.ids) == n
        assert g.payload.shape == (n, g.info["payload_bits"]) and g.info["reference"]["bits"] == g.payload.size
        stored = variant.written[g.start:g.stop].astype(np.float64)
        assert ch.native_precision(stored) in ("f16", g.info["storage"])
        # distinct payload per vector, and the group decodes from what is written as the reference says
        assert len({row.tobytes() for row in g.payload}) == n or g.info["payload_bits"] < 16
        assert driver.decode_group(g, stored, variant.covers) == g.info["reference"]
    blind = [g for g in variant.groups[1:] if g.info["blind"] and g.info["encoder"] != "protect"]
    assert blind and all(g.info["reference"]["errors"] == 0 for g in blind)

    small = model_output(20)
    no_protect = driver.build_variant("unit", unit32(small)[:4], unit32(small), namespace(driver))
    assert no_protect.facts["protected_directions"] == 0 and "more cover vectors" in no_protect.facts["protect_note"]
    assert not any(g.info.get("encoder") == "protect" for g in no_protect.groups)


# --- comparison --------------------------------------------------------------------


def test_compare_identity_and_decimal_transport(driver):
    w = model_output(40)
    same = driver.compare(w, w.copy())
    assert same["n"] == same["exact_as_returned"] == same["exact_as_float32"] == 40
    assert same["max_abs_diff"] == 0.0 and same["normalised"] == 0 and same["off_unit"] == 40
    assert same["returned_width"] == "f32" and same["direction_change_max"] == 0.0
    assert driver.describe_transform(same) == "returned bit for bit"

    text = decimal_transport(w)
    assert not np.array_equal(text, w)
    stats = driver.compare(w, text)
    assert stats["exact_as_returned"] < 40 and stats["exact_as_float32"] == 40
    assert stats["returned_width"] == "f64" and stats["narrowed_width"] == "f32"
    assert 0.0 < stats["max_abs_diff"] < 1e-6 and stats["max_abs_diff_float32"] == 0.0
    assert "same float32 values" in driver.describe_transform(stats)

    signed_zero = w.copy()
    w[0, 0], signed_zero[0, 0] = 0.0, -0.0
    assert driver.compare(w, signed_zero)["exact_as_float32"] == 39
    with pytest.raises(ValueError):
        driver.compare(w, w[:, :-1])


def test_compare_recognises_normalisation_only_where_it_happened(driver):
    w = model_output(40)
    stats = driver.compare(w, unit32(w))
    assert stats["off_unit"] == stats["normalised"] == 40 and stats["exact_as_float32"] == 0
    assert stats["norm_returned"][0] > 0.999999 and stats["norm_returned"][1] < 1.000001
    assert driver.normalised_text(stats).startswith("yes") and "normalised to unit length" in driver.describe_transform(stats)
    assert stats["unit_distance_kept_max"] is None and stats["unit_distance_normalised_min"] > 1.0

    unit = unit32(w)
    untouched = driver.compare(unit, unit)
    assert untouched["off_unit"] == 0 and driver.normalised_text(untouched).startswith("n/a")

    # vectors a little off unit norm in a store that rounds: the returned norm is not evidence of normalisation
    rng = np.random.default_rng(1)
    near = (unit * (1.0 + rng.uniform(-3e-5, 3e-5, size=(40, 1)))).astype(np.float32).astype(np.float64)
    rounded = near.astype(np.float16).astype(np.float64)
    lossy = driver.compare(near, rounded)
    assert lossy["off_unit"] > 30 and lossy["normalised"] == 0
    assert driver.normalised_text(lossy).startswith("no")

    # an engine that normalises beyond a tolerance: both sides of it are reported
    scale = np.where(np.arange(40) < 20, 1.0 + 2e-6, 1.0 + 1e-3)[:, None]
    mixed = (unit * scale).astype(np.float32).astype(np.float64)
    out = mixed.copy()
    out[20:] = unit32(mixed[20:])
    part = driver.compare(mixed, out)
    assert part["normalised"] == 20 and part["exact_as_float32"] == 20
    assert part["unit_distance_kept_max"] < 1e-5 < part["unit_distance_normalised_min"]
    assert driver.normalised_text(part).startswith("partly")


def test_compare_recognises_float16_rounding_also_through_decimal_transport(driver):
    w = model_output(40)
    w[:5] = w[:5].astype(np.float16).astype(np.float64)  # five vectors that are on the half-precision grid already
    half = w.astype(np.float16).astype(np.float64)
    stats = driver.compare(w, half)
    assert stats["float16_would_change"] == stats["rounded_to_float16"] == 35 and stats["exact_as_float32"] == 5
    assert stats["returned_width"] == "f16" and stats["reference_width"] == "f32"
    assert driver.describe_transform(stats).startswith("rounded to float16; 35 of 40 vectors changed")
    text = driver.compare(w, decimal_transport(half))
    assert text["rounded_to_float16"] == 35 and text["narrowed_width"] == "f16"
    assert driver.describe_transform(text).startswith("rounded to float16")
    both = driver.compare(w, unit32(w).astype(np.float16).astype(np.float64))
    assert both["normalised"] == 40
    assert driver.describe_transform(both).startswith("normalised to unit length; returned on the float16 grid")


def test_merge_stats_adds_counts_and_keeps_extremes(driver):
    w = model_output(30)
    a = driver.compare(w[:10], w[:10])
    b = driver.compare(w[10:], unit32(w[10:]))
    merged = driver.merge_stats([a, b])
    assert merged["n"] == 30 and merged["exact_as_float32"] == 10 and merged["normalised"] == 20
    assert merged["max_abs_diff"] == b["max_abs_diff"] and merged["norm_returned"][0] == b["norm_returned"][0]
    assert merged["norm_returned"][1] == a["norm_returned"][1]
    assert merged["unit_distance_kept_max"] == a["unit_distance_kept_max"]
    assert merged["unit_distance_normalised_min"] == b["unit_distance_normalised_min"]
    whole = driver.compare(w, np.concatenate([w[:10], unit32(w[10:])]))
    for key in ("n", "exact_as_returned", "exact_as_float32", "off_unit", "normalised", "max_abs_diff", "returned_width"):
        assert merged[key] == whole[key], key
    with pytest.raises(ValueError):
        driver.merge_stats([])


def test_bit_error_text_and_survival_cells(driver):
    assert driver.fmt_ber(None) == "—"
    zero = driver.fmt_ber({"bits": 10_000, "errors": 0})
    assert zero.startswith("0 / 1.00e+04") and f"{1 - 0.05 ** (1 / 10_000):.1e}" in zero
    assert driver.fmt_ber({"bits": 2000, "errors": 500}) == "500 / 2.00e+03 (BER 0.25)"

    def point(name, family, storage, blind, payload, delta, errors):
        return ({"name": name, "family": family, "storage": storage, "blind": blind, "payload_bits": payload, "delta_mean": delta},
                {"bits": 1000, "errors": errors})

    points = [point("q1", "qim", "f32", True, 100, 0.01, 0), point("q2", "qim", "f32", True, 200, 0.02, 30),
              point("l1", "low_bit", "f32", True, 300, 1e-6, 500), point("a1", "arc_givens", "f32", False, 400, 1.4, 0),
              point("a2", "arc_givens", "f32", False, 400, 0.003, 0)]
    assert driver.class_cell(points[:2]) == "1 / 2 (worst BER 0.03)"
    assert driver.class_cell(points[:1]) == "1 / 1" and driver.class_cell([]) == "—"
    assert driver.best_payload(points, blind=True).startswith("100 at displacement 0.01: q1 (0 / 1.0e+03 bits)")
    # equal payload: the point with the smaller displacement is named
    assert driver.best_payload(points, blind=False).startswith("400 at displacement 0.003: a2")
    assert driver.best_payload(points[2:3], blind=True) == "none" and driver.best_payload(points[:2], blind=False) == "—"
    cells = driver.survival_cells(points)
    assert len(cells) == len(driver.CLASSES) + 2 and cells[0] == "2 / 2" and cells[4] == "0 / 1 (worst BER 0.5)"
    record = driver.survival_record(points)
    assert record["classes"]["QIM, float32"] == {"points": 2, "without_bit_error": 1, "worst_ber": 0.03, "errors": 30, "bits": 2000}
    assert record["classes"]["QIM, float16"] is None
    assert record["largest_payload"]["blind"] == {"channel": "q1", "payload_bits": 100, "delta_mean": 0.01, "bits_tested": 1000,
                                                  "errors": 0}
    assert record["largest_payload"]["non_blind"]["channel"] == "a2"
    assert driver.survival_record(points[2:3])["largest_payload"] == {"blind": None, "non_blind": None}


# --- the collection loop, against stand-ins for an engine ----------------------------------


class MemoryEngine(eg.Engine):
    """An engine that keeps what ``transform`` makes of the vectors, and hands back ``deliver`` of what it keeps."""

    name = "memory"

    def __init__(self, transform=None, deliver=None, refuse: Exception | None = None, code_bits: int | None = None) -> None:
        super().__init__()
        self.transform = transform or (lambda x: x)
        self.deliver = deliver or (lambda x: x)
        self.refuse = refuse
        self.code_bits = code_bits
        self.collections: dict[str, dict] = {}
        self.created: list[str] = []
        self.writes = 0

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self.collections.clear()

    def versions(self) -> dict:
        return {"client": "memory 1.0", "server": "embedded library"}

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        if self.refuse is not None:
            raise self.refuse
        self._register(name, dim, metric, options, code_bits=self.code_bits)
        self.collections[name] = {}
        self.created.append(name)

    def drop(self, name: str) -> None:
        self.collections.pop(name, None)
        self._info.pop(name, None)

    def write(self, name: str, ids, vectors, metadata=None) -> None:
        x = eg._as_float32(vectors)
        self.writes += 1
        stored = np.asarray(self.transform(x.astype(np.float64)), dtype=np.float64)
        for i, row, meta in zip(ids, stored, self._meta(len(ids), metadata), strict=True):
            self.collections[name][i] = (row, meta)

    def read(self, name: str, ids) -> eg.ReadResult:
        found = {i: (self.deliver(self.collections[name][i][0]), self.collections[name][i][1]) for i in ids}
        return eg._order(ids, found, "numpy.ndarray[float64] (memory)")


def small_variant(driver, name: str = "raw", n: int = 5):
    pool = model_output(120)
    pool = pool if name == "raw" else unit32(pool)
    return driver.build_variant(name, pool[:n], pool, namespace(driver))


def config(**overrides: Any) -> eg.EngineConfig:
    values = {"engine": "memory", "label": "test", "metric": "dot"}
    return eg.EngineConfig(**{**values, **overrides})


def errors_by_group(variant, result: dict, key: str) -> dict:
    infos = {g.name: g.info for g in variant.groups}
    return {g["name"]: (infos[g["name"]], g[key]) for g in result["groups"] if key in g}


@pytest.mark.parametrize("mode", ["new", "inplace"])
def test_an_engine_that_returns_what_it_got_leaves_every_channel_as_encoded(driver, mode):
    variant = small_variant(driver)
    engine = MemoryEngine()
    result = driver.run_collection(engine, config(), variant, "c1", mode)
    n = variant.written.shape[0]
    assert result["status"] == "ok" and result["records"] == n and result["rewrite_mode"] == mode
    assert result["write"]["exact_as_returned"] == n and result["rewrite"]["exact_as_returned"] == n
    assert result["metadata_mismatches"] == 0 and result["rewrite_cast"] is None and result["code_bits"] is None
    assert len(result["groups"]) == len(variant.groups) and "ber_write" not in result["groups"][0]
    for key in ("ber_write", "ber_rewrite"):
        for name, (info, ber) in errors_by_group(variant, result, key).items():
            assert ber == info["reference"], name
    # everything is dropped afterwards; the re-write went to a second collection or to the same one
    assert engine.collections == {} and engine.writes == 2
    assert engine.created == (["c1", "c1b"] if mode == "new" else ["c1"])
    json.dumps(result)


def test_a_normalising_engine_destroys_low_bits_and_leaves_the_scale_free_channels(driver):
    variant = small_variant(driver, "raw")
    result = driver.run_collection(MemoryEngine(transform=unit32), config(metric="cosine"), variant, "c1", "new")
    n = variant.written.shape[0]
    assert result["write"]["normalised"] == result["write"]["off_unit"] == n
    assert result["write"]["exact_as_float32"] == 0
    # normalising a normalised float32 vector again moves at most the last bit
    assert result["rewrite"]["max_abs_diff"] < 1e-6
    groups = errors_by_group(variant, result, "ber_write")
    for name, (info, ber) in groups.items():
        rate = ber["errors"] / ber["bits"]
        if info["family"] == "low_bit":
            assert 0.2 < rate < 0.6, name
        elif info["family"] == "qim" and info["encoder"] != "protect":
            assert ber["errors"] == 0, name
        elif info["family"] == "arc_givens" and info["storage"] == "f32" and info["encoder"] != "protect":
            assert ber["errors"] == info["reference"]["errors"] == 0, name


def test_a_half_precision_engine_keeps_only_the_channels_made_for_it(driver):
    variant = small_variant(driver, "unit")

    def half(x):
        return x.astype(np.float16).astype(np.float64)

    result = driver.run_collection(MemoryEngine(transform=half, code_bits=16 * DIM), config(originals="codes"), variant, "c1", "new")
    assert result["code_bits"] == 16 * DIM and result["codebook_bits"] == 0 and result["write"]["narrowed_width"] == "f16"
    assert driver.code_cap(result) == 16 * DIM
    assert driver.code_cap({"code_bits": 100, "codebook_bits": 5000, "records": 50}) == 200.0
    assert driver.code_cap({"code_bits": None, "codebook_bits": None, "records": 50}) is None
    assert result["write"]["rounded_to_float16"] == result["write"]["float16_would_change"] > 0
    # rounding twice is rounding once
    assert result["rewrite"]["exact_as_returned"] == result["rewrite"]["n"]
    groups = errors_by_group(variant, result, "ber_write")
    for name, (info, ber) in groups.items():
        if info["family"] == "low_bit" and info["storage"] == "f32":
            assert ber["errors"] / ber["bits"] > 0.2, name
        if info["family"] == "low_bit" and info["storage"] == "f16":
            assert ber["errors"] == 0, name
        if info["storage"] == "f16":
            assert ber == info["reference"], name


def test_a_store_that_changes_vectors_on_every_write_shows_in_the_rewrite_step(driver):
    variant = small_variant(driver, "raw")

    def drift(x):
        return (x * (1.0 + 3e-7)).astype(np.float32).astype(np.float64)

    result = driver.run_collection(MemoryEngine(transform=drift), config(), variant, "c1", "new")
    n = variant.written.shape[0]
    assert result["write"]["exact_as_float32"] < n and result["rewrite"]["exact_as_returned"] < n
    assert result["rewrite_vs_written"]["max_abs_diff"] >= result["write"]["max_abs_diff"]
    again = [g["rewrite"]["n"] - g["rewrite"]["exact_as_returned"] for g in result["groups"]]
    assert sum(again) == result["rewrite"]["n"] - result["rewrite"]["exact_as_returned"] > 0


def test_decimal_transport_is_exact_as_float32_and_written_back_as_float32(driver):
    variant = small_variant(driver, "raw", n=3)
    result = driver.run_collection(MemoryEngine(deliver=decimal_transport), config(), variant, "c1", "new")
    n = variant.written.shape[0]
    assert result["write"]["exact_as_float32"] == n and result["write"]["exact_as_returned"] < n
    assert result["rewrite_cast"] == "float32"
    # the second read delivers the same numbers as the first
    assert result["rewrite"]["exact_as_returned"] == n
    for name, (info, ber) in errors_by_group(variant, result, "ber_write").items():
        assert ber == info["reference"], name


def test_run_engine_records_refusals_errors_and_too_small_collections(driver):
    variant = small_variant(driver, "raw", n=3)
    counter = [0]
    rows = driver.run_engine("memory", MemoryEngine(), [config(), config(label="big", min_records=10**6)], [variant], "new", counter)
    assert [r["status"] for r in rows] == ["ok", "skipped"] and "at least 1000000" in rows[1]["reason"]
    assert rows[0]["engine"] == "memory" and rows[0]["input"] == "raw" and rows[0]["config"]["label"] == "test"
    refused = driver.run_engine("memory", MemoryEngine(refuse=eg.ConfigUnsupported("no such index")), [config()], [variant], "new", counter)
    assert refused[0]["status"] == "unsupported" and refused[0]["reason"] == "no such index"
    broken = driver.run_engine("memory", MemoryEngine(refuse=RuntimeError("connection lost")), [config()], [variant], "new", counter)
    assert broken[0]["status"] == "error" and "RuntimeError: connection lost" in broken[0]["reason"]
    assert counter[0] == 4


# --- command line --------------------------------------------------------------------


def test_resolve_engines_and_choices(driver):
    assert driver.resolve_engines("embedded") == list(eg.EMBEDDED_ENGINES)
    assert driver.resolve_engines("all") == list(eg.ENGINES)
    assert driver.resolve_engines("faiss, docker,faiss")[0] == "faiss"
    assert driver.resolve_engines("faiss,docker")[1:] == list(eg.DOCKER_ENGINES)
    with pytest.raises(SystemExit):
        driver.resolve_engines("faiss,nothing")
    assert driver._choices("qim", driver.FAMILIES, "--families") == ("qim",)
    with pytest.raises(SystemExit):
        driver._choices("qim,morse", driver.FAMILIES, "--families")
    assert driver.NORMALIZE == {"none": ("raw",), "l2": ("unit",), "both": ("raw", "unit")}
    with pytest.raises(SystemExit) as stopped:
        driver._terminate(15, None)
    assert stopped.value.code == 143


def strict_json(path: Path) -> dict:
    def refuse(token: str):
        raise AssertionError(f"not strict JSON: {token}")

    return json.loads(path.read_text(), parse_constant=refuse)


def run_cli(driver, tmp_path: Path, *extra: str, rows: int = 80, dim: int = 32) -> tuple[dict, str]:
    emb = np.random.default_rng(5).normal(size=(rows, dim)).astype(np.float32) * 3.0
    np.save(tmp_path / "emb.npy", emb.astype(np.float64))
    assert driver.main(["--label", "unit_test", "--embeddings", str(tmp_path / "emb.npy"), "--out-root", str(tmp_path / "out"),
                        "--n", "6", *extra]) == 0
    (out_dir,) = (tmp_path / "out" / "unit_test").iterdir()
    assert sorted(p.name for p in out_dir.iterdir()) == ["report.md", "summary.json"]
    return strict_json(out_dir / "summary.json"), (out_dir / "report.md").read_text()


def test_command_line_end_to_end_on_faiss(driver, tmp_path):
    pytest.importorskip("faiss")
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text("".join(json.dumps({"idx": i, "doc_id": f"d{i // 4}", "text": "t"}) + "\n" for i in range(80)))
    summary, report = run_cli(driver, tmp_path, "--engines", "faiss", "--chunks", str(chunks))
    assert summary["complete"] is True and summary["experiment"] == "backends" and summary["protocol_version"] == cfg.PROTOCOL_VERSION
    assert summary["config"]["QIM_POINTS"] == [list(p) for p in cfg.QIM_POINTS] and set(summary["git"]) == {"commit", "dirty"}
    assert summary["constants"]["CONTAINER_PREFIX"] == "vsb-" and summary["n_records"] == 6 and 1 <= summary["n_documents"] <= 6
    assert set(summary["inputs"]) == {"raw", "unit"} and summary["inputs"]["raw"]["input_cast"] is None
    assert [e["status"] for e in summary["engines"]] == ["ok"] and summary["engines"][0]["versions"]["client"].startswith("faiss")
    rows = summary["rows"]
    assert len(rows) == 2 * len(eg.standard_configs("faiss")) and all(r["status"] == "ok" for r in rows)
    by_label = {(r["config"]["label"], r["config"]["metric"], r["input"]): r for r in rows}
    flat = by_label[("IndexFlat", "dot", "raw")]
    assert flat["write"]["exact_as_returned"] == flat["write"]["n"] == flat["records"]
    reference = {g["name"]: g["reference"] for g in summary["inputs"]["raw"]["groups"] if "reference" in g}
    assert all(g["ber_write"] == reference[g["name"]] for g in flat["groups"] if "ber_write" in g)
    survival = flat["survival"]["write"]
    assert set(survival["classes"]) == {label for _, _, label in driver.CLASSES} and survival == flat["survival"]["rewrite"]
    low_f32 = survival["classes"]["low-bit, float32"]
    assert low_f32["points"] == low_f32["without_bit_error"] == len(cfg.LOW_BIT_K["f32"]) and low_f32["errors"] == 0
    best = survival["largest_payload"]["blind"]
    assert best["channel"] == f"low-bit k={max(cfg.LOW_BIT_K['f32'])} at f32" and best["payload_bits"] == 32 * max(cfg.LOW_BIT_K["f32"])
    assert best["bits_tested"] == 6 * best["payload_bits"] and survival["largest_payload"]["non_blind"]["errors"] == 0
    pq = by_label[("IndexIVFPQ (dim/8 x 8 bit)", "l2", "raw")]
    # 256 centroids per sub-vector trained on a few hundred vectors reproduce some of them exactly; most are changed
    assert pq["code_bits"] == 4 * 8 + 4 and pq["write"]["exact_as_float32"] < pq["write"]["n"] / 2
    assert pq["describe"]["trained_on"] == pq["records"] and pq["codebook_bits"] == (256 + 16) * 32 * 32
    assert "trained on fewer vectors" in report
    low = [g["ber_write"] for g in pq["groups"] if g["name"].startswith("low-bit")]
    assert low and sum(b["errors"] for b in low) / sum(b["bits"] for b in low) > 0.1
    for heading in ("## 1. Engines", "## 2. What is returned", "## 3. Channels decoded", "## 4. Stores that keep only codes",
                    "## 5. Operating points", "## 6. Per operating point", "## 7. Not run"):
        assert heading in report, heading
    assert "faiss | IndexFlat | dot | raw" in report and "BER <" in report
    assert "exactly the bit errors of the *no store* column" in report and summary["normalize"] == "both"
    for word in ("undetectable", "capacity", "nan", "inf"):
        assert word not in report.lower().replace("information", "").replace("configuration", ""), word


def test_command_line_records_an_engine_that_cannot_start_and_goes_on(driver, tmp_path, monkeypatch):
    class Absent(MemoryEngine):
        name = "absent"

        def start(self) -> None:
            raise eg.EngineUnavailable("the library is not installed here")

    class Present(MemoryEngine):
        name = "present"

    monkeypatch.setattr(eg, "ENGINES", {"absent": Absent, "present": Present})
    monkeypatch.setattr(eg, "STANDARD_CONFIGS", (config(engine="absent"), config(engine="present"),
                                                 config(engine="present", label="other", metric="l2")))
    summary, report = run_cli(driver, tmp_path, "--engines", "absent,present", "--normalize", "none", "--families", "qim,low_bit",
                              "--config-filter", "test")
    engines = {e["engine"]: e for e in summary["engines"]}
    assert engines["absent"]["status"] == "unavailable" and engines["absent"]["reason"] == "the library is not installed here"
    assert engines["present"]["status"] == "ok" and engines["present"]["configurations"] == 1
    assert [r["engine"] for r in summary["rows"]] == ["present"] and summary["rows"][0]["input"] == "raw"
    assert "the library is not installed here" in report and "**not run**" in report
    assert "normalize = none" in summary["deviations"] and "config_filter = test" in summary["deviations"]
    assert summary["normalize"] == "none" and set(summary["inputs"]) == {"raw"}
    families = {g["family"] for g in summary["inputs"]["raw"]["groups"]}
    assert families == {"clean", "qim", "low_bit"}


def test_command_line_refuses_a_run_that_would_not_fit_in_memory(driver, tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "MEMORY_BUDGET", 1e4)
    np.save(tmp_path / "emb.npy", np.random.default_rng(0).normal(size=(40, 32)))
    with pytest.raises(SystemExit, match="lower --n"):
        driver.main(["--label", "x", "--embeddings", str(tmp_path / "emb.npy"), "--out-root", str(tmp_path / "out"), "--engines", "faiss"])
    assert not (tmp_path / "out").exists()
