# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the score-only reader (experiment E8, ``scripts/eval_query_reader.py``).

No container and no network. The arithmetic that turns query vectors and
scores into coordinates is tested against a simulated float32 scorer; the
collection loop against an in-memory engine built on the same scorer, with
an id filter, top-k answers, normalisation at the write on cosine
collections and 8-bit codes; the command line end to end on the client
library's own serverless mode.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from analysis import eval_config as cfg
from vector_backends import engines as eg

ROOT = Path(__file__).resolve().parents[2]
DIM = 48
F32 = np.float32


def load_driver():
    spec = importlib.util.spec_from_file_location("eval_query_reader", ROOT / "scripts" / "eval_query_reader.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # the dataclasses of the driver look their module up by name
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def driver():
    return load_driver()


# --- a simulated engine -----------------------------------------------------------------


def unit32(n: int, dim: int = DIM, seed: int = 0) -> np.ndarray:
    """Unit-norm float32 vectors (as float32)."""
    x = np.random.default_rng(seed).normal(size=(n, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(F32)


def simulate(metric: str, stored: np.ndarray, queries: np.ndarray, dtype: type = F32, squared: bool = False) -> np.ndarray:
    """Scores of a flat scorer working in ``dtype``: one row per stored vector, one column per query.

    ``cosine`` normalises the query and takes the stored vector as it is (a
    store that normalises does so at the write); ``l2`` returns the distance,
    or its square.
    """
    v, q = np.asarray(stored, dtype=dtype), np.asarray(queries, dtype=dtype)
    if metric == "cosine":
        q = q / np.sqrt(np.einsum("ij,ij->i", q, q, dtype=dtype))[:, None]
    if metric in ("dot", "cosine"):
        return (v @ q.T).astype(np.float64)
    diff = v[:, None, :] - q[None, :, :]
    square = np.einsum("rmk,rmk->rm", diff, diff, dtype=dtype)
    return (square if squared else np.sqrt(square)).astype(np.float64)


class SimulatedEngine(eg.Engine):
    """The interface of the engine wrapper over ``simulate``: exact float32 scores, top-k, an id filter.

    A cosine collection normalises a vector at the write when its norm is
    off 1 by more than ``UNIT_TOL``. With ``quantization="scalar"`` a query
    with ``quantization={"rescore": False}`` is scored against 8-bit codes
    of the stored values instead of the values.
    """

    name = "simulated"
    UNIT_TOL = 1e-6

    def start(self) -> None:
        self._cols: dict[str, dict] = {}
        self.calls: list[dict] = []

    def stop(self) -> None:
        self._cols = {}

    def versions(self) -> dict[str, str | None]:
        return {"client": "none", "server": "simulated float32 scorer"}

    def score_kind(self, metric: str) -> str:
        return {"cosine": "cosine similarity", "dot": "inner product", "l2": "Euclidean distance, not squared"}[metric]

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        self._register(name, dim, metric, options)
        self._cols[name] = {"ids": [], "vectors": np.zeros((0, dim), dtype=F32)}

    def drop(self, name: str) -> None:
        self._cols.pop(name, None)
        self._info.pop(name, None)

    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        x = np.array(vectors, dtype=F32)
        if self._info[name]["metric"] == "cosine":
            norms = np.sqrt(np.einsum("ij,ij->i", x, x, dtype=F32))
            off = np.abs(norms - F32(1.0)) > self.UNIT_TOL
            x[off] = x[off] / norms[off, None]
        col = self._cols[name]
        col["ids"] = col["ids"] + list(ids)
        col["vectors"] = np.concatenate([col["vectors"], x], axis=0)

    def finalize(self, name: str) -> None:
        self._info[name]["indexed_vectors_count"] = 0

    def read(self, name: str, ids: Sequence[str]) -> eg.ReadResult:
        col = self._cols[name]
        rows = [col["ids"].index(i) for i in ids]
        return eg.ReadResult(ids=list(ids), vectors=col["vectors"][rows].astype(np.float64), native_type="numpy.ndarray[float32]",
                             metadata=[None] * len(rows))

    def _scored(self, name: str, params: dict) -> np.ndarray:
        values, info = self._cols[name]["vectors"], self._info[name]
        from_codes = info["options"].get("quantization") == "scalar" and (params.get("quantization") or {}).get("rescore") is False
        if not from_codes:
            return values
        low, high = float(values.min()), float(values.max())
        codes = np.rint((values.astype(np.float64) - low) / (high - low) * 255.0)
        return (low + codes * (high - low) / 255.0).astype(F32)

    def query_batch(self, name: str, vectors: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[list[eg.Hit]]:
        col, metric = self._cols[name], self._info[name]["metric"]
        self.calls.append({"queries": len(vectors), "k": k, "filtered": ids is not None, "params": params})
        scores = simulate(metric, self._scored(name, params), np.atleast_2d(vectors))
        allowed = None if ids is None else {col["ids"].index(i) for i in ids}
        out = []
        for column in scores.T:
            order = np.argsort(column if metric == "l2" else -column, kind="stable")
            hits = [eg.Hit(col["ids"][r], float(column[r])) for r in order if allowed is None or r in allowed]
            out.append(hits[:k])
        return out

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[eg.Hit]:
        return self.query_batch(name, np.asarray(vector)[None, :], k, ids, **params)[0]


def namespace(driver: Any, **overrides: Any) -> argparse.Namespace:
    values = {"n": 3, "n_near": 1, "n_background": 12, "seed": 0, "encoders": ("naive",), "families": driver.FAMILIES,
              "point_precisions": driver.POINT_PRECISIONS, "access": driver.ACCESS, "scales": (1.0, 2.0**40),
              "decimals": (None, 4), "page_size": 4, "batch": 16}
    return argparse.Namespace(**{**values, **overrides})


def build(driver: Any, args: argparse.Namespace, seed: int = 0) -> Any:
    pool = unit32(260, seed=seed).astype(np.float64)
    return driver.build_input("unit", pool, pool, args)


def rows_of(result: dict, **fixed: Any) -> list[dict]:
    return [r for r in result["rows"] if all(r[k] == v for k, v in fixed.items())]


def one(result: dict, **fixed: Any) -> dict:
    found = rows_of(result, **fixed)
    assert len(found) == 1, (fixed, len(found))
    return found[0]


def statuses(row: dict, family: str) -> set[str]:
    return {c["status"] for c in row["channels"] if c["name"].startswith(family)}


# --- query vectors -------------------------------------------------------------------------


def test_axis_probes_differ_from_the_reference_query_in_one_coordinate(driver):
    probes = driver.axis_probes(5, np.arange(5), 1.0, None, 2.0**20)
    assert probes.dtype == np.float32
    np.testing.assert_array_equal(probes, np.eye(5, dtype=F32) * F32(2.0**20))
    np.testing.assert_array_equal(driver.reference_query(5), np.zeros((1, 5), dtype=F32))

    near = unit32(1, 7, seed=3)[0]
    for scale in (1.0, 8.0, 3.0):
        some = driver.axis_probes(7, np.array([4, 0, 6]), 0.25, near, scale)
        ref = driver.reference_query(7, near, scale)
        assert some.dtype == np.float32 and ref.shape == (1, 7)
        diff = some.astype(np.float64) - ref.astype(np.float64)
        assert [list(np.flatnonzero(row)) for row in diff] == [[4], [0], [6]]
        np.testing.assert_allclose(diff[[0, 1, 2], [4, 0, 6]], 0.25 * scale, rtol=1e-6)
    assert driver.axis_probes(7, np.array([], dtype=int), 1.0).shape == (0, 7)


def test_round_scores_homing_steps_and_the_cost_formulas(driver):
    s = np.array([[0.123456, np.nan, -2.00005]])
    assert driver.round_scores(s, None) is not None and np.array_equal(driver.round_scores(s, None), s, equal_nan=True)
    np.testing.assert_array_equal(driver.round_scores(s, 4), np.array([[0.1235, np.nan, -2.0]]))

    steps = driver.HOMING_STEPS
    assert driver.homing_steps("dot") == tuple(sorted(steps, reverse=True)) == driver.homing_steps("cosine")
    assert driver.homing_steps("l2") == tuple(sorted(steps))

    assert driver.expected_queries("dot", "filter", 768, 41, 10) == (768 * 5, "d x ceil(T / k)")
    assert driver.expected_queries("cosine", "filter", 768, 40, 10)[0] == 768 * 4
    assert driver.expected_queries("l2", "filter", 768, 41, 10) == (769 * 5, "(d + 1) x ceil(T / k)")
    assert driver.expected_queries("dot", "basis", 768, 41, 10)[0] == 768
    assert driver.expected_queries("l2", "basis", 768, 41, 10)[0] == 769
    assert driver.expected_queries("dot", "near", 768, 41, 10)[0] == 769 * 41 == driver.expected_queries("l2", "near", 768, 41, 10)[0]
    with pytest.raises(ValueError):
        driver.expected_queries("dot", "dump", 768, 41, 10)


# --- coordinates from scores -----------------------------------------------------------------


@pytest.mark.parametrize("scale", [1.0, 8.0, 2.0**20, 2.0**40])
def test_inner_product_scores_of_basis_queries_are_the_stored_float32_values(driver, scale):
    stored = (unit32(9, seed=1) * F32(3.7)).astype(F32)
    queries = driver.axis_probes(DIM, np.arange(DIM), 1.0, None, scale)
    got = driver.reconstruct("dot", queries, simulate("dot", stored, queries))
    np.testing.assert_array_equal(got, stored.astype(np.float64))


def test_rounded_inner_products_lose_the_low_bits_unless_the_query_is_scaled(driver):
    stored = unit32(9, seed=2)
    truth = stored.astype(np.float64)

    def read(scale: float) -> np.ndarray:
        queries = driver.axis_probes(DIM, np.arange(DIM), 1.0, None, scale)
        return driver.reconstruct("dot", queries, driver.round_scores(simulate("dot", stored, queries), 4))

    plain = read(1.0)
    assert 1e-6 < np.abs(plain - truth).max() <= 0.5e-4 + 1e-12
    assert np.mean(plain.astype(F32) == stored) < 0.01
    # the same rounding at a query scale of 2**20 leaves an error of 5e-5 / 2**20, and of 2**40 nothing after the cast
    assert np.abs(read(2.0**20) - truth).max() <= 0.5e-4 / 2.0**20 * (1 + 1e-6)
    assert np.mean(read(2.0**20).astype(F32) == stored) > 0.9
    np.testing.assert_array_equal(read(2.0**40).astype(F32), stored)


def test_cosine_scores_give_the_unit_vector_whatever_the_query_scale(driver):
    stored = unit32(6, seed=4)
    plain = driver.axis_probes(DIM, np.arange(DIM), 1.0, None, 1.0)
    scaled = driver.axis_probes(DIM, np.arange(DIM), 1.0, None, 2.0**20)
    np.testing.assert_array_equal(simulate("cosine", stored, plain), simulate("cosine", stored, scaled))
    for queries in (plain, scaled):
        got = driver.reconstruct("cosine", queries, simulate("cosine", stored, queries))
        np.testing.assert_array_equal(got.astype(F32), stored)
    # rounding is not undone by the scale: the engine normalises the query
    for queries in (plain, scaled):
        got = driver.reconstruct("cosine", queries, driver.round_scores(simulate("cosine", stored, queries), 4))
        assert 1e-6 < np.abs(got - stored.astype(np.float64)).max() <= 0.5e-4 * (1 + 1e-6)


@pytest.mark.parametrize("squared", [False, True])
def test_euclidean_scores_need_the_origin_and_lose_bits_to_float32_rounding(driver, squared):
    stored = unit32(8, seed=5)
    truth = stored.astype(np.float64)
    queries = np.vstack([driver.reference_query(DIM), driver.axis_probes(DIM, np.arange(DIM), 1.0)])
    exact = driver.reconstruct("l2", queries, simulate("l2", truth, queries, dtype=np.float64, squared=squared), 0, squared=squared)
    np.testing.assert_allclose(exact, truth, atol=1e-13)
    got = driver.reconstruct("l2", queries, simulate("l2", stored, queries, squared=squared), 0, squared=squared)
    error = np.linalg.norm(got - truth, axis=1) / np.linalg.norm(truth, axis=1)
    assert 1e-9 < error.max() < 1e-5
    assert np.mean(got.astype(F32) == stored) < 0.9
    with pytest.raises(ValueError, match="reference"):
        driver.reconstruct("l2", queries[1:], simulate("l2", stored, queries[1:]))
    # the wrong reading of the score (a distance taken for its square) does not give the vector
    wrong = driver.reconstruct("l2", queries, simulate("l2", stored, queries, squared=squared), 0, squared=not squared)
    assert np.abs(wrong - truth).max() > 1e-3


@pytest.mark.parametrize("metric", ["dot", "cosine", "l2"])
def test_probes_around_a_vector_near_the_record_read_it_with_and_without_float32_rounding(driver, metric):
    cover = unit32(1, seed=6)[0]
    stored = (cover.astype(np.float64) + 0.01 * unit32(1, seed=7)[0]).astype(F32)[None, :]
    if metric == "cosine":
        stored = (stored / np.linalg.norm(stored.astype(np.float64))).astype(F32)
    truth = stored.astype(np.float64)

    def read(step: float, dtype: type, scale: float = 1.0) -> np.ndarray:
        queries = np.vstack([driver.reference_query(DIM, cover, scale), driver.axis_probes(DIM, np.arange(DIM), step, cover, scale)])
        return driver.reconstruct(metric, queries, simulate(metric, stored, queries, dtype=dtype), 0)

    for step in driver.HOMING_STEPS:
        np.testing.assert_allclose(read(step, np.float64), truth, atol=1e-9)
        np.testing.assert_allclose(read(step, np.float64, 8.0), truth, atol=1e-9)
    errors = {step: float(np.linalg.norm(read(step, F32) - truth) / np.linalg.norm(truth)) for step in driver.HOMING_STEPS}
    assert all(0 < e < 1e-4 for e in errors.values()), errors
    # the order of HOMING_ORDER: the first step tried is the one that reads most precisely
    first, last = driver.homing_steps(metric)[0], driver.homing_steps(metric)[-1]
    assert errors[first] < errors[last], errors


def test_unreturned_records_stay_unread_and_the_first_score_of_a_coordinate_counts(driver):
    stored = unit32(3, 6, seed=8)
    queries = np.vstack([driver.axis_probes(6, np.arange(6), 1.0), driver.axis_probes(6, np.array([2, 5]), 1.0, None, 4.0)])
    scores = simulate("dot", stored, queries)
    scores[0, 2] = np.nan  # record 0: coordinate 2 only through the repeated probe
    scores[1, 5] = scores[1, 7] = np.nan  # record 1: coordinate 5 never
    scores[2, 6] = 123.0  # record 2: the repeated probe of coordinate 2 is ignored, the first one has a score
    got = driver.reconstruct("dot", queries, scores)
    expected = stored.astype(np.float64)
    expected[1, 5] = np.nan
    np.testing.assert_array_equal(got, expected)

    # without the score of the reference query nothing is read
    near = stored[0]
    block = np.vstack([driver.reference_query(6, near), driver.axis_probes(6, np.arange(6), 0.5, near)])
    scores = simulate("l2", stored[:1], block)
    scores[0, 0] = np.nan
    assert np.all(np.isnan(driver.reconstruct("l2", block, scores, 0)))


def test_reconstruct_refuses_queries_that_are_not_probes(driver):
    queries = driver.axis_probes(4, np.arange(4), 1.0)
    scores = np.zeros((2, 4))
    with pytest.raises(ValueError, match="metric"):
        driver.reconstruct("manhattan", queries, scores)
    with pytest.raises(ValueError, match="expected queries"):
        driver.reconstruct("dot", queries, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="expected queries"):
        driver.reconstruct("dot", queries[0], scores)
    two = queries.copy()
    two[1, 3] = 1.0
    with pytest.raises(ValueError, match="2 coordinates"):
        driver.reconstruct("dot", two, scores)
    same = np.vstack([queries[:1], queries[:1]])
    with pytest.raises(ValueError, match="0 coordinates"):
        driver.reconstruct("dot", same, np.zeros((2, 2)), 0)
    with pytest.raises(ValueError, match="reference row"):
        driver.reconstruct("dot", queries, scores, 9)


# --- asking an engine --------------------------------------------------------------------------


def test_ask_batches_counts_and_marks_records_an_answer_does_not_hold(driver):
    vectors = unit32(20, 8, seed=9)
    ids = eg.make_ids(20, "ask")
    with SimulatedEngine() as engine:
        engine.create("c", 8, "dot")
        engine.write("c", ids, vectors)
        queries = driver.axis_probes(8, np.arange(8), 1.0)
        cost = driver.Cost()
        wanted = ids[3:7]
        filtered = driver.ask(engine, "c", queries, wanted, 4, True, {"exact": True}, 3, cost)
        np.testing.assert_array_equal(filtered, vectors[3:7].astype(np.float64))
        assert (cost.queries, cost.requests) == (8, 3)
        assert [c["queries"] for c in engine.calls] == [3, 3, 2] and all(c["filtered"] and c["k"] == 4 for c in engine.calls)
        assert engine.calls[0]["params"] == {"exact": True}

        open_cost = driver.Cost()
        top = driver.ask(engine, "c", queries, ids, 4, False, {}, 8, open_cost)
        assert (open_cost.queries, open_cost.requests) == (8, 1)
        # every query reads exactly its 4 best records, and reads them correctly
        assert np.all(np.isfinite(top).sum(axis=0) == 4)
        seen = np.isfinite(top)
        np.testing.assert_array_equal(top[seen], vectors.astype(np.float64)[seen])
        for column in range(8):
            assert top[seen[:, column], column].min() >= np.sort(vectors[:, column])[-4]


# --- inputs ----------------------------------------------------------------------------------------


def test_build_input_gives_every_blind_point_its_own_covers_ids_and_payloads(driver):
    args = namespace(driver, encoders=driver.ENCODERS)
    pool = unit32(260).astype(np.float64)
    variant = driver.build_input("unit", pool, pool, args)
    n = args.n
    assert variant.precision == "f32" and variant.facts["protected_directions"] == cfg.SKIP_COORDS + cfg.PROTECT_DIRECTIONS
    assert all(g.channel.blind and g.info["family"] in ("qim", "low_bit") for g in variant.groups)
    names = [g.name for g in variant.groups]
    assert len(names) == len(set(names)) and any("protect" in name for name in names) and any("at f16" in name for name in names)
    assert not any(name.startswith("arc") for name in names)
    total = len(variant.groups) * n
    assert variant.written.shape == (total, DIM) and variant.written.dtype == np.float32
    assert len(set(variant.ids + variant.background_ids)) == total + args.n_background
    np.testing.assert_array_equal(variant.covers, pool[:total])
    np.testing.assert_array_equal(variant.background, pool[total:total + args.n_background].astype(F32))
    for index, g in enumerate(variant.groups):
        assert (g.start, g.stop) == (index * n, (index + 1) * n) and variant.ids[g.start:g.stop] == g.ids
        assert g.payload.shape == (n, g.info["payload_bits"]) and len({row.tobytes() for row in g.payload}) == n
        stored = variant.written[g.start:g.stop].astype(np.float64)
        assert int(driver.errors_per_vector(g, stored, np.arange(n)).sum()) == g.info["reference"]["errors"]
        # a stego record is a small move of its own cover and of no other record's
        assert 0 < g.info["delta_mean"] < 0.1
    plain = [g for g in variant.groups if g.info.get("encoder") != "protect"]
    assert plain and all(g.info["reference"]["errors"] == 0 for g in plain)

    with pytest.raises(ValueError, match="need"):
        driver.build_input("unit", pool[:20], pool, args)
    few = driver.build_input("unit", pool, pool[:DIM], args)
    assert few.facts["protect_note"] and not any("protect" in g.name for g in few.groups)


def test_store_options_come_from_the_standard_configurations(driver):
    assert driver.store_options("exact") == {}
    assert driver.store_options("sq") == {"quantization": "scalar", "indexing_threshold": 1}
    for store, searches in driver.SEARCHES.items():
        assert store in driver.STORES and searches
    assert set(driver.SEARCHES["sq"]) == {"rescore", "no rescore"}
    assert driver.SEARCHES["sq"]["no rescore"]["quantization"]["rescore"] is False


# --- what a reconstruction is worth -----------------------------------------------------------------


def test_channel_status_rules(driver):
    bits = 1000
    assert driver.channel_status(0, 0, bits) == "same"
    assert driver.channel_status(3, 3, bits) == "same" and driver.channel_status(2, 3, bits) == "same"
    assert driver.channel_status(4, 3, bits) == "errors"
    assert driver.channel_status(49, 0, bits) == "errors"
    assert driver.channel_status(50, 0, bits) == "lost" and driver.channel_status(500, 0, bits) == "lost"
    assert driver.channel_status(500, 50, bits) == "store" and driver.channel_status(0, 500, bits) == "store"


def test_measure_counts_bit_exact_values_unread_coordinates_and_bit_errors(driver):
    args = namespace(driver)
    variant = build(driver, args)
    stored = variant.written.astype(np.float64)
    raw = [driver.errors_per_vector(g, stored[g.start:g.stop], np.arange(args.n)) for g in variant.groups]
    total = stored.shape[0]

    exact = driver.measure(stored.copy(), np.arange(total), stored, variant.groups, raw)
    rec = exact["reconstruction"]
    assert rec == {"vectors": total, "coordinates": total * DIM, "unread": 0, "bit_exact_coordinates": total * DIM,
                   "bit_exact_vectors": total, "relative_error_median": 0.0, "relative_error_max": 0.0}
    assert len(exact["channels"]) == len(variant.groups)
    for c, g in zip(exact["channels"], variant.groups, strict=True):
        assert c == {"name": g.name, "vectors": args.n, "bits": int(g.payload.size), "errors": g.info["reference"]["errors"],
                     "raw_errors": g.info["reference"]["errors"], "status": "same"}

    # a subset in another order, one vector half unread, one moved by 1e-4 of its norm
    index = np.array([variant.groups[-1].start, variant.groups[0].start + 1, variant.groups[0].start])
    part = stored[index].copy()
    part[0, : DIM // 2] = np.nan
    part[1] += 1e-4 / np.sqrt(DIM) * np.linalg.norm(part[1])
    got = driver.measure(part, index, stored, variant.groups, raw)
    rec = got["reconstruction"]
    assert rec["vectors"] == 3 and rec["unread"] == DIM // 2 and rec["bit_exact_vectors"] == 1
    assert rec["bit_exact_coordinates"] == DIM + DIM // 2
    assert rec["relative_error_max"] > 0.5 and abs(rec["relative_error_median"] - 1e-4) < 1e-6
    by_name = {c["name"]: c for c in got["channels"]}
    assert set(by_name) == {variant.groups[0].name, variant.groups[-1].name}
    first, last = by_name[variant.groups[0].name], by_name[variant.groups[-1].name]
    assert first["vectors"] == 2 and first["bits"] == 2 * variant.groups[0].info["payload_bits"]
    assert last["vectors"] == 1 and last["errors"] > 0.1 * last["bits"] and last["status"] == "lost"


def condition(**values: Any) -> dict:
    row = {"input": "unit", "metric": "dot", "store": "sq", "search": "rescore", "access": "filter", "scale": 1.0, "decimals": None,
           "reconstruction": {"unread": 0}}
    row.update(values)
    wrong = {"same": 0, "errors": 10, "lost": 500, "store": 500}
    row["channels"] = [{"name": name, "status": status, "bits": 1000, "errors": wrong[status]}
                       for name, status in row.pop("status").items()]
    return row


def test_attribute_names_the_property_whose_removal_reads_the_channel(driver):
    rows = [
        condition(status={"qim": "same", "low": "same", "odd": "errors", "norm": "store"}),
        condition(decimals=4, status={"qim": "same", "low": "lost", "odd": "lost", "norm": "store"}),
        condition(search="no rescore", status={"qim": "lost", "low": "lost", "odd": "lost", "norm": "store"}),
        condition(search="no rescore", decimals=4, status={"qim": "lost", "low": "lost", "odd": "lost", "norm": "store"}),
        condition(access="near", status={"qim": "same", "low": "errors", "odd": "errors", "norm": "store"}),
        condition(access="near", decimals=4, status={"qim": "same", "low": "lost", "odd": "lost", "norm": "store"}),
        condition(access="basis", reconstruction={"unread": 7}, status={"qim": "lost", "low": "lost", "odd": "lost", "norm": "store"}),
    ]
    driver.attribute(rows, {"norm": True})
    base, rounded, codes, both, near, near_rounded, basis = (r["outcome"] for r in rows)
    assert base == {"recovered": "partly", "same": 2, "errors": 1, "lost": 0, "store": 1, "worst_ber": 0.01,
                    "stopped_by": {"arithmetic": 1, "store": 1}}
    # rounding costs `low` and worsens `odd`, which the unrounded scores do not give as stored either
    assert rounded["stopped_by"] == {"rounding": 2, "arithmetic": 1, "store": 1} and rounded["recovered"] == "partly"
    assert codes["stopped_by"] == {"quantisation": 3, "arithmetic": 1, "store": 1} and codes["recovered"] == "no"
    # rounding and codes together: `qim` comes back with rescoring alone; `low` and `odd` only without both
    assert both["stopped_by"] == {"quantisation": 3, "rounding": 2, "arithmetic": 1, "store": 1}
    assert near["stopped_by"] == {"no filter": 1, "arithmetic": 1, "store": 1}
    assert near_rounded["stopped_by"] == {"rounding": 2, "arithmetic": 1, "store": 1}
    assert basis["stopped_by"] == {"no filter": 3, "arithmetic": 1, "store": 1}
    assert all(r["outcome"]["store"] == 1 for r in rows)

    alone = [condition(decimals=4, status={"qim": "lost"}), condition(status={"qim": "store"})]
    driver.attribute(alone[:1])
    assert alone[0]["outcome"]["stopped_by"] == {"undetermined": 1}
    driver.attribute(alone[1:], {"qim": False})
    assert alone[1]["outcome"] == {"recovered": "n/a", "same": 0, "errors": 0, "lost": 0, "store": 1, "worst_ber": None,
                                   "stopped_by": {"written": 1}}
    for single in ("same", "lost"):
        # lost only with both properties: either removal reads it. Lost with either: only the removal of both does.
        joint = [condition(status={"qim": "same"}), condition(decimals=4, status={"qim": single}),
                 condition(access="near", status={"qim": single}), condition(access="near", decimals=4, status={"qim": "lost"})]
        driver.attribute(joint)
        assert joint[3]["outcome"]["stopped_by"] == {"rounding": 1, "no filter": 1}
        assert joint[0]["outcome"] == {"recovered": "yes", "same": 1, "errors": 0, "lost": 0, "store": 0, "worst_ber": None,
                                       "stopped_by": {}}


# --- one collection, on the simulated engine ---------------------------------------------------------


@pytest.fixture(scope="module")
def simulated(driver):
    """Every metric and store on the simulated engine: {(metric, store): result of run_collection}."""
    args = namespace(driver)
    variant = build(driver, args)
    results = {}
    with SimulatedEngine() as engine:
        for metric in driver.METRICS:
            for store in driver.STORES:
                results[(metric, store)] = driver.run_collection(engine, f"c_{metric}_{store}", variant, metric, store, args)
        assert engine._cols == {}  # every collection was dropped
    return args, variant, results


def test_every_condition_is_a_row_and_the_query_count_follows_the_cost_table(driver, simulated):
    args, variant, results = simulated
    total, points = len(variant.ids), len(variant.groups)
    for (metric, store), result in results.items():
        searches = list(driver.SEARCHES[store])
        keys = [driver.condition_key(r) for r in result["rows"]]
        assert len(keys) == len(set(keys)) == len(searches) * len(args.scales) * len(args.access) * len(args.decimals)
        assert {r["search"] for r in result["rows"]} == set(searches)
        col = result["collection"]
        assert col["status"] == "ok" and col["records"] == total + args.n_background and col["stego_records"] == total
        assert len(col["groups"]) == points and col["options"] == driver.store_options(store)
        for r in result["rows"]:
            cost, rec = r["cost"], r["reconstruction"]
            assert "outcome" in r and len(r["channels"]) == points and cost["page_size"] == args.page_size
            if r["access"] == "near":
                assert cost["targets"] == rec["vectors"] == points * args.n_near
                assert cost["formula_queries"] == (DIM + 1) * cost["targets"]
                # one reference query per record, and every coordinate asked at least once unless the reference failed
                assert cost["queries"] >= cost["targets"]
                if rec["unread"] == 0:
                    assert cost["queries"] >= cost["formula_queries"]
            else:
                assert cost["targets"] == rec["vectors"] == total
                assert cost["queries"] == cost["formula_queries"]
                assert cost["queries_per_vector"] == cost["queries"] / total
            passes = DIM + (metric == "l2")
            if r["access"] == "filter":
                assert cost["queries"] == passes * -(-total // args.page_size) and rec["unread"] == 0
            if r["access"] == "basis":
                assert cost["queries"] == passes and cost["requests"] == -(-passes // args.batch)
                # an unfiltered answer holds page_size records: most coordinates of most records are never read
                assert rec["unread"] >= total * DIM - passes * args.page_size


def test_dot_product_scores_with_a_filter_give_what_a_read_by_id_gives(driver, simulated):
    args, variant, results = simulated
    result = results[("dot", "exact")]
    assert result["collection"]["read_by_id"]["exact_as_float32"] == len(variant.ids)
    for scale in args.scales:
        row = one(result, access="filter", scale=scale, decimals=None)
        rec = row["reconstruction"]
        assert rec["bit_exact_coordinates"] == rec["coordinates"] and rec["relative_error_max"] == 0.0
        assert row["outcome"]["recovered"] == "yes" and row["outcome"]["stopped_by"] == {}
        assert all(c["errors"] == c["raw_errors"] for c in row["channels"])

    rounded = one(result, access="filter", scale=1.0, decimals=4)
    assert statuses(rounded, "low-bit k=4 at f32") == {"lost"} and statuses(rounded, "qim") == {"same"}
    assert rounded["outcome"]["recovered"] == "partly" and set(rounded["outcome"]["stopped_by"]) == {"rounding"}
    # the same rounding behind a query scale of 2**40 changes nothing
    scaled = one(result, access="filter", scale=2.0**40, decimals=4)
    assert scaled["reconstruction"]["bit_exact_coordinates"] == scaled["reconstruction"]["coordinates"]
    assert scaled["outcome"]["recovered"] == "yes"
    assert scaled["scores_vs_unit_queries"]["scaled_exactly"] == scaled["scores_vs_unit_queries"]["compared"] == len(variant.ids) * DIM


def test_without_a_filter_basis_queries_read_little_and_a_vector_near_the_record_reads_it(driver, simulated):
    args, variant, results = simulated
    result = results[("dot", "exact")]
    basis = one(result, access="basis", scale=1.0, decimals=None)
    assert basis["outcome"]["recovered"] in ("no", "partly") and basis["outcome"]["same"] < len(variant.groups)
    assert basis["outcome"]["stopped_by"]["no filter"] == basis["outcome"]["errors"] + basis["outcome"]["lost"]
    near = one(result, access="near", scale=1.0, decimals=None)
    assert near["reconstruction"]["unread"] == 0 and near["reconstruction"]["relative_error_max"] < 1e-5
    assert statuses(near, "qim") == {"same"}
    assert sum(near["coordinates_read_per_step"].values()) == near["reconstruction"]["coordinates"]
    assert list(near["coordinates_read_per_step"])[0] == f"{max(driver.HOMING_STEPS):g}"
    # float32 low bits do not survive a score that also carries <c, v>; the filter would have given them
    assert statuses(near, "low-bit k=4 at f32") <= {"lost", "errors"}
    assert near["outcome"]["stopped_by"].get("no filter", 0) >= 1
    euclid = one(results[("l2", "exact")], access="near", scale=1.0, decimals=None)
    assert list(euclid["coordinates_read_per_step"])[0] == f"{min(driver.HOMING_STEPS):g}" and euclid["reconstruction"]["unread"] == 0


def test_scores_from_codes_stop_the_reader_and_rescoring_does_not(driver, simulated):
    args, variant, results = simulated
    for metric in ("dot", "cosine"):
        result = results[(metric, "sq")]
        rescored = one(result, search="rescore", access="filter", scale=1.0, decimals=None)
        plain = one(results[(metric, "exact")], search="exact", access="filter", scale=1.0, decimals=None)
        assert rescored["reconstruction"] == plain["reconstruction"]
        assert [c["errors"] for c in rescored["channels"]] == [c["errors"] for c in plain["channels"]]
        codes = one(result, search="no rescore", access="filter", scale=1.0, decimals=None)
        assert codes["reconstruction"]["bit_exact_vectors"] == 0 and codes["reconstruction"]["relative_error_median"] > 1e-3
        readable = [c for c in codes["channels"] if c["status"] != "store"]
        assert readable and all(c["status"] == "lost" for c in readable)
        assert codes["outcome"]["recovered"] == "no" and codes["outcome"]["stopped_by"]["quantisation"] == len(readable)


def test_a_cosine_collection_gives_the_normalised_vector_and_the_scale_changes_nothing(driver, simulated):
    args, variant, results = simulated
    result = results[("cosine", "exact")]
    col = result["collection"]
    changed = {g["name"] for g in col["groups"] if g["returned_bit_exact"] < g["records"]}
    assert changed and col["read_by_id"]["normalised"] > 0
    row = one(result, access="filter", scale=1.0, decimals=None)
    # the scores give exactly what the store holds, which for the renormalised records is not what was written
    assert row["reconstruction"]["bit_exact_coordinates"] == row["reconstruction"]["coordinates"]
    assert all(c["errors"] == c["raw_errors"] for c in row["channels"])
    lost = {c["name"] for c in row["channels"] if c["status"] == "store"}
    assert lost and lost <= changed and row["outcome"]["stopped_by"] == {"store": len(lost)}
    assert row["outcome"]["recovered"] == "yes" and row["outcome"]["store"] == len(lost)
    scaled = one(result, access="filter", scale=2.0**40, decimals=4)
    same = scaled["scores_vs_unit_queries"]
    assert same["identical"] == same["compared"] and same["scaled_exactly"] == 0
    rounded = one(result, access="filter", scale=1.0, decimals=4)
    assert [c["errors"] for c in scaled["channels"]] == [c["errors"] for c in rounded["channels"]]
    assert statuses(rounded, "low-bit k=4 at f32") <= {"lost", "store"}


def test_a_euclidean_collection_reads_coarse_channels_and_names_the_arithmetic(driver, simulated):
    args, variant, results = simulated
    row = one(results[("l2", "exact")], access="filter", scale=1.0, decimals=None)
    rec = row["reconstruction"]
    assert 0 < rec["relative_error_median"] < 1e-5 and rec["bit_exact_vectors"] == 0 and rec["unread"] == 0
    assert statuses(row, "qim") == {"same"} and statuses(row, "low-bit k=8 at f32") == {"lost"}
    assert row["outcome"]["recovered"] == "partly" and set(row["outcome"]["stopped_by"]) == {"arithmetic"}
    # a query scale that suits an inner product drowns the coordinate in the float32 rounding of the distance
    far = one(results[("l2", "exact")], access="filter", scale=2.0**40, decimals=None)
    assert far["outcome"]["recovered"] == "no" and set(far["outcome"]["stopped_by"]) == {"arithmetic"}


def test_no_near_records_means_no_near_rows(driver):
    args = namespace(driver, n_near=0, scales=(1.0,), decimals=(None,))
    variant = build(driver, args)
    with SimulatedEngine() as engine:
        result = driver.run_collection(engine, "c", variant, "dot", "exact", args)
    assert {r["access"] for r in result["rows"]} == {"filter", "basis"}


# --- report helpers and the command line ----------------------------------------------------------------


def test_labels_cells_and_argument_parsing(driver, tmp_path):
    assert driver.scale_label(1.0) == "1" and driver.scale_label(8.0) == "8" and driver.scale_label(2.0**20) == "2^20"
    assert driver.scale_label(2.0**40) == "2^40" and driver.scale_label(1000.0) == "1000"
    assert driver.decimals_label(None) == "float32" and driver.decimals_label(4) == "4 decimals"
    assert driver.ber_cell(0, 0) == "—" and driver.ber_cell(12, 6000) == "12 (0.002)"
    assert driver.ber_cell(0, 6144) == f"0 (< {1 - 0.05 ** (1 / 6144):.1e})"
    assert driver.fmt_number(None) == "—" and driver.fmt_number(0.0) == "0" and driver.fmt_number(300) == "300"
    assert driver.fmt_number(2.5e-6) == "2.5e-06" and driver.fmt_number("inf") == "inf"

    assert driver._floats("1,8,1048576.0", "--scales") == (1.0, 8.0, 2.0**20)
    assert driver._floats(",".join(repr(s) for s in driver.QUERY_SCALES), "--scales") == driver.QUERY_SCALES
    assert driver._decimals("full,4") == (None, 4) == driver.SCORE_DECIMALS
    for bad in ("", "0", "-1", "x", "inf"):
        with pytest.raises(SystemExit):
            driver._floats(bad, "--scales")
    for bad in ("", "four", "-1"):
        with pytest.raises(SystemExit):
            driver._decimals(bad)

    assert driver.display_path(None) is None
    assert driver.display_path(ROOT / "data" / "corpora" / "emb.npy") == str(Path("data") / "corpora" / "emb.npy")
    assert driver.display_path(tmp_path / "somewhere" / "emb.npy") == "emb.npy"
    names = driver.constants()
    assert names["QUERY_SCALES"] == list(driver.QUERY_SCALES) and names["HOMING_ORDER"]["l2"] == "smallest first"
    assert "PROJECT_ROOT" not in names and names["NOT_RECOVERED_BER"] == driver.NOT_RECOVERED_BER
    json.dumps(names)


def write_inputs(tmp_path: Path, n: int = 140, dim: int = 32) -> tuple[Path, Path]:
    emb = tmp_path / "emb_test.npy"
    np.save(emb, unit32(n, dim, seed=11).astype(np.float64) * 3.0)
    chunks = tmp_path / "chunks_test.jsonl"
    chunks.write_text("".join(json.dumps({"idx": i, "doc_id": f"d{i // 4}", "text": "x"}) + "\n" for i in range(n)))
    return emb, chunks


@pytest.mark.filterwarnings("ignore:Local mode performs exact")
def test_command_line_end_to_end_without_a_server(driver, tmp_path):
    emb, chunks = write_inputs(tmp_path)
    out = tmp_path / "out"
    code = driver.main(["--label", "cli", "--embeddings", str(emb), "--chunks", str(chunks), "--engine", "qdrant-local", "--n", "2",
                        "--n-near", "1", "--n-background", "10", "--encoders", "naive", "--point-precisions", "native",
                        "--metrics", "dot,l2", "--stores", "exact", "--scales", "1,1099511627776", "--page-size", "5",
                        "--out-root", str(out)])
    assert code == 0
    (run_dir,) = (out / "cli").iterdir()
    summary = json.loads((run_dir / "summary.json").read_text())
    report = (run_dir / "report.md").read_text()
    assert summary["complete"] and summary["experiment"] == "query_reader" and summary["protocol_version"] == cfg.PROTOCOL_VERSION
    assert summary["engine"]["status"] == "ok" and summary["engine"]["kind"] == "embedded"
    assert summary["embeddings"] == "emb_test.npy" and summary["chunks"] == "chunks_test.jsonl" and summary["normalize"] == "l2"
    assert summary["n_documents"] and len(summary["rows_selected"]) == summary["n_rows"] == len(set(summary["rows_selected"]))
    assert summary["config"]["KEY"] == cfg.KEY and "commit" in summary["git"]
    assert summary["constants"]["PAGE_SIZE"] == driver.PAGE_SIZE and summary["page_size"] == 5
    assert "n = 2" in summary["deviations"] and "engine = qdrant-local" in summary["deviations"]
    groups = summary["inputs"]["unit"]["groups"]
    assert len(groups) == len(cfg.QIM_POINTS) + len(cfg.LOW_BIT_K["f32"])
    assert [(c["metric"], c["store"], c["status"]) for c in summary["collections"]] == [("dot", "exact", "ok"), ("l2", "exact", "ok")]
    rows = summary["rows"]
    assert len(rows) == 2 * 2 * 3 * 2
    exact = [r for r in rows if r["metric"] == "dot" and r["access"] == "filter" and r["decimals"] is None]
    assert len(exact) == 2 and all(r["outcome"]["recovered"] == "yes" for r in exact)
    assert all(r["reconstruction"]["bit_exact_coordinates"] == r["reconstruction"]["coordinates"] for r in exact)
    assert all(r["cost"]["queries"] == r["cost"]["formula_queries"] for r in rows if r["access"] != "near")

    # the outputs do not name this machine's directories, and keep to the agreed wording
    for text in (report, json.dumps(summary)):
        assert str(tmp_path) not in text and str(ROOT) not in text
    lowered = report.lower()
    assert "undetectable" not in lowered and "capacity" not in lowered
    for heading in ("## 1. One property at a time", "## 3. Query cost", "## 4. Every condition", "## 5. Bit errors per channel"):
        assert heading in report
    assert "d x ceil(T / k)" in report and "(d + 1) x ceil(T / k)" in report and "**no server**" in report
    assert "This run was not finished" not in report


def test_command_line_records_an_engine_that_cannot_start(driver, tmp_path, monkeypatch):
    emb, _ = write_inputs(tmp_path)

    def refuse(name: str, **kwargs: Any) -> eg.Engine:
        assert kwargs["container_prefix"] == "vsq-" and name == "qdrant"
        raise eg.EngineUnavailable("image qdrant/qdrant:latest is not present locally")

    monkeypatch.setattr(driver.eg, "open_engine", refuse)
    monkeypatch.setattr(driver.backends, "docker_version", lambda: None)
    out = tmp_path / "out"
    code = driver.main(["--label", "down", "--embeddings", str(emb), "--n", "1", "--n-background", "5", "--encoders", "naive",
                        "--point-precisions", "native", "--out-root", str(out)])
    assert code == 1
    (run_dir,) = (out / "down").iterdir()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["engine"]["status"] == "unavailable" and "not present" in summary["engine"]["reason"]
    assert summary["rows"] == [] and summary["collections"] == [] and not summary["complete"]
    assert summary["container"] == {"prefix": "vsq-", "cpus": driver.CONTAINER_CPUS, "cpu_shares": driver.CONTAINER_CPU_SHARES,
                                    "memory": "3g", "start_timeout": None}
    report = (run_dir / "report.md").read_text()
    assert "**not run**" in report and "The engine did not start" in report


def test_command_line_refuses_too_few_vectors_and_bad_choices(driver, tmp_path):
    emb, _ = write_inputs(tmp_path, n=30)
    base = ["--label", "x", "--embeddings", str(emb), "--engine", "qdrant-local", "--out-root", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="vectors are needed"):
        driver.main([*base, "--n", "50", "--encoders", "naive", "--point-precisions", "native"])
    with pytest.raises(SystemExit, match="--access"):
        driver.main([*base, "--access", "dump"])
    with pytest.raises(SystemExit, match="--metrics"):
        driver.main([*base, "--metrics", "manhattan"])
    with pytest.raises(SystemExit, match="at least 1"):
        driver.main([*base, "--n", "0"])
    assert not (tmp_path / "out").exists()
