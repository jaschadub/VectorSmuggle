# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the benign-drift driver (``scripts/eval_drift.py``)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from analysis import eval_config as cfg
from analysis import evalkit as ek

ROOT = Path(__file__).resolve().parents[2]


def load_driver():
    name = "eval_drift_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval_drift.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class First:
    """Detector whose score is the first coordinate."""

    def fit(self, _):
        return self

    def score(self, v):
        return np.asarray(v, dtype=np.float64)[:, 0].copy()


def first_units(seed, n_fit, dim):
    return [ek.SingleDetector("first", First())], {}


def clustered(rng, n_docs: int, per_doc: int, dim: int = 3, sd_doc: float = 0.3):
    """Vectors with a document effect, and the document of every vector."""
    docs = np.repeat(np.arange(n_docs), per_doc)
    return sd_doc * rng.normal(size=(n_docs, dim))[docs] + rng.normal(size=(docs.size, dim)), docs


# --- constants ---------------------------------------------------------------------


def test_constants_come_from_the_frozen_grid_and_serialise():
    driver = load_driver()
    deltas = driver.context_deltas()
    assert [key for _, key, _ in deltas] == ["0.001", "0.01", "0.1", "0.316", "1"]
    assert all(cfg.DELTA_GRID[index] == delta for index, _, delta in deltas)
    const = json.loads(json.dumps(driver.constants()))
    assert const["TOPIC_CLUSTERS"] == 8 and const["NEW_DOCUMENT_FRACTION"] == 0.125 and const["SHORT_CHUNK_CHARS"] == 150
    assert const["TOPIC_KMEANS_SEED"] == 0 and const["RECALIBRATION_FRACTION"] == 0.5
    assert const["CONTEXT_PERTURBATION"] in cfg.PERTURBATIONS and const["CONTEXT_DELTA_INDICES"] == [4, 8, 12, 14, 16]
    assert list(driver.RUNGS) == ["documents", "topics", "long", "short", "corpus"]
    assert not any(name.startswith("_") for name in const)


# --- building the ladder -----------------------------------------------------------


def test_split_units_takes_whole_units_until_the_share_is_reached():
    driver = load_driver()
    units = np.repeat(np.arange(40), np.random.default_rng(0).integers(1, 9, size=40))
    first, rest = driver.split_units(units, 0.25, np.random.default_rng(1))
    assert not set(units[first]) & set(units[rest])
    assert sorted(np.r_[first, rest]) == list(range(units.size))
    # the unit that reaches the share is the last one taken
    assert 0.25 * units.size <= first.size < 0.25 * units.size + 8
    again, _ = driver.split_units(units, 0.25, np.random.default_rng(1))
    assert np.array_equal(first, again)
    # one unit stays on each side whatever the share
    all_but_one, rest = driver.split_units(np.array([0, 0, 0, 1, 2]), 1.0, np.random.default_rng(2))
    assert all_but_one.size >= 2 and rest.size >= 1
    with pytest.raises(ValueError):
        driver.split_units(np.zeros(5, dtype=int), 0.5, np.random.default_rng(0))


def test_topic_clusters_keep_units_whole_and_are_numbered_by_size():
    driver = load_driver()
    rng = np.random.default_rng(2)
    centres = 6.0 * rng.normal(size=(3, 10))
    topic_of_unit = np.repeat(np.arange(3), (30, 20, 10))
    units = np.repeat(np.arange(60), 4)
    emb = centres[topic_of_unit[units]] + rng.normal(size=(240, 10))
    labels = driver.topic_clusters(emb, units, n_clusters=3)
    # the largest topic is cluster 0, and no unit is split
    assert np.array_equal(labels, topic_of_unit[units])
    assert np.array_equal(labels, driver.topic_clusters(emb, units, n_clusters=3))
    centroids = driver.unit_centroids(emb, units)
    assert centroids.shape == (60, 10) and np.allclose(np.linalg.norm(centroids, axis=1), 1.0)
    # nine units give at most three clusters, four units give none
    few = driver.topic_clusters(emb[:36], units[:36])
    assert few is not None and few.max() + 1 <= 3
    assert all(np.unique(few[units[:36] == u]).size == 1 for u in range(9))
    assert driver.topic_clusters(emb[:16], units[:16]) is None


def make_corpus(driver, rng, n_docs: int = 48, per_doc: int = 5, with_text: bool = True, name: str = "home"):
    emb, docs = clustered(rng, n_docs, per_doc, dim=6)
    lengths = np.where(np.arange(docs.size) % per_doc == 0, 40, 400) if with_text else None
    return driver.Corpus(name=name, embeddings=f"{name}.npy", chunks=f"{name}.jsonl", emb=emb, units=docs, unit="document",
                         lengths=lengths, precision="f64", topics=np.repeat(np.arange(4), n_docs // 4)[docs])


def test_scenarios_put_aside_what_they_name():
    driver = load_driver()
    rng = np.random.default_rng(3)
    home, other = make_corpus(driver, rng), make_corpus(driver, rng, n_docs=20, name="other")
    inside, drifts = driver.scenario(home, None, "documents", None, seed=3)
    (documents,) = drifts
    held = set(documents.units)
    assert documents.rung == "documents" and not held & set(home.units[inside])
    assert inside.size + documents.vectors.shape[0] == home.units.size
    assert documents.vectors.shape[0] >= driver.NEW_DOCUMENT_FRACTION * home.units.size
    # another seed puts other documents aside
    assert set(driver.scenario(home, None, "documents", None, seed=4)[1][0].units) != held
    # with a second corpus the same fit scores it as a whole
    _, both = driver.scenario(home, other, "documents", None, seed=3)
    assert [d.rung for d in both] == ["documents", "corpus"] and both[1].vectors is other.emb
    assert len({d.stream for d in both}) == 2
    # the format rung keeps long chunks on the calibration side and scores both classes of the same documents
    inside_long, (long, short) = driver.scenario(home, None, "length", None, seed=3)
    assert set(inside_long) <= set(inside) and np.all(home.lengths[inside_long] >= driver.SHORT_CHUNK_CHARS)
    assert (long.rung, short.rung) == ("long", "short") and set(long.units) == set(short.units) == held
    assert long.vectors.shape[0] == 4 * len(held) and short.vectors.shape[0] == len(held)
    # a topic cluster is put aside as a whole
    inside_topics, (cluster,) = driver.scenario(home, None, "topics", 2, seed=3)
    assert cluster.rung == "topics" and np.all(home.topics[inside_topics] != 2)
    assert cluster.vectors.shape[0] == int(np.sum(home.topics == 2))
    with pytest.raises(ValueError):
        driver.scenario(home, None, "pages", None, seed=0)


def test_plan_lists_every_fit_and_says_why_a_rung_is_not_run():
    driver = load_driver()
    rng = np.random.default_rng(4)
    home = make_corpus(driver, rng)
    tasks, skipped = driver.plan([home], driver.OPTIONAL_RUNGS, n_splits=2)
    assert tasks.count((0, "documents", None, 0)) == 1 and (0, "length", None, 1) in tasks
    assert sum(kind == "topics" for _, kind, _, _ in tasks) == 4 * 2
    assert skipped == [{"corpus": "one corpus was given"}]
    no_text = make_corpus(driver, rng, with_text=False, name="b")
    no_text.topics = None
    tasks, skipped = driver.plan([home, no_text], ("topics", "length", "corpus"), n_splits=1)
    assert [t for t in tasks if t[0] == 1] == [(1, "documents", None, 0)]
    assert "no text" in skipped[1]["length"] and "clusters" in skipped[1]["topics"] and "corpus" not in skipped[1]
    all_short = make_corpus(driver, rng, name="c")
    all_short.lengths = np.full(all_short.units.size, 30)
    assert "shorter than 150" in driver.plan([all_short], ("length",), n_splits=1)[1][0]["length"]
    # a cluster that leaves fewer than three units outside cannot be held out
    lopsided = make_corpus(driver, rng, name="d")
    lopsided.topics = np.where(lopsided.units < 46, 0, 1)
    tasks, skipped = driver.plan([lopsided], ("topics",), n_splits=1)
    assert (0, "topics", 1, 0) in tasks and (0, "topics", 0, 0) not in tasks and "only 2 units" in skipped[0]["topics/1"]
    assert driver.plan([home], (), n_splits=3)[0] == [(0, "documents", None, seed) for seed in range(3)]


def test_legacy_pair_can_be_switched_off():
    driver = load_driver()
    driver._STATE.update(skip_legacy=True, precision="f32")
    units, not_applicable = driver.make_units(0, 100, 8)
    names = [name for unit in units for name in unit.names]
    assert "iforest" not in names and "ocsvm" not in names and {"knn1", "pca", "norm", "minor1"} <= set(names)
    assert "switched off" in not_applicable["iforest"] and "switched off" in not_applicable["ocsvm"]
    assert "not float16-exact" in not_applicable["division"]
    driver._STATE.update(skip_legacy=False)
    units, not_applicable = driver.make_units(0, 100, 8)
    assert {"iforest", "ocsvm"} <= {name for unit in units for name in unit.names} and "iforest" not in not_applicable


# --- statistics of one split ---------------------------------------------------------


def test_weighted_transform_agrees_with_the_public_one():
    driver = load_driver()
    rng = np.random.default_rng(5)
    cal = rng.normal(size=50)
    values = 2.0 * rng.normal(size=30)
    order = np.argsort(cal)
    assert np.allclose(driver.pit_rows(values, cal[order], np.ones((1, 50)))[0], ek.pit_fold(values, cal))
    # integer weights stand for a resampled calibration set
    weights = rng.integers(0, 3, size=50)
    weights[[cal.argmin(), cal.argmax()]] = 1
    resampled = driver.pit_rows(values, cal[order], weights[order][None, :].astype(float))[0]
    assert np.allclose(resampled, ek.pit_fold(values, np.repeat(cal, weights)))


def test_flagged_rates_follow_the_support_rule_and_the_conformal_threshold():
    driver = load_driver()
    rng = np.random.default_rng(6)
    cal = rng.normal(size=400)
    scores = rng.normal(size=300) + 1.0
    cal_w, w = np.ones((3, 400)), np.ones((3, 300))
    out = driver.flagged_rates(cal, cal_w, scores, w, fpr_levels=(0.05, 0.01), support=10)
    assert set(out) == {"0.05"}  # 1% needs 1,000 vectors on each side
    descending = np.sort(cal)[::-1]
    one, two = out["0.05"]["one"], out["0.05"]["two"]
    assert one["count"] == int(np.sum(scores > descending[math.floor(0.05 * 401) - 1])) and one["n"] == 300
    assert one["rate"] == pytest.approx(one["count"] / 300) and 0.15 < one["rate"] < 0.40
    high, low = descending[math.floor(0.025 * 401) - 1], descending[::-1][math.floor(0.025 * 401) - 1]
    assert two["count"] == int(np.sum((scores > high) | (scores < low)))
    # with unit weights every replicate is the sample itself
    assert np.allclose(one["rep"], one["rate"]) and one["rep"].shape == (3,)
    # scores that moved down are seen by the two-sided rule only
    down = driver.flagged_rates(cal, cal_w, scores - 5.0, w, fpr_levels=(0.05,), support=10)["0.05"]
    assert down["one"]["count"] == 0 and down["two"]["rate"] > 0.9
    # the frozen support applies unless another is given: 400 vectors support no level
    assert driver.flagged_rates(cal, cal_w, scores, w) == {}
    assert driver.flagged_rates(cal, cal_w, scores[:150], w[:, :150], fpr_levels=(0.05,), support=10) == {}
    # weights on the scored vectors move the replicate rates
    flagged = scores > descending[math.floor(0.05 * 401) - 1]
    only_flagged = np.r_[np.ones((1, 300)), flagged[None, :].astype(float)]
    rep = driver.flagged_rates(cal, np.ones((2, 400)), scores, only_flagged, fpr_levels=(0.05,), support=10)["0.05"]["one"]["rep"]
    assert rep[0] == pytest.approx(one["rate"]) and rep[1] == pytest.approx(1.0)


def test_drift_statistics_are_the_protocol_statistics_of_two_unpaired_sets():
    driver = load_driver()
    rng = np.random.default_rng(7)
    cal, reference, drift = rng.normal(size=60), rng.normal(size=45), rng.normal(size=80) + 0.4
    units = (np.repeat(np.arange(20), 3), np.repeat(np.arange(15), 3), np.repeat(np.arange(20), 4))
    cal_w, ref_w, drift_w = (ek.unit_weights(u, int(u.max()) + 1, 6, rng) for u in units)
    out = driver.drift_statistics(cal, reference, drift, cal_w, ref_w, drift_w, fpr_levels=(0.05,), support=2)
    assert out["a_plus"] == ek.auc_plus(reference, drift) and out["a_fold"] == ek.auc_fold(reference, drift, cal)
    assert out["a_plus"] > 0.5 and not out["constant"] and set(out["flagged"]) == {"0.05"}
    # replicate r is the statistic of the three resampled sets
    for r in range(6):
        resampled = [np.repeat(x, w[r].astype(int)) for x, w in ((reference, ref_w), (drift, drift_w), (cal, cal_w))]
        assert out["rep_plus"][r] == pytest.approx(ek.auc_plus(resampled[0], resampled[1]), abs=1e-6)
        assert out["rep_fold"][r] == pytest.approx(ek.auc_fold(*resampled), abs=1e-6)
    blind = driver.drift_statistics(cal, np.zeros(5), np.zeros(8), cal_w, np.ones((6, 5)), np.ones((6, 8)), fpr_levels=())
    assert blind["constant"] and blind["a_plus"] == 0.5 and np.all(blind["rep_plus"] == 0.5) and blind["flagged"] == {}


def test_interval_of_an_unpaired_comparison_covers_a_known_auc():
    """Document-clustered scores with a known shift between two sets of documents: about 95% of the intervals hold the truth."""
    driver = load_driver()
    rng = np.random.default_rng(8)
    n_docs, per_doc, shift, sd_doc, sd_record = 60, 5, 0.5, 0.7, 0.7
    truth = stats.norm.cdf(shift / math.sqrt(2 * sd_doc**2 + 2 * sd_record**2))
    docs = np.repeat(np.arange(n_docs), per_doc)

    def draw():
        return sd_doc * rng.normal(size=n_docs)[docs] + sd_record * rng.normal(size=docs.size)

    covered, trials = 0, 150
    for _ in range(trials):
        weights = [ek.unit_weights(docs, n_docs, 80, rng) for _ in range(3)]
        out = driver.drift_statistics(draw(), draw(), draw() + shift, *weights, fpr_levels=())
        lo, hi = ek.interval(out["rep_plus"])
        covered += lo <= truth <= hi
    assert 0.88 <= covered / trials <= 1.0


def test_no_drift_meets_the_level_and_a_shift_inflates_it(monkeypatch):
    driver = load_driver()
    monkeypatch.setattr(cfg, "FPR_SUPPORT", 20)  # 5% then needs 400 vectors, 1% needs 2,000
    rng = np.random.default_rng(9)
    inside, units = clustered(rng, 900, 4)
    fresh, fresh_units = clustered(rng, 500, 4)
    moved = fresh + np.array([1.0, 0.0, 0.0])
    drifts = [driver.DriftSet("documents", fresh, fresh_units), driver.DriftSet("corpus", moved, fresh_units)]
    out = driver.evaluate_split(inside, units, drifts, seed=0, n_bootstrap=40, unit_factory=first_units)
    assert out["names"] == ["first"] and out["sizes"]["fit"] + out["sizes"]["cal"] + out["sizes"]["test"] == 3600
    assert out["drift_sizes"] == {"documents": {"vectors": 2000, "units": 500}, "corpus": {"vectors": 2000, "units": 500}}
    same, far = out["drift"]["documents"]["first"], out["drift"]["corpus"]["first"]
    # exchangeable documents: no shift, and the nominal rate within its interval
    lo, hi = ek.interval(same["rep_plus"])
    assert lo < 0.5 < hi and abs(same["a_plus"] - 0.5) < 0.04 and abs(same["a_fold"] - 0.5) < 0.04
    assert set(same["flagged"]) == {"0.05"}
    for side in ("one", "two"):
        point = same["flagged"]["0.05"][side]
        lo, hi = ek.interval(point["rep"])
        assert lo <= 0.05 <= hi and point["rate"] == pytest.approx(0.05, abs=0.02) and point["count"] == round(point["rate"] * 2000)
        assert point["rep"].std() > 0  # documents and thresholds are redrawn
    # a shifted clean population: scores move up and the realised rate is several times the nominal one
    sd = math.sqrt(1.0 + 0.3**2)
    expected = 1.0 - stats.norm.cdf(stats.norm.ppf(0.95) - 1.0 / sd)
    assert far["a_plus"] == pytest.approx(stats.norm.cdf(1.0 / (sd * math.sqrt(2.0))), abs=0.03)
    assert far["flagged"]["0.05"]["one"]["rate"] == pytest.approx(expected, abs=0.04)
    assert ek.interval(far["flagged"]["0.05"]["one"]["rep"])[0] > 0.15
    # the reference column is the protocol's own realised rate on the clean test fold
    reference = out["reference"]["first"]["0.05"]
    for key, cells in out["context"].items():
        for side in ("one", "two"):
            point = cells["first"]["flagged"]["0.05"][side]
            assert point["clean_rate"] == pytest.approx(reference[side]["rate"]), key
            assert np.allclose(point["clean_rep"], reference[side]["rep"])
    # context modifications: nothing to see at the smallest displacement, a wider score distribution at the largest
    assert abs(out["context"]["0.001"]["first"]["a_plus"] - 0.5) < 0.01 and out["context"]["1"]["first"]["a_fold"] > 0.53
    assert list(out["context"]) == ["0.001", "0.01", "0.1", "0.316", "1"]
    # null control of the protocol
    assert abs(out["null"]["first"]["a_plus"] - 0.5) < 0.05 and out["null"]["first"]["rep_plus"].shape == (40,)
    # thresholds taken from drifted clean data bring the rate of drifted clean vectors back to the level
    sizes = out["recal_sizes"]["corpus"]
    assert sizes["cal"] + sizes["test"] == 2000 and sizes["cal_units"] + sizes["test_units"] == 500
    assert sizes["cal"] == pytest.approx(1000, abs=4)
    again = out["recal"]["corpus"]["0.001"]["first"]["flagged"]["0.05"]["one"]
    assert again["clean_rate"] == pytest.approx(0.05, abs=0.025) and again["n"] == sizes["test"]
    assert out["recal"]["corpus"]["1"]["first"]["a_fold"] > 0.53


def test_max_test_bounds_reference_and_drift_sets_and_empty_sets_are_left_out():
    driver = load_driver()
    rng = np.random.default_rng(10)
    inside, units = clustered(rng, 60, 4)
    fresh, fresh_units = clustered(rng, 40, 4)
    drifts = [driver.DriftSet("documents", fresh, fresh_units), driver.DriftSet("short", fresh[:0], fresh_units[:0]),
              driver.DriftSet("long", fresh[:4], fresh_units[:4])]
    out = driver.evaluate_split(inside, units, drifts, seed=1, n_bootstrap=10, max_fit=50, max_cal=30, max_test=25,
                                unit_factory=first_units)
    assert (out["sizes"]["fit"], out["sizes"]["cal"], out["sizes"]["test"]) == (50, 30, 25)
    assert out["drift_sizes"]["documents"]["vectors"] == 25 and "short" not in out["drift"]
    # a single unit cannot be split for re-calibration
    assert "long" in out["drift"] and "long" not in out["recal"] and "documents" in out["recal"]
    assert out["drift"]["documents"]["first"]["flagged"] == {}  # sets of this size support no fixed rate
    again = driver.evaluate_split(inside, units, drifts, seed=1, n_bootstrap=10, max_fit=50, max_cal=30, max_test=25,
                                  unit_factory=first_units)
    assert again["drift"]["documents"]["first"]["a_plus"] == out["drift"]["documents"]["first"]["a_plus"]
    assert np.array_equal(again["drift"]["documents"]["first"]["rep_fold"], out["drift"]["documents"]["first"]["rep_fold"])


# --- aggregation -------------------------------------------------------------------------


def test_shift_ranges_and_comparisons():
    driver = load_driver()
    up = {"a_plus": 0.62, "a_fold": 0.55, "interval": {"a_plus": [0.58, 0.66], "a_fold": [0.49, 0.60]}}
    down = {"a_plus": 0.30, "a_fold": 0.50, "interval": {"a_plus": [0.25, 0.36], "a_fold": [0.47, 0.53]}}
    none = {"a_plus": 0.51, "a_fold": 0.50, "interval": {"a_plus": [0.47, 0.55], "a_fold": [0.46, 0.53]}}
    bare = {"a_plus": 0.70, "a_fold": 0.50, "interval": None}
    assert driver.shift_range(up) == pytest.approx({"value": 0.12, "low": 0.08, "high": 0.16})
    assert driver.shift_range(down) == pytest.approx({"value": 0.20, "low": 0.14, "high": 0.25})
    # both intervals hold 0.5: no shift is established
    assert driver.shift_range(none) == pytest.approx({"value": 0.01, "low": 0.0, "high": 0.05})
    assert driver.shift_range(bare) == {"value": pytest.approx(0.2), "low": None, "high": None}
    ranges = {name: driver.shift_range(row) for name, row in (("up", up), ("down", down), ("none", none), ("bare", bare))}
    assert driver.compare_shifts(ranges["up"], ranges["none"]) == "drift"
    assert driver.compare_shifts(ranges["none"], ranges["up"]) == "modification"
    assert driver.compare_shifts(ranges["up"], ranges["down"]) == "unseparated"
    assert driver.compare_shifts(ranges["bare"], ranges["up"]) is None and driver.compare_shifts(ranges["up"], ranges["bare"]) is None
    assert driver.verdict_words({"0.001": "drift", "0.01": "drift"}) == "larger than every modification shown"
    assert driver.verdict_words({"0.001": "modification", "0.01": "modification"}) == "smaller than every modification shown"
    assert driver.verdict_words({"0.001": "unseparated"}) == "not separated from any modification shown"
    mixed = driver.verdict_words({"0.001": "drift", "0.01": "drift", "0.1": "unseparated", "1": "modification"})
    assert mixed == "larger than delta = 0.001, 0.01; not separated from delta = 0.1; smaller than delta = 1"
    assert "no decision" in driver.verdict_words({"0.001": None, "0.01": None})
    # several topic clusters: the verdict of more than half of the clusters that have one
    counts = {"0.001": {"drift": 5, "unseparated": 1, "modification": 0}, "0.1": {"drift": 3, "unseparated": 3, "modification": 0},
              "1": {"drift": 0, "unseparated": 2, "modification": 4}}
    assert driver.majority_words(counts) == ("in more than half of the clusters: larger than delta = 0.001; smaller than delta = 1; "
                                             "no majority at delta = 0.1")
    assert "no decision" in driver.majority_words({"1": dict.fromkeys(driver.VERDICTS, 0)})


def _split_stats(rng, a_plus: float, count: int, levels=("0.05",)):
    point = {"count": count, "n": 100, "rate": count / 100, "rep": (count / 100 + 0.01 * rng.normal(size=30)).astype(np.float32)}
    reps = (a_plus + 0.01 * rng.normal(size=30)).astype(np.float32)
    return {"a_plus": a_plus, "a_fold": 0.5, "rep_plus": reps, "rep_fold": np.full(30, 0.5, dtype=np.float32), "constant": False,
            "flagged": {alpha: {"one": dict(point), "two": dict(point)} for alpha in levels}}


def test_rows_pool_splits_keep_counts_and_report_a_level_only_when_every_split_supports_it():
    driver = load_driver()
    rng = np.random.default_rng(11)
    per_split = [_split_stats(rng, 0.60, 5, levels=("0.05", "0.01")), _split_stats(rng, 0.64, 9)]
    row = driver.summarise_rows(per_split, n_units=200, row_units=40.0, family=3)
    assert row["a_plus"] == pytest.approx(0.62) and row["n_splits"] == 2 and not row["identical"]
    lo, hi = row["interval"]["a_plus"]
    assert lo < 0.60 and hi > 0.64 and row["shift"]["low"] == pytest.approx(lo - 0.5)
    assert set(row["flagged"]) == {"0.05"}
    one = row["flagged"]["0.05"]["one"]
    assert (one["count"], one["n"], one["n_splits"]) == (14, 200, 2) and one["rate"] == pytest.approx(0.07)
    assert one["interval"][0] < 0.05 < 0.09 < one["interval"][1] and one["splits"] == pytest.approx([0.05, 0.07, 0.09])
    assert row["decision"]["0.75"] == {"detected": False, "how": None, "at_chance": False}
    # too few units: the spread over splits instead of an interval, and no decision
    few = driver.summarise_rows(per_split, n_units=9, row_units=3.0, family=3)
    assert few["interval"] is None and "decision" not in few and few["shift"]["low"] is None
    assert few["flagged"]["0.05"]["one"]["interval"] is None and few["flagged"]["0.05"]["one"]["count"] == 14
    spread = driver.rows_spread([row, driver.summarise_rows([_split_stats(rng, 0.80, 20, levels=())], 200, 40.0, 3)])
    assert spread["a_plus"] == pytest.approx({"median": 0.71, "min": 0.62, "max": 0.80, "n": 2})
    assert spread["flagged"]["0.05"]["one"]["n"] == 1  # one of the two clusters supports the level


def test_cells_print_rates_with_counts_and_statistics_with_intervals():
    driver = load_driver()
    point = {"rate": 0.079, "count": 158, "n": 2000, "interval": [0.052, 0.110], "splits": [0.06, 0.08, 0.10],
             "clean_rate": 0.049, "clean_interval": [0.04, 0.06]}
    assert driver._rate_cell(point) == "7.9% (158/2000) [5.2%, 11.0%]"
    assert driver._rate_cell({**point, "interval": None}) == "7.9% (158/2000) (6.0%–10.0%)"
    assert driver._rate_cell(point, clean=True) == "4.9% [4.0%, 6.0%]" and driver._rate_cell(None) == "n/s"
    row = {"identical": False, "a_plus": 0.5123, "a_fold": 0.9, "a_plus_splits": [0.4, 0.5, 0.6], "interval": None}
    assert driver._auc_cell(row, "a_plus") == "0.512 (0.400–0.600)" and driver._auc_cell(None, "a_plus") == "n/a"
    row = {"identical": False, "a_plus": 1.0, "a_fold": 0.9, "interval": {"a_plus": [1.0, 1.0], "a_fold": [0.8, 0.95]}, "degenerate": True}
    assert driver._auc_cell(row, "a_plus") == "1.000†" and driver._auc_cell(row, "a_fold") == "0.900 [0.800, 0.950]"
    assert driver._auc_cell({"identical": True}, "a_plus") == "=" and driver._decision_cell({"identical": True}) == "="
    assert driver._spread_cell({"median": 0.5, "min": 0.25, "max": 0.75}) == "0.500 (0.250–0.750)" and driver._spread_cell(None) == "n/s"
    decided = {"identical": False, "decision": {"0.75": {"detected": True, "how": "plus", "at_chance": False}}}
    assert driver._decision_cell(decided) == "separated at 0.75 (plus)"
    decided["decision"]["0.75"] = {"detected": False, "how": None, "at_chance": True}
    assert driver._decision_cell(decided) == "within 0.05 of 0.5"
    assert driver._decision_cell({"identical": False}) == "no decision"
    safe = driver._json_safe({"a": np.float32(1.5), "b": np.int64(3), "c": np.bool_(True), "d": np.array([1.0, np.inf]),
                              "e": (float("nan"), -math.inf), 5: "five"})
    assert safe == {"a": 1.5, "b": 3, "c": True, "d": [1.0, "inf"], "e": [None, "-inf"], "5": "five"}
    json.dumps(safe, allow_nan=False)


# --- the driver end to end ----------------------------------------------------------------


def write_corpus(directory: Path, name: str, emb: np.ndarray, doc_ids, texts) -> list[str]:
    np.save(directory / f"emb_{name}.npy", emb.astype(np.float32).astype(np.float64))
    with (directory / f"chunks_{name}.jsonl").open("w", encoding="utf-8") as f:
        for idx, (doc_id, text) in enumerate(zip(doc_ids, texts, strict=True)):
            f.write(json.dumps({"idx": idx, "doc_id": str(doc_id), "text": text}) + "\n")
    return [str(directory / f"emb_{name}.npy"), str(directory / f"chunks_{name}.jsonl")]


def two_corpora(directory: Path) -> tuple[list[str], list[str]]:
    """Abstracts in three topics with a short title chunk each, and near-duplicate question pairs from elsewhere."""
    rng = np.random.default_rng(13)
    dim = 12
    topic_centres = 4.0 * rng.normal(size=(3, dim))
    # 300 documents: the 1/8 of them put aside for the baseline rung is 38 units, enough for an interval
    doc_centres = topic_centres[np.repeat(np.arange(3), 100)] + 0.5 * rng.normal(size=(300, dim))
    docs = np.repeat(np.arange(300), 5)
    abstracts = doc_centres[docs] + 0.5 * rng.normal(size=(1500, dim))
    title = np.arange(1500) % 5 == 0
    abstracts[title] += 2.0
    texts = ["title " * 5 if t else "body " * 60 for t in title]
    first = write_corpus(directory, "abstracts", abstracts, [f"doc{d}" for d in docs], texts)
    base = 4.0 * rng.normal(size=(200, dim)) + 12.0 * np.eye(dim)[0]
    questions = np.repeat(base, 2, axis=0) + 0.01 * rng.normal(size=(400, dim))
    second = write_corpus(directory, "questions", questions, range(400), ["a question?"] * 400)
    return first, second


def test_driver_runs_the_ladder_in_both_directions(tmp_path, monkeypatch):
    driver = load_driver()
    (emb_a, chunks_a), (emb_b, chunks_b) = two_corpora(tmp_path)
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(driver, "TOPIC_CLUSTERS", 3)
    assert driver.main(["--label", "pair", "--embeddings", emb_a, "--chunks", chunks_a, "--name", "abstracts",
                        "--embeddings-b", emb_b, "--chunks-b", chunks_b, "--name-b", "questions", "--cluster-documents-b",
                        "--splits", "2", "--bootstrap", "20", "--fpr-support", "3", "--skip-legacy"]) == 0
    assert cfg.FPR_SUPPORT == 100  # the override does not outlive the run
    (out,) = (tmp_path / "results" / "drift" / "pair").iterdir()
    text = (out / "summary.json").read_text()
    summary = json.loads(text)
    assert "NaN" not in text and "Infinity" not in text

    # provenance: configuration, commit, the driver's constants and every deviation
    assert summary["config"]["SPLIT_FRACTIONS"] == [0.5, 0.2, 0.3] and summary["config"]["FPR_SUPPORT"] == 3
    assert set(summary["git"]) == {"commit", "dirty"} and len(summary["driver_sha256"]) == 64
    assert summary["constants"]["TOPIC_CLUSTERS"] == 3 and summary["constants"]["SEED_HOLDOUT"] == 50_000
    assert summary["overrides"] == "splits = 2, bootstrap replicates = 20, FPR_SUPPORT (frozen value 100) = 3"
    assert summary["fpr_support"] == 3 and summary["context_deltas"] == pytest.approx([1e-3, 1e-2, 1e-1, 10**-0.5, 1.0])
    assert summary["storage"] == "f32" and summary["skip_legacy"] and "switched off" in summary["not_applicable"]["iforest"]
    first, second = summary["corpora"]
    assert (first["n_vectors"], first["n_units"], first["unit"]) == (1500, 300, "document")
    # every question pair is one unit; pairs that happen to be close are chained into larger ones, as the protocol does
    expected = np.unique(ek.cluster_groups(np.load(emb_b), cfg.CLUSTER_THRESHOLD)).size
    assert second["n_units"] == expected and 150 <= expected <= 200 and second["unit"].startswith("near-duplicate cluster")
    assert first["topics"]["records"] == [500, 500, 500] and first["length"]["short_share"] == pytest.approx(0.2)

    home, back = summary["homes"]
    assert (home["name"], home["other"], back["name"]) == ("abstracts", "questions", "abstracts"[:0] + "questions")
    assert list(home["rungs"]) == ["documents", "topics/1", "topics/2", "topics/3", "long", "short", "corpus"]
    assert list(back["rungs"]) == ["documents", "topics/1", "topics/2", "topics/3", "corpus"]
    assert "shorter than 150" in back["skipped"]["length"] and home["skipped"] == {}
    assert home["rungs"]["corpus"]["scenario"] == "documents" and home["rungs"]["short"]["scenario"] == "length"
    assert home["scenarios"]["documents"]["n_splits"] == 2 and "minor1" in home["scenarios"]["documents"]["detectors"]
    assert home["rungs"]["corpus"]["sizes"] == {"vectors": 400, "units": second["n_units"]}

    rows = {key: entry["detectors"]["knn1"] for key, entry in home["rungs"].items()}
    # the baseline: new documents of the same corpus are not told apart from the reference fold
    lo, hi = rows["documents"]["interval"]["a_plus"]
    assert lo < 0.5 < hi and rows["documents"]["shift"]["low"] == 0.0
    baseline = rows["documents"]["flagged"]["0.05"]["one"]
    assert baseline["n"] == 2 * home["rungs"]["documents"]["sizes"]["vectors"]
    assert baseline["count"] == round(baseline["rate"] * baseline["n"])
    assert baseline["rate"] < 0.25 and "0.01" not in rows["documents"]["flagged"]
    # every held-out topic, the short chunks and the other corpus are
    assert all(rows[f"topics/{c}"]["a_plus"] > 0.9 for c in (1, 2, 3))
    assert rows["short"]["a_plus"] > rows["long"]["a_plus"] + 0.2 and rows["short"]["flagged"] == {}  # 38 short chunks per split
    far = rows["corpus"]
    assert far["a_plus"] > 0.99 and far["flagged"]["0.05"]["one"]["rate"] > 0.95 and far["flagged"]["0.05"]["one"]["interval"][0] > 0.9
    assert far["decision"]["0.75"]["detected"] and not rows["documents"]["decision"]["0.75"]["detected"]
    # the grid check gives every float32 vector the same score: no shift, nothing flagged
    assert home["rungs"]["corpus"]["detectors"]["grid"]["identical"]
    assert home["rungs"]["corpus"]["detectors"]["grid"]["flagged"]["0.05"]["one"]["count"] == 0

    # context modifications and the comparison with the drift
    context = home["scenarios"]["documents"]["context"]
    assert list(context) == ["0.001", "0.01", "0.1", "0.316", "1"] and context["1"]["knn1"]["a_plus"] > 0.95
    assert abs(context["0.001"]["knn1"]["a_plus"] - 0.5) < 0.02
    assert context["1"]["knn1"]["flagged"]["0.05"]["one"]["rate"] > 0.9
    reference = home["scenarios"]["documents"]["reference"]["knn1"]["0.05"]["one"]
    assert context["1"]["knn1"]["flagged"]["0.05"]["one"]["clean_rate"] == pytest.approx(reference["rate"])
    verdicts = home["rungs"]["corpus"]["comparison"]["knn1"]
    assert verdicts["0.001"] == "drift" and verdicts["0.01"] == "drift" and verdicts["1"] != "drift"
    assert home["rungs"]["documents"]["comparison"]["knn1"]["1"] == "modification"
    assert home["rungs"]["documents"]["comparison"]["knn1"]["0.001"] in ("unseparated", "modification")
    together = home["topics"]["detectors"]["knn1"]
    assert home["topics"]["clusters"] == ["topics/1", "topics/2", "topics/3"] and together["a_plus"]["min"] > 0.9
    assert together["comparison"]["0.001"] == {"drift": 3, "unseparated": 0, "modification": 0}
    assert together["decision"] == {"n": 3, "detected": 3, "at_chance": 0}
    assert together["flagged"]["0.05"]["one"]["n"] == 3 and together["flagged"]["0.05"]["one"]["min"] > 0.5

    # after re-calibration on drifted clean data the level is met again; the modification is still seen, but less
    # clearly than on the home corpus, because the far corpus already sits where the neighbour distance is large
    recal = home["rungs"]["corpus"]["recal"]
    assert home["rungs"]["corpus"]["recal_sizes"]["cal"] + home["rungs"]["corpus"]["recal_sizes"]["test"] == 400
    assert 0.7 < recal["1"]["knn1"]["a_plus"] < context["1"]["knn1"]["a_plus"]
    assert recal["1"]["knn1"]["interval"]["a_plus"][0] > 0.6 and abs(recal["0.001"]["knn1"]["a_plus"] - 0.5) < 0.02
    assert recal["0.001"]["knn1"]["flagged"]["0.05"]["one"]["clean_rate"] < 0.2
    assert recal["1"]["knn1"]["flagged"]["0.05"]["one"]["rate"] > 2 * recal["1"]["knn1"]["flagged"]["0.05"]["one"]["clean_rate"]
    assert together["recal"]["1"]["a_plus"]["median"] > 0.8 and together["recal"]["0.001"]["a_plus"]["max"] < 0.52

    # the other direction is a fit of its own
    assert back["rungs"]["corpus"]["sizes"] == {"vectors": 1500, "units": 300}
    assert back["rungs"]["corpus"]["detectors"]["knn1"]["a_plus"] > 0.8
    assert back["rungs"]["documents"]["detectors"]["knn1"]["flagged"] == {}  # 50 records put aside support no level

    report = (out / "report.md").read_text()
    for heading in ("## 0. Corpora", "## 1. Detectors fitted and calibrated on `abstracts`", "### 1.2 Realised false-positive rate",
                    "### 1.3 Score shift", "### 1.4 Topic clusters one by one", "### 1.5 Context",
                    "### 1.6 Does benign drift shift the scores more", "### 1.7 After re-calibration",
                    "## 2. Detectors fitted and calibrated on `questions`", "### 2.7 After re-calibration"):
        assert heading in report
    assert "**Deviations from the frozen configuration**" in report and "upper bound" in report
    assert "k-means with k = 3, seed 0" in report and "Not run: `length`" in report
    assert "larger than every modification shown" in report or "larger than delta = 0.001" in report
    lowered = report.lower()
    for phrase in ("undetectable", "at chance", "the only", "capacity", "nan"):
        assert phrase not in lowered, phrase


def test_driver_on_one_small_corpus_gives_no_interval_and_keeps_the_legacy_pair(tmp_path, monkeypatch):
    driver = load_driver()
    rng = np.random.default_rng(14)
    emb, docs = clustered(rng, 9, 8, dim=6)
    emb_path, chunks_path = write_corpus(tmp_path, "tiny", emb, docs, ["body " * 60] * docs.size)
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    assert driver.main(["--label", "tiny", "--embeddings", emb_path, "--chunks", chunks_path, "--splits", "2", "--bootstrap", "10",
                        "--rungs"]) == 0
    (out,) = (tmp_path / "results" / "drift" / "tiny").iterdir()
    summary = json.loads((out / "summary.json").read_text())
    (home,) = summary["homes"]
    assert summary["rungs"] == ["documents"] and list(home["rungs"]) == ["documents"] and home["topics"] is None
    assert summary["with_intervals"] == {"emb_tiny": False} and home["skipped"] == {}
    assert {"iforest", "ocsvm", "knn1"} <= set(home["scenarios"]["documents"]["detectors"])
    row = home["rungs"]["documents"]["detectors"]["iforest"]
    assert row["interval"] is None and "decision" not in row and row["flagged"] == {}
    assert home["rungs"]["documents"]["comparison"]["iforest"]["1"] is None
    report = (out / "report.md").read_text()
    assert "no decision, because a set has fewer than 30 units" in report and "not supported for any rung" in report
    assert "undetectable" not in report.lower() and "at chance" not in report.lower()
