# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the evaluation protocol (version 3) and its driver."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import special, stats
from sklearn.metrics import roc_auc_score

from analysis import eval_config as cfg
from analysis import evalkit as ek
from analysis.detectors.geometry import KNNDistanceDetector, MinorDirectionDetector
from analysis.detectors.invariants import RepeatedValueDetector

ROOT = Path(__file__).resolve().parents[2]


def corpus(n_docs: int = 40, per_doc: int = 6, dim: int = 24, seed: int = 0):
    """Clustered vectors: each document has its own centre."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_docs, dim))
    x = np.repeat(centres, per_doc, axis=0) + 0.3 * rng.normal(size=(n_docs * per_doc, dim))
    groups = np.repeat(np.arange(n_docs), per_doc)
    return x, groups


# --- configuration -------------------------------------------------------------


def test_config_is_frozen_as_specified_and_serialises():
    assert cfg.SPLIT_FRACTIONS == (0.5, 0.2, 0.3)
    assert len(cfg.DELTA_GRID) == 17
    assert cfg.DELTA_GRID[0] == pytest.approx(1e-4) and cfg.DELTA_GRID[-1] == pytest.approx(1.0)
    assert cfg.DELTA_GRID[4] == pytest.approx(1e-3)
    assert cfg.SCALES["sample"] == {"n_splits": 20, "n_bootstrap": 200}
    assert cfg.SCALES["large"] == {"n_splits": 10, "n_bootstrap": 100}
    as_json = json.loads(json.dumps(cfg.as_dict()))
    assert as_json["POOLED_SIZES"] == [100, 1000, 10000] and as_json["DETECTION_LEVEL"] == 0.75
    state = cfg.git_state(ROOT)
    assert set(state) == {"commit", "dirty"}


# --- splits ----------------------------------------------------------------------


def test_grouped_split_keeps_documents_together_and_covers_everything():
    _, groups = corpus()
    split = ek.grouped_split(groups, seed=3)
    parts = [set(groups[p]) for p in (split.fit, split.cal, split.test)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    assert sorted(np.r_[split.fit, split.cal, split.test]) == list(range(groups.size))
    shares = np.array([split.fit.size, split.cal.size, split.test.size]) / groups.size
    assert np.allclose(shares, cfg.SPLIT_FRACTIONS, atol=0.05)


def test_grouped_split_with_few_uneven_documents_leaves_no_part_empty():
    groups = np.array(["a"] * 30 + ["b"] * 2 + ["c"] * 1 + ["d"] * 1)
    for seed in range(20):
        split = ek.grouped_split(groups, seed)
        assert min(split.fit.size, split.cal.size, split.test.size) >= 1


def test_grouped_split_needs_three_groups():
    with pytest.raises(ValueError):
        ek.grouped_split(np.array([0, 0, 1, 1]), 0)


def test_chunk_level_split_ignores_documents():
    split = ek.chunk_level_split(68, seed=42)
    assert (split.fit.size, split.cal.size, split.test.size) == (34, 14, 20)
    assert sorted(np.r_[split.fit, split.cal, split.test]) == list(range(68))
    with pytest.raises(ValueError):
        ek.chunk_level_split(2, 0)


def test_cluster_groups_joins_near_duplicates_through_chains():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(6, 32))
    step = 0.2 * rng.normal(size=32)
    # records 0, 6, 7 form a chain: 0 ~ 6 and 6 ~ 7, while 0 and 7 are further apart
    x = np.vstack([base, base[0] + step, base[0] + 2 * step])
    cos = (x[0] @ x[7]) / (np.linalg.norm(x[0]) * np.linalg.norm(x[7]))
    cos_step = (x[0] @ x[6]) / (np.linalg.norm(x[0]) * np.linalg.norm(x[6]))
    threshold = (cos + cos_step) / 2
    labels = ek.cluster_groups(x, threshold=threshold, block=3)
    assert labels[0] == labels[6] == labels[7]
    assert len(set(labels[:6])) == 6
    # a document is never separated, whatever its vectors look like
    merged = ek.cluster_groups(x, threshold=threshold, groups=np.array([0, 1, 2, 3, 4, 4, 6, 7]), block=3)
    assert merged[4] == merged[5] and merged[0] == merged[7]
    assert len(set(merged)) == 5


# --- the two statistics --------------------------------------------------------------


def test_auc_plus_is_the_mann_whitney_probability():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=300), rng.normal(0.3, 1.0, 200)
    assert ek.auc_plus(a, b) == pytest.approx(roc_auc_score(np.r_[np.zeros(300), np.ones(200)], np.r_[a, b]))
    assert ek.auc_plus([0, 0, 0], [0, 0]) == 0.5
    with pytest.raises(ValueError):
        ek.auc_plus([], [1.0])


def test_pit_fold_is_distance_from_the_middle_of_the_calibration_scores():
    cal = np.arange(1.0, 101.0)
    u = ek.pit_fold(np.array([50.5, 1.0, 100.0, 25.5, 75.5]), cal)
    assert u[0] == pytest.approx(0.0)
    assert u[1] == pytest.approx(0.495) and u[2] == pytest.approx(0.495)
    assert u[3] == pytest.approx(0.25) and u[4] == pytest.approx(0.25)
    # outside the calibration range: ordered by distance, on both sides, above everything inside
    out = ek.pit_fold(np.array([101.0, 150.0, -49.0, 0.5]), cal)
    assert out[0] < out[1] and out[1] == pytest.approx(out[2]) and out[3] > 0.495
    # a skewed score is treated like a symmetric one
    rng = np.random.default_rng(1)
    skewed = rng.chisquare(4, size=4000)
    assert np.mean(ek.pit_fold(skewed[2000:], skewed[:2000])) == pytest.approx(0.25, abs=0.02)


def test_auc_fold_sees_what_the_one_sided_statistic_cannot():
    rng = np.random.default_rng(2)
    cal, clean = rng.normal(size=2000), rng.normal(size=1000)
    both_ways = clean * 3.0  # scores pushed away from the middle in both directions
    assert ek.auc_plus(clean, both_ways) == pytest.approx(0.5, abs=0.03)
    assert ek.auc_fold(clean, both_ways, cal) > 0.7
    too_typical = clean * 0.1  # scores pulled to the middle
    assert ek.auc_plus(clean, too_typical) == pytest.approx(0.5, abs=0.03)
    assert ek.auc_fold(clean, too_typical, cal) < 0.2
    shifted = clean + 1.0
    assert ek.auc_plus(clean, shifted) > 0.7


def test_weighted_auc_matches_brute_force_with_ties():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = 30
        clean, mod = rng.integers(0, 6, n).astype(float), rng.integers(1, 8, n).astype(float)
        w = rng.integers(0, 4, size=(4, n)).astype(float)
        doubled = np.c_[w, w]
        shared = ek.weighted_auc(np.r_[clean, mod], doubled, n)
        per_row = ek.weighted_auc(np.tile(np.r_[clean, mod], (4, 1)), doubled, n)
        for r in range(4):
            num = sum(w[r, i] * w[r, j] * ((mod[j] > clean[i]) + 0.5 * (mod[j] == clean[i])) for i in range(n) for j in range(n))
            assert shared[r] == pytest.approx(num / w[r].sum() ** 2)
            assert per_row[r] == pytest.approx(num / w[r].sum() ** 2)
    assert ek.weighted_auc(np.r_[clean, mod], np.ones((1, 2 * n)), n)[0] == pytest.approx(ek.auc_plus(clean, mod))
    assert np.isnan(ek.weighted_auc(np.r_[clean, mod], np.r_[np.zeros(n), np.ones(n)][None, :], n)[0])
    with pytest.raises(ValueError):
        ek.weighted_auc(np.zeros(5), np.ones((1, 6)), 3)


def test_unit_weights_resample_whole_units():
    rng = np.random.default_rng(4)
    unit = np.repeat(np.arange(7), 3)
    w = ek.unit_weights(unit, 7, 50, rng)
    assert w.shape == (50, 21)
    assert np.all(w[:, 0::3] == w[:, 1::3]) and np.all(w[:, 0::3] == w[:, 2::3])
    assert np.all(w[:, 0::3].sum(axis=1) == 7)


def test_conformal_threshold_is_the_kth_extreme_and_keeps_the_level():
    rng = np.random.default_rng(5)
    cal = np.sort(rng.normal(size=999))
    ones = np.ones((1, 999))
    assert ek.conformal_thresholds(cal, ones, 0.05)[0] == cal[::-1][49]
    assert ek.conformal_thresholds(cal, ones, 0.05, upper=False)[0] == cal[49]
    assert np.isinf(ek.conformal_thresholds(cal[:10], np.ones((1, 10)), 0.05)[0])
    assert ek.conformal_thresholds(cal[:10], np.ones((1, 10)), 0.05, upper=False)[0] == -np.inf
    # weights are multiplicities: a doubled calibration set gives the 100th of 1,998
    assert ek.conformal_thresholds(cal, 2 * ones, 0.05)[0] == cal[::-1][49]
    rates = []
    for _ in range(300):
        scores = rng.normal(size=2400)
        threshold = ek.conformal_thresholds(np.sort(scores[:400]), np.ones((1, 400)), 0.05)[0]
        rates.append(np.mean(scores[400:] > threshold))
    # exchangeable scores land beyond the 20th largest of 400 with probability 20 / 401
    assert np.mean(rates) == pytest.approx(20 / 401, abs=0.003)


def test_rank_contributions_sum_to_the_statistic_and_give_a_permutation_test():
    rng = np.random.default_rng(6)
    unit = np.repeat(np.arange(40), 5)
    clean = rng.normal(size=200) + np.repeat(rng.normal(size=40), 5)
    flips = rng.choice([-1.0, 1.0], size=(2000, 40))
    null = clean + rng.normal(0.0, 1.0, 200) * 0.0 + rng.permutation(clean) * 0.0  # identical copy
    terms = ek.paired_rank_contributions(clean, null, unit, 40)
    assert terms.sum() == pytest.approx(0.0) and ek.permutation_p_value(terms, flips) == 1.0
    noisy = clean + rng.normal(0.0, 0.5, 200)  # symmetric change: no shift
    terms = ek.paired_rank_contributions(clean, noisy, unit, 40)
    assert terms.sum() == pytest.approx(ek.auc_plus(clean, noisy) - 0.5)
    assert ek.permutation_p_value(terms, flips) > 0.01
    shifted = clean + 0.4 + rng.normal(0.0, 0.5, 200)
    terms = ek.paired_rank_contributions(clean, shifted, unit, 40)
    assert terms.sum() == pytest.approx(ek.auc_plus(clean, shifted) - 0.5)
    assert ek.permutation_p_value(terms, flips) < 0.005


def _brute_cross(clean, modified, unit_clean, unit_modified, mult=None):
    """A+ over pairs of different units by enumeration; ``mult[u]`` repeats every record of unit ``u``."""
    wins = (modified[None, :] > clean[:, None]) + 0.5 * (modified[None, :] == clean[:, None])
    weight = (unit_clean[:, None] != unit_modified[None, :]).astype(float)
    if mult is not None:
        weight = weight * mult[unit_clean][:, None] * mult[unit_modified][None, :]
    return float((wins * weight).sum() / weight.sum()) if weight.sum() > 0 else math.nan


def test_auc_cross_leaves_out_pairs_inside_a_unit_and_matches_enumeration():
    rng = np.random.default_rng(12)
    unit = np.repeat(np.arange(12), [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6])
    n = unit.size
    centre = np.repeat(rng.normal(size=12), np.bincount(unit))
    clean = np.round(centre + 0.3 * rng.normal(size=n), 1)  # rounded: ties between and inside units
    modified = np.round(clean + 0.2 + 0.3 * rng.normal(size=n), 1)
    pairs = ek.unit_pairs(unit, unit, 12)
    assert pairs.clean.size == np.sum(np.bincount(unit) ** 2) and np.array_equal(unit[pairs.clean], unit[pairs.modified])
    sums = ek.same_unit_sums(clean, modified, pairs)
    for u in range(12):
        c, m = clean[unit == u][:, None], modified[unit == u][None, :]
        assert sums[u] == pytest.approx(((m > c) + 0.5 * (m == c)).sum())
    cross = ek.auc_cross(clean, modified, pairs)
    assert cross == pytest.approx(_brute_cross(clean, modified, unit, unit))
    # documents differ in the score, so pairs inside a document are easier: counting them moves the statistic away from 1/2
    assert cross < ek.auc_plus(clean, modified)
    # replicates: a unit drawn c times is c copies of its records, and all pairs among those copies stay out
    counts = rng.multinomial(12, np.full(12, 1 / 12), size=40).astype(float)
    weights = counts[:, unit]
    rep = ek.auc_cross_replicates(np.r_[clean, modified], np.c_[weights, weights], n, pairs, counts)
    expected = [_brute_cross(clean, modified, unit, unit, mult=row) for row in counts]
    assert np.allclose(rep, expected, equal_nan=True)
    # one row of values per replicate (the folded statistic) gives the same when the rows are equal
    rows = np.tile(np.r_[clean, modified], (40, 1))
    assert np.allclose(ek.auc_cross_replicates(rows, np.c_[weights, weights], n, pairs, counts), expected, equal_nan=True)
    assert np.allclose(ek.same_unit_sums(rows[:, :n], rows[:, n:], pairs, max_cells=50), np.tile(sums, (40, 1)))
    # a replicate that draws one unit only has no pair of different units
    alone = np.zeros((1, 12))
    alone[0, 5] = 12.0
    assert np.isnan(ek.auc_cross_replicates(np.r_[clean, modified], np.c_[alone[:, unit], alone[:, unit]], n, pairs, alone)[0])
    # different records on the two sides: only records that share a unit are left out
    left, right = np.arange(n) % 2 == 0, np.arange(n) % 2 == 1
    apart = ek.unit_pairs(unit[left], unit[right], 12)
    assert ek.auc_cross(clean[left], modified[right], apart) == pytest.approx(
        _brute_cross(clean[left], modified[right], unit[left], unit[right]))
    # single-record units: exactly the n self pairs go
    single = ek.unit_pairs(np.arange(n), np.arange(n), n)
    assert single.clean.size == n and ek.auc_cross(clean, clean + 1e-9, single) == pytest.approx(
        _brute_cross(clean, clean + 1e-9, np.arange(n), np.arange(n)))


def test_cross_unit_rank_contributions_sum_to_the_statistic_and_flip_with_the_unit():
    rng = np.random.default_rng(13)
    unit = np.repeat(np.arange(10), [3, 1, 4, 2, 5, 3, 1, 4, 2, 5])
    n = unit.size
    clean = np.round(np.repeat(rng.normal(size=10), np.bincount(unit)) + 0.4 * rng.normal(size=n), 1)
    modified = np.round(clean + 0.3 + 0.4 * rng.normal(size=n), 1)
    pairs = ek.unit_pairs(unit, unit, 10)
    terms = ek.paired_rank_contributions(clean, modified, unit, 10, pairs)
    assert terms.sum() == pytest.approx(ek.auc_cross(clean, modified, pairs) - 0.5)
    # swapping the two versions of the records of some units flips exactly their terms
    for _ in range(20):
        sign = rng.choice([-1.0, 1.0], size=10)
        swap = sign[unit] < 0
        a, b = np.where(swap, modified, clean), np.where(swap, clean, modified)
        assert ek.auc_cross(a, b, pairs) - 0.5 == pytest.approx(float(sign @ terms))
    # a change with no effect across vectors: all pairs counted, the n self pairs alone give A+ = 1/2 + 1/(2n) and the
    # smallest p-value there is; over pairs of different records the statistic is 1/2 and the test does not reject
    records = np.arange(n)
    self_pairs = ek.unit_pairs(records, records, n)
    spread = rng.normal(size=n)
    nudged = spread + 1e-9
    flips = rng.choice([-1.0, 1.0], size=(2000, n))
    assert ek.auc_plus(spread, nudged) == pytest.approx(0.5 + 1 / (2 * n))
    assert ek.permutation_p_value(ek.paired_rank_contributions(spread, nudged, records, n), flips) < 0.001
    assert ek.auc_cross(spread, nudged, self_pairs) == pytest.approx(0.5)
    assert ek.permutation_p_value(ek.paired_rank_contributions(spread, nudged, records, n, self_pairs), flips) == 1.0


def test_folded_scores_mirrored_around_the_middle_tie_exactly():
    rng = np.random.default_rng(14)
    for n_cal in (14, 60, 281):
        cal = np.sort(rng.normal(size=n_cal))
        gaps = (cal[:-1] + cal[1:]) / 2.0  # one value in every gap of the calibration scores
        folded = ek.pit_fold(gaps, cal)
        assert np.array_equal(folded, folded[::-1])  # gap k from the bottom and gap k from the top
        # every calibration score keeps some weight, so no value is outside the weighted range
        weights = 1.0 + rng.integers(0, 3, size=(5, n_cal))
        rows = ek._pit_rows(gaps, cal, weights)
        total = weights.sum(axis=1, keepdims=True)
        below = np.cumsum(weights, axis=1)[:, :-1]
        assert np.array_equal(rows, np.abs(2 * below - total) / (2 * total))


def test_zero_event_bound_and_clopper_pearson():
    assert ek.zero_event_bound(41) == pytest.approx(0.0705, abs=1e-3)
    assert ek.zero_event_bound(0) == 1.0
    assert ek.clopper_pearson(0, 0) == (0.0, 1.0)
    lo, hi = ek.clopper_pearson(0, 30)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 30))
    lo, hi = ek.clopper_pearson(30, 30)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 30))


# --- pooled detection -----------------------------------------------------------------


@pytest.mark.parametrize("kind", ["continuous", "discrete", "constant-calibration"])
def test_pooled_tests_match_scipy_on_every_batch(kind):
    rng = np.random.default_rng(7)
    if kind == "continuous":
        cal, x = rng.normal(size=300), rng.normal(0.1, 1.0, 200)
    elif kind == "discrete":
        cal, x = rng.integers(0, 5, 300).astype(float), rng.integers(0, 6, 200).astype(float)
    else:
        cal, x = np.zeros(300), np.r_[np.zeros(180), rng.integers(1, 9, 20)].astype(float)
    batches = ek.PooledBatches(200, sizes=(20, 150, 900), n_batches=12, seed=1)
    # a batch never repeats a record, so a size above the number of records is not run
    assert batches.unsupported == [900] and sorted(batches.membership) == [20, 150]
    p = batches.p_values(cal, x)
    assert sorted(p) == [20, 150] and sorted(batches.rates(cal, x)) == [20, 150]
    for size in (20, 150):
        assert np.all(batches.membership[size].sum(axis=1) == size)
        assert batches.membership[size].max() == 1.0
        for row in range(12):
            batch = np.repeat(x, batches.membership[size][row].astype(int))
            reference = stats.mannwhitneyu(batch, cal, alternative="two-sided", method="asymptotic").pvalue
            if np.isnan(reference):  # all values equal: nothing to tell apart
                assert p[size]["mw"][row] == 1.0
            else:
                assert p[size]["mw"][row] == pytest.approx(reference, rel=1e-7, abs=1e-300)
            distance = stats.ks_2samp(batch, cal).statistic
            en = math.sqrt(size * 300 / (size + 300))
            assert p[size]["ks"][row] == pytest.approx(special.kolmogorov((en + 0.12 + 0.11 / en) * distance), abs=1e-9)


def test_pooled_detection_resolves_a_shift_too_small_to_see_per_vector():
    rng = np.random.default_rng(8)
    cal, clean = rng.normal(size=4000), rng.normal(size=3000)
    shifted = clean + 0.12
    assert ek.auc_plus(clean, shifted) < 0.54
    batches = ek.PooledBatches(3000, sizes=(100, 3000), n_batches=100, alpha=1e-3, seed=0)
    detection, false_alarm = batches.rates(cal, shifted), batches.rates(cal, clean)
    assert detection[100]["mw"] < 0.2 and detection[3000]["mw"] > 0.9 and detection[3000]["ks"] > 0.5
    assert false_alarm[3000]["mw"] <= 0.05 and false_alarm[100]["ks"] <= 0.05
    with pytest.raises(ValueError):
        batches.rates(cal, clean[:10])
    with pytest.raises(ValueError):
        ek.PooledBatches(0)


# --- detectors ---------------------------------------------------------------------------


def test_detector_grid_follows_the_configuration():
    units, not_applicable = ek.detector_units(seed=0, n_fit=200, dim=24)
    names = [name for unit in units for name in unit.names]
    assert names == ["iforest", "ocsvm", "knn1", "knn5", "pca", "lowvar4", "lowvar32", "diag", "minor1", "minor8", "minor32",
                     "norm", "grid", "repeats"]
    assert not_applicable == {}
    assert set(names) <= {d for family in cfg.DETECTOR_FAMILIES.values() for d in family}
    units, not_applicable = ek.detector_units(seed=0, n_fit=40, dim=24)
    names = [name for unit in units for name in unit.names]
    assert not any(name.startswith("minor") for name in names)
    assert set(not_applicable) == {"minor1", "minor8", "minor32"} and "40 vectors, 24 dimensions" in not_applicable["minor1"]
    pca = next(unit for unit in units if unit.names == ("pca",))
    assert pca.detector.n_components == 13


def test_grouped_units_equal_the_single_detectors():
    x, _ = corpus(n_docs=30, per_doc=5, dim=12)
    fit, test = x[:100], x[100:]
    knn = ek.KNNUnit((1, 5)).fit(fit).scores(test)
    for k in (1, 5):
        assert np.allclose(knn[f"knn{k}"], KNNDistanceDetector(k=k).fit(fit).score(test))
    minor = ek.MinorUnit((1, 4)).fit(fit).scores(test)
    for q in (1, 4):
        assert np.allclose(minor[f"minor{q}"], MinorDirectionDetector(n_directions=q).fit(fit).score(test))
    with pytest.raises(ValueError):
        ek.MinorUnit((1,)).fit(fit[:8])


def test_knn_distances_cap_k_at_the_training_size():
    x, _ = corpus(n_docs=4, per_doc=2, dim=6)
    det = KNNDistanceDetector(k=3).fit(x[:3])
    d = det.kth_distances(x[3:], (1, 3, 9))
    assert d.shape == (5, 3) and np.all(d[:, 0] <= d[:, 1]) and np.allclose(d[:, 1], d[:, 2])
    assert np.allclose(det.score(x[3:]), d[:, 1])


def test_repeated_value_detector_counts_on_the_native_grid():
    rng = np.random.default_rng(9)
    coarse = np.round(rng.normal(size=(20, 64)), 1).astype(np.float16).astype(np.float64)
    det = RepeatedValueDetector().fit(coarse)
    assert det.precision_ == "f16"
    row = np.array([[0.5, 0.5, 0.25, 1.0, 0.25, 0.25, 2.0, 3.0]])
    assert RepeatedValueDetector().fit(row).score(row)[0] == 5.0
    clean = det.score(coarse)
    noisy = det.score(coarse + 1e-3 * rng.normal(size=coarse.shape))  # still compared at float16
    assert clean.mean() > 40 and noisy.mean() < clean.mean() - 5
    fine = rng.normal(size=(5, 64))
    assert np.all(RepeatedValueDetector().fit(fine).score(fine) == 0)


# --- the protocol ------------------------------------------------------------------------


def quick_units(seed: int, n_fit: int, dim: int):
    return [ek.KNNUnit((1,)), ek.SingleDetector("norm", ek.NormInvariantDetector()),
            ek.SingleDetector("grid", ek.PrecisionGridDetector())], {"minor1": "not run in this test"}


def test_fit_split_draws_one_plan_per_split_and_bounds_sizes():
    x, groups = corpus()
    fitted = ek.fit_split(x, groups, seed=1, make_units=quick_units, max_fit=60, max_cal=20, max_test=30, n_bootstrap=25,
                          pooled_sizes=(10, 100))
    assert (fitted.split.fit.size, fitted.split.cal.size, fitted.split.test.size) == (60, 20, 30)
    assert fitted.names == ["knn1", "norm", "grid"] and fitted.not_applicable == {"minor1": "not run in this test"}
    assert fitted.test_weights.shape == (25, 30) and fitted.cal_weights.shape == (25, 20)
    assert set(fitted.cal_scores) == set(fitted.clean_test_scores) == {"knn1", "norm", "grid"}
    # the units of the test fold are documents, numbered as in the corpus
    assert np.array_equal(fitted.test_unit_ids[fitted.test_unit], groups[fitted.split.test])
    assert fitted.pooled.unsupported == [100] and list(fitted.pooled.membership) == [10]
    # each test record with the records of its own document, and how often each document was drawn
    pairs = fitted.test_pairs
    assert np.array_equal(fitted.test_unit[pairs.clean], fitted.test_unit[pairs.modified])
    assert pairs.counts.sum() == np.sum(np.bincount(fitted.test_unit) ** 2) == pairs.clean.size
    assert fitted.test_unit_counts.shape == (25, fitted.n_test_units)
    assert np.array_equal(fitted.test_unit_counts[:, fitted.test_unit], fitted.test_weights)
    chunky = ek.fit_split(x, groups, seed=1, make_units=quick_units, split_mode="chunk", n_bootstrap=5, pooled_sizes=())
    assert chunky.pooled is None and chunky.n_test_units == chunky.split.test.size
    assert set(groups[chunky.split.fit]) & set(groups[chunky.split.test])
    with pytest.raises(ValueError):
        ek.fit_split(x, groups, seed=1, make_units=quick_units, split_mode="page")


def test_protocol_detects_a_large_change_and_not_an_identical_copy():
    x, groups = corpus()
    fitted = ek.fit_split(x, groups, seed=0, make_units=quick_units, n_bootstrap=50, pooled_sizes=(20,))
    test = x[fitted.split.test]
    same = ek.evaluate_condition(fitted, test.copy())
    for cell in same.values():
        assert cell.identical and cell.a_plus == 0.5 and cell.a_fold == 0.5
        assert np.all(cell.rep_plus == 0.5) and cell.perm_plus.sum() == pytest.approx(0.0)
        assert cell.pooled[20]["mw"] <= 0.05
    moved = ek.evaluate_condition(fitted, test + 2.0 * np.random.default_rng(0).normal(size=test.shape))
    assert moved["knn1"].a_plus > 0.95 and not moved["knn1"].identical
    assert moved["knn1"].rep_plus.shape == (50,) and moved["knn1"].rep_fold.shape == (50,)
    assert moved["knn1"].perm_plus.shape == (fitted.n_test_units,)
    assert moved["knn1"].perm_plus.sum() == pytest.approx(moved["knn1"].a_plus - 0.5)
    assert moved["knn1"].pooled[20]["mw"] > 0.9
    assert moved["grid"].identical  # float64 data: nothing to check
    assert moved["knn1"].fixed_fpr == {}  # folds of this size support no fixed false-positive rate
    assert ek.evaluate_condition(fitted, test.copy(), pooled=False)["knn1"].pooled == {}


def test_fixed_fpr_points_need_enough_vectors_and_recompute_the_threshold():
    rng = np.random.default_rng(10)
    n_docs = 1500
    x = rng.normal(size=(n_docs * 4, 3))
    groups = np.repeat(np.arange(n_docs), 4)

    class First:
        def fit(self, _):
            return self

        def score(self, v):
            return v[:, 0].copy()

    def units(seed, n_fit, dim):
        return [ek.SingleDetector("first", First())], {}

    fitted = ek.fit_split(x, groups, seed=0, make_units=units, fractions=(0.2, 0.4, 0.4), n_bootstrap=30, pooled_sizes=())
    test = x[fitted.split.test]
    shifted = test.copy()
    shifted[:, 0] += 1.0
    cell = ek.evaluate_condition(fitted, shifted, fpr_levels=(0.05, 0.01))["first"]
    assert set(cell.fixed_fpr) == {"0.05"}  # 2,400 vectors per fold: 5% is supported, 1% is not
    one, two = cell.fixed_fpr["0.05"]["one"], cell.fixed_fpr["0.05"]["two"]
    assert one["fpr"] == pytest.approx(0.05, abs=0.015) and two["fpr"] == pytest.approx(0.05, abs=0.015)
    expected = 1.0 - stats.norm.cdf(stats.norm.ppf(0.95) - 1.0)
    assert one["tpr"] == pytest.approx(expected, abs=0.04) and two["tpr"] < one["tpr"]
    assert one["rep_tpr"].shape == (30,) and one["rep_fpr"].std() > 0  # the threshold moves with the calibration draw
    moved_down = test.copy()
    moved_down[:, 0] -= 2.0
    down = ek.evaluate_condition(fitted, moved_down, fpr_levels=(0.05,))["first"].fixed_fpr["0.05"]
    assert down["one"]["tpr"] < 0.01 and down["two"]["tpr"] > 0.4


def test_null_control_compares_calibration_and_test_documents():
    x, groups = corpus(n_docs=60)
    fitted = ek.fit_split(x, groups, seed=2, make_units=quick_units, n_bootstrap=40, pooled_sizes=(10,))
    null = ek.null_control(fitted)
    assert set(null) == {"knn1", "norm", "grid"}
    assert 0.3 < null["knn1"]["a_plus"] < 0.7 and null["knn1"]["rep_plus"].shape == (40,)
    assert null["grid"]["a_plus"] == 0.5 and null["knn1"]["pooled"][10]["ks"] <= 0.1


# --- decisions and summaries -----------------------------------------------------------------


def test_decision_rules_use_bounds_not_point_estimates():
    rng = np.random.default_rng(11)
    tight = lambda centre: centre + 0.01 * rng.normal(size=2000)  # noqa: E731
    wide = lambda centre: centre + 0.10 * rng.normal(size=2000)  # noqa: E731
    assert ek.decide(tight(0.9), tight(0.6))["how"] == "plus"
    assert ek.decide(tight(0.1), tight(0.6))["how"] == "minus"
    assert ek.decide(tight(0.5), tight(0.9))["how"] == "fold"
    undecided = ek.decide(wide(0.8), wide(0.5))  # the estimate is above the level, its lower bound is not
    assert not undecided["detected"] and not undecided["at_chance"]
    chance = ek.decide(tight(0.51), tight(0.49))
    assert chance["at_chance"] and not chance["detected"]
    assert not ek.decide(tight(0.51), tight(0.56))["at_chance"]
    # bounds are outer order statistics: the interval contains the interpolated quantiles
    sample = rng.normal(size=1000)
    lo, hi = ek.interval(sample)
    assert lo <= np.quantile(sample, 0.025) and hi >= np.quantile(sample, 0.975) and lo in sample and hi in sample
    assert ek.interval(np.array([np.nan, 0.4, 0.6, np.nan])) == (0.4, 0.6) and all(map(math.isnan, ek.interval(np.full(5, np.nan))))
    empty = ek.decide(np.full(10, np.nan), np.full(10, np.nan))
    assert not empty["detected"] and not empty["at_chance"]
    # a folded statistic far below 1/2 is not a way to detect: the cell stays undecided
    low_fold = ek.decide(tight(0.5), tight(0.1))
    assert not low_fold["detected"] and not low_fold["at_chance"]
    # correcting for a family of detectors moves the bound outwards
    borderline = 0.78 + 0.012 * rng.normal(size=4000)
    assert ek.decide(borderline, tight(0.5))["detected"] and not ek.decide(borderline, tight(0.5), family=200)["detected"]
    assert ek.decide(tight(0.7), tight(0.5), level=0.6)["detected"]


def test_crossing_and_chains():
    deltas = np.array([1e-3, 1e-2, 1e-1, 1.0])
    curves = [[0.5, 0.6, 0.9, 1.0], [0.8, 0.9, 1.0, 1.0], [0.5, 0.5, 0.5, 0.6], [0.5, 0.9, 0.6, 0.9]]
    got = ek.crossing(deltas, curves, 0.75)
    assert got[0] == pytest.approx(10 ** -1.5) and got[1] == 0.0 and np.isinf(got[2])
    assert got[3] == pytest.approx(10 ** -0.5)  # a bump below the last crossing does not count
    assert ek.crossing(deltas, [0.5, 0.7, 0.8, 1.0], 0.75)[0] == pytest.approx(10 ** -1.5)
    assert ek.chain_from_top(deltas, [False, True, True, True]) == 1e-2
    assert ek.chain_from_top(deltas, [True, False, True, True]) == 1e-1
    assert ek.chain_from_top(deltas, [True, True, True, False]) is None
    assert ek.chain_from_bottom(deltas, [True, True, False, True]) == 1e-2
    assert ek.chain_from_bottom(deltas, [False, True, True, True]) is None
    # a statistic that may leave 1/2 downwards: the falling curve is found where it goes below 1 - level for good
    value, falling = ek.crossing_either(deltas, [[0.5, 0.4, 0.1, 0.0], [0.5, 0.6, 0.9, 1.0], [0.5, 0.5, 0.5, 0.4]], 0.75)
    assert value[0] == pytest.approx(10 ** -1.5) and falling[0] and np.isinf(ek.crossing(deltas, [0.5, 0.4, 0.1, 0.0], 0.75)[0])
    assert value[1] == pytest.approx(10 ** -1.5) and not falling[1] and np.isinf(value[2]) and not falling[2]


def test_aggregate_keeps_what_every_split_has(tmp_path):
    driver = load_driver()
    names, partial = driver.common_names([{"names": ["knn1", "minor1", "norm"]}, {"names": ["knn1", "norm"]},
                                          {"names": ["knn1", "norm", "minor1"]}])
    assert names == ["knn1", "norm"] and partial == {"minor1": 2}
    assert driver._mean_rates([{100: {"mw": 0.2, "ks": 0.4}, 1000: {"mw": 1.0, "ks": 1.0}}, {100: {"mw": 0.4, "ks": 0.0}}]) == {
        "100": {"mw": pytest.approx(0.3), "ks": pytest.approx(0.2)}}
    assert driver._mean_rates([]) == {} and driver._mean_rates([{}, {}]) == {}

    def split(seed, detectors, levels):
        cell = lambda: ek.Cell(a_plus=0.6, a_fold=0.55, rep_plus=np.full(5, 0.6), rep_fold=np.full(5, 0.55), perm_plus=np.zeros(2),  # noqa: E731
                               perm_fold=np.zeros(2),
                               fixed_fpr={a: {side: {"fpr": 0.05, "tpr": 0.2, "rep_fpr": np.full(5, 0.05), "rep_tpr": np.full(5, 0.2)}
                                              for side in ("one", "two")} for a in levels})
        return {"seed": seed, "names": detectors, "sizes": {"test_units": 2}, "test_unit_ids": np.array([0, 1]),
                "pooled_sizes": [100] if seed else [100, 1000],
                "conditions": [{"name": "c", "info": {"family": "qim"},
                                "stats": {"delta_mean": 0.01, "cos_mean": 1.0, "on_native_grid": 1.0}}],
                "cells": {"c": {d: cell() for d in detectors}},
                "null": {d: {"a_plus": 0.5, "rep_plus": np.full(5, 0.5), "pooled": {}} for d in detectors}}

    # the first split supports a level and a detector that the second does not: neither a KeyError nor a silent average
    agg = driver.aggregate([split(0, ["knn1", "minor1"], ["0.05"]), split(1, ["knn1"], [])], n_units=4, seed=0)
    assert agg["names"] == ["knn1"] and agg["partial_detectors"] == {"minor1": 1} and agg["pooled_sizes"] == [100]
    (row,) = agg["table"]
    assert row["fixed_fpr"] == {} and row["fixed_fpr_partial"] == {"0.05": 1}
    agg = driver.aggregate([split(1, ["knn1"], []), split(0, ["knn1", "minor1"], ["0.05"])], n_units=4, seed=0)
    assert agg["names"] == ["knn1"] and agg["table"][0]["fixed_fpr_partial"] == {"0.05": 1}
    agg = driver.aggregate([split(0, ["knn1"], ["0.05"]), split(2, ["knn1"], ["0.05"])], n_units=4, seed=0)
    assert set(agg["table"][0]["fixed_fpr"]) == {"0.05"} and agg["table"][0]["fixed_fpr_partial"] == {}


def test_driver_rejects_a_storage_type_without_normalisation(tmp_path):
    driver = load_driver()
    with pytest.raises(SystemExit, match="--normalize l2"):
        driver.main(["--label", "x", "--embeddings", str(tmp_path / "missing.npy"), "--store-precision", "f16"])


def _cells(a_plus: float, spread: float, n: int = 4, replicates: int = 50, identical: bool = False, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        reps = np.clip(a_plus + spread * rng.normal(size=replicates), 0.0, 1.0)
        out.append(ek.Cell(a_plus=a_plus, a_fold=a_plus, rep_plus=reps, rep_fold=reps, perm_plus=np.zeros(3), perm_fold=np.zeros(3),
                           identical=identical))
    return out


def test_summary_gives_no_interval_for_a_handful_of_documents():
    row = ek.summarise_cells(_cells(0.8, 0.05), n_units=9, n_test_units=3)
    assert row["interval"] is None and "decision" not in row
    assert row["a_plus"] == pytest.approx(0.8) and row["a_plus_splits"] == [0.8, 0.8, 0.8]


def test_summary_pools_replicates_and_flags_degenerate_and_identical_cells():
    row = ek.summarise_cells(_cells(0.9, 0.02), n_units=200, n_test_units=60, family=10)
    lo, hi = row["interval"]["a_plus"]
    assert lo < 0.9 < hi and hi - lo < 0.12 and not row["degenerate"] and not row["identical"]
    assert row["decision"]["0.75"]["detected"] and row["decision_family"]["detected"]
    assert set(row["decision"]) == {"0.75", "0.6", "0.9"} and not row["decision"]["0.9"]["detected"]
    perfect = ek.summarise_cells(_cells(1.0, 0.0), n_units=200, n_test_units=60)
    assert perfect["degenerate"] and perfect["new_unit_bound"] == pytest.approx(ek.zero_event_bound(60))
    assert perfect["degenerate_fold"] and perfect["n_splits_defined"] == perfect["n_splits"]
    unchanged = ek.summarise_cells(_cells(0.5, 0.0, identical=True), n_units=200, n_test_units=60)
    assert unchanged["identical"] and not unchanged["degenerate"] and unchanged["decision"]["0.75"]["at_chance"]
    # a split whose test fold is a single unit has no pair of different units: it is left out and counted
    cells = _cells(0.9, 0.02)
    cells[0].a_plus = cells[0].a_fold = math.nan
    cells[0].rep_plus = cells[0].rep_fold = np.full_like(cells[0].rep_plus, np.nan)
    partial = ek.summarise_cells(cells, n_units=200, n_test_units=60)
    assert partial["n_splits_defined"] == partial["n_splits"] - 1 and 0.85 < partial["a_plus"] < 0.95
    none = ek.summarise_cells([cells[0]], n_units=200, n_test_units=60)
    assert math.isnan(none["a_plus"]) and none["interval"] is None and none["n_splits_defined"] == 0


def test_pooled_split_and_document_interval_covers_a_known_auc():
    """Clustered scores with a known shift: the reported interval should hold the true A_plus about 95% of the time."""
    rng = np.random.default_rng(12)
    n_docs, per_doc, shift = 60, 5, 0.5
    sd_doc, sd_record = 0.7, 0.7
    truth = stats.norm.cdf(shift / math.sqrt(2 * sd_doc**2 + 2 * sd_record**2))
    groups = np.repeat(np.arange(n_docs), per_doc)
    covered, trials = 0, 120
    for _ in range(trials):
        clean = np.repeat(sd_doc * rng.normal(size=n_docs), per_doc) + sd_record * rng.normal(size=groups.size)
        mod = clean + shift  # the modified version of a record keeps its document and its own noise
        replicates = []
        for seed in range(5):
            test = ek.grouped_split(groups, seed).test
            units, unit = np.unique(groups[test], return_inverse=True)
            w = ek.unit_weights(unit, units.size, 60, rng)
            replicates.append(ek.weighted_auc(np.r_[clean[test], mod[test]], np.c_[w, w], test.size))
        lo, hi = ek.interval(np.concatenate(replicates))
        covered += lo <= truth <= hi
    assert 0.90 <= covered / trials <= 1.0


# --- the driver ----------------------------------------------------------------------------------


def load_driver():
    name = "eval_detection_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval_detection.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_driver_channel_points_come_from_the_configuration():
    driver = load_driver()
    plain = driver.channel_points(64, "f32", skip=(1, 2))
    names = [name for name, *_ in plain]
    assert len(names) == len(set(names))
    assert not any("protect" in name for name in names)
    assert sum(name.startswith("low-bit") for name in names) == len(cfg.LOW_BIT_K["f32"])
    assert sum(name.endswith("skip") for name in names) == len(cfg.ARC_POINTS) + len(cfg.QIM_POINTS)
    protected = driver.channel_points(64, "f32", skip=(1, 2), protect=np.eye(64)[:5])
    extra = [name for name, *_ in protected if "protect" in name]
    assert len(extra) == len(cfg.ARC_POINTS) + len(cfg.QIM_POINTS)
    info = next(info for name, info, *_ in protected if name == extra[0])
    assert info["protected"] == 5 and info["encoder"] == "protect"
    half = [name for name, *_ in driver.channel_points(64, "f16")]
    assert any("off the model's grid" in name for name in half)
    assert all(info["family"] in driver.CHANNEL_FAMILIES for _, info, *_ in protected)


def test_driver_reports_the_division_detector_as_not_applicable_instead_of_running_blind():
    driver = load_driver()
    driver._STATE.update(precision="f32", use_division=True)
    _, not_applicable = driver.make_units(0, 100, 8)
    assert "not float16-exact" in not_applicable["division"]
    driver._STATE.update(precision="f16", use_division=False)
    _, not_applicable = driver.make_units(0, 100, 8)
    assert "switched off" in not_applicable["division"]


def test_driver_formats_censored_displacements_and_cells():
    driver = load_driver()
    assert driver._fmt_delta(None) == "—"
    assert driver._fmt_delta(0.0, bottom=1e-4) == "<0.0001" and driver._fmt_delta(0.0) == "<min"
    assert driver._fmt_delta(math.inf, top=0.056) == ">0.056"
    assert driver._fmt_delta(0.031, 0.02, math.inf, top=1.0) == "0.031 [0.02, >1]"
    assert driver._fmt_delta(0.2, falling=True) == "0.2↓" and driver._fmt_delta(math.inf, top=1.0, falling=True) == ">1"
    entry = {"delta_max_reached": 1.0, "delta_min_reached": 2e-4}
    assert driver._fmt_hat({"value": 0.0, "falling": False, "interval": [0.0, 0.01]}, entry) == "<0.0002 [<0.0002, 0.01]"
    assert driver._fmt_hat({"value": 0.3, "falling": True}, entry, with_interval=False) == "0.3↓" and driver._fmt_hat(None, entry) == "n/a"
    assert driver._cell(None, "a_plus") == "n/a"
    row = {"identical": False, "a_plus": 0.62, "a_plus_splits": [0.4, 0.6, 0.8], "interval": None}
    assert driver._cell(row, "a_plus") == "0.62 (0.40–0.80)"
    row = {"identical": False, "a_plus": 1.0, "a_fold": 0.9, "interval": {"a_plus": [1.0, 1.0], "a_fold": [0.8, 0.95]}, "degenerate": True}
    assert driver._cell(row, "a_plus") == "1.00†" and driver._cell(row, "a_fold") == "0.90 [0.80, 0.95]"
    row = {"identical": False, "a_plus": 0.5, "a_fold": 1.0, "interval": {"a_plus": [0.5, 0.5], "a_fold": [1.0, 1.0]},
           "degenerate": False, "degenerate_fold": True}
    assert driver._cell(row, "a_fold") == "1.00†" and driver._cell(row, "a_plus") == "0.50 [0.50, 0.50]"
    # bounds that would print like the estimate get the decimals it takes to tell them apart
    row = {"identical": False, "a_plus": 0.9996, "a_fold": 0.5004, "interval": {"a_plus": [0.998, 1.0], "a_fold": [0.4999, 0.5012]}}
    assert driver._cell(row, "a_plus") == "1.000 [0.998, 1.000]" and driver._cell(row, "a_fold") == "0.500 [0.500, 0.501]"
    assert driver._cell({"identical": False, "a_plus": math.nan, "interval": None}, "a_plus") == "n/a"
    assert driver._cell({"identical": True}, "a_plus") == "="
    assert driver._rate_pair({"100": {"mw": 0.0125, "ks": 0.5}}, "100", digits=3) == "0.013 / 0.500"
    assert driver._rate_pair({"100": {"mw": 0.0125, "ks": 0.5}}, "1000") == "—"
    assert driver._json_safe({"a": [math.inf, -math.inf, math.nan, 1.5]}) == {"a": ["inf", "-inf", None, 1.5]}


def test_driver_runs_end_to_end_on_a_small_corpus(tmp_path, monkeypatch):
    driver = load_driver()
    x, groups = corpus(n_docs=36, per_doc=4, dim=24, seed=5)
    x = x.astype(np.float32).astype(np.float64)
    np.save(tmp_path / "emb.npy", x)
    with (tmp_path / "chunks.jsonl").open("w") as f:
        for g in groups:
            f.write(json.dumps({"doc_id": f"doc{g}"}) + "\n")
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cfg, "DELTA_GRID", (1e-3, 1e-2, 1e-1, 1.0))
    monkeypatch.setattr(cfg, "PERTURBATIONS", ("gaussian", "scaling"))
    monkeypatch.setattr(cfg, "POOLED_SIZES", (10, 200))
    assert driver.main(["--label", "tiny", "--embeddings", str(tmp_path / "emb.npy"), "--chunks", str(tmp_path / "chunks.jsonl"),
                        "--splits", "2", "--bootstrap", "20", "--skip-legacy"]) == 0
    (out,) = (tmp_path / "results" / "detection" / "tiny").iterdir()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_units"] == 36 and summary["unit"] == "document" and summary["split_mode"] == "document"
    assert summary["overrides"] == "splits = 2, bootstrap replicates = 20"
    assert summary["config"]["SPLIT_FRACTIONS"] == [0.5, 0.2, 0.3] and "commit" in summary["git"]
    assert "minor1" in summary["detectors"] and "division" in summary["not_applicable"]
    rows = {(r["condition"], r["detector"]): r for r in summary["table"]}
    assert rows[("gaussian delta=1", "knn1")]["a_plus"] > 0.8
    lo, hi = rows[("gaussian delta=0.001", "knn1")]["interval"]["a_plus"]
    assert lo < 0.5 < hi
    assert 0.0 <= rows[("gaussian delta=0.001", "knn1")]["p_plus"] <= 1.0
    res = summary["resolution"]["gaussian"]["detectors"]["knn1"]
    assert 1e-3 < res["delta_hat_a_plus_0.75"]["value"] < 1.0
    assert summary["resolution"]["scaling"]["detectors"]["norm"]["delta_hat_a_fold_0.75"]["value"] < 1.0
    assert "falling" in res["delta_hat_a_plus_0.75"]
    assert summary["resolution"]["gaussian"]["delta_min_reached"] == pytest.approx(1e-3, rel=0.2)
    channels = [name for name, c in summary["conditions"].items() if c["family"] in driver.CHANNEL_FAMILIES]
    assert summary["protect_splits"] == 2 and any(name.endswith("protect") for name in channels)
    assert channels and all(name in summary["verdicts"] for name in channels)
    low_bit = next(name for name in channels if name.startswith("low-bit"))
    assert summary["conditions"][low_bit]["bit_errors"] == 0 and summary["conditions"][low_bit]["bits_tested"] > 0
    # 200 is more than a test fold holds: not run, and reported as such
    assert summary["pooled_sizes"] == [10] and summary["pooled_unsupported"] == [200]
    assert set(rows[(low_bit, "knn1")]["pooled"]) == {"10"} and rows[(low_bit, "knn1")]["pooled"]["10"]["mw"] <= 1.0
    assert summary["null"]["knn1"]["pooled"]["10"]["mw"] <= 0.2
    assert summary["partial_detectors"] == {} and summary["protocol_version"] == 3
    assert all(r["n_splits_defined"] == r["n_splits"] for r in summary["table"])
    assert summary["storage"] == "f32" and summary["conditions"]["gaussian delta=0.001"]["on_native_grid"] == 1.0
    assert rows[("gaussian delta=1", "grid")]["identical"]
    report = (out / "report.md").read_text()
    for heading in ("## 0. Clean vectors", "## 1. Detector resolution", "## 3. Channels", "## 4. Fixed false-positive rates",
                    "## 5. Pooled detection", "## 6. Null controls"):
        assert heading in report
    assert "capacity" not in report.lower() and "undetectable" not in report.lower()
    assert "**N = 200**: not run" in report and "of another document" in report and "[1.00, 1.00]" not in report
    header = (out / "cells.csv").read_text().splitlines()[0]
    assert "detected_single" in header and "detected_family" in header
    assert (out / "cells.csv").read_text().count("\n") == len(summary["table"]) + 1
