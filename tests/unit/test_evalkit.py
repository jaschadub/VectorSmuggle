# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the shared evaluation protocol (analysis/evalkit.py)."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from analysis import evalkit as ek


def corpus(n_docs: int = 30, per_doc: int = 8, dim: int = 48, seed: int = 0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_docs, dim))
    x = np.repeat(centres, per_doc, axis=0) + 0.3 * rng.normal(size=(n_docs * per_doc, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x, np.repeat(np.arange(n_docs), per_doc)


def test_grouped_split_keeps_documents_together_and_covers_everything():
    _, groups = corpus()
    split = ek.grouped_split(groups, seed=1)
    parts = [set(groups[idx]) for idx in (split.train, split.cal, split.test)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    assert split.train.size + split.cal.size + split.test.size == groups.size
    assert min(split.train.size, split.cal.size, split.test.size) > 0
    assert abs(split.train.size / groups.size - 0.4) < 0.1


def test_grouped_split_with_few_uneven_documents_leaves_no_part_empty():
    groups = np.array([0] * 30 + [1] * 2 + [2] * 3 + [3] * 1)
    for seed in range(10):
        split = ek.grouped_split(groups, seed=seed)
        assert min(split.train.size, split.cal.size, split.test.size) > 0


def test_grouped_split_needs_three_groups():
    with pytest.raises(ValueError):
        ek.grouped_split(np.array([0, 0, 1, 1]), seed=0)


def test_centre_makes_too_typical_scores_detectable():
    rng = np.random.default_rng(0)
    cal, clean = rng.normal(size=500), rng.normal(size=500)
    shifted_down = rng.normal(size=500) - 5.0  # "more normal than clean"
    assert ek.auc(clean, shifted_down) < 0.01
    assert ek.auc(ek.centre(clean, cal), ek.centre(shifted_down, cal)) > 0.99


def test_tpr_at_fpr_reports_support_and_realised_rate():
    rng = np.random.default_rng(1)
    cal, clean, mod = rng.normal(size=2000), rng.normal(size=2000), rng.normal(size=2000) + 3.0
    r = ek.tpr_at_fpr(cal, clean, mod, 0.01)
    assert r["supported"] and 0.003 < r["realised_fpr"] < 0.03 and r["tpr"] > 0.6
    assert r["tpr_lo"] <= r["tpr"] <= r["tpr_hi"]
    assert not ek.tpr_at_fpr(cal[:50], clean, mod, 0.01)["supported"]


def test_clopper_pearson_edges():
    assert ek.clopper_pearson(0, 10)[0] == 0.0
    assert ek.clopper_pearson(10, 10)[1] == 1.0
    lo, hi = ek.clopper_pearson(5, 10)
    assert lo < 0.5 < hi


def test_grouped_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(40), 5)
    clean, mod = rng.normal(size=200), rng.normal(size=200) + 0.5
    lo, hi = ek.grouped_bootstrap_auc(clean, mod, groups, n_boot=300)
    assert lo < ek.auc(clean, mod) < hi


def test_protocol_detects_a_large_change_and_not_a_null_one():
    x, groups = corpus()
    factories = {k: v for k, v in ek.default_detectors().items() if k in ("knn", "mahalanobis", "norm", "grid")}
    results = []
    for seed in range(3):
        fitted = ek.fit_split(x, groups, seed, factories)
        test = x[fitted.split.test]
        results += ek.score_condition(fitted, "null", test.copy())
        results += ek.score_condition(fitted, "scaled", test * 1.1)
    table = {(r["condition"], r["detector"]): r for r in ek.summarise(results)}
    assert table[("scaled", "norm")]["auc_two_sided_mean"] > 0.99
    assert table[("null", "norm")]["auc_two_sided_mean"] == pytest.approx(0.5, abs=1e-9)
    assert table[("null", "knn")]["auc_two_sided_mean"] == pytest.approx(0.5, abs=1e-9)
    assert table[("scaled", "norm")]["n_splits"] == 3


def test_fit_split_subsampling_bounds_sizes():
    x, groups = corpus(n_docs=60)
    factories = {"norm": ek.default_detectors()["norm"]}
    fitted = ek.fit_split(x, groups, 0, factories, max_test=50, max_train=40)
    assert fitted.split.train.size == 40 and fitted.split.test.size == 50 and fitted.split.cal.size <= 50


# --- batch-level statistics ----------------------------------------------------


def test_deflection_is_the_mean_shift_in_units_of_the_clean_spread():
    clean = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    result = ek.deflection(clean, clean + 0.5, paired=True)
    assert result.value == pytest.approx(0.5 / clean.std(ddof=1))
    assert result.shift_z == math.inf  # every record moved by exactly the same amount
    unpaired = ek.deflection(clean, np.array([2.5, 2.5, 2.5]))
    assert unpaired.value == pytest.approx(0.5 / clean.std(ddof=1))
    assert unpaired.shift_z == pytest.approx(0.5 / math.sqrt(clean.var(ddof=1) / 5))


def test_deflection_of_an_unmodified_copy_is_exactly_zero():
    clean = np.random.default_rng(0).normal(size=50)
    assert ek.deflection(clean, clean.copy(), paired=True) == (0.0, 0.0, 0.0)


def test_deflection_with_a_constant_clean_score():
    assert ek.deflection(np.zeros(10), np.zeros(10), paired=True) == (0.0, 0.0, 0.0)
    up = ek.deflection(np.zeros(10), np.full(10, 3.0), paired=True)
    assert up.value == math.inf and up.se == 0.0 and up.shift_z == math.inf
    assert ek.deflection(np.ones(10), np.zeros(10)).value == -math.inf
    # one record in ten deviates: infinite in units of a zero spread, but a z-score of one
    one = np.zeros(10)
    one[3] = 5.0
    assert ek.deflection(np.zeros(10), one, paired=True).shift_z == pytest.approx(1.0)


def test_deflection_rejects_bad_input():
    with pytest.raises(ValueError):
        ek.deflection(np.zeros(1), np.zeros(1))
    with pytest.raises(ValueError):
        ek.deflection(np.zeros(5), np.zeros(4), paired=True)


@pytest.mark.parametrize("paired", [False, True])
def test_deflection_standard_error_matches_its_spread_over_replicates(paired):
    rng = np.random.default_rng(1)
    values, errors = [], []
    for _ in range(400):
        clean = rng.normal(size=200)
        mod = clean + 0.3 + 0.45 * rng.normal(size=200) if paired else rng.normal(size=200) + 0.3
        result = ek.deflection(clean, mod, paired=paired)
        values.append(result.value)
        errors.append(result.se)
    assert np.mean(values) == pytest.approx(0.3, abs=0.02)
    assert np.mean(errors) == pytest.approx(np.std(values), rel=0.15)
    # pairing removes the variation the two versions share
    assert np.mean(errors) < (0.05 if paired else 0.12)


def test_batch_resampler_means_have_the_moments_of_a_sample_mean():
    rng = np.random.default_rng(2)
    scores = rng.normal(loc=3.0, scale=2.0, size=40)
    sizes = (5, 40, 160)  # below, at and above the number of records: both ways of drawing a batch
    draws = ek.BatchResampler(40, sizes, n_draws=4000, seed=3)
    means = draws.means(scores)
    assert means.shape == (3, 4000)
    for row, size in enumerate(sizes):
        assert means[row].mean() == pytest.approx(scores.mean(), abs=4 * scores.std() / math.sqrt(size * 4000))
        assert means[row].std() == pytest.approx(scores.std() / math.sqrt(size), rel=0.06)
    # the batches are fixed: a second score vector of the same records sees the same ones
    assert np.allclose(draws.means(scores + 1.0), means + 1.0)
    assert np.array_equal(ek.BatchResampler(40, sizes, 4000, 3).means(scores), means)
    with pytest.raises(ValueError):
        draws.means(scores[:-1])
    with pytest.raises(ValueError):
        ek.BatchResampler(40, (0,))


def test_n_for_power_interpolates_in_log_size():
    sizes = (10, 100, 1000)
    assert ek.n_for_power(sizes, (0.1, 0.5, 0.95)) == pytest.approx(10 ** (2 + (0.9 - 0.5) / 0.45))
    assert ek.n_for_power(sizes, (0.1, 0.9, 1.0)) == pytest.approx(100.0)
    assert ek.n_for_power(sizes, (0.95, 1.0, 1.0)) == 10.0  # already there at the smallest size: "at most"
    assert ek.n_for_power(sizes, (0.1, 0.2, 0.3)) is None
    assert ek.n_for_power(sizes, (0.1, 0.5, 0.95), target=0.5) == pytest.approx(100.0)
    # the first crossing counts, also on a curve that is not monotone
    assert ek.n_for_power(sizes, (0.1, 0.95, 0.6)) == pytest.approx(10 ** (1 + 0.8 / 0.85))


def test_pooled_power_follows_normal_theory_for_normal_scores():
    rng = np.random.default_rng(4)
    clean, mod = rng.normal(size=5000), rng.normal(size=5000) + 0.2
    result = ek.pooled_power(clean, mod, n_draws=2000, seed=0)
    assert result.sizes == ek.POOLED_SIZES and len(result.power) == len(ek.POOLED_SIZES)
    assert result.deflection == pytest.approx(0.2, abs=0.05)
    assert result.deflection_se == pytest.approx(math.sqrt(2 / 5000), rel=0.1)
    d = result.deflection
    for size, power in zip(result.sizes, result.power, strict=True):
        # one-sided z test at 5%: power = Phi(d' sqrt(N) - 1.645)
        expected = 0.5 * math.erfc(-(d * math.sqrt(size) - 1.645) / math.sqrt(2))
        assert power == pytest.approx(expected, abs=0.07)
    assert result.n_for_power(0.9) == pytest.approx((1.645 + 1.282) ** 2 / d**2, rel=0.35)
    assert result.power[0] < 0.25 and result.power[-1] == 1.0


def test_pooled_power_of_an_unmodified_copy_is_the_false_positive_rate():
    clean = np.random.default_rng(5).normal(size=300)
    result = ek.pooled_power(clean, clean.copy(), paired=True)
    assert result.deflection == 0.0 and result.shift_z == 0.0
    assert all(0.03 < p <= 0.05 for p in result.power)
    assert result.n_for_power(0.9) is None
    loose = ek.pooled_power(clean, clean.copy(), target_fpr=0.2, paired=True)
    assert all(0.17 < p <= 0.2 for p in loose.power)


def test_pooled_power_resolves_a_shift_too_small_to_see_per_vector():
    rng = np.random.default_rng(6)
    clean = rng.normal(size=2000)
    mod = clean + 0.1 + 0.3 * rng.normal(size=2000)
    assert ek.auc(clean, mod) < 0.56  # per vector this is next to chance
    result = ek.pooled_power(clean, mod, paired=True)
    assert result.shift_z > 5.0
    assert result.power[0] < 0.2 and result.power[-1] > 0.99
    assert 300 < result.n_for_power(0.9) < 3000


def test_pooled_power_degenerate_and_negative_cases():
    constant = ek.pooled_power(np.zeros(30), np.full(30, 2.0), paired=True)
    assert constant.deflection == math.inf and set(constant.power) == {1.0} and constant.n_for_power() == 10.0
    dead = ek.pooled_power(np.zeros(30), np.zeros(30), paired=True)
    assert dead.deflection == 0.0 and set(dead.power) == {0.0} and dead.n_for_power() is None
    clean = np.random.default_rng(7).normal(size=500)
    towards_median = ek.pooled_power(clean, clean - 0.3, paired=True)
    assert towards_median.deflection < 0 and towards_median.power[-1] == 0.0 and towards_median.n_for_power() is None


def test_pooled_power_accepts_unpaired_samples_and_serialises():
    rng = np.random.default_rng(8)
    result = ek.pooled_power(rng.normal(size=80), rng.normal(size=50) + 1.0, sizes=(5, 20, 80), n_draws=500, seed=3)
    assert result.n_clean == 80 and result.n_modified == 50 and result.paired is False
    assert result.power[-1] == 1.0
    as_dict = result.to_dict()
    assert json.loads(json.dumps(as_dict, allow_nan=False))["sizes"] == [5, 20, 80]
    assert as_dict["n_for_power_90"] == result.n_for_power(0.9)
    # the same seed gives the same curve
    again = ek.pooled_power(rng.normal(size=10), rng.normal(size=10), sizes=(5,), n_draws=50, seed=1)
    assert again.sizes == (5,)
    with pytest.raises(ValueError):
        ek.pooled_power(np.zeros(5), np.zeros(4), paired=True)


def test_score_condition_and_summarise_carry_the_batch_statistics():
    x, groups = corpus()
    factories = {k: v for k, v in ek.default_detectors().items() if k in ("knn", "norm", "grid")}
    results = []
    for seed in range(3):
        fitted = ek.fit_split(x, groups, seed, factories)
        test = x[fitted.split.test]
        results += ek.score_condition(fitted, "null", test.copy())
        results += ek.score_condition(fitted, "scaled", test * 1.1)
        results += ek.score_condition(fitted, "rounded", test.astype(np.float32).astype(np.float64))
        assert len(fitted.pooled_cache) == 1 + len(factories)  # one set of batches, one threshold vector per detector
    by_key = {(r.condition, r.detector, r.split_seed): r for r in results}
    null = by_key[("null", "norm", 0)]
    assert null.deflection == 0.0 and null.deflection_se == 0.0 and null.shift_z == 0.0
    assert set(null.pooled["power"]) == {str(n) for n in ek.POOLED_SIZES}
    assert max(null.pooled["power"].values()) <= 0.05
    assert by_key[("scaled", "norm", 0)].deflection > 100 and by_key[("scaled", "norm", 0)].pooled["power"]["10"] == 1.0

    table = {(r["condition"], r["detector"]): r for r in ek.summarise(results)}
    scaled = table[("scaled", "norm")]
    assert scaled["deflection_mean"] > 100 and scaled["deflection_sd"] > 0 and scaled["deflection_se_mean"] > 0
    assert scaled["n_for_power_90"] == 10.0 and scaled["pooled_target_fpr"] == 0.05
    assert scaled["pooled_power_mean"] == {str(n): 1.0 for n in ek.POOLED_SIZES}
    quiet = table[("null", "knn")]
    assert quiet["deflection_mean"] == 0.0 and quiet["n_for_power_90"] is None and quiet["shift_z_mean"] == 0.0
    # the grid detector is constant on clean float64 data and stays so: zero deflection, no power
    assert table[("rounded", "grid")]["deflection_mean"] == 0.0 and table[("rounded", "grid")]["n_for_power_90"] is None
    json.dumps(list(table.values()), allow_nan=False)


def test_summarise_reports_an_infinite_deflection_as_missing_not_as_a_number():
    x, groups = corpus()
    grid_clean = x.astype(np.float32).astype(np.float64)  # clean data on the float32 grid: the grid score is constant 0
    results = []
    for seed in range(2):
        fitted = ek.fit_split(grid_clean, groups, seed, {"grid": ek.default_detectors()["grid"]})
        results += ek.score_condition(fitted, "off grid", grid_clean[fitted.split.test] * (1.0 + 1e-9))
    assert all(r.deflection == math.inf for r in results)
    (row,) = ek.summarise(results)
    assert row["deflection_mean"] is None and row["deflection_nonfinite_splits"] == 2
    assert row["shift_z_nonfinite_splits"] + (row["shift_z_mean"] is not None) >= 1
    assert row["n_for_power_90"] == 10.0 and row["auc_two_sided_mean"] == 1.0
    json.dumps(row, allow_nan=False)


def test_pooled_statistics_can_be_switched_off():
    x, groups = corpus()
    fitted = ek.fit_split(x, groups, 0, {"norm": ek.default_detectors()["norm"]})
    results = ek.score_condition(fitted, "scaled", x[fitted.split.test] * 1.1, pooled_sizes=())
    assert results[0].pooled == {} and results[0].deflection > 100 and not fitted.pooled_cache
    row = ek.summarise(results)[0]
    assert "pooled_power_mean" not in row and row["deflection_mean"] > 100


class FirstCoordinate:
    """A detector whose raw score is the first coordinate, so that a modification can push scores *below* clean ones."""

    def fit(self, x):
        return self

    def score(self, x):
        return np.asarray(x, dtype=np.float64)[:, 0].copy()


def test_batch_statistics_are_taken_on_the_two_sided_scores():
    x, groups = corpus()
    fitted = ek.fit_split(x, groups, 0, {"first": FirstCoordinate})
    test = x[fitted.split.test]
    lowered = test.copy()
    lowered[:, 0] -= 10.0  # every raw score far below every clean one
    (result,) = ek.score_condition(fitted, "lowered", lowered)
    assert result.auc_one_sided == 0.0 and result.auc_two_sided == 1.0
    cal = fitted.cal_scores["first"]
    expected = ek.deflection(ek.centre(test[:, 0], cal), ek.centre(lowered[:, 0], cal), paired=True)
    # on the raw scores the deflection would be negative and a test on the mean would have no power
    assert result.deflection == pytest.approx(expected.value) and result.deflection > 0
    assert result.deflection_se == pytest.approx(expected.se) and result.shift_z == pytest.approx(expected.shift_z)
    assert set(result.pooled["power"].values()) == {1.0}


def test_score_condition_accepts_a_test_part_of_one_record():
    x = np.random.default_rng(0).normal(size=(3, 8))
    fitted = ek.fit_split(x, np.array(["a", "b", "c"]), 0, {"norm": ek.default_detectors()["norm"]})
    assert fitted.split.test.size == 1
    test = x[fitted.split.test]
    (same,) = ek.score_condition(fitted, "copy", test.copy())
    assert same.auc_two_sided == 0.5 and (same.deflection, same.deflection_se, same.shift_z) == (0.0, 0.0, 0.0)
    (moved,) = ek.score_condition(fitted, "scaled", test * 3.0)
    # one record has no spread: the convention of a constant clean score
    assert moved.auc_two_sided == 1.0 and moved.deflection == math.inf and moved.deflection_se == 0.0
    (row,) = ek.summarise([moved])
    assert row["deflection_mean"] is None and row["deflection_nonfinite_splits"] == 1
    json.dumps(row, allow_nan=False)


def test_minor_detector_is_registered_and_reads_chance_without_enough_training_vectors():
    assert "minor" in ek.default_detectors()
    x, groups = corpus(n_docs=60, per_doc=10, dim=16)  # 240 training vectors, 16 dimensions: active
    small, small_groups = corpus(n_docs=12, per_doc=4, dim=48)  # about 19 training vectors, 48 dimensions: not
    for data, grp, active in ((x, groups, True), (small, small_groups, False)):
        fitted = ek.fit_split(data, grp, 0, {"minor": ek.default_detectors()["minor"]})
        det = fitted.detectors["minor"]
        assert det.underdetermined_ is (not active)
        test = data[fitted.split.test]
        if active:
            # ten training standard deviations along the least-variable direction
            step = 10.0 * math.sqrt(det.variances_[0]) * det.directions_[0]
            result = ek.score_condition(fitted, "step", test + step)[0]
            assert result.auc_two_sided > 0.9 and result.deflection > 1.0
        else:
            result = ek.score_condition(fitted, "scaled", test * 3.0)[0]
            assert result.auc_two_sided == 0.5 and result.deflection == 0.0 and max(result.pooled["power"].values()) == 0.0


# --- the detection driver's report helpers ---------------------------------------


def load_driver():
    """``scripts/eval_detection.py`` by path; skipped where its optional imports are missing."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "eval_detection.py"
    spec = importlib.util.spec_from_file_location("vs_eval_detection", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        pytest.skip(f"eval_detection.py cannot be imported here: {exc}")
    return module


def test_driver_pooled_cell_states_what_was_and_was_not_resolved():
    driver = load_driver()
    sizes = [10, 30, 100]
    power = {"10": 0.2, "30": 0.6, "100": 1.0}
    base = {"pooled_power_mean": power, "deflection_se_mean": 0.1, "shift_z_mean": 5.0, "n_for_power_90": 62.0, "deflection_mean": 0.4}
    assert driver._pooled_cell(base, sizes) == "+0.40±0.10 / 62"
    assert driver._pooled_cell({**base, "shift_z_mean": 1.2}, sizes) == "+0.40±0.10 / n.s."
    assert driver._pooled_cell({**base, "n_for_power_90": None}, sizes) == "+0.40±0.10 / >100"
    assert driver._pooled_cell({**base, "n_for_power_90": 10.0}, sizes) == "+0.40±0.10 / ≤10"
    assert driver._pooled_cell({**base, "deflection_mean": -0.4, "shift_z_mean": -5.0, "n_for_power_90": None}, sizes) == "-0.40±0.10 / –"
    assert driver._pooled_cell({**base, "deflection_mean": 0.0, "deflection_se_mean": 0.0, "shift_z_mean": 0.0}, sizes) == "0 / –"
    assert driver._pooled_cell({**base, "deflection_mean": None, "shift_z_mean": None, "n_for_power_90": 10.0}, sizes) == "inf / ≤10"
    assert driver._pooled_cell({**base, "deflection_mean": 1234.5, "deflection_se_mean": 99.6}, sizes) == "+1234±100 / 62"
    assert driver._pooled_cell(None, sizes) == "—" and driver._pooled_cell({"deflection_mean": 1.0}, sizes) == "—"


def test_driver_channel_points_add_protected_encoders_only_when_given_directions():
    driver = load_driver()
    ch = driver.ch
    dim, skip = 64, (3, 9)
    plain = driver.channel_points(dim, "f32", skip)
    assert not any(info.get("encoder") == "protect" for _, info, _, _ in plain)
    directions = np.vstack([ch.axis_directions(dim, skip), np.ones(dim)])
    points = driver.channel_points(dim, "f32", skip, directions)
    protected = [(name, info, channel, store) for name, info, channel, store in points if info.get("encoder") == "protect"]
    assert len(protected) == 8 and len(points) == len(plain) + 8  # four arc and four QIM operating points
    assert [name for name, _, _, _ in points if not name.endswith("protect")] == [name for name, _, _, _ in plain]
    covers = np.random.default_rng(0).normal(size=(4, dim))
    for name, info, channel, _ in protected:
        assert isinstance(channel, ch.ProtectedSubspace) and info["protected"] == 3 and name.endswith(" protect")
        payload = ch.random_payload(np.random.default_rng(1), 4, channel.capacity_bits(dim))
        stego = ch.encode_batch(channel, covers, payload, "k")
        assert np.abs((stego - covers) @ directions.T).max() < 1e-12
        decoded = ch.decode_batch(channel, stego, "k", covers=None if channel.blind else covers)
        assert ch.bit_error_rate(payload, decoded) == 0.0


def test_driver_detector_set_includes_minor_and_division_only_on_float16_data():
    driver = load_driver()
    assert "minor" in driver.detector_factories(0, "f32") and "division" not in driver.detector_factories(0, "f32")
    assert "division" not in driver.detector_factories(0, "f16", use_division=False)
    if importlib.util.find_spec("analysis.detectors.arithmetic") is not None:
        assert "division" in driver.detector_factories(0, "f16")
    assert set(driver.detector_factories(0, "f16")) <= set(driver.DETECTOR_ORDER)
    assert set(driver.ADDED_PERTURBATIONS) <= set(driver.PERTURBATIONS) <= set(driver.ch.PERTURBATION_KINDS)

