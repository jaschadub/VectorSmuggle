# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the shared evaluation protocol (analysis/evalkit.py)."""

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
