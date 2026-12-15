# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the scheme-aware steganalysis driver (``scripts/eval_steganalysis.py``)."""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from analysis import eval_config as cfg
from analysis import evalkit as ek
from analysis.detectors.geometry import MinorDirectionDetector
from analysis.detectors.invariants import DiagonalMahalanobisDetector, LowVarianceCoordinateDetector
from steganography import channels as ch

ROOT = Path(__file__).resolve().parents[2]


def load_driver():
    name = "eval_steganalysis_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval_steganalysis.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


steg = load_driver()


def corpus(n_docs: int = 40, per_doc: int = 6, dim: int = 24, seed: int = 0, anisotropic: bool = False):
    """Clustered float32-exact vectors: each document has its own centre.

    ``anisotropic`` gives the vectors what the output of an embedding model
    has and what the structural features read: a common mean and coordinate
    spreads over two orders of magnitude. Without it the population is
    rotation-invariant around zero and a perturbation has little to betray it.
    """
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_docs, dim))
    x = np.repeat(centres, per_doc, axis=0) + 0.3 * rng.normal(size=(n_docs * per_doc, dim))
    if anisotropic:
        x = rng.normal(size=dim) + x * np.logspace(0.0, -2.0, dim)
    groups = np.repeat(np.arange(n_docs), per_doc)
    return ch.to_precision(x, "f32"), groups


def unit_rows(n: int = 64, dim: int = 48, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, dim))
    return ch.to_precision(x / np.linalg.norm(x, axis=1, keepdims=True), "f32")


# --- features ----------------------------------------------------------------------


def test_bit_plane_fractions_read_the_mantissa_lowest_bit_first():
    x = np.array([[1.0, 1.5], [1.0 + 2.0**-23, 1.0 + 2.0**-23], [1.75, 1.75]])
    planes = steg.bit_plane_fractions(x, "f32")
    assert planes.shape == (3, 23)
    assert planes[0, 22] == 0.5 and planes[0, :22].sum() == 0.0  # 1.5 sets the top mantissa bit only
    assert planes[1, 0] == 1.0 and planes[1, 1:].sum() == 0.0  # one unit in the last place
    assert planes[2, 22] == 1.0 and planes[2, 21] == 1.0 and planes[2, :21].sum() == 0.0
    assert steg.bit_plane_fractions(x, "f16").shape == (3, 10)
    assert steg.bit_plane_fractions(x, "f64").shape == (3, 52)


def test_grid_distances_are_zero_on_a_grid_and_positive_off_it():
    raw = np.random.default_rng(0).normal(size=(5, 32))
    half, single = ch.to_precision(raw, "f16"), ch.to_precision(raw, "f32")
    assert np.all(steg.grid_distances(half) == 0.0)
    d32 = steg.grid_distances(single)
    assert np.all(d32[:, 0] > 0.0) and np.all(d32[:, 1] == 0.0)
    d64 = steg.grid_distances(raw)
    assert np.all(d64[:, 0] > d64[:, 1]) and np.all(d64[:, 1] > 0.0)
    assert np.all(np.isfinite(steg.grid_distances(np.array([[0.0, 1e300, 1.0]]))))  # overflows float32 without a warning or NaN


@pytest.mark.parametrize("n", [1, 2, 5, 24, 768, 3072])
def test_dyadic_bands_partition_the_range(n):
    bands = steg.dyadic_bands(n)
    assert bands[0][0] == 0 and bands[-1][1] == n
    assert all(hi > lo for lo, hi in bands)
    assert all(bands[i][1] == bands[i + 1][0] for i in range(len(bands) - 1))
    assert all(hi - lo == max(1, lo) for lo, hi in bands[:-1])


def test_lattice_coordinates_are_distinct_and_within_the_vector():
    for dim in (8, 24, 384, 3072):
        coords = steg.lattice_coordinates(dim)
        assert coords.size == min(steg.LATTICE_COORDS, dim) and np.unique(coords).size == coords.size
        assert coords.min() == 0 and coords.max() == dim - 1


def test_lattice_position_is_constant_per_key_with_a_shared_dither_and_spread_out_without():
    x = unit_rows()
    n, dim = x.shape
    coords = steg.lattice_coordinates(dim)
    ids = np.arange(n)

    def concentration(channel, key):
        payload = ch.random_payload(np.random.default_rng(1), n, channel.capacity_bits(dim))
        stego = ch.to_precision(ch.encode_batch(channel, x, payload, key, record_ids=ids), "f32")
        position = steg.lattice_residues(stego, channel.symbol_spacing(1.0, dim), coords)
        assert position.shape == (n, coords.size) and position.min() >= 0.0 and position.max() < 1.0
        # length of the mean direction on the circle: 1 for one constant, about 1 / sqrt(n) for uniform positions
        return np.abs(np.exp(2j * np.pi * position).mean(axis=0)), np.angle(np.exp(2j * np.pi * position).mean(axis=0))

    shared = ch.QIMChannel(delta_rel=0.02, levels=4, precision="f32", shared_dither=True)
    per_record = ch.QIMChannel(delta_rel=0.02, levels=4, precision="f32")
    length_a, angle_a = concentration(shared, "key-a")
    length_b, angle_b = concentration(shared, "key-b")
    assert length_a.min() > 0.9 and length_b.min() > 0.9
    # another key puts the constant somewhere else: what a classifier learned from key a does not transfer
    assert np.median(np.abs(np.angle(np.exp(1j * (angle_a - angle_b))))) > 0.3
    assert concentration(per_record, "key-a")[0].max() < 0.5
    clean = steg.lattice_residues(x, shared.symbol_spacing(1.0, dim), coords)
    assert np.abs(np.exp(2j * np.pi * clean).mean(axis=0)).max() < 0.5


def test_structural_features_take_their_reference_from_the_fit_vectors_only():
    x, _ = corpus(n_docs=50, per_doc=6, dim=24)
    fit, rest = x[:200], x[200:]
    extractor = steg.StructuralFeatures("f32").fit(fit)
    features = extractor.transform(rest)
    assert features.shape == (rest.shape[0], len(extractor.names_))
    assert len(set(extractor.names_)) == len(extractor.names_)
    assert [name for names in extractor.families_.values() for name in names] == extractor.names_
    assert set(extractor.families_) == {"summary", "bit_planes", "grid", "lowvar", "quadratic", "minor", "spectrum"}
    assert extractor.not_applicable_ == {"division": "the vectors are not float16-exact"}
    column = {name: features[:, i] for i, name in enumerate(extractor.names_)}
    for q in cfg.LOWVAR_Q:
        np.testing.assert_allclose(column[f"lowvar{q}"], LowVarianceCoordinateDetector(n_coords=q).fit(fit).score(rest), rtol=1e-9)
    np.testing.assert_allclose(column["diag"], DiagonalMahalanobisDetector().fit(fit).score(rest), rtol=1e-9)
    z2 = MinorDirectionDetector(n_directions=max(cfg.MINOR_Q)).fit(fit).z_scores(rest) ** 2
    for q in cfg.MINOR_Q:
        np.testing.assert_allclose(column[f"minor{q}"], z2[:, :q].max(axis=1), rtol=1e-6)
    # the spectrum bands average the squared whitened projections over all directions: about one on clean vectors
    bands = features[:, [i for i, name in enumerate(extractor.names_) if name.startswith("band")]]
    assert bands.shape[1] == len(steg.dyadic_bands(24)) and 0.5 < np.median(bands) < 2.0


def test_structural_features_of_a_vector_do_not_depend_on_the_other_rows():
    x, _ = corpus(n_docs=50, per_doc=6, dim=24)
    extractor = steg.StructuralFeatures("f32", block=7).fit(x[:200])
    together = extractor.transform(x[200:240])
    alone = np.vstack([extractor.transform(x[i : i + 1]) for i in range(200, 240)])
    np.testing.assert_allclose(together, alone, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(together, extractor.transform(x[200:240][::-1])[::-1], rtol=1e-12, equal_nan=True)
    assert extractor.transform(x[:0]).shape == (0, len(extractor.names_))


def test_structural_features_name_the_families_they_leave_out():
    x, _ = corpus(n_docs=8, per_doc=5, dim=24)  # 40 fitting vectors for 24 dimensions
    extractor = steg.StructuralFeatures("f32").fit(x)
    assert "minor" not in extractor.families_ and "spectrum" not in extractor.families_
    assert set(extractor.not_applicable_) == {"minor", "spectrum", "division"}
    assert "40 vectors, 24 dimensions" in extractor.not_applicable_["minor"]
    assert extractor.transform(x).shape == (40, len(extractor.names_))
    off = steg.StructuralFeatures("f16", use_division=False).fit(ch.to_precision(x, "f16"))
    assert off.not_applicable_["division"] == "switched off (--no-division)"
    assert off.families_["bit_planes"] == [f"plane{i}" for i in range(10)]


def test_structural_features_hold_no_infinity():
    x, _ = corpus(n_docs=50, per_doc=6, dim=24)
    extractor = steg.StructuralFeatures("f32").fit(x[:200])
    wild = x[200:210].copy()
    wild[0] = 0.0
    wild[1, 0] = 1e200
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        features = extractor.transform(wild)
    assert not np.isinf(features).any() and np.isnan(features[:2]).any() and np.isfinite(features[2:]).all()


# --- sampling, batches, cells ---------------------------------------------------------


def test_limit_records_keeps_whole_documents_within_the_bound():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), rng.integers(1, 9, size=60))
    assert np.array_equal(steg.limit_records(groups, None), np.arange(groups.size))
    assert np.array_equal(steg.limit_records(groups, groups.size), np.arange(groups.size))
    kept = steg.limit_records(groups, 100)
    assert kept.size <= 100 and np.all(np.diff(kept) > 0)
    for g in np.unique(groups[kept]):
        assert np.count_nonzero(groups[kept] == g) == np.count_nonzero(groups == g)
    assert np.array_equal(kept, steg.limit_records(groups, 100))  # seeded
    assert not np.array_equal(kept, np.arange(kept.size))  # not the head of the file
    assert np.unique(groups[steg.limit_records(groups, 1)]).size == 3  # the protocol needs three folds


def test_residue_batches_are_disjoint_and_keep_documents_together():
    units = np.repeat(np.arange(30), 4)
    batches = steg.residue_batches(units, seed=0)
    assert len(batches) == 120 // steg.RESIDUE_BATCH_SIZE
    assert all(b.size == steg.RESIDUE_BATCH_SIZE for b in batches)
    flat = np.concatenate(batches)
    assert np.unique(flat).size == flat.size
    assert all(np.unique(units[b]).size == steg.RESIDUE_BATCH_SIZE // 4 for b in batches)
    assert len(steg.residue_batches(np.arange(5000), seed=0)) == steg.RESIDUE_MAX_BATCHES
    assert len(steg.residue_batches(np.arange(5), seed=0)) == 1 and steg.residue_batches(np.arange(1), seed=0) == []


def test_make_cell_is_the_auc_over_pairs_of_different_documents_with_documents_as_the_bootstrap_unit():
    rng = np.random.default_rng(0)
    units = np.repeat(np.arange(20), 5)
    negative, positive = rng.normal(size=100), rng.normal(size=100) + 1.0
    weights = ek.unit_weights(units, 20, 50, np.random.default_rng(1))
    cell = steg.make_cell(negative, positive, weights, weights, units, units, 20, paired=True)
    other = units[:, None] != units[None, :]  # [clean record, modified record]
    wins = (positive[None, :] > negative[:, None]) + 0.5 * (positive[None, :] == negative[:, None])
    expected = wins[other].mean()
    assert cell.a_plus == pytest.approx(expected) and cell.a_fold == cell.a_plus
    assert cell.rep_plus.shape == (50,) and np.array_equal(cell.rep_plus, cell.rep_fold)
    assert abs(cell.rep_plus.mean() - expected) < 0.05 and cell.rep_plus.std() > 0.0
    assert cell.perm_plus.shape == (20,) and cell.perm_plus.sum() == pytest.approx(expected - 0.5)
    assert not cell.identical and steg.make_cell(negative, negative, weights, weights, units, units, 20, paired=True).identical
    # records 0..39 and 40..99 share no document, so nothing is left out
    unpaired = steg.make_cell(negative[:40], positive[40:], weights[:, :40], weights[:, 40:], units[:40], units[40:], 20)
    assert unpaired.perm_plus.size == 0 and not unpaired.identical
    assert unpaired.a_plus == pytest.approx(roc_auc_score(np.r_[np.zeros(40), np.ones(60)], np.r_[negative[:40], positive[40:]]))


def test_make_classifier_scales_the_leaf_size_and_rejects_unknown_names():
    assert steg.make_classifier("structural_gbt", 40, 0).min_samples_leaf == 4
    assert steg.make_classifier("structural_gbt", 10_000, 0).min_samples_leaf == steg.GBT_MIN_SAMPLES_LEAF
    assert steg.make_classifier("structural_gbt", 3, 0).min_samples_leaf == 1
    assert steg.make_classifier("linear_raw", 40, 0)[-1].C == steg.LOGISTIC_PARAMS["C"]
    with pytest.raises(ValueError, match="unknown classifier"):
        steg.make_classifier("mlp", 40, 0)


def split_data(seed: int = 0):
    x, groups = corpus(n_docs=60, per_doc=5, dim=24, seed=seed)
    fit, cal, test = x[:150], x[150:210], x[210:]
    extractor = steg.StructuralFeatures("f32").fit(fit)
    units = groups[210:] - groups[210]
    weights = ek.unit_weights(units, 18, 40, np.random.default_rng(seed))
    return steg.SplitData(seed=seed, cal=cal, test=test, extractor=extractor, cal_features=extractor.transform(cal),
                          test_features=extractor.transform(test), weights=weights, test_unit=units, n_test_units=18)


def test_evaluate_trains_on_the_labelled_fold_and_scores_every_key_mode(monkeypatch):
    monkeypatch.setattr(steg, "GBT_PARAMS", {**steg.GBT_PARAMS, "max_iter": 30})
    sp = split_data()
    shift = 1.5 * np.ones(24)
    cells, sizes = steg.evaluate(sp, sp.cal + shift, {"different": sp.test + shift, "same": sp.test - shift})
    assert set(cells) == {(kind, key) for kind in steg.CLASSIFIERS for key in steg.KEY_MODES}
    assert sizes["train"] == [60, 60] and sizes["test"] == [90, 90] and sizes["not_converged"] == {"linear_raw": False}
    for kind in steg.CLASSIFIERS:
        assert cells[(kind, "different")].a_plus > 0.95  # the change it was trained on
        assert cells[(kind, "different")].perm_plus.shape == (18,)
    # one model scores both versions: the linear classifier learned the direction of the shift, and reads the opposite
    # shift as "more clean than clean"; the structural one learned that the vector is displaced, whichever way
    assert cells[("linear_raw", "same")].a_plus < 0.05 and cells[("structural_gbt", "same")].a_plus > 0.9
    # scheme-specific columns reach the structural classifier
    seen = []

    def extra(rows):
        seen.append(rows.shape[0])
        return np.zeros((rows.shape[0], 2))

    steg.evaluate(sp, sp.cal + shift, {"different": sp.test + shift}, extra=extra)
    assert seen == [60, 60, 90, 90]


def test_evaluate_with_labels_uses_disjoint_records_and_finds_nothing_on_clean_vectors(monkeypatch):
    monkeypatch.setattr(steg, "GBT_PARAMS", {**steg.GBT_PARAMS, "max_iter": 30})
    sp = split_data()
    rng = np.random.default_rng(5)
    labels = tuple(rng.permutation(n) < n // 2 for n in (60, 90))
    cells, sizes = steg.evaluate(sp, sp.cal, {steg.NO_KEY: sp.test}, labels=labels)
    assert sizes["train"] == [30, 30] and sizes["test"] == [45, 45]
    for kind in steg.CLASSIFIERS:
        cell = cells[(kind, steg.NO_KEY)]
        assert 0.25 < cell.a_plus < 0.75
        assert cell.perm_plus.size == 0 and not cell.identical  # unpaired: no record is on both sides


def test_residue_test_separates_a_shared_dither_from_a_dither_per_record():
    x = unit_rows(n=96, dim=48)
    ids = np.arange(96)
    batches = steg.residue_batches(np.repeat(np.arange(24), 4), seed=0)
    results = {}
    for name, shared in (("shared", True), ("per_record", False)):
        channel = ch.QIMChannel(delta_rel=0.01, levels=4, precision="f32", shared_dither=shared)
        payload = ch.random_payload(np.random.default_rng(2), 96, channel.capacity_bits(48))
        stego = ch.to_precision(ch.encode_batch(channel, x, payload, cfg.KEY, record_ids=ids), "f32")
        results[name] = steg.residue_test(x, stego, channel.symbol_spacing(1.0, 48), batches, seed=0, n_bootstrap=30)
    cell, clean, modified = results["shared"]
    assert cell.a_plus == 1.0 and modified.max() < 0.05 and 0.2 < clean.min() and clean.max() < 0.3
    assert cell.rep_plus.shape == (30,) and cell.perm_plus.shape == (len(batches),)
    cell, clean, modified = results["per_record"]
    assert 0.2 < modified.min() and modified.max() < 0.3 and 0.1 < cell.a_plus < 0.9


# --- verdicts and controls ---------------------------------------------------------------


def table_row(kind: str, centre: float, spread: float = 0.01, n_units: int = 60, key: str = "different", cond: str = "channel x",
              seed: int = 0) -> dict:
    """A table row whose bootstrap replicates lie around ``centre``."""
    rng = np.random.default_rng(seed)
    cells = []
    for _ in range(2):
        rep = np.clip(centre + spread * rng.standard_normal(100), 0.0, 1.0)
        cells.append(ek.Cell(a_plus=centre, a_fold=centre, rep_plus=rep, rep_fold=rep, perm_plus=np.zeros(0), perm_fold=np.zeros(0)))
    return {"condition": cond, "classifier": kind, "key": key, **ek.summarise_cells(cells, n_units, 18.0, family=len(steg.CLASSIFIERS)),
            "p_plus": None, "not_converged": 0}


ENTRY = {"n_test": [90, 90], "n_train": [60, 60], "test_units": 18, "train_units": 12, "n_splits": 2}


def test_detected_follows_the_protocol_rule_in_both_directions():
    assert steg.detected(table_row("structural_gbt", 0.95)) is True
    assert steg.detected(table_row("structural_gbt", 0.05)) is True  # informative with the order inverted
    assert steg.detected(table_row("structural_gbt", 0.74)) is False
    assert steg.detected(table_row("structural_gbt", 0.76, spread=0.02)) is False  # the lower bound decides, not the estimate
    assert steg.detected(table_row("structural_gbt", 0.95, n_units=20)) is None  # too few units for an interval


def test_verdict_names_the_classifier_the_sample_and_the_bound():
    hit, miss = table_row("structural_gbt", 0.95), table_row("linear_raw", 0.55, spread=0.05)
    out = steg.verdict([hit, miss], ENTRY, void=[])
    assert out["detected_by"] == ["structural_gbt"] and out["at_chance"] is False
    assert out["text"].startswith("detected by structural_gbt (A+ 0.95, lower bound 0.9")
    assert "not detected at level 0.75 by linear_raw (A+ 0.55, upper bound 0.6" in out["text"]
    assert "n = 90+90 clean+modified test vectors of 18 units per split, 2 splits, trained on 60+60 vectors of 12 units" in out["text"]

    out = steg.verdict([table_row("structural_gbt", 0.6, spread=0.03), miss], ENTRY, void=[])
    assert out["detected_by"] == [] and out["at_chance"] is False
    assert out["text"].startswith("not detected at level 0.75 by structural_gbt (A+ 0.60, upper bound 0.6")
    assert out["text"].endswith("not shown to be at chance within 0.05")

    chance = [table_row(kind, 0.5, spread=0.01) for kind in steg.CLASSIFIERS]
    out = steg.verdict(chance, ENTRY, void=[])
    assert out["at_chance"] is True and out["text"].endswith("at chance within 0.05 for structural_gbt, linear_raw")

    inverted = steg.verdict([table_row("structural_gbt", 0.05)], ENTRY, void=[])
    assert "detected by structural_gbt with the order inverted (A+ 0.05, upper bound 0.0" in inverted["text"]


def test_verdict_does_not_count_a_classifier_that_failed_its_positive_control():
    chance = [table_row(kind, 0.5, spread=0.01) for kind in steg.CLASSIFIERS]
    out = steg.verdict(chance, ENTRY, void=["linear_raw"])
    assert "linear_raw (A+ 0.50, upper bound 0.52; void: it failed the positive control of this noise shape)" in out["text"]
    assert out["at_chance"] is True and out["text"].endswith("at chance within 0.05 for structural_gbt")
    out = steg.verdict(chance, ENTRY, void=list(steg.CLASSIFIERS))
    assert out["at_chance"] is False
    assert out["text"].endswith("no classifier that passed its positive control tested this channel")


def test_verdict_gives_no_decision_without_an_interval_and_never_claims_more_than_it_tested():
    out = steg.verdict([table_row(kind, 0.5, n_units=9) for kind in steg.CLASSIFIERS], ENTRY, void=[])
    assert out == {"text": "no decision: too few units for an interval", "detected_by": [], "at_chance": None}
    for centre in (0.05, 0.5, 0.6, 0.95):
        text = steg.verdict([table_row(kind, centre) for kind in steg.CLASSIFIERS], ENTRY, void=["linear_raw"])["text"]
        assert "undetectable" not in text.lower() and "capacity" not in text.lower()
        assert "n = 90+90" in text and "bound" in text


def control_table(null=(0.5, 0.5), offset=(0.99, 0.99), uniform=(0.99, 0.5), shared=(0.6, 0.5), residue=0.99, n_units=60) -> dict:
    """An aggregate with one negative control, two payload-free controls and the shared-dither control."""
    dither = "control: qim shared dither"
    conditions = {
        steg.NULL_NAME: {"family": "null", "role": "negative_control"},
        "control: shared_offset": {"family": "perturbation", "role": "positive_control", "kind": "shared_offset"},
        "control: uniform": {"family": "perturbation", "role": "positive_control", "kind": "uniform"},
        dither: {"family": "qim", "role": "positive_control"},
        "qim point": {"family": "qim", "role": "channel"},
    }
    table = []
    for cond, centres, keys in ((steg.NULL_NAME, null, (steg.NO_KEY,)), ("control: shared_offset", offset, (steg.NO_KEY,)),
                                ("control: uniform", uniform, (steg.NO_KEY,)), (dither, shared, steg.KEY_MODES),
                                ("qim point", (0.5, 0.5), steg.KEY_MODES)):
        for kind, centre in zip(steg.CLASSIFIERS, centres, strict=True):
            table += [table_row(kind, centre, spread=0.02, n_units=n_units, key=key, cond=cond) for key in keys]
    rows = [{"condition": dither, **{k: v for k, v in table_row("batch", residue, n_units=n_units).items()
                                     if k not in ("condition", "classifier", "key")}}]
    return {"conditions": conditions, "table": table, "residue": rows}


def test_control_outcomes_report_a_missed_positive_control_as_a_failure_of_that_test():
    out = steg.control_outcomes(control_table())
    assert out["negative"] == {"structural_gbt": True, "linear_raw": True}
    assert out["failed"] == {"structural_gbt": [], "linear_raw": ["control: uniform"]}
    assert out["positive"]["control: shared_offset"]["detected"] is True and out["positive"]["control: shared_offset"]["missed_by"] == []
    assert out["positive"]["control: uniform"]["detected"] is True  # by the structural classifier
    assert out["positive"]["control: uniform"]["missed_by"] == ["linear_raw"]
    # the noise shape of the uniform control is that of the QIM family: the linear classifier's QIM rows are void
    family = next(f for f, kind in cfg.MATCHING_CLASS.items() if kind == "uniform")
    assert out["void_families"] == {family: ["linear_raw"]}

    nothing = steg.control_outcomes(control_table(uniform=(0.5, 0.5)))
    assert nothing["positive"]["control: uniform"]["detected"] is False
    assert nothing["void_families"] == {family: ["structural_gbt", "linear_raw"]}


def test_control_outcomes_require_the_batch_statistic_for_the_shared_dither_and_not_the_classifiers():
    out = steg.control_outcomes(control_table())["positive"]["control: qim shared dither"]
    required = {t["test"]: t["required"] for t in out["tests"]}
    assert required == {"structural_gbt, different key": False, "structural_gbt, same key": False, "linear_raw, different key": False,
                        "linear_raw, same key": False, "batch lattice statistic": True}
    assert out["detected"] is True and out["missed_by"] == []  # although no classifier detected it
    missed = steg.control_outcomes(control_table(shared=(0.99, 0.99), residue=0.5))
    assert missed["positive"]["control: qim shared dither"]["detected"] is False
    assert missed["positive"]["control: qim shared dither"]["missed_by"] == ["batch lattice statistic"]
    assert missed["failed"]["structural_gbt"] == []  # `failed` is about the payload-free controls


def test_control_outcomes_flag_a_negative_control_that_separates_and_decide_nothing_without_intervals():
    out = steg.control_outcomes(control_table(null=(0.5, 0.62)))
    assert out["negative"] == {"structural_gbt": True, "linear_raw": False}
    small = steg.control_outcomes(control_table(n_units=9))
    assert small["negative"] == {"structural_gbt": None, "linear_raw": None}
    assert all(item["detected"] is None for item in small["positive"].values())
    assert small["failed"] == {"structural_gbt": [], "linear_raw": []} and small["void_families"] == {}


# --- configuration and output ---------------------------------------------------------------


def test_operating_points_and_constants_come_from_the_shared_configuration():
    assert Path(steg.detection.__file__).resolve() == ROOT / "scripts" / "eval_detection.py"
    names = [name for name, *_ in steg.detection.channel_points(64, "f32", skip=(1, 2))]
    assert len(names) == len(set(names))
    assert len(names) == len(cfg.ARC_LEGACY_POINTS) + 2 * len(cfg.ARC_POINTS) + 2 * len(cfg.QIM_POINTS) + len(cfg.LOW_BIT_K["f32"])
    assert steg.ANALYST_KEY != cfg.KEY
    assert 0 <= steg.CONTROL_SHARED_DITHER_POINT < len(cfg.QIM_POINTS)
    assert steg.CONTROL_PERTURBATIONS[0] == "shared_offset" and set(cfg.MATCHING_CLASS.values()) <= set(steg.CONTROL_PERTURBATIONS)
    constants = json.loads(json.dumps(steg.constants()))
    assert constants["ANALYST_KEY"] == steg.ANALYST_KEY and constants["CLASSIFIERS"] == list(steg.CLASSIFIERS)
    assert constants["GBT_PARAMS"] == steg.GBT_PARAMS and constants["CONTROL_DELTA"] == steg.CONTROL_DELTA
    module_constants = {name for name in vars(steg) if name.isupper() and not name.startswith("_")} - {"PROJECT_ROOT"}
    assert set(constants) == module_constants and len(constants) >= 20


def test_json_safe_writes_strict_json():
    value = {"a": float("inf"), "b": [float("-inf"), float("nan"), 1.5], 3: ("x", None)}
    assert steg.json_safe(value) == {"a": "inf", "b": ["-inf", None, 1.5], "3": ["x", None]}
    json.dumps(steg.json_safe(value), allow_nan=False)


def strict_json(path: Path) -> dict:
    def refuse(token):
        raise AssertionError(f"not strict JSON: {token}")

    return json.loads(path.read_text(), parse_constant=refuse)


def small_configuration(monkeypatch, tmp_path, anisotropic: bool):
    """A 240 x 24 corpus of 40 documents on disk and a reduced grid of operating points; returns the common arguments."""
    x, groups = corpus(anisotropic=anisotropic)
    np.save(tmp_path / "emb.npy", x)
    with (tmp_path / "chunks.jsonl").open("w") as f:
        for g in groups:
            f.write(json.dumps({"doc_id": f"d{g}"}) + "\n")
    monkeypatch.setattr(cfg, "ARC_LEGACY_POINTS", cfg.ARC_LEGACY_POINTS[-1:])
    monkeypatch.setattr(cfg, "ARC_POINTS", cfg.ARC_POINTS[:1])
    monkeypatch.setattr(cfg, "QIM_POINTS", cfg.QIM_POINTS[:2])
    monkeypatch.setattr(cfg, "LOW_BIT_K", {precision: ks[:1] for precision, ks in cfg.LOW_BIT_K.items()})
    monkeypatch.setattr(steg, "GBT_PARAMS", {**steg.GBT_PARAMS, "max_iter": 20})
    return ["--embeddings", str(tmp_path / "emb.npy"), "--chunks", str(tmp_path / "chunks.jsonl"), "--results-root", str(tmp_path / "out")]


def read_run(tmp_path: Path, label: str) -> tuple[dict, str]:
    (out,) = (tmp_path / "out" / "steganalysis" / label).iterdir()
    assert sorted(f.name for f in out.iterdir()) == ["report.md", "summary.json"]
    return strict_json(out / "summary.json"), (out / "report.md").read_text()


def test_driver_runs_end_to_end_on_a_small_corpus(tmp_path, monkeypatch):
    common = small_configuration(monkeypatch, tmp_path, anisotropic=True)
    monkeypatch.setattr(steg, "RESIDUE_BATCH_SIZE", 4)  # 60 disjoint batches in the corpus: enough for an interval
    assert steg.main(["--label", "tiny", *common, "--splits", "3", "--bootstrap", "60"]) == 0
    summary, report = read_run(tmp_path, "tiny")

    # provenance and sizes
    assert summary["experiment"] == "steganalysis" and summary["protocol_version"] == cfg.PROTOCOL_VERSION
    assert summary["config"]["KEY"] == cfg.KEY and summary["constants"]["ANALYST_KEY"] == steg.ANALYST_KEY
    assert set(summary["git"]) == {"commit", "dirty"}
    assert summary["n_vectors"] == summary["n_vectors_total"] == 240 and summary["n_units"] == 40 and summary["unit"] == "document"
    assert summary["native_precision"] == "f32" and summary["storage"] == "f32"
    assert summary["overrides"] == "splits = 3, bootstrap replicates = 60"
    assert summary["sizes"]["fit"] + summary["sizes"]["cal"] + summary["sizes"]["test"] == 240

    # every operating point of the detection driver has a row for both classifiers and both keys, with its n
    conditions = summary["conditions"]
    channels = [name for name, c in conditions.items() if c["role"] == "channel"]
    assert channels == [name for name, *_ in steg.detection.channel_points(24, "f32", skip=(0,), protect=np.eye(24)[:2])]
    table = {(r["condition"], r["classifier"], r["key"]): r for r in summary["table"]}
    for name in channels:
        c = conditions[name]
        assert c["n_splits"] == 3 and c["n_train"][0] == c["n_train"][1] > 0 and c["n_test"][0] == c["n_test"][1] > 0
        assert c["train_units"] > 0 and c["test_units"] > 0 and c["bit_errors"] == 0 and c["bits_tested"] > 0
        for kind in steg.CLASSIFIERS:
            for key in steg.KEY_MODES:
                row = table[(name, kind, key)]
                assert 0.0 <= row["a_plus"] <= 1.0 and len(row["interval"]["a_plus"]) == 2 and row["p_plus"] is not None
        text = summary["verdicts"][name]["text"]
        assert "detected" in text and f"n = {c['n_test'][0]}+{c['n_test'][1]} clean+modified test vectors" in text and "bound" in text
    assert len(summary["key_separation"]) == (len(channels) + 1) * len(steg.CLASSIFIERS)
    assert all(len(item["interval"]) == 2 for item in summary["key_separation"])

    # negative control: near 0.5, and the recorded outcome is the stated rule
    null = conditions[steg.NULL_NAME]
    assert null["n_test"][0] + null["n_test"][1] == summary["sizes"]["test"]  # no record on both sides
    for kind in steg.CLASSIFIERS:
        row = table[(steg.NULL_NAME, kind, steg.NO_KEY)]
        assert 0.3 < row["a_plus"] < 0.7 and row["p_plus"] is None and not row["decision_family"]["detected"]
        lo, hi = row["interval"]["a_plus"]
        assert summary["controls"]["negative"][kind] == (lo <= 0.5 <= hi)

    # positive controls: the structural classifier detects every payload-free perturbation, both detect a shift of
    # the mean, and the batch statistic detects the shared dither
    controls = summary["controls"]
    positive = controls["positive"]
    assert len(positive) == len(steg.CONTROL_PERTURBATIONS) + 1
    offset = next(name for name in positive if "shared_offset" in name)
    assert positive[offset]["detected"] is True and offset not in controls["failed"]["linear_raw"]
    assert table[(offset, "linear_raw", steg.NO_KEY)]["a_plus"] > 0.95 and table[(offset, "structural_gbt", steg.NO_KEY)]["a_plus"] > 0.8
    for kind in cfg.MATCHING_CLASS.values():  # zero-mean changes: the structural classifier's job
        name = next(name for name in positive if f" {kind} " in name)
        assert name not in controls["failed"]["structural_gbt"] and table[(name, "structural_gbt", steg.NO_KEY)]["a_plus"] > 0.95
    dither = next(name for name in positive if "shared dither" in name)
    residue = {r["condition"]: r for r in summary["residue"]}
    assert set(residue) == {name for name, c in conditions.items() if c["family"] == "qim"}
    assert residue[dither]["a_plus"] > 0.95 and residue[dither]["modified"][0] < 0.15 < 0.2 < residue[dither]["clean"][0]
    assert positive[dither]["detected"] is True and positive[dither]["missed_by"] == []
    assert all(0.2 < r["modified"][0] < 0.3 for name, r in residue.items() if name != dither)  # a dither per record leaves nothing

    # the report: every section, the wording rules, failures named as failures of the test
    for heading in ("## 1. Controls", "### Negative control", "### Positive controls", "## 2. Channels, different key",
                    "## 3. Key separation", "## 4. Batch-level lattice statistic (QIM)", "## 5. What this run does not cover"):
        assert heading in report
    assert "undetectable" not in report.lower() and "capacity" not in report.lower()
    assert "**Deviations from the frozen configuration**: splits = 3, bootstrap replicates = 60." in report
    assert all(f"| {name} |" in report for name in channels)
    for kind, failed in controls["failed"].items():
        line = f"**`{kind}` FAILED {len(failed)} of {len(steg.CONTROL_PERTURBATIONS)} payload-free positive controls**"
        assert (line in report) == bool(failed)
    assert ("Every classifier detected every payload-free positive control." in report) == (not any(controls["failed"].values()))


def test_driver_reports_undetected_positive_controls_as_failures_of_the_test(tmp_path, monkeypatch):
    # A rotation-invariant population with 48 labelled vectors: the classifiers do not find the perturbations.
    # The report has to say that the test failed, and no verdict on a channel may rest on those classifiers.
    common = small_configuration(monkeypatch, tmp_path, anisotropic=False)
    for label in ("a", "b"):
        assert steg.main(["--label", label, *common, "--splits", "2", "--bootstrap", "40", "--no-protect"]) == 0
    (summary, report), (again, _) = read_run(tmp_path, "a"), read_run(tmp_path, "b")
    assert summary["table"] == again["table"] and summary["key_separation"] == again["key_separation"]  # seeded
    assert summary["verdicts"] == again["verdicts"] and summary["residue"] == again["residue"]
    assert summary["protect_splits"] == 0 and not any("protect" in name for name in summary["conditions"])

    controls = summary["controls"]
    uniform = next(name for name in controls["positive"] if "uniform" in name)
    assert controls["positive"][uniform]["detected"] is False
    assert controls["positive"][uniform]["missed_by"] == list(steg.CLASSIFIERS)
    assert all(uniform in controls["failed"][kind] for kind in steg.CLASSIFIERS)
    assert (f"- **FAILED: `{uniform}` was not detected by any required test.** This is a failure of the test, not a property "
            "of a channel.") in report
    assert "**NOT DETECTED: the test failed**" in report
    assert set(controls["void_families"]["qim"]) == set(steg.CLASSIFIERS)
    for name, c in summary["conditions"].items():
        if c["role"] == "channel" and c["family"] == "qim":
            out = summary["verdicts"][name]
            assert out["detected_by"] == [] and out["at_chance"] is False
            assert out["text"].count("void: it failed the positive control of this noise shape") == len(steg.CLASSIFIERS)
            assert out["text"].endswith("no classifier that passed its positive control tested this channel")
    # the batch statistic is decided on batches: 240 // 16 = 15 disjoint batches do not support an interval
    assert summary["residue_units"] == 15 and all(r["interval"] is None for r in summary["residue"])
    assert "(15 disjoint batches in the corpus: no interval and no decision)" in report
    assert "undetectable" not in report.lower() and "capacity" not in report.lower()


def test_driver_bounds_the_records_and_decides_nothing_on_too_few_documents(tmp_path, monkeypatch):
    common = small_configuration(monkeypatch, tmp_path, anisotropic=True)
    assert steg.main(["--label", "bounded", *common, "--splits", "2", "--bootstrap", "40", "--max-records", "150", "--no-protect"]) == 0
    summary, report = read_run(tmp_path, "bounded")
    assert summary["n_vectors"] == 150 and summary["n_vectors_total"] == 240 and summary["n_units"] == 25
    assert summary["max_records"] == 150
    # fewer than 30 documents: spread over splits, no interval, no decision, and the report says so
    assert all(r["interval"] is None and len(r["a_plus_splits"]) == 3 for r in summary["table"])
    assert all(item["interval"] is None and item["key_dependent"] is None for item in summary["key_separation"])
    assert all(v == {"text": "no decision: too few units for an interval", "detected_by": [], "at_chance": None}
               for v in summary["verdicts"].values())
    assert summary["controls"]["negative"] == dict.fromkeys(steg.CLASSIFIERS)
    assert all(item["detected"] is None for item in summary["controls"]["positive"].values())
    assert summary["controls"]["failed"] == {kind: [] for kind in steg.CLASSIFIERS}
    assert "**No intervals and no decisions**: 25 units" in report and "**No decision on any control**" in report
    assert "whole documents drawn at random under --max-records 150" in report
    assert "FAILED" not in report  # an undecided control is not reported as a failed one


def test_driver_refuses_a_corpus_without_document_ids(tmp_path):
    x, _ = corpus(n_docs=5)
    np.save(tmp_path / "emb.npy", x)
    with pytest.raises(SystemExit):
        steg.main(["--label", "x", "--embeddings", str(tmp_path / "emb.npy"), "--results-root", str(tmp_path / "out")])
