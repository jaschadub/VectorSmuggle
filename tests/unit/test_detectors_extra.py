# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the invariant, geometric and supervised detectors."""

import numpy as np
import pytest

from analysis.detectors import (
    KNNDistanceDetector,
    MahalanobisPCADetector,
    NormInvariantDetector,
    PrecisionGridDetector,
)
from analysis.detectors.supervised import (
    cross_validated_auc,
    lattice_residue_statistic,
    reembedding_score,
    steganalysis_features,
)


def unit(n: int, dim: int, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, dim))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class TestNormInvariant:
    def test_flags_scaling_but_not_rotation(self):
        clean = unit(50, 64)
        det = NormInvariantDetector().fit(clean)
        assert det.score(clean).max() < 1e-12
        assert det.score(clean * 0.97).min() > 0.02
        rotated = clean[:, ::-1]  # a permutation is an orthogonal map
        assert det.score(rotated).max() < 1e-12

    def test_requires_fit(self):
        with pytest.raises(RuntimeError):
            NormInvariantDetector().score(unit(2, 8))


class TestPrecisionGrid:
    def test_learns_float16_grid_and_counts_off_grid_components(self):
        clean = unit(20, 128).astype(np.float16).astype(np.float64)
        det = PrecisionGridDetector().fit(clean)
        assert det.precision_ == "f16"
        assert np.all(det.score(clean) == 0)
        edited = clean.copy()
        edited[:, :7] += 1e-7
        assert np.all(det.score(edited) == 7)

    def test_full_precision_data_gives_no_signal(self):
        clean = unit(20, 128)
        det = PrecisionGridDetector().fit(clean)
        assert det.precision_ == "f64"
        assert np.all(det.score(clean + 1e-9) == 0)

    def test_float32_grid(self):
        clean = unit(10, 64).astype(np.float32).astype(np.float64)
        assert PrecisionGridDetector().fit(clean).precision_ == "f32"


class TestGeometry:
    def test_knn_distance_is_zero_on_training_points_and_grows_with_noise(self):
        clean = unit(200, 32)
        det = KNNDistanceDetector(k=1, block=64).fit(clean)
        assert det.score(clean).max() < 1e-6
        rng = np.random.default_rng(1)
        near = clean + 0.01 * rng.normal(size=clean.shape)
        far = clean + 0.5 * rng.normal(size=clean.shape)
        assert det.score(near).mean() < det.score(far).mean()

    def test_mahalanobis_separates_off_manifold_points(self):
        rng = np.random.default_rng(0)
        basis = rng.normal(size=(5, 64))
        clean = rng.normal(size=(300, 5)) @ basis  # data on a 5-d subspace
        det = MahalanobisPCADetector(n_components=5).fit(clean[:200])
        inside = det.score(clean[200:])
        outside = det.score(clean[200:] + 0.5 * rng.normal(size=(100, 64)))
        assert outside.min() > inside.max()


class TestSupervised:
    def test_reembedding_score_is_relative_distance(self):
        ref = unit(5, 16) * 20.0
        stored = ref * 1.01
        assert np.allclose(reembedding_score(stored, ref), 0.01)

    def test_features_have_one_row_per_vector(self):
        x = unit(7, 64).astype(np.float16).astype(np.float64)
        feats = steganalysis_features(x, precision="f16", low_bits=3)
        assert feats.shape[0] == 7
        assert np.all(np.isfinite(feats))

    def test_classifier_finds_an_obvious_change_and_not_a_null_one(self):
        clean = unit(120, 32, seed=3)
        groups = np.arange(120) // 4
        scaled = clean * 1.2
        obvious = cross_validated_auc(clean, scaled, groups, kind="gbt_features", n_splits=4)
        assert obvious["auc"] > 0.95
        null = cross_validated_auc(clean, clean.copy(), groups, kind="gbt_features", n_splits=4)
        assert 0.3 < null["auc"] < 0.7

    def test_lattice_statistic_detects_a_shared_lattice(self):
        rng = np.random.default_rng(0)
        step = 1e-3
        free = rng.normal(scale=0.02, size=(40, 256))
        on_lattice = np.round(free / step) * step + rng.uniform(0, step, size=256)
        assert lattice_residue_statistic(on_lattice, step) < 1e-6
        assert lattice_residue_statistic(free, step) == pytest.approx(0.25, abs=0.02)


class TestPerCoordinate:
    def test_low_variance_detector_catches_a_small_move_of_a_constant_coordinate(self):
        from analysis.detectors import DiagonalMahalanobisDetector, LowVarianceCoordinateDetector

        rng = np.random.default_rng(0)
        clean = unit(200, 64)
        clean[:, 7] = 1e-5 + 1e-7 * rng.normal(size=200)
        det = LowVarianceCoordinateDetector(n_coords=2).fit(clean[:100])
        assert 7 in det.index_
        moved = clean[100:].copy()
        moved[:, 7] += 1e-4  # tiny for the vector, a thousand sigma for this coordinate
        assert det.score(moved).min() > det.score(clean[100:]).max()
        diag = DiagonalMahalanobisDetector().fit(clean[:100])
        assert diag.score(moved).mean() > diag.score(clean[100:]).mean()
