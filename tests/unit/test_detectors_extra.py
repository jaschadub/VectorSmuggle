# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the invariant, geometric and supervised detectors."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis.detectors import (
    KNNDistanceDetector,
    MahalanobisPCADetector,
    MinorDirectionDetector,
    NormInvariantDetector,
    PrecisionGridDetector,
    supervised,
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


def load_channels():
    """``steganography/channels.py`` by path (the package import pulls in optional dependencies)."""
    if "vs_channels" in sys.modules:
        return sys.modules["vs_channels"]
    path = Path(__file__).resolve().parents[2] / "steganography" / "channels.py"
    spec = importlib.util.spec_from_file_location("vs_channels", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["vs_channels"] = module
    spec.loader.exec_module(module)
    return module


def constant_sum(n: int, dim: int, seed: int = 0, jitter: float = 0.0) -> np.ndarray:
    """Vectors whose coordinate sum is (almost) the same for every row: one direction of (almost) no variance."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)) / math.sqrt(dim)
    x = x - x.mean(axis=1, keepdims=True) + 0.5 / dim
    return x + jitter * rng.normal(size=(n, 1)) / dim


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


def separation(clean_scores: np.ndarray, modified_scores: np.ndarray) -> float:
    """Probability that a modified vector scores above a clean one (ties count half)."""
    above = np.mean(modified_scores[:, None] > clean_scores[None, :])
    return float(above + 0.5 * np.mean(modified_scores[:, None] == clean_scores[None, :]))


class TestMinorDirections:
    DIM = 32

    def test_finds_the_constrained_direction_and_sees_a_change_the_pca_detector_misses(self):
        data = constant_sum(600, self.DIM, jitter=1e-4)
        train, test = data[:400], data[400:]
        det = MinorDirectionDetector(n_directions=4).fit(train)
        assert det.underdetermined_ is False
        assert det.directions_.shape == (4, self.DIM) and det.variances_.shape == (4,)
        ones = np.ones(self.DIM) / math.sqrt(self.DIM)
        assert abs(det.directions_[0] @ ones) > 0.999
        assert det.variances_[0] < 1e-6 * det.variances_[1]
        assert det.median_eigenvalue_ == pytest.approx(1.0 / self.DIM, rel=0.2)
        # isotropic noise of 0.1% of the norm: nothing for a vector, thousands of sigma along that direction
        rng = np.random.default_rng(1)
        noise = rng.normal(size=test.shape)
        moved = test + 1e-3 * np.linalg.norm(test, axis=1, keepdims=True) * noise / np.linalg.norm(noise, axis=1, keepdims=True)
        assert separation(det.score(test), det.score(moved)) > 0.9
        pca = MahalanobisPCADetector(n_components=8).fit(train)
        assert separation(pca.score(test), pca.score(moved)) < 0.6
        # the same noise with its component along the direction removed is not seen
        noise -= np.outer(noise @ ones, ones)
        hidden = test + 1e-3 * np.linalg.norm(test, axis=1, keepdims=True) * noise / np.linalg.norm(noise, axis=1, keepdims=True)
        assert separation(det.score(test), det.score(hidden)) < 0.6

    def test_score_is_the_largest_squared_z_over_the_kept_directions(self):
        data = constant_sum(300, self.DIM, jitter=1e-4)
        det = MinorDirectionDetector(n_directions=3).fit(data[:200])
        z = det.z_scores(data[200:])
        assert z.shape == (100, 3)
        assert np.allclose(det.score(data[200:]), (z**2).max(axis=1))
        # standardised on the training data: unit variance there
        assert np.allclose(det.z_scores(data[:200]).std(axis=0, ddof=1), 1.0, rtol=1e-6)
        # a step of three training standard deviations along direction 1 only
        step = 3.0 * math.sqrt(det.variances_[1]) * det.directions_[1]
        assert np.allclose(det.z_scores(data[200:] + step) - z, [0.0, 3.0, 0.0], atol=1e-6)

    def test_too_few_training_vectors_sets_the_flag_and_scores_zero(self):
        for n in (10, self.DIM):  # fewer than, and exactly as many as, dimensions
            det = MinorDirectionDetector().fit(unit(n, self.DIM))
            assert det.underdetermined_ is True
            assert np.array_equal(det.score(unit(7, self.DIM, seed=1) * 5.0), np.zeros(7))
        assert MinorDirectionDetector().fit(unit(self.DIM + 1, self.DIM)).underdetermined_ is False

    def test_an_exactly_constant_direction_does_not_divide_by_zero(self):
        data = unit(200, 16)
        data[:, 3] = 0.25  # no variance at all along this axis
        det = MinorDirectionDetector(n_directions=2).fit(data[:120])
        clean, moved = data[120:], data[120:].copy()
        moved[:, 3] += 1e-9
        assert np.all(np.isfinite(det.score(clean))) and np.all(np.isfinite(det.score(moved)))
        assert abs(det.directions_[0, 3]) > 1 - 1e-9
        assert det.variances_[0] == pytest.approx(det.median_eigenvalue_ * det.variance_floor)
        assert det.score(moved).min() > det.score(clean).max()
        # a floor far above the move hides it: the floor is a parameter with consequences
        blunt = MinorDirectionDetector(n_directions=2, variance_floor=1e-6).fit(data[:120])
        assert separation(blunt.score(clean), blunt.score(moved)) < 0.6

    def test_requires_fit_and_caps_the_number_of_directions(self):
        with pytest.raises(RuntimeError):
            MinorDirectionDetector().score(unit(2, 8))
        det = MinorDirectionDetector(n_directions=50).fit(unit(40, 8))
        assert det.directions_.shape == (8, 8)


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

    @pytest.mark.parametrize("precision", [None, "f16"])
    def test_features_of_a_vector_do_not_depend_on_its_batch(self, precision):
        x = (unit(12, 64) * np.linspace(0.9, 1.1, 12)[:, None]).astype(np.float16).astype(np.float64)
        together = steganalysis_features(x, precision=precision)
        # the same vectors alone, in another order, and next to vectors of a very different norm
        alone = np.vstack([steganalysis_features(row[None, :], precision=precision) for row in x])
        mixed = steganalysis_features(np.vstack([x[::-1], 50.0 * unit(5, 64, seed=9)]), precision=precision)[:12][::-1]
        assert np.array_equal(together, alone)
        assert np.array_equal(together, mixed)

    def test_reference_norm_is_an_argument_not_a_batch_statistic(self):
        x = unit(6, 32) * np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])[:, None]
        norms = np.linalg.norm(x, axis=1)
        assert np.allclose(steganalysis_features(x)[:, 1], np.abs(norms - 1.0))
        assert np.allclose(steganalysis_features(x, reference_norm=2.0)[:, 1], np.abs(norms - 2.0))
        assert np.allclose(steganalysis_features(x)[:, 0], norms)

    def test_cross_validation_takes_the_reference_norm_from_training_folds(self):
        # norms differ between clean and "stego" by far less than the spread of norms across documents,
        # around a norm that is nowhere near the default reference of 1
        rng = np.random.default_rng(4)
        clean = unit(160, 24, seed=5) * (20.0 + 0.01 * rng.normal(size=(160, 1)))
        groups = np.arange(160) // 4
        scaled = clean * 1.01
        result = cross_validated_auc(clean, scaled, groups, kind="gbt_features", n_splits=4)
        assert result["auc"] > 0.95 and result["n_folds"] == 4

    def test_cross_validation_reference_norm_is_the_median_of_the_clean_training_vectors(self, monkeypatch):
        """What the classifier is handed in each fold: column 1 is measured from the clean training norms only."""
        seen = []

        class Recorder:
            def fit(self, x, y):
                seen.append((x.copy(), y.copy()))
                return self

            def predict_proba(self, x):
                seen.append(x.copy())
                return np.column_stack([np.zeros(x.shape[0]), np.linspace(0.0, 1.0, x.shape[0])])

        monkeypatch.setattr(supervised, "_classifier", lambda *args, **kwargs: Recorder())
        rng = np.random.default_rng(6)
        clean = unit(48, 16, seed=7) * rng.uniform(5.0, 9.0, size=(48, 1))  # norms far from 1 and different per record
        stego = clean * rng.uniform(1.2, 1.6, size=(48, 1))
        groups = np.arange(48) // 2
        cross_validated_auc(clean, stego, groups, kind="gbt_features", n_splits=4)
        assert len(seen) == 8
        references = []
        for (train_x, train_y), held_x in zip(seen[0::2], seen[1::2], strict=True):
            assert train_x.shape[0] == 72 and held_x.shape[0] == 24
            reference = float(np.median(train_x[train_y == 0, 0]))
            assert np.allclose(train_x[:, 1], np.abs(train_x[:, 0] - reference), rtol=0, atol=1e-12)
            assert np.allclose(held_x[:, 1], np.abs(held_x[:, 0] - reference), rtol=0, atol=1e-12)
            references.append(reference)
        # the folds have different training vectors, so a statistic of all clean vectors would not pass the loop above
        all_clean = float(np.median(np.linalg.norm(clean, axis=1)))
        assert len({round(r, 9) for r in references}) > 1 and any(abs(r - all_clean) > 1e-3 for r in references)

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
        with pytest.raises(ValueError):
            lattice_residue_statistic(free, 0.0)

    @pytest.mark.parametrize("levels", [2, 4, 16])
    def test_lattice_statistic_needs_the_sub_lattice_spacing_for_m_ary_symbols(self, levels):
        """Each record sits on one of M lattices offset by step / M: differences are multiples of step / M."""
        rng = np.random.default_rng(1)
        step = 1e-3
        free = rng.normal(scale=0.02, size=(40, 256))
        dither = rng.uniform(0, step, size=256)
        symbols = rng.integers(0, levels, size=free.shape)
        offset = dither + symbols * step / levels
        stego = np.round((free - offset) / step) * step + offset
        assert lattice_residue_statistic(stego, step / levels) < 1e-6
        # with the full step the shared lattice looks exactly like unrelated values
        assert lattice_residue_statistic(stego, step) == pytest.approx(0.25, abs=0.02)
        assert lattice_residue_statistic(free, step / levels) == pytest.approx(0.25, abs=0.02)

    def test_lattice_statistic_on_the_repo_qim_channel(self):
        """``QIMChannel`` scales its step by each vector's norm: the lattice is shared after dividing by it."""
        ch = load_channels()
        dim = 512
        covers = unit(30, dim, seed=2) * np.linspace(0.97, 1.03, 30)[:, None]
        rng = np.random.default_rng(3)
        results = {}
        for shared in (True, False):
            channel = ch.QIMChannel(delta_rel=0.01, levels=4, shared_dither=shared)
            payload = ch.random_payload(rng, 30, channel.capacity_bits(dim))
            stego = ch.encode_batch(channel, covers, payload, "key")
            spacing = channel.symbol_spacing(1.0, dim)
            results[shared] = (
                lattice_residue_statistic(stego, spacing, relative_to_norm=True),
                lattice_residue_statistic(stego, spacing * 4, relative_to_norm=True),
                lattice_residue_statistic(stego, spacing),
            )
        relative, full_step, absolute = results[True]
        assert relative < 0.01  # shared dither, sub-lattice spacing, norms divided out
        assert full_step == pytest.approx(0.25, abs=0.02)  # the false negative of the lattice step
        assert absolute > 0.15  # norms that differ by a few percent hide the lattice without the division
        assert results[False][0] == pytest.approx(0.25, abs=0.02)  # a per-record dither leaves nothing to find
        assert lattice_residue_statistic(covers, spacing, relative_to_norm=True) == pytest.approx(0.25, abs=0.02)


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
