# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Format-invariant detectors: properties every genuine output of a model has.

These need no density model. They are learned from a handful of clean
vectors and then checked per vector:

* ``NormInvariantDetector``: models that L2-normalise their output produce
  vectors whose norm sits in a very narrow band. Noise, offsets and scaling
  leave it; rotations do not.
* ``PrecisionGridDetector``: a serving stack that computes or returns
  embeddings at reduced precision produces values on a coarse grid (the
  committed ``text-embedding-3-large`` vectors are exactly representable in
  float16). Any edit computed in a wider type leaves that grid unless the
  writer rounds back to it.

* ``LowVarianceCoordinateDetector``: some models have coordinates that are
  almost constant over all inputs. A change that is small for the vector as
  a whole can be many standard deviations for such a coordinate.
* ``DiagonalMahalanobisDetector``: the same idea over all coordinates, each
  standardised by its own clean spread.

* ``RepeatedValueDetector``: on a coarse value grid many coordinates of a
  vector share a value with another coordinate; an edit changes how many.

All are cheap to run and all are evaded by a writer who knows them (a
norm-preserving, on-grid encoder that leaves near-constant coordinates
alone), so they bound naive attackers only.
"""

from __future__ import annotations

import numpy as np

_FLOAT_TYPES = {"f16": np.float16, "f32": np.float32}


class NormInvariantDetector:
    """Score = distance of the vector norm from the clean norms' median."""

    def __init__(self) -> None:
        self.center_: float | None = None
        self.spread_: float | None = None

    def fit(self, clean_embeddings: np.ndarray) -> NormInvariantDetector:
        norms = np.linalg.norm(np.asarray(clean_embeddings, dtype=np.float64), axis=1)
        self.center_ = float(np.median(norms))
        self.spread_ = float(np.median(np.abs(norms - self.center_)))
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        if self.center_ is None:
            raise RuntimeError("Detector must be fit before scoring")
        norms = np.linalg.norm(np.asarray(embeddings, dtype=np.float64), axis=1)
        return np.abs(norms - self.center_)


class PrecisionGridDetector:
    """Score = number of components that are off the clean data's value grid.

    ``fit`` finds the narrowest float type (float16, then float32) at which
    every clean value is exactly representable. If the clean data need full
    float64 the detector has nothing to check and scores everything zero.
    """

    def __init__(self) -> None:
        self.precision_: str | None = None

    def fit(self, clean_embeddings: np.ndarray) -> PrecisionGridDetector:
        x = np.asarray(clean_embeddings, dtype=np.float64)
        self.precision_ = "f64"
        for name, ftype in _FLOAT_TYPES.items():
            if np.array_equal(x.astype(ftype).astype(np.float64), x):
                self.precision_ = name
                break
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        if self.precision_ is None:
            raise RuntimeError("Detector must be fit before scoring")
        x = np.asarray(embeddings, dtype=np.float64)
        if self.precision_ == "f64":
            return np.zeros(x.shape[0])
        rounded = x.astype(_FLOAT_TYPES[self.precision_]).astype(np.float64)
        return np.sum(rounded != x, axis=1).astype(np.float64)


class LowVarianceCoordinateDetector:
    """Largest squared z-score over the ``n_coords`` least-variable coordinates."""

    def __init__(self, n_coords: int = 8) -> None:
        self.n_coords = n_coords
        self.index_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, clean_embeddings: np.ndarray) -> LowVarianceCoordinateDetector:
        x = np.asarray(clean_embeddings, dtype=np.float64)
        std = x.std(axis=0)
        self.index_ = np.sort(np.argsort(std, kind="stable")[: self.n_coords])
        self.mean_ = x[:, self.index_].mean(axis=0)
        floor = max(float(np.median(std)) * 1e-6, 1e-300)
        self.std_ = np.maximum(std[self.index_], floor)
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        if self.index_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("Detector must be fit before scoring")
        z = (np.asarray(embeddings, dtype=np.float64)[:, self.index_] - self.mean_) / self.std_
        return np.max(z**2, axis=1)


class DiagonalMahalanobisDetector:
    """Mean squared per-coordinate z-score (a Mahalanobis distance with a diagonal covariance)."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, clean_embeddings: np.ndarray) -> DiagonalMahalanobisDetector:
        x = np.asarray(clean_embeddings, dtype=np.float64)
        std = x.std(axis=0)
        self.mean_ = x.mean(axis=0)
        self.std_ = np.maximum(std, max(float(np.median(std)) * 1e-6, 1e-300))
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Detector must be fit before scoring")
        z = (np.asarray(embeddings, dtype=np.float64) - self.mean_) / self.std_
        return np.mean(z**2, axis=1)


class RepeatedValueDetector:
    """Score = number of coordinates whose value occurs more than once in the vector.

    Values are compared at the narrowest float type that holds every clean
    value exactly (found in ``fit``, as in ``PrecisionGridDetector``), so
    that a float16-exact vector is compared on its own grid. The score moves
    in either direction under an edit: noise computed in a wider type breaks
    repeats, an encoder that rounds to a coarser set creates them. The
    declared direction is "more repeats = higher"; the opposite one is seen
    by the folded statistic of the evaluation.
    """

    def __init__(self) -> None:
        self.precision_: str | None = None

    def fit(self, clean_embeddings: np.ndarray) -> RepeatedValueDetector:
        x = np.asarray(clean_embeddings, dtype=np.float64)
        self.precision_ = "f64"
        for name, ftype in _FLOAT_TYPES.items():
            if np.array_equal(x.astype(ftype).astype(np.float64), x):
                self.precision_ = name
                break
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        if self.precision_ is None:
            raise RuntimeError("Detector must be fit before scoring")
        x = np.asarray(embeddings, dtype=np.float64)
        if self.precision_ != "f64":
            x = x.astype(_FLOAT_TYPES[self.precision_])
        if x.shape[1] < 2:
            return np.zeros(x.shape[0])
        ordered = np.sort(x, axis=1)
        same = ordered[:, 1:] == ordered[:, :-1]
        repeated = np.zeros(ordered.shape, dtype=bool)
        repeated[:, 1:] |= same
        repeated[:, :-1] |= same
        return repeated.sum(axis=1).astype(np.float64)
