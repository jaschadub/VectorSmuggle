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

Both are free to run and both are evaded by a writer who knows them (a
norm-preserving, on-grid encoder), so they bound naive attackers only.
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
