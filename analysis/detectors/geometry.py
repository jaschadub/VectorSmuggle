# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Geometric anomaly detectors that a defender would reasonably try first.

Isolation Forest and a default-kernel One-Class SVM are weak in thousands of
dimensions with few training points. These two are the usual stronger
baselines for embedding spaces:

* ``KNNDistanceDetector``: distance to the k-th nearest clean vector.
* ``MahalanobisPCADetector``: Mahalanobis distance in the principal subspace
  of the clean data plus the energy outside that subspace.

Both expose the same ``fit`` / ``score`` interface as the other detectors
(higher score = more anomalous).
"""

from __future__ import annotations

import numpy as np


class KNNDistanceDetector:
    """Euclidean distance to the k-th nearest clean training vector."""

    def __init__(self, k: int = 1, block: int = 2048) -> None:
        self.k = k
        self.block = block
        self._train: np.ndarray | None = None
        self._train_sq: np.ndarray | None = None

    def fit(self, clean_embeddings: np.ndarray) -> KNNDistanceDetector:
        self._train = np.ascontiguousarray(clean_embeddings, dtype=np.float64)
        self._train_sq = np.einsum("ij,ij->i", self._train, self._train)
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        if self._train is None or self._train_sq is None:
            raise RuntimeError("Detector must be fit before scoring")
        x = np.asarray(embeddings, dtype=np.float64)
        out = np.empty(x.shape[0])
        k = min(self.k, self._train.shape[0])
        for start in range(0, x.shape[0], self.block):
            xb = x[start : start + self.block]
            sq = np.einsum("ij,ij->i", xb, xb)[:, None] + self._train_sq[None, :] - 2.0 * (xb @ self._train.T)
            np.maximum(sq, 0.0, out=sq)
            kth = np.partition(sq, k - 1, axis=1)[:, k - 1]
            out[start : start + self.block] = np.sqrt(kth)
        return out


class MahalanobisPCADetector:
    """Mahalanobis distance in a PCA subspace plus scaled residual energy.

    Args:
        n_components: Size of the principal subspace; capped at
            ``n_train - 1`` and at the data dimension.
        whiten_floor: Lower bound on a component's variance, relative to the
            largest, to keep the inverse stable.
    """

    def __init__(self, n_components: int = 64, whiten_floor: float = 1e-6) -> None:
        self.n_components = n_components
        self.whiten_floor = whiten_floor
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.variances_: np.ndarray | None = None
        self.residual_variance_: float = 1.0

    def fit(self, clean_embeddings: np.ndarray) -> MahalanobisPCADetector:
        x = np.asarray(clean_embeddings, dtype=np.float64)
        n, dim = x.shape
        self.mean_ = x.mean(axis=0)
        centred = x - self.mean_
        k = max(1, min(self.n_components, n - 1, dim))
        # economy SVD of the centred data; rows of vt are principal directions
        _, s, vt = np.linalg.svd(centred, full_matrices=False)
        var = (s**2) / max(n - 1, 1)
        self.components_ = vt[:k]
        self.variances_ = np.maximum(var[:k], var[0] * self.whiten_floor)
        residual = centred - (centred @ self.components_.T) @ self.components_
        res_energy = np.einsum("ij,ij->i", residual, residual)
        self.residual_variance_ = float(max(res_energy.mean(), var[0] * self.whiten_floor))
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None or self.variances_ is None:
            raise RuntimeError("Detector must be fit before scoring")
        centred = np.asarray(embeddings, dtype=np.float64) - self.mean_
        proj = centred @ self.components_.T
        in_subspace = np.sum(proj**2 / self.variances_, axis=1)
        residual = centred - proj @ self.components_
        outside = np.einsum("ij,ij->i", residual, residual) / self.residual_variance_
        return in_subspace / self.components_.shape[0] + outside
