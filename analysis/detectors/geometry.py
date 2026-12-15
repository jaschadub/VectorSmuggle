# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Geometric anomaly detectors that a defender would reasonably try first.

Isolation Forest and a default-kernel One-Class SVM are weak in thousands of
dimensions with few training points. These are the usual stronger baselines
for embedding spaces:

* ``KNNDistanceDetector``: distance to the k-th nearest clean vector.
* ``MahalanobisPCADetector``: Mahalanobis distance in the principal subspace
  of the clean data plus the energy outside that subspace.
* ``MinorDirectionDetector``: z-scores along the directions in which clean
  vectors vary *least*. ``MahalanobisPCADetector`` adds everything outside
  its principal subspace into one residual energy, where a direction of
  almost no variance is drowned by thousands of ordinary ones; this detector
  keeps each such direction separate. It needs more training vectors than
  dimensions.

All expose the same ``fit`` / ``score`` interface as the other detectors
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

    def kth_distances(self, embeddings: np.ndarray, ks: tuple[int, ...] | list[int]) -> np.ndarray:
        """Distance to the k-th nearest clean training vector for every ``k`` in ``ks``, shape ``(n, len(ks))``.

        One pass over the training set serves all ``ks``; each ``k`` is capped
        at the number of training vectors.
        """
        if self._train is None or self._train_sq is None:
            raise RuntimeError("Detector must be fit before scoring")
        x = np.asarray(embeddings, dtype=np.float64)
        capped = [min(int(k), self._train.shape[0]) - 1 for k in ks]
        out = np.empty((x.shape[0], len(capped)))
        for start in range(0, x.shape[0], self.block):
            xb = x[start : start + self.block]
            sq = np.einsum("ij,ij->i", xb, xb)[:, None] + self._train_sq[None, :] - 2.0 * (xb @ self._train.T)
            np.maximum(sq, 0.0, out=sq)
            kth = np.partition(sq, sorted(set(capped)), axis=1)[:, capped]
            out[start : start + self.block] = np.sqrt(kth)
        return out

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        return self.kth_distances(embeddings, (self.k,))[:, 0]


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


class MinorDirectionDetector:
    """Largest squared z-score over the smallest-variance directions of the clean covariance.

    A model can constrain its output along directions that are not
    coordinate axes: a final layer normalisation fixes the coordinate sum,
    for example, which leaves one direction with a variance many orders of
    magnitude below the rest. A change that is small for the vector as a
    whole is then many standard deviations along that direction.

    ``fit`` takes the eigen-decomposition of the covariance of the clean
    vectors and keeps the ``n_directions`` eigenvectors with the smallest
    eigenvalues, each as a direction of its own. ``score`` projects a vector
    on each, standardises by that direction's clean spread and returns the
    largest squared z-score.

    Args:
        n_directions: Number of smallest-variance directions kept.
        variance_floor: Lower bound on a direction's variance, relative to
            the median eigenvalue of the covariance, so that an exactly
            constant direction does not divide by zero. The default is far
            below the variance that rounding to float32 leaves along a
            direction the model holds exactly constant (about 1e-13 of the
            median on the second model of the study), so it only acts on a
            variance of literally zero.

    The detector means something only when the covariance has full rank,
    that is with more training vectors than dimensions. With fewer, the
    covariance has exact null directions that come from the sample and not
    from the model, and every unseen clean vector leaves them. In that case
    ``fit`` sets ``underdetermined_`` and ``score`` returns zeros, so that
    an evaluation reports chance (two-sided AUC 0.50) instead of an artefact.
    With only slightly more vectors than dimensions the smallest sample
    eigenvalues are still biased far below the true ones; scores should be
    calibrated on clean vectors that were not used for fitting, which the
    evaluation protocol does.
    """

    def __init__(self, n_directions: int = 8, variance_floor: float = 1e-24) -> None:
        self.n_directions = n_directions
        self.variance_floor = variance_floor
        self.underdetermined_: bool | None = None
        self.mean_: np.ndarray | None = None
        self.directions_: np.ndarray | None = None
        self.variances_: np.ndarray | None = None
        self.median_eigenvalue_: float | None = None

    def fit(self, clean_embeddings: np.ndarray) -> MinorDirectionDetector:
        x = np.asarray(clean_embeddings, dtype=np.float64)
        n, dim = x.shape
        self.mean_ = x.mean(axis=0)
        self.underdetermined_ = bool(n <= dim)
        if self.underdetermined_:
            self.directions_ = np.zeros((0, dim))
            self.variances_ = np.zeros(0)
            self.median_eigenvalue_ = None
            return self
        centred = x - self.mean_
        eigenvalues, vectors = np.linalg.eigh(centred.T @ centred / (n - 1))  # increasing order
        k = max(1, min(self.n_directions, dim))
        self.directions_ = np.ascontiguousarray(vectors[:, :k].T)
        self.median_eigenvalue_ = float(np.median(eigenvalues))
        # The variance along each kept direction, measured directly: the eigenvalues carry an
        # absolute error of about machine epsilon times the largest one, which matters here.
        variances = np.sum((centred @ self.directions_.T) ** 2, axis=0) / (n - 1)
        self.variances_ = np.maximum(variances, max(self.median_eigenvalue_ * self.variance_floor, 1e-300))
        return self

    def z_scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Standardised projection on every kept direction, shape ``(n, n_directions)``."""
        if self.mean_ is None or self.directions_ is None or self.variances_ is None:
            raise RuntimeError("Detector must be fit before scoring")
        centred = np.asarray(embeddings, dtype=np.float64) - self.mean_
        return (centred @ self.directions_.T) / np.sqrt(self.variances_)

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        z = self.z_scores(embeddings)
        if z.shape[1] == 0:
            return np.zeros(z.shape[0])
        return np.max(z**2, axis=1)
