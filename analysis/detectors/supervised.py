# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Scheme-aware steganalysis and the re-embedding check.

The anomaly detectors elsewhere in this package never see a stego example.
The standard test in steganalysis is stronger: the analyst knows the
embedding algorithm (not the key), generates their own stego examples, and
trains a classifier to tell them from clean ones. ``cross_validated_auc``
runs that test. A channel should only be called statistically undetectable
if this stays at chance on enough data.

``reembedding_score`` is the other reference point: if the defender can
recompute the model's output for the stored text, the distance between the
stored vector and the recomputed one detects every change larger than the
model's own run-to-run variation.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_FLOAT_VIEWS = {"f16": (np.float16, np.uint16, 10), "f32": (np.float32, np.uint32, 23)}

# columns of ``steganalysis_features`` that ``cross_validated_auc`` recomputes per fold
_NORM_COLUMN = 0
_NORM_DEVIATION_COLUMN = 1


def reembedding_score(stored: np.ndarray, recomputed: np.ndarray) -> np.ndarray:
    """Relative distance between each stored vector and the model's recomputed output."""
    stored = np.asarray(stored, dtype=np.float64)
    recomputed = np.asarray(recomputed, dtype=np.float64)
    return np.linalg.norm(stored - recomputed, axis=1) / np.linalg.norm(recomputed, axis=1)


def steganalysis_features(
    x: np.ndarray,
    precision: str | None = None,
    low_bits: int = 4,
    reference_norm: float = 1.0,
) -> np.ndarray:
    """Per-vector summary features a scheme-aware analyst would look at.

    * norm, its distance from ``reference_norm``, and simple moments of the
      component distribution;
    * histogram of the ``low_bits`` low mantissa bits at ``precision`` (the
      natural place for low-bit and coarse-lattice embedding to show up);
    * counts of exact zeros, repeated values and off-grid components.

    Every feature is a function of the one vector and of the arguments, never
    of the other rows of ``x``: a vector gets the same features whatever
    batch it is in. ``reference_norm`` is the norm clean output is expected to
    have. The default suits a model that L2-normalises; for any other model
    pass a constant estimated on clean *training* vectors (their median
    norm), as ``cross_validated_auc`` does within each fold.

    The set has no per-coordinate, minor-direction or arithmetic feature;
    those tests are separate detectors (``LowVarianceCoordinateDetector``,
    ``MinorDirectionDetector``, ``analysis.detectors.arithmetic``).
    """
    x = np.asarray(x, dtype=np.float64)
    n, dim = x.shape
    norms = np.linalg.norm(x, axis=1)
    centred = x - x.mean(axis=1, keepdims=True)
    std = centred.std(axis=1) + 1e-300
    feats = [
        norms,
        np.abs(norms - reference_norm),
        x.mean(axis=1),
        std,
        (centred**3).mean(axis=1) / std**3,
        (centred**4).mean(axis=1) / std**4,
        np.abs(x).max(axis=1),
        np.mean(x == 0.0, axis=1),
        np.array([dim - np.unique(row).size for row in x], dtype=np.float64) / dim,
    ]
    if precision in _FLOAT_VIEWS:
        ftype, utype, _ = _FLOAT_VIEWS[precision]
        narrow = x.astype(ftype)
        feats.append(np.mean(narrow.astype(np.float64) != x, axis=1))
        raw = narrow.view(utype).astype(np.int64)
        low = raw & ((1 << low_bits) - 1)
        hist = np.stack([np.bincount(row, minlength=1 << low_bits) for row in low]) / dim
        feats.extend(hist.T)
        # individual bit planes: fraction of ones in each of the low bits
        feats.extend(((raw >> b) & 1).mean(axis=1) for b in range(low_bits))
    return np.column_stack(feats)


def _classifier(kind: str, n_train: int, dim: int, seed: int):
    if kind == "linear_raw":
        steps = [StandardScaler()]
        if dim > 256 and n_train > 1:
            steps.append(PCA(n_components=min(256, n_train - 1), random_state=seed))
        steps.append(LogisticRegression(C=1.0, max_iter=2000))
        return make_pipeline(*steps)
    if kind == "gbt_features":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    raise ValueError(f"unknown classifier kind: {kind}")


def cross_validated_auc(
    clean: np.ndarray,
    stego: np.ndarray,
    groups: np.ndarray,
    kind: str = "gbt_features",
    precision: str | None = None,
    n_splits: int = 5,
    seed: int = 0,
) -> dict[str, float]:
    """Train clean-vs-stego classifiers with grouped cross-validation.

    ``clean[i]`` and ``stego[i]`` are the two versions of record ``i``; both
    are kept in the same fold, and so is every record sharing ``groups[i]``
    (use the source-document id), so the classifier is always tested on
    documents it has not seen in either form. The stego examples should be
    produced with keys that differ per record, so test keys are never seen
    in training.

    With ``kind="gbt_features"`` the reference norm of
    ``steganalysis_features`` is the median norm of the clean vectors of the
    training folds, so no statistic of a held-out vector, clean or stego,
    enters the features of another.

    Returns the AUC pooled over held-out folds and the per-fold spread.
    """
    clean = np.asarray(clean, dtype=np.float64)
    stego = np.asarray(stego, dtype=np.float64)
    groups = np.asarray(groups)
    n = clean.shape[0]
    n_splits = min(n_splits, np.unique(groups).size)
    if kind == "gbt_features":
        xc = steganalysis_features(clean, precision)
        xs = steganalysis_features(stego, precision)
    else:
        xc, xs = clean, stego
    scores = np.full(2 * n, np.nan)
    labels = np.r_[np.zeros(n), np.ones(n)]
    fold_aucs: list[float] = []
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(xc, groups=groups):
        if kind == "gbt_features":
            reference = float(np.median(xc[train_idx, _NORM_COLUMN]))
            for feats in (xc, xs):
                feats[:, _NORM_DEVIATION_COLUMN] = np.abs(feats[:, _NORM_COLUMN] - reference)
        model = _classifier(kind, 2 * train_idx.size, xc.shape[1], seed)
        model.fit(np.vstack([xc[train_idx], xs[train_idx]]), np.r_[np.zeros(train_idx.size), np.ones(train_idx.size)])
        held = np.vstack([xc[test_idx], xs[test_idx]])
        prob = model.predict_proba(held)[:, 1]
        scores[test_idx] = prob[: test_idx.size]
        scores[n + test_idx] = prob[test_idx.size :]
        fold_aucs.append(float(roc_auc_score(np.r_[np.zeros(test_idx.size), np.ones(test_idx.size)], prob)))
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs)),
        "n_records": int(n),
        "n_folds": int(n_splits),
    }


def lattice_residue_statistic(
    batch: np.ndarray,
    spacing: float,
    pairs: int = 2000,
    seed: int = 0,
    relative_to_norm: bool = False,
) -> float:
    """Batch-level test for a lattice shared across vectors.

    If every vector in ``batch`` was quantised to the same per-coordinate
    lattice (a QIM encoder that reuses one dither), then for any two vectors
    the coordinate-wise difference is a multiple of the lattice spacing.
    Returns the mean distance of such differences to the nearest multiple of
    ``spacing``, as a fraction of ``spacing``: about 0.25 for unrelated
    values, near 0 for a shared lattice.

    ``spacing`` is the spacing of the lattice the *stored values* lie on.
    A QIM encoder with ``M`` symbols uses ``M`` lattices of spacing ``step``
    offset by ``step / M``, and a stored coordinate is on whichever of them
    its symbol selects, so two records differ by multiples of ``step / M``,
    not of ``step``. Pass the sub-lattice spacing ``step / M``
    (``QIMChannel.symbol_spacing``). With the full ``step`` the statistic
    reads 0.25 for a shared dither as well, for every ``M > 1``.

    ``QIMChannel`` defines its step relative to each vector's norm, so its
    lattice is shared only after dividing each vector by its norm. Set
    ``relative_to_norm`` for that: every row is divided by its norm first and
    ``spacing`` is then in units of the norm
    (``channel.symbol_spacing(1.0, dim)``). Without it, norms that differ by
    a few parts in ten thousand already blur the lattice.

    A per-record dither leaves nothing for this test to find; it reads 0.25.
    """
    batch = np.asarray(batch, dtype=np.float64)
    if spacing <= 0.0:
        raise ValueError("spacing must be positive")
    if relative_to_norm:
        batch = batch / np.linalg.norm(batch, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, batch.shape[0], size=pairs)
    j = rng.integers(0, batch.shape[0], size=pairs)
    keep = i != j
    diff = batch[i[keep]] - batch[j[keep]]
    residue = np.mod(diff, spacing)
    return float(np.mean(np.minimum(residue, spacing - residue)) / spacing)
