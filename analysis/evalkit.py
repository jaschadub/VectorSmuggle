# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Shared protocol for the detector evaluation.

Every experiment in the revised study answers the same question: *given
detectors fitted on clean vectors, how well do they separate clean test
vectors from modified versions of the same vectors?* This module fixes how
that question is asked so that numbers are comparable across experiments:

* Splits are made by **source document**, never by chunk, into three parts:
  ``train`` (detectors are fitted here), ``cal`` (clean vectors used only to
  centre scores and to set thresholds) and ``test``.
* Scores are reported **two-sided**: a detector's raw score is turned into
  ``|score - median(cal scores)|`` so that a batch that looks *more* typical
  than clean data counts as detected too. The raw one-sided AUC is kept for
  comparison with the original paper.
* A threshold for a target false-positive rate is taken from the ``cal``
  scores and the false-positive rate actually realised on the clean test
  vectors is reported next to the true-positive rate.
* Everything is repeated over several random splits; tables report the mean
  over splits and the spread across them. Within one split, a bootstrap that
  resamples whole documents gives an interval that respects the pairing of
  clean and modified versions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM

from analysis.detectors.geometry import KNNDistanceDetector, MahalanobisPCADetector
from analysis.detectors.invariants import (
    DiagonalMahalanobisDetector,
    LowVarianceCoordinateDetector,
    NormInvariantDetector,
    PrecisionGridDetector,
)

# --- basic statistics --------------------------------------------------------


def auc(clean_scores: np.ndarray, modified_scores: np.ndarray) -> float:
    """Probability that a modified vector scores above a clean one (ties count half)."""
    y = np.r_[np.zeros(len(clean_scores)), np.ones(len(modified_scores))]
    return float(roc_auc_score(y, np.r_[clean_scores, modified_scores]))


def centre(scores: np.ndarray, calibration_scores: np.ndarray) -> np.ndarray:
    """Two-sided score: distance from the median of clean calibration scores."""
    return np.abs(np.asarray(scores) - float(np.median(calibration_scores)))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial confidence interval for ``k`` successes out of ``n``."""
    if n == 0:
        return (0.0, 1.0)
    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - a, k + 1, n - k))
    return (lo, hi)


def grouped_bootstrap_auc(
    clean_scores: np.ndarray,
    modified_scores: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval for the AUC, resampling whole groups (documents).

    ``clean_scores[i]`` and ``modified_scores[i]`` belong to the same record
    and ``groups[i]`` is its document; resampling a document brings both
    versions of all its records, which respects both the pairing and the
    within-document dependence.
    """
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(uniq.size)]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, uniq.size, size=uniq.size)
        idx = np.concatenate([members[g] for g in pick])
        vals[b] = auc(clean_scores[idx], modified_scores[idx])
    a = (1.0 - level) / 2.0
    return (float(np.quantile(vals, a)), float(np.quantile(vals, 1.0 - a)))


def tpr_at_fpr(
    calibration_scores: np.ndarray,
    clean_test_scores: np.ndarray,
    modified_scores: np.ndarray,
    target_fpr: float,
) -> dict[str, float | bool]:
    """Detection rate at a threshold set on calibration data.

    The threshold is the ``1 - target_fpr`` quantile of the clean calibration
    scores. ``supported`` is False when the calibration set has fewer than
    ``10 / target_fpr`` vectors, in which case the quantile is not
    meaningfully estimated and the row should not be quoted as an operating
    point.
    """
    cal = np.sort(np.asarray(calibration_scores))
    threshold = float(np.quantile(cal, 1.0 - target_fpr, method="higher"))
    fp = int(np.sum(clean_test_scores > threshold))
    tp = int(np.sum(modified_scores > threshold))
    lo, hi = clopper_pearson(tp, len(modified_scores))
    return {
        "target_fpr": target_fpr,
        "threshold": threshold,
        "supported": bool(len(cal) * target_fpr >= 10),
        "realised_fpr": fp / max(len(clean_test_scores), 1),
        "tpr": tp / max(len(modified_scores), 1),
        "tpr_lo": lo,
        "tpr_hi": hi,
    }


# --- splits ------------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    cal: np.ndarray
    test: np.ndarray


def grouped_split(groups: Sequence, seed: int, fractions: tuple[float, float, float] = (0.4, 0.2, 0.4)) -> Split:
    """Split record indices into train / cal / test by whole groups.

    Groups are shuffled and assigned greedily so that each part receives
    about its fraction of the *records* (documents differ in size).
    """
    groups = np.asarray(groups)
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if uniq.size < 3:
        raise ValueError("need at least three groups (documents) to make train / cal / test")
    order = np.random.default_rng(seed).permutation(uniq.size)
    targets = np.array(fractions, dtype=float) / sum(fractions) * groups.size
    filled = np.zeros(3)
    assign = np.empty(uniq.size, dtype=int)
    for pos, g in enumerate(order):
        remaining_groups = uniq.size - pos
        empty = [p for p in range(3) if filled[p] == 0]
        if len(empty) >= remaining_groups:
            part = empty[0]  # make sure no part ends up empty
        else:
            part = int(np.argmax(targets - filled))
        assign[g] = part
        filled[part] += counts[g]
    part_of_record = assign[inv]
    return Split(*(np.flatnonzero(part_of_record == p) for p in range(3)))


# --- detectors ---------------------------------------------------------------


class _Scored:
    """Adapter giving sklearn outlier models the ``fit`` / ``score`` interface."""

    def __init__(self, model, max_fit: int | None = None, seed: int = 0) -> None:
        self.model = model
        self.max_fit = max_fit
        self.seed = seed

    def fit(self, x: np.ndarray) -> _Scored:
        if self.max_fit is not None and x.shape[0] > self.max_fit:
            x = x[np.random.default_rng(self.seed).choice(x.shape[0], self.max_fit, replace=False)]
        self.model.fit(x)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "decision_function") and isinstance(self.model, OneClassSVM):
            return -self.model.decision_function(x)
        return -self.model.score_samples(x)


def default_detectors(seed: int = 0, n_jobs: int = 1, svm_max_fit: int = 3000) -> dict[str, Callable[[], object]]:
    """Factories for the standard detector set.

    ``iforest`` and ``ocsvm`` use the hyper-parameters of the original paper
    (200 trees, contamination 0.05; RBF kernel, nu 0.05, gamma 'scale'). The
    SVM is fitted on at most ``svm_max_fit`` training vectors.
    """
    return {
        "iforest": lambda: _Scored(IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=n_jobs)),
        "ocsvm": lambda: _Scored(OneClassSVM(kernel="rbf", nu=0.05, gamma="scale"), max_fit=svm_max_fit, seed=seed),
        "knn": lambda: KNNDistanceDetector(k=1),
        "mahalanobis": lambda: MahalanobisPCADetector(n_components=64),
        "diag": DiagonalMahalanobisDetector,
        "lowvar": lambda: LowVarianceCoordinateDetector(n_coords=8),
        "norm": NormInvariantDetector,
        "grid": PrecisionGridDetector,
    }


# --- the protocol ------------------------------------------------------------


@dataclass
class ConditionResult:
    """Scores of one detector on one condition in one split."""

    condition: str
    detector: str
    split_seed: int
    n_train: int
    n_cal: int
    n_test: int
    auc_one_sided: float
    auc_two_sided: float
    tpr: dict = field(default_factory=dict)


@dataclass
class FittedSplit:
    """Detectors fitted on one split, with clean scores cached."""

    seed: int
    split: Split
    detectors: dict[str, object]
    cal_scores: dict[str, np.ndarray]
    clean_test_scores: dict[str, np.ndarray]


def fit_split(
    embeddings: np.ndarray,
    groups: Sequence,
    seed: int,
    detector_factories: dict[str, Callable[[], object]] | None = None,
    fractions: tuple[float, float, float] = (0.4, 0.2, 0.4),
    max_test: int | None = None,
    max_train: int | None = None,
) -> FittedSplit:
    """Make one grouped split and fit every detector on its training part.

    ``max_train`` / ``max_test`` subsample those parts (after the grouped
    split, so documents never straddle parts) to bound run time at scale.
    """
    split = grouped_split(groups, seed, fractions)
    rng = np.random.default_rng(seed + 10_000)
    train, cal, test = split.train, split.cal, split.test
    if max_train is not None and train.size > max_train:
        train = np.sort(rng.choice(train, max_train, replace=False))
    if max_test is not None and test.size > max_test:
        test = np.sort(rng.choice(test, max_test, replace=False))
    if max_test is not None and cal.size > max_test:
        cal = np.sort(rng.choice(cal, max_test, replace=False))
    split = Split(train, cal, test)
    factories = detector_factories or default_detectors(seed)
    detectors = {name: make().fit(embeddings[train]) for name, make in factories.items()}
    return FittedSplit(
        seed=seed,
        split=split,
        detectors=detectors,
        cal_scores={name: det.score(embeddings[cal]) for name, det in detectors.items()},
        clean_test_scores={name: det.score(embeddings[test]) for name, det in detectors.items()},
    )


def score_condition(
    fitted: FittedSplit,
    condition: str,
    modified_test: np.ndarray,
    fprs: Sequence[float] = (0.05, 0.01),
) -> list[ConditionResult]:
    """Score modified versions of the split's test vectors with every fitted detector."""
    out: list[ConditionResult] = []
    for name, det in fitted.detectors.items():
        cal = fitted.cal_scores[name]
        clean = fitted.clean_test_scores[name]
        mod = det.score(modified_test)
        two_clean, two_mod, two_cal = centre(clean, cal), centre(mod, cal), centre(cal, cal)
        out.append(
            ConditionResult(
                condition=condition,
                detector=name,
                split_seed=fitted.seed,
                n_train=int(fitted.split.train.size),
                n_cal=int(fitted.split.cal.size),
                n_test=int(fitted.split.test.size),
                auc_one_sided=auc(clean, mod),
                auc_two_sided=auc(two_clean, two_mod),
                tpr={f"{a:g}": tpr_at_fpr(two_cal, two_clean, two_mod, a) for a in fprs},
            )
        )
    return out


def summarise(results: Sequence[ConditionResult]) -> list[dict]:
    """Aggregate per-split results into one row per (condition, detector)."""
    rows: dict[tuple[str, str], list[ConditionResult]] = {}
    for r in results:
        rows.setdefault((r.condition, r.detector), []).append(r)
    table = []
    for (condition, detector), rs in rows.items():
        two = np.array([r.auc_two_sided for r in rs])
        one = np.array([r.auc_one_sided for r in rs])
        row = {
            "condition": condition,
            "detector": detector,
            "n_splits": len(rs),
            "n_train": int(np.mean([r.n_train for r in rs])),
            "n_cal": int(np.mean([r.n_cal for r in rs])),
            "n_test": int(np.mean([r.n_test for r in rs])),
            "auc_two_sided_mean": float(two.mean()),
            "auc_two_sided_sd": float(two.std(ddof=1)) if two.size > 1 else 0.0,
            "auc_two_sided_min": float(two.min()),
            "auc_two_sided_max": float(two.max()),
            "auc_one_sided_mean": float(one.mean()),
            "auc_one_sided_sd": float(one.std(ddof=1)) if one.size > 1 else 0.0,
        }
        for key in rs[0].tpr:
            tprs = np.array([r.tpr[key]["tpr"] for r in rs])
            fprs = np.array([r.tpr[key]["realised_fpr"] for r in rs])
            row[f"tpr_at_{key}_mean"] = float(tprs.mean())
            row[f"realised_fpr_at_{key}_mean"] = float(fprs.mean())
            row[f"tpr_at_{key}_supported"] = bool(all(r.tpr[key]["supported"] for r in rs))
        table.append(row)
    return table


def results_to_dicts(results: Sequence[ConditionResult]) -> list[dict]:
    return [asdict(r) for r in results]
