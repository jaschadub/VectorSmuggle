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
* Detection is also reported for a **batch** of vectors, because an auditor
  of a store sees all of them: the per-vector deflection ``d'`` of a score and
  the power of a test on the mean score of ``N`` vectors (``pooled_power``).
  A per-vector AUC that is indistinguishable from 0.5 on a few dozen test
  vectors is compatible with a deflection that a few hundred pooled vectors
  resolve.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import NamedTuple

import numpy as np
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM

from analysis.detectors.geometry import KNNDistanceDetector, MahalanobisPCADetector, MinorDirectionDetector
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


# --- batch-level (pooled) statistics -----------------------------------------

POOLED_SIZES = (10, 30, 100, 300, 1000, 3000)


class BatchResampler:
    """Random batches, drawn once, of several sizes from ``n`` records.

    A batch of size ``N`` is ``N`` record positions drawn with replacement.
    ``means`` returns the mean of a score vector over every batch. Keeping
    the batches fixed lets many score vectors of the same records (several
    detectors, clean and modified versions) be evaluated on the same
    batches, at the cost of one gather or one matrix product each.
    """

    def __init__(self, n: int, sizes: Sequence[int], n_draws: int = 2000, seed: int | Sequence[int] = 0) -> None:
        if n < 1:
            raise ValueError("need at least one record to resample")
        if any(int(size) < 1 for size in sizes):
            raise ValueError("batch sizes must be positive")
        self.n = int(n)
        self.sizes = tuple(int(size) for size in sizes)
        self.n_draws = int(n_draws)
        rng = np.random.default_rng(seed)
        self._plans: list[tuple[str, np.ndarray]] = []
        for size in self.sizes:
            if size <= self.n:
                # small batch: the positions themselves
                self._plans.append(("index", rng.integers(0, self.n, size=(self.n_draws, size), dtype=np.int32)))
            else:
                # large batch: how often each record was drawn, as a weight
                counts = rng.multinomial(size, np.full(self.n, 1.0 / self.n), size=self.n_draws)
                self._plans.append(("weight", counts / float(size)))

    def means(self, scores: np.ndarray) -> np.ndarray:
        """Batch means of ``scores``, shape ``(len(sizes), n_draws)``."""
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if scores.size != self.n:
            raise ValueError(f"resampler was built for {self.n} records, got {scores.size} scores")
        out = np.empty((len(self.sizes), self.n_draws))
        for row, (how, plan) in enumerate(self._plans):
            out[row] = scores[plan].mean(axis=1) if how == "index" else plan @ scores
        return out


class Deflection(NamedTuple):
    """Per-vector shift of a score: ``value`` is ``d'``, with its standard error and the z-score of the shift."""

    value: float
    se: float
    shift_z: float


def _signed_ratio(numerator: float, denominator: float) -> float:
    """``numerator / denominator``, with 0 / 0 = 0 and x / 0 = plus or minus infinity."""
    if denominator > 0.0:
        return numerator / denominator
    return 0.0 if numerator == 0.0 else math.copysign(math.inf, numerator)


def deflection(clean_scores: np.ndarray, modified_scores: np.ndarray, paired: bool = False) -> Deflection:
    """Per-vector deflection ``d' = (mean_modified - mean_clean) / sd_clean``, its standard error, and a z-score.

    ``d'`` is the shift of the score caused by the modification, in units of
    the clean spread. A test on the mean score of ``N`` vectors separates
    the two hypotheses by about ``d' * sqrt(N)`` standard errors, which is
    why a ``d'`` far too small to see per vector matters for a store.

    Two different uncertainties are returned, because they answer different
    questions:

    * ``se``, the standard error of ``d'`` itself (delta method through the
      influence function). It includes the estimation of ``sd_clean`` and
      says how well the *size* of the deflection, hence a vector count
      derived from it, is known. It is a large-sample formula and comes out
      too small, by 10 to 20% in simulation, for heavy-tailed scores on a
      few dozen vectors.
    * ``shift_z``, the mean shift divided by its own standard error (a
      t-statistic). It says whether there is a shift *at all*; a score that
      is constant on clean vectors except for a few outliers has a poorly
      determined ``sd_clean`` and therefore ``d'``, while the shift is
      beyond doubt.

    With ``paired=True`` (``clean_scores[i]`` and ``modified_scores[i]`` are
    the same record) both use the per-record differences.

    Degenerate cases: if the clean scores are constant, ``d'`` is 0 when the
    modified mean equals that constant and plus or minus infinity otherwise,
    and ``se`` is 0; ``shift_z`` is infinite when the shift is non-zero and
    has no spread.
    """
    clean = np.asarray(clean_scores, dtype=np.float64).reshape(-1)
    mod = np.asarray(modified_scores, dtype=np.float64).reshape(-1)
    if clean.size < 2 or mod.size < 1:
        raise ValueError("need at least two clean scores and one modified score")
    if paired and clean.size != mod.size:
        raise ValueError("paired scores must have the same length")
    shift = float(mod.mean() - clean.mean())
    if paired:
        shift_se = float((mod - clean).std(ddof=1)) / math.sqrt(clean.size)
    else:
        shift_se = math.sqrt(float(clean.var(ddof=1)) / clean.size + (float(mod.var(ddof=1)) / mod.size if mod.size > 1 else 0.0))
    shift_z = _signed_ratio(shift, shift_se)
    sd = float(clean.std(ddof=1))
    if sd == 0.0:
        return Deflection(_signed_ratio(shift, 0.0), 0.0, shift_z)
    d = shift / sd
    centred = clean - clean.mean()
    # influence of one record on d': through the two means and through sd_clean
    clean_part = -centred / sd - 0.5 * d * (centred**2 / sd**2 - 1.0)
    mod_part = (mod - mod.mean()) / sd
    if paired:
        se = float((clean_part + mod_part).std(ddof=1)) / math.sqrt(clean.size)
    else:
        var_mod = float(mod_part.var(ddof=1)) / mod.size if mod.size > 1 else 0.0
        se = math.sqrt(float(clean_part.var(ddof=1)) / clean.size + var_mod)
    return Deflection(d, se, shift_z)


def n_for_power(sizes: Sequence[int], power: Sequence[float], target: float = 0.9) -> float | None:
    """Batch size at which a power curve first reaches ``target``.

    Interpolates linearly in ``log N`` between the two listed sizes that
    bracket the first crossing. Returns the smallest listed size if the
    curve is already at ``target`` there (read it as "at most"), and ``None``
    if the curve never reaches ``target`` within the listed sizes.
    """
    sizes = [float(size) for size in sizes]
    power = [float(p) for p in power]
    for pos, value in enumerate(power):
        if value >= target:
            if pos == 0:
                return sizes[0]
            before = power[pos - 1]
            frac = (target - before) / (value - before)
            return float(math.exp(math.log(sizes[pos - 1]) + frac * (math.log(sizes[pos]) - math.log(sizes[pos - 1]))))
    return None


@dataclass(frozen=True)
class PooledPower:
    """Result of ``pooled_power``: power of a mean-score test per batch size, and the deflection."""

    sizes: tuple[int, ...]
    power: tuple[float, ...]
    deflection: float
    deflection_se: float
    shift_z: float
    target_fpr: float
    n_draws: int
    n_clean: int
    n_modified: int
    paired: bool

    def n_for_power(self, target: float = 0.9) -> float | None:
        """Batch size at which the power reaches ``target`` (see the module-level ``n_for_power``)."""
        return n_for_power(self.sizes, self.power, target)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["sizes"], out["power"] = list(self.sizes), list(self.power)
        out["n_for_power_90"] = self.n_for_power(0.9)
        return out


def _pooled_thresholds(clean_batch_means: np.ndarray, target_fpr: float) -> np.ndarray:
    return np.quantile(clean_batch_means, 1.0 - target_fpr, axis=1, method="higher")


def pooled_power(
    clean_scores: np.ndarray,
    modified_scores: np.ndarray,
    sizes: Sequence[int] = POOLED_SIZES,
    target_fpr: float = 0.05,
    n_draws: int = 2000,
    seed: int = 0,
    paired: bool = False,
) -> PooledPower:
    """Power of a batch-level test on the mean score, by resampling.

    For each batch size ``N``: draw ``n_draws`` batches of ``N`` clean scores
    and ``n_draws`` batches of ``N`` modified scores, with replacement, and
    report the fraction of modified batches whose mean exceeds the
    ``1 - target_fpr`` quantile of the clean batch means. Also returns the
    per-vector deflection ``d'`` with its standard error and the z-score of
    the shift (``deflection``).

    Pass two-sided (centred) scores, as ``score_condition`` does. The test is
    one-sided on their mean: a modification that moves scores *towards* the
    calibration median has a negative ``d'`` and no power here.

    With ``paired=True`` the two arrays are the two versions of the same
    records and every modified batch uses the record positions of the
    corresponding clean batch. This does not change what is estimated; it
    removes resampling noise from the comparison, so that an unmodified
    copy is flagged in at most ``target_fpr`` of the draws.

    What the numbers assume, and they are optimistic for the defender on
    all three counts: the auditor knows the clean distribution of the batch
    mean exactly; records are independent (chunks of one document are not);
    and the whole batch is modified. Sizes beyond the number of scores
    supplied extrapolate from that sample by resampling it. The sampling
    error of the supplied scores is not in the curve: when the shift is
    within about two of its standard errors of zero (``shift_z``), the curve
    extrapolates noise and must not be quoted, and otherwise the standard
    error of ``d'`` says how far a vector count can be trusted.
    """
    clean = np.asarray(clean_scores, dtype=np.float64).reshape(-1)
    mod = np.asarray(modified_scores, dtype=np.float64).reshape(-1)
    d, se, shift_z = deflection(clean, mod, paired=paired)
    sizes = tuple(int(size) for size in sizes)
    clean_draws = BatchResampler(clean.size, sizes, n_draws, seed)
    mod_draws = clean_draws if paired else BatchResampler(mod.size, sizes, n_draws, [seed, 1])
    thresholds = _pooled_thresholds(clean_draws.means(clean), target_fpr)
    power = np.mean(mod_draws.means(mod) > thresholds[:, None], axis=1)
    return PooledPower(
        sizes=sizes,
        power=tuple(float(p) for p in power),
        deflection=d,
        deflection_se=se,
        shift_z=shift_z,
        target_fpr=float(target_fpr),
        n_draws=int(n_draws),
        n_clean=int(clean.size),
        n_modified=int(mod.size),
        paired=bool(paired),
    )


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

    ``minor`` needs more training vectors than dimensions. With fewer it
    scores every vector zero (its ``underdetermined_`` flag is then set), so
    its AUC reads 0.50 and a table must say why.
    """
    return {
        "iforest": lambda: _Scored(IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=n_jobs)),
        "ocsvm": lambda: _Scored(OneClassSVM(kernel="rbf", nu=0.05, gamma="scale"), max_fit=svm_max_fit, seed=seed),
        "knn": lambda: KNNDistanceDetector(k=1),
        "mahalanobis": lambda: MahalanobisPCADetector(n_components=64),
        "diag": DiagonalMahalanobisDetector,
        "lowvar": lambda: LowVarianceCoordinateDetector(n_coords=8),
        "minor": lambda: MinorDirectionDetector(n_directions=8),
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
    # batch-level statistics of the two-sided scores (see ``pooled_power``)
    deflection: float = 0.0
    deflection_se: float = 0.0
    shift_z: float = 0.0
    pooled: dict = field(default_factory=dict)


@dataclass
class FittedSplit:
    """Detectors fitted on one split, with clean scores cached."""

    seed: int
    split: Split
    detectors: dict[str, object]
    cal_scores: dict[str, np.ndarray]
    clean_test_scores: dict[str, np.ndarray]
    # batches and clean thresholds for the pooled statistics, built on first use
    pooled_cache: dict = field(default_factory=dict, repr=False)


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


def _pooled_for_split(
    fitted: FittedSplit,
    detector: str,
    two_clean: np.ndarray,
    sizes: tuple[int, ...],
    target_fpr: float,
    n_draws: int,
) -> tuple[BatchResampler, np.ndarray]:
    """The split's batches and the detector's clean thresholds, computed once per split."""
    draws_key = ("draws", sizes, n_draws)
    if draws_key not in fitted.pooled_cache:
        fitted.pooled_cache[draws_key] = BatchResampler(two_clean.size, sizes, n_draws, [fitted.seed, 20_000])
    draws = fitted.pooled_cache[draws_key]
    thr_key = ("thresholds", detector, sizes, n_draws, target_fpr)
    if thr_key not in fitted.pooled_cache:
        fitted.pooled_cache[thr_key] = _pooled_thresholds(draws.means(two_clean), target_fpr)
    return draws, fitted.pooled_cache[thr_key]


def score_condition(
    fitted: FittedSplit,
    condition: str,
    modified_test: np.ndarray,
    fprs: Sequence[float] = (0.05, 0.01),
    pooled_sizes: Sequence[int] = POOLED_SIZES,
    pooled_fpr: float = 0.05,
    pooled_draws: int = 2000,
) -> list[ConditionResult]:
    """Score modified versions of the split's test vectors with every fitted detector.

    Besides the per-vector AUCs and rates, each result carries the
    batch-level statistics of the two-sided scores: the deflection ``d'``
    with its standard error, the z-score of the shift and, unless
    ``pooled_sizes`` is empty, the power
    of a mean-score test on batches of those sizes (``pooled_power`` with
    ``paired=True``; the same batches are used for every detector and
    condition of a split).
    """
    out: list[ConditionResult] = []
    sizes = tuple(int(size) for size in pooled_sizes)
    for name, det in fitted.detectors.items():
        cal = fitted.cal_scores[name]
        clean = fitted.clean_test_scores[name]
        mod = det.score(modified_test)
        two_clean, two_mod, two_cal = centre(clean, cal), centre(mod, cal), centre(cal, cal)
        if two_clean.size > 1:
            d, d_se, shift_z = deflection(two_clean, two_mod, paired=True)
        else:
            # A test part of one record has no spread: the convention of a constant clean score
            # (see ``deflection``), so that the protocol still runs on a corpus of three documents.
            d = shift_z = _signed_ratio(float(two_mod.mean() - two_clean.mean()), 0.0)
            d_se = 0.0
        pooled: dict = {}
        if sizes:
            draws, thresholds = _pooled_for_split(fitted, name, two_clean, sizes, pooled_fpr, pooled_draws)
            power = np.mean(draws.means(two_mod) > thresholds[:, None], axis=1)
            pooled = {
                "target_fpr": pooled_fpr,
                "n_draws": pooled_draws,
                "power": {str(size): float(p) for size, p in zip(sizes, power, strict=True)},
            }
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
                deflection=d,
                deflection_se=d_se,
                shift_z=shift_z,
                pooled=pooled,
            )
        )
    return out


def summarise(results: Sequence[ConditionResult]) -> list[dict]:
    """Aggregate per-split results into one row per (condition, detector).

    Batch-level columns: ``deflection_mean`` / ``deflection_sd`` (mean and
    spread of ``d'`` over splits), ``deflection_se_mean`` (its mean
    within-split standard error) and ``shift_z_mean`` (mean z-score of the
    shift); ``pooled_power_mean`` (mean power over splits, keyed by batch
    size) and ``n_for_power_90`` (batch size at which that mean curve
    reaches 0.9; ``None`` if it does not within the listed sizes, the
    smallest listed size if it is already there). ``n_for_power_90`` is
    computed for every row; quote it only where the shift is resolved
    (``|shift_z_mean|`` of about two or more, or a clean score with no
    spread), because otherwise the curve extrapolates sampling noise. The
    test sets of different splits overlap, so these means are not more
    certain than one split's value. ``d'`` and the z-score are infinite in
    a split where the quantity they are scaled by has no spread while the
    shift is not zero; the mean is then ``None`` and
    ``deflection_nonfinite_splits`` / ``shift_z_nonfinite_splits`` count
    such splits.
    """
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
        defl = np.array([r.deflection for r in rs], dtype=np.float64)
        finite = np.isfinite(defl)
        row["deflection_mean"] = float(defl.mean()) if finite.all() else None
        row["deflection_sd"] = (float(defl.std(ddof=1)) if defl.size > 1 else 0.0) if finite.all() else None
        row["deflection_se_mean"] = float(np.mean([r.deflection_se for r in rs]))
        row["deflection_nonfinite_splits"] = int((~finite).sum())
        z = np.array([r.shift_z for r in rs], dtype=np.float64)
        z_finite = np.isfinite(z)
        row["shift_z_mean"] = float(z.mean()) if z_finite.all() else None
        row["shift_z_nonfinite_splits"] = int((~z_finite).sum())
        if all(r.pooled for r in rs):
            sizes = list(rs[0].pooled["power"])
            mean_power = {size: float(np.mean([r.pooled["power"][size] for r in rs])) for size in sizes}
            row["pooled_target_fpr"] = rs[0].pooled["target_fpr"]
            row["pooled_power_mean"] = mean_power
            row["n_for_power_90"] = n_for_power([int(size) for size in sizes], [mean_power[size] for size in sizes], 0.9)
        table.append(row)
    return table


def results_to_dicts(results: Sequence[ConditionResult]) -> list[dict]:
    return [asdict(r) for r in results]
