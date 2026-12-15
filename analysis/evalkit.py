# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Shared protocol for the detector evaluation (version 3).

Every experiment asks the same question: *given detectors fitted on clean
vectors, how well do they separate clean test vectors from modified
versions of the same vectors?* This module fixes how the question is asked.
The constants (fractions, seeds, grids, levels) are in
``analysis/eval_config.py``.

* **Splits** are made by source document into ``fit`` (detectors are fitted
  here), ``cal`` (clean vectors used only for the probability-integral
  transform and for thresholds) and ``test``. Scores of the fitting vectors
  are never used for anything. A chunk-level split exists only to reproduce
  the "same documents on both sides" setting of the original paper.
* **Two statistics** per detector and condition. ``A_plus`` is the
  probability that a modified vector scores above a clean one, in the
  direction the detector declares (higher = more anomalous). ``A_fold`` is
  the same probability for ``u = |F_cal(s) - 1/2|``, where ``F_cal`` is the
  empirical distribution of the calibration scores: it sees modifications
  that move scores in both directions or towards the typical value.
* **Intervals** come from resampling whole documents of the test fold
  (clean and modified versions of a record travel together; the calibration
  documents are redrawn in the same replicate) in every split, and pooling
  the replicates of all splits. The point estimate is the mean over splits.
* **Decisions** are made on bounds, not on point estimates: ``detected`` at
  a level and ``at chance`` within a margin (``decide``).
* **Fixed false-positive rates** use a conformal threshold from the
  calibration fold and are reported only where the fold is large enough.
* **A store is audited as a whole.** ``PooledBatches`` gives the rate at
  which a batch of ``N`` vectors is told apart from the calibration scores
  by a rank test and by a Kolmogorov-Smirnov test, for modified batches and,
  as the false-alarm rate that has to stand next to it, for clean ones.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse, special, stats
from scipy.sparse import csgraph
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from analysis import eval_config as cfg
from analysis.detectors.geometry import KNNDistanceDetector, MahalanobisPCADetector, MinorDirectionDetector
from analysis.detectors.invariants import (
    DiagonalMahalanobisDetector,
    LowVarianceCoordinateDetector,
    NormInvariantDetector,
    PrecisionGridDetector,
    RepeatedValueDetector,
)

# --- basic statistics --------------------------------------------------------


def auc_plus(clean_scores: np.ndarray, modified_scores: np.ndarray) -> float:
    """Probability that a modified vector scores above a clean one (ties count half)."""
    clean = np.asarray(clean_scores, dtype=np.float64).reshape(-1)
    mod = np.asarray(modified_scores, dtype=np.float64).reshape(-1)
    if clean.size == 0 or mod.size == 0:
        raise ValueError("need at least one clean and one modified score")
    ranks = stats.rankdata(np.r_[clean, mod])
    u = ranks[clean.size :].sum() - mod.size * (mod.size + 1) / 2.0
    return float(u / (clean.size * mod.size))


def pit_fold(scores: np.ndarray, calibration_scores: np.ndarray) -> np.ndarray:
    """``u = |F_cal(s) - 1/2|``: how far a score is from the middle of the clean calibration scores.

    ``F_cal`` is the mid-rank empirical distribution function of the
    calibration scores, so the shape of the score distribution does not
    matter. A score outside the calibration range gets 1/2 plus its distance
    beyond the range (in units of the range), so that such scores are
    ordered among themselves instead of all tying at 1/2.
    """
    cal = np.sort(np.asarray(calibration_scores, dtype=np.float64).reshape(-1))
    if cal.size == 0:
        raise ValueError("need at least one calibration score")
    return _pit_rows(np.asarray(scores, dtype=np.float64).reshape(-1), cal, np.ones((1, cal.size)))[0]


def auc_fold(clean_scores: np.ndarray, modified_scores: np.ndarray, calibration_scores: np.ndarray) -> float:
    """``auc_plus`` of the folded scores ``pit_fold``."""
    return auc_plus(pit_fold(clean_scores, calibration_scores), pit_fold(modified_scores, calibration_scores))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial confidence interval for ``k`` successes out of ``n``."""
    if n == 0:
        return (0.0, 1.0)
    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - a, k + 1, n - k))
    return (lo, hi)


def zero_event_bound(n: int, level: float = 0.95) -> float:
    """One-sided upper bound on a rate when no event was seen in ``n`` independent trials."""
    if n <= 0:
        return 1.0
    return float(1.0 - (1.0 - level) ** (1.0 / n))


# --- weighted rank statistics ------------------------------------------------


def weighted_auc(values: np.ndarray, weights: np.ndarray, n_clean: int) -> np.ndarray:
    """Weighted ``A_plus`` for many weightings at once.

    ``values`` holds the clean scores first (``n_clean`` of them), then the
    modified ones; it is one vector shared by all rows, or one row per
    weighting. ``weights`` has one row per weighting (a bootstrap replicate:
    how often each record was drawn). Returns, per row,

        sum_{i clean, j modified} w_i w_j (1[v_j > v_i] + 1/2 1[v_j = v_i]) / (W_clean W_modified)

    and NaN for a row in which one side has no weight. Ties are handled
    exactly; the cost is one sort.
    """
    weights = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    values = np.asarray(values, dtype=np.float64)
    n = weights.shape[1]
    if values.shape[-1] != n:
        raise ValueError(f"{values.shape[-1]} values for {n} weights")
    if values.ndim == 1:
        order = np.argsort(values, kind="stable")
        v = values[order]
        w = weights[:, order]
        is_mod = order >= n_clean
        is_start = np.r_[True, v[1:] != v[:-1]]
        is_end = np.r_[is_start[1:], True]
    else:
        order = np.argsort(values, axis=1, kind="stable")
        v = np.take_along_axis(values, order, axis=1)
        w = np.take_along_axis(weights, order, axis=1)
        is_mod = order >= n_clean
        is_start = np.ones(v.shape, dtype=bool)
        is_start[:, 1:] = v[:, 1:] != v[:, :-1]
        is_end = np.ones(v.shape, dtype=bool)
        is_end[:, :-1] = is_start[:, 1:]
    w_clean = np.where(is_mod, 0.0, w)
    w_mod = w - w_clean
    through = np.cumsum(w_clean, axis=1)  # clean weight up to and including each position
    before = through - w_clean
    # clean weight strictly below the tie group of a position: `before` at the start of its group
    below = np.maximum.accumulate(np.where(is_start, before, 0.0), axis=1)
    # clean weight up to the end of the group: `through` at the group's last position
    upto = np.minimum.accumulate(np.where(is_end, through, np.inf)[:, ::-1], axis=1)[:, ::-1]
    numerator = np.sum(w_mod * (0.5 * (below + upto)), axis=1)
    denominator = w_clean.sum(axis=1) * w_mod.sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


@dataclass
class UnitPairs:
    """The (clean, modified) pairs of records that belong to the same unit (document), sorted by unit."""

    clean: np.ndarray  # position of the pair's record on the clean side
    modified: np.ndarray  # position of its record on the modified side
    starts: np.ndarray  # first pair of every unit that has pairs
    units: np.ndarray  # the unit of each such run of pairs
    counts: np.ndarray  # number of pairs per unit, length n_units


def unit_pairs(unit_clean: np.ndarray, unit_modified: np.ndarray, n_units: int) -> UnitPairs:
    """Every pair of a clean and a modified record of one unit.

    ``unit_clean[i]`` and ``unit_modified[j]`` are unit numbers in
    ``0 .. n_units - 1``. When both sides hold the same records this is each
    record with its own modified version and with the modified versions of
    the other records of its document.
    """
    unit_clean = np.asarray(unit_clean, dtype=np.int64)
    unit_modified = np.asarray(unit_modified, dtype=np.int64)
    order_c, order_m = np.argsort(unit_clean, kind="stable"), np.argsort(unit_modified, kind="stable")
    count_c, count_m = np.bincount(unit_clean, minlength=n_units), np.bincount(unit_modified, minlength=n_units)
    start_c, start_m = np.cumsum(count_c) - count_c, np.cumsum(count_m) - count_m
    counts = count_c * count_m
    units = np.flatnonzero(counts)
    clean, modified = [], []
    for u in units:
        c = order_c[start_c[u] : start_c[u] + count_c[u]]
        m = order_m[start_m[u] : start_m[u] + count_m[u]]
        clean.append(np.repeat(c, m.size))
        modified.append(np.tile(m, c.size))
    empty = np.zeros(0, dtype=np.int64)
    run = counts[units]
    return UnitPairs(clean=np.concatenate(clean) if clean else empty, modified=np.concatenate(modified) if modified else empty,
                     starts=(np.cumsum(run) - run).astype(np.int64), units=units, counts=counts.astype(np.float64))


def same_unit_sums(clean: np.ndarray, modified: np.ndarray, pairs: UnitPairs, max_cells: int = 4_000_000) -> np.ndarray:
    """Per unit, the sum over its pairs of ``1[modified > clean] + 1/2 1[modified = clean]``.

    The values are one vector per side (result of length ``n_units``) or one
    row per weighting on each side (result ``(rows, n_units)``).
    """
    clean = np.asarray(clean, dtype=np.float64)
    modified = np.asarray(modified, dtype=np.float64)
    out = np.zeros(clean.shape[:-1] + (pairs.counts.size,))
    if pairs.clean.size == 0:
        return out
    if clean.ndim == 1:
        c, m = clean[pairs.clean], modified[pairs.modified]
        out[pairs.units] = np.add.reduceat((m > c) + 0.5 * (m == c), pairs.starts)
        return out
    step = max(1, max_cells // pairs.clean.size)
    for lo in range(0, clean.shape[0], step):
        c, m = clean[lo : lo + step][:, pairs.clean], modified[lo : lo + step][:, pairs.modified]
        out[lo : lo + step][:, pairs.units] = np.add.reduceat((m > c) + 0.5 * (m == c), pairs.starts, axis=1)
    return out


def cross_unit_auc(a_all: np.ndarray | float, total: np.ndarray | float, within: np.ndarray | float,
                   within_count: np.ndarray | float) -> np.ndarray:
    """``A_plus`` over the pairs whose two records belong to different units.

    ``a_all`` is the statistic over all ``total`` (weighted) pairs,
    ``within`` the (weighted) sum of ``same_unit_sums`` and ``within_count``
    the (weighted) number of same-unit pairs. NaN when every pair is inside
    one unit.
    """
    numerator = np.asarray(total, dtype=np.float64) * a_all - within
    denominator = np.asarray(total - within_count, dtype=np.float64)
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def auc_cross(clean: np.ndarray, modified: np.ndarray, pairs: UnitPairs) -> float:
    """``auc_plus`` over the pairs of records from different units (the detector never sees a clean chunk of a new document)."""
    clean = np.asarray(clean, dtype=np.float64).reshape(-1)
    modified = np.asarray(modified, dtype=np.float64).reshape(-1)
    within = same_unit_sums(clean, modified, pairs).sum()
    return float(cross_unit_auc(auc_plus(clean, modified), clean.size * modified.size, within, pairs.counts.sum()))


def auc_cross_replicates(values: np.ndarray, weights: np.ndarray, n_clean: int, pairs: UnitPairs,
                         unit_counts: np.ndarray) -> np.ndarray:
    """``auc_cross`` in every bootstrap replicate.

    ``values`` and ``weights`` are as in ``weighted_auc`` (the weight of a
    record is how often its unit was drawn); ``unit_counts`` holds those
    multiplicities per unit, ``(replicates, n_units)``. A unit drawn ``c``
    times contributes ``c * c`` copies of each of its same-unit pairs, and
    all of them are left out.
    """
    weights = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    values = np.asarray(values, dtype=np.float64)
    squared = np.asarray(unit_counts, dtype=np.float64) ** 2
    sums = same_unit_sums(values[..., :n_clean], values[..., n_clean:], pairs)
    within = np.sum(squared * sums, axis=1) if sums.ndim == 2 else squared @ sums
    total = weights[:, :n_clean].sum(axis=1) * weights[:, n_clean:].sum(axis=1)
    return cross_unit_auc(weighted_auc(values, weights, n_clean), total, within, squared @ pairs.counts)


def _pit_rows(values: np.ndarray, cal_sorted: np.ndarray, cal_weights: np.ndarray) -> np.ndarray:
    """``pit_fold`` of ``values`` under each row of weights on the sorted calibration scores, shape ``(rows, n)``."""
    lo = np.searchsorted(cal_sorted, values, side="left")
    hi = np.searchsorted(cal_sorted, values, side="right")
    cum = np.concatenate([np.zeros((cal_weights.shape[0], 1)), np.cumsum(cal_weights, axis=1)], axis=1)
    # |F - 1/2| from integer counts, so that scores mirrored around the middle tie exactly
    folded = np.abs(cum[:, lo] + cum[:, hi] - cum[:, -1:]) / (2.0 * cum[:, -1:])
    positive = cal_weights > 0
    first = positive.argmax(axis=1)
    last = cal_sorted.size - 1 - positive[:, ::-1].argmax(axis=1)
    span = float(cal_sorted[-1] - cal_sorted[0])
    scale = span if span > 0.0 else 1.0
    beyond = np.maximum(values[None, :] - cal_sorted[last][:, None], cal_sorted[first][:, None] - values[None, :])
    return folded + np.maximum(beyond, 0.0) / scale


def conformal_thresholds(cal_sorted: np.ndarray, cal_weights: np.ndarray, alpha: float, upper: bool = True) -> np.ndarray:
    """Per row of weights: the ``k``-th most extreme calibration score, ``k = floor(alpha (n + 1))``.

    ``n`` is the row's total weight (the size of the resampled calibration
    set). A new clean score exchangeable with the calibration scores lies
    beyond the returned value with probability at most ``alpha``. With
    ``k < 1`` nothing can be rejected at that level and the threshold is
    infinite (minus infinity for the lower tail).
    """
    cal_weights = np.atleast_2d(cal_weights)
    k = np.floor(alpha * (cal_weights.sum(axis=1) + 1.0))
    ordered = cal_sorted[::-1] if upper else cal_sorted
    cum = np.cumsum(cal_weights[:, ::-1] if upper else cal_weights, axis=1)
    index = (cum >= k[:, None]).argmax(axis=1)
    return np.where(k >= 1.0, ordered[index], np.inf if upper else -np.inf)


def unit_weights(unit_index: np.ndarray, n_units: int, n_bootstrap: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap multiplicities of records when whole units (documents) are resampled, shape ``(n_bootstrap, n_records)``."""
    counts = rng.multinomial(n_units, np.full(n_units, 1.0 / n_units), size=n_bootstrap)
    return counts[:, unit_index].astype(np.float64)


def paired_rank_contributions(clean: np.ndarray, modified: np.ndarray, unit_index: np.ndarray, n_units: int,
                              pairs: UnitPairs | None = None) -> np.ndarray:
    """Each unit's contribution to ``A_plus - 1/2`` of paired scores.

    With ``r`` the mid-ranks in the pooled sample of both versions,
    ``A_plus - 1/2 = sum_i (r(modified_i) - r(clean_i)) / (2 n^2)`` over all
    pairs. Swapping the two versions of the records of a unit flips the sign
    of its term and leaves the pooled ranks alone, so a sign-flip
    permutation test needs only these per-unit sums
    (``permutation_p_value``). With ``pairs`` the terms are those of
    ``auc_cross``: the comparisons inside a unit, whose sum ``S_u`` over its
    ``m_u`` pairs also changes sign around ``m_u / 2`` under the swap, are
    taken out, and the terms add up to ``auc_cross - 1/2``.
    """
    n = clean.size
    ranks = stats.rankdata(np.r_[clean, modified])
    half = np.bincount(unit_index, weights=ranks[n:] - ranks[:n], minlength=n_units) / 2.0
    if pairs is None:
        return half / (n * n)
    denominator = n * n - pairs.counts.sum()
    if denominator <= 0:
        return np.zeros(n_units)
    return (half - (same_unit_sums(clean, modified, pairs) - pairs.counts / 2.0)) / denominator


def permutation_p_value(contributions: np.ndarray, flips: np.ndarray) -> float:
    """Two-sided sign-flip p-value for ``sum(contributions)``; ``flips`` is ``(n_permutations, n_units)`` of +-1."""
    observed = abs(float(np.sum(contributions)))
    permuted = np.abs(flips @ np.asarray(contributions, dtype=np.float64))
    # the tolerance keeps the identity permutation from losing to its own rounding
    return float((1 + np.sum(permuted >= observed * (1.0 - 1e-12))) / (flips.shape[0] + 1))


# --- batch-level (pooled) detection ------------------------------------------


class PooledBatches:
    """Random batches of test records and the two-sample tests of a batch against calibration scores.

    A batch of size ``N`` is drawn without replacement. Sizes above the
    number of test records are not run (``unsupported``): a batch that
    repeats records is tested as if its values were independent, which
    neither holds the level nor estimates what a real batch of that size
    would show. The batches are drawn once and reused for every detector
    and condition of a split.

    ``rates`` tests each batch against the calibration scores with a
    two-sided Mann-Whitney test (normal approximation with tie and
    continuity corrections) and a Kolmogorov-Smirnov test (asymptotic
    distribution; conservative for scores with ties) and returns the
    fraction of batches rejected at the nominal level ``alpha``. Called on
    modified scores it is a detection rate. Called on the clean test scores
    it is the level the audit actually has, which exceeds ``alpha`` when
    calibration and test documents differ, and has to be read next to it.
    """

    def __init__(self, n_records: int, sizes: Sequence[int] = cfg.POOLED_SIZES, n_batches: int = cfg.POOLED_BATCHES,
                 alpha: float = cfg.POOLED_ALPHA, seed: int | Sequence[int] = 0) -> None:
        if n_records < 1:
            raise ValueError("need at least one record")
        rng = np.random.default_rng(seed)
        self.n_records = int(n_records)
        self.alpha = float(alpha)
        self.n_batches = int(n_batches)
        # per batch size: how often each record is in each batch, shape (n_batches, n_records)
        self.membership: dict[int, np.ndarray] = {}
        self.unsupported: list[int] = []
        for size in (int(s) for s in sizes):
            if size < 1:
                raise ValueError("batch sizes must be positive")
            if size > self.n_records:
                self.unsupported.append(size)
                continue
            chosen = rng.permuted(np.tile(np.arange(self.n_records), (self.n_batches, 1)), axis=1)[:, :size]
            member = np.zeros((self.n_batches, self.n_records))
            np.put_along_axis(member, chosen, 1.0, axis=1)
            self.membership[size] = member

    def p_values(self, calibration_scores: np.ndarray, scores: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
        """Per batch size, the Mann-Whitney (``mw``) and Kolmogorov-Smirnov (``ks``) p-values of every batch."""
        cal = np.sort(np.asarray(calibration_scores, dtype=np.float64).reshape(-1))
        x = np.asarray(scores, dtype=np.float64).reshape(-1)
        if x.size != self.n_records:
            raise ValueError(f"batches were drawn for {self.n_records} records, got {x.size} scores")
        m = cal.size
        values, value_of_record = np.unique(x, return_inverse=True)  # the distinct scores of the records, increasing
        below = np.searchsorted(cal, values, side="left").astype(np.float64)
        upto = np.searchsorted(cal, values, side="right").astype(np.float64)
        equal = upto - below  # calibration scores tied with each distinct value
        cal_counts = np.unique(cal, return_counts=True)[1].astype(np.float64)
        cal_ties = float(np.sum(cal_counts**3 - cal_counts))
        indicator = sparse.csr_matrix((np.ones(x.size), (np.arange(x.size), value_of_record)), shape=(x.size, values.size))
        out: dict[int, dict[str, np.ndarray]] = {}
        for size, member in self.membership.items():
            rows = member.shape[0]
            # how often each distinct value occurs in each batch
            counts = np.ascontiguousarray((indicator.T @ member.T).T)
            total = size + m
            u = counts @ (below + 0.5 * equal)
            # sum of t^3 - t over the distinct values of batch and calibration scores together, t = their multiplicity
            tie_term = cal_ties + 3.0 * (counts @ equal**2) + 3.0 * (counts**2 @ equal) + np.sum(counts**3 - counts, axis=1)
            variance = size * m / 12.0 * ((total + 1.0) - tie_term / (total * (total - 1.0)))
            excess = np.maximum(np.abs(u - size * m / 2.0) - 0.5, 0.0)
            z = np.divide(excess, np.sqrt(np.maximum(variance, 0.0)), out=np.zeros(rows), where=variance > 0)
            # The two distribution functions differ most at a batch value or just before one.
            cum = np.cumsum(counts, axis=1)
            at = np.abs(cum / size - upto / m).max(axis=1)
            before = np.abs((cum - counts) / size - below / m).max(axis=1)
            en = math.sqrt(size * m / total)
            out[size] = {"mw": 2.0 * stats.norm.sf(z), "ks": special.kolmogorov((en + 0.12 + 0.11 / en) * np.maximum(at, before))}
        return out

    def rates(self, calibration_scores: np.ndarray, scores: np.ndarray) -> dict[int, dict[str, float]]:
        """Per batch size, the fraction of batches each test rejects at ``alpha``."""
        return {size: {test: float(np.mean(p < self.alpha)) for test, p in tests.items()}
                for size, tests in self.p_values(calibration_scores, scores).items()}


# --- splits ------------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    fit: np.ndarray
    cal: np.ndarray
    test: np.ndarray


def grouped_split(groups: Sequence, seed: int, fractions: tuple[float, float, float] = cfg.SPLIT_FRACTIONS) -> Split:
    """Split record indices into fit / cal / test by whole groups.

    Groups are shuffled and assigned greedily so that each part receives
    about its fraction of the *records* (documents differ in size).
    """
    groups = np.asarray(groups)
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if uniq.size < 3:
        raise ValueError("need at least three groups (documents) to make fit / cal / test")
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


def chunk_level_split(n: int, seed: int, fractions: tuple[float, float, float] = cfg.SPLIT_FRACTIONS) -> Split:
    """Split record indices at random, ignoring documents ("same documents on both sides").

    This is the setting of the original paper. Chunks of one document land
    in the fitting and in the test part, so it estimates detection for new
    chunks of documents the detector has seen, and must be labelled so.
    """
    if n < 3:
        raise ValueError("need at least three records")
    order = np.random.default_rng(seed).permutation(n)
    share = np.array(fractions, dtype=float) / sum(fractions)
    n_fit = min(max(1, round(share[0] * n)), n - 2)
    n_cal = min(max(1, round(share[1] * n)), n - n_fit - 1)
    return Split(np.sort(order[:n_fit]), np.sort(order[n_fit : n_fit + n_cal]), np.sort(order[n_fit + n_cal :]))


def cluster_groups(embeddings: np.ndarray, threshold: float = cfg.CLUSTER_THRESHOLD, groups: Sequence | None = None,
                   block: int = 2048) -> np.ndarray:
    """Single-linkage clusters of records whose cosine similarity is at least ``threshold``.

    For corpora whose documents are single chunks (duplicate-question data)
    the near-duplicate cluster takes the place of the document as the unit
    of splitting and resampling: two records joined by a chain of pairs at
    or above the threshold never land on different sides of a split. With
    ``groups`` (a document per record), records of one document are joined
    as well, so a cluster never separates them. Returns a cluster label per
    record. Similarities are computed block by block, so memory stays at
    ``block * n`` values.
    """
    x = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.where(norms > 0, norms, 1.0)
    n = x.shape[0]
    rows, cols = [], []
    for start in range(0, n, block):
        r, c = np.nonzero(x[start : start + block] @ x.T >= threshold)
        keep = c > r + start
        rows.append(r[keep] + start)
        cols.append(c[keep])
    if groups is not None:
        order = np.argsort(np.unique(np.asarray(groups), return_inverse=True)[1], kind="stable")
        same = np.asarray(groups)[order][1:] == np.asarray(groups)[order][:-1]
        rows.append(order[:-1][same])
        cols.append(order[1:][same])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = sparse.coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n))
    return csgraph.connected_components(graph, directed=False)[1]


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
        if isinstance(self.model, OneClassSVM):
            return -self.model.decision_function(x)
        return -self.model.score_samples(x)


class SingleDetector:
    """One named detector as a scoring unit."""

    def __init__(self, name: str, detector) -> None:
        self.names = (name,)
        self.detector = detector

    def fit(self, x: np.ndarray) -> SingleDetector:
        self.detector.fit(x)
        return self

    def scores(self, x: np.ndarray) -> dict[str, np.ndarray]:
        return {self.names[0]: np.asarray(self.detector.score(x), dtype=np.float64)}


class KNNUnit:
    """Distance to the k-th nearest fitting vector for several ``k`` from one pass (``knn<k>``)."""

    def __init__(self, ks: Sequence[int] = cfg.KNN_K) -> None:
        self.ks = tuple(int(k) for k in ks)
        self.names = tuple(f"knn{k}" for k in self.ks)
        self.detector = KNNDistanceDetector(k=max(self.ks))

    def fit(self, x: np.ndarray) -> KNNUnit:
        self.detector.fit(x)
        return self

    def scores(self, x: np.ndarray) -> dict[str, np.ndarray]:
        distances = self.detector.kth_distances(x, self.ks)
        return {name: distances[:, col] for col, name in enumerate(self.names)}


class MinorUnit:
    """Largest squared z-score over the ``q`` smallest-variance directions, for several ``q`` (``minor<q>``)."""

    def __init__(self, qs: Sequence[int] = cfg.MINOR_Q) -> None:
        self.qs = tuple(int(q) for q in qs)
        self.names = tuple(f"minor{q}" for q in self.qs)
        self.detector = MinorDirectionDetector(n_directions=max(self.qs))

    def fit(self, x: np.ndarray) -> MinorUnit:
        self.detector.fit(x)
        if self.detector.underdetermined_:
            raise ValueError("the minor-direction check needs more fitting vectors than dimensions")
        return self

    def scores(self, x: np.ndarray) -> dict[str, np.ndarray]:
        z2 = self.detector.z_scores(x) ** 2  # columns in order of increasing variance
        return {name: z2[:, :q].max(axis=1) for q, name in zip(self.qs, self.names, strict=True)}


def detector_units(seed: int, n_fit: int, dim: int, n_jobs: int = 1) -> tuple[list, dict[str, str]]:
    """The detector grid of ``eval_config`` as scoring units, and the detectors that do not apply.

    Returns ``(units, not_applicable)``. ``not_applicable`` maps a detector
    name to the reason it is not run on this data; such a detector is
    absent from every result and must never be shown as 0.50.

    ``iforest`` and ``ocsvm`` keep the hyper-parameters of the original
    paper and are labelled legacy; the SVM is fitted on at most
    ``SVM_MAX_FIT`` vectors.
    """
    units: list = [
        SingleDetector("iforest", _Scored(IsolationForest(**cfg.IFOREST, n_jobs=n_jobs))),
        SingleDetector("ocsvm", _Scored(OneClassSVM(**cfg.OCSVM), max_fit=cfg.SVM_MAX_FIT, seed=seed)),
        KNNUnit(cfg.KNN_K),
        SingleDetector("pca", MahalanobisPCADetector(n_components=max(1, min(cfg.PCA_COMPONENTS, n_fit // 3)))),
        *(SingleDetector(f"lowvar{q}", LowVarianceCoordinateDetector(n_coords=q)) for q in cfg.LOWVAR_Q),
        SingleDetector("diag", DiagonalMahalanobisDetector()),
    ]
    not_applicable: dict[str, str] = {}
    if n_fit > cfg.MINOR_MIN_FIT_PER_DIM * dim:
        units.append(MinorUnit(cfg.MINOR_Q))
    else:
        reason = (f"needs more than {cfg.MINOR_MIN_FIT_PER_DIM} fitting vectors per dimension "
                  f"({n_fit} vectors, {dim} dimensions)")
        not_applicable.update({f"minor{q}": reason for q in cfg.MINOR_Q})
    units += [
        SingleDetector("norm", NormInvariantDetector()),
        SingleDetector("grid", PrecisionGridDetector()),
        SingleDetector("repeats", RepeatedValueDetector()),
    ]
    return units, not_applicable


# --- the protocol ------------------------------------------------------------


@dataclass
class FittedSplit:
    """Detectors fitted on one split, clean scores, and the split's resampling plan."""

    seed: int
    split: Split
    units: list
    names: list[str]
    not_applicable: dict[str, str]
    cal_scores: dict[str, np.ndarray]
    clean_test_scores: dict[str, np.ndarray]
    # resampling unit (document) of each test / calibration record, numbered within the fold
    test_unit: np.ndarray
    cal_unit: np.ndarray
    # corpus-wide unit number of each of the test fold's units
    test_unit_ids: np.ndarray
    test_weights: np.ndarray
    cal_weights: np.ndarray
    pooled: PooledBatches | None
    cache: dict = field(default_factory=dict, repr=False)

    @property
    def n_test_units(self) -> int:
        return int(self.test_unit_ids.size)

    @property
    def test_pairs(self) -> UnitPairs:
        """Each test record with the modified versions of the records of its own unit (itself included)."""
        if "test_pairs" not in self.cache:
            self.cache["test_pairs"] = unit_pairs(self.test_unit, self.test_unit, self.n_test_units)
        return self.cache["test_pairs"]

    @property
    def test_unit_counts(self) -> np.ndarray:
        """How often each test unit was drawn in each bootstrap replicate, shape ``(replicates, units)``."""
        if "test_unit_counts" not in self.cache:
            first = np.unique(self.test_unit, return_index=True)[1]
            self.cache["test_unit_counts"] = self.test_weights[:, first]
        return self.cache["test_unit_counts"]

    def score(self, x: np.ndarray) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for unit in self.units:
            out.update(unit.scores(x))
        return out


def fit_split(
    embeddings: np.ndarray,
    groups: Sequence,
    seed: int,
    make_units: Callable[[int, int, int], tuple[list, dict[str, str]]] | None = None,
    fractions: tuple[float, float, float] = cfg.SPLIT_FRACTIONS,
    max_fit: int | None = None,
    max_cal: int | None = None,
    max_test: int | None = None,
    split_mode: str = "document",
    n_bootstrap: int = 200,
    pooled_sizes: Sequence[int] = cfg.POOLED_SIZES,
) -> FittedSplit:
    """Make one split, fit every detector on its fitting part and draw the split's resampling plan.

    ``split_mode`` is ``"document"`` (whole groups on one side; the group is
    the resampling unit) or ``"chunk"`` (records split at random; the record
    is the resampling unit). ``max_fit`` / ``max_cal`` / ``max_test``
    subsample a part after the split, so documents never straddle parts.
    ``make_units(seed, n_fit, dim)`` returns the scoring units and the
    detectors that do not apply (default: ``detector_units``). An empty
    ``pooled_sizes`` switches pooled detection off.
    """
    groups = np.asarray(groups)
    n = groups.size
    if split_mode == "document":
        split = grouped_split(groups, seed, fractions)
        unit_of_record = np.unique(groups, return_inverse=True)[1]
    elif split_mode == "chunk":
        split = chunk_level_split(n, seed, fractions)
        unit_of_record = np.arange(n)
    else:
        raise ValueError(f"unknown split mode {split_mode!r}")
    rng = np.random.default_rng(seed + cfg.SEED_SUBSAMPLE)
    parts = []
    for part, limit in ((split.fit, max_fit), (split.cal, max_cal), (split.test, max_test)):
        if limit is not None and part.size > limit:
            part = np.sort(rng.choice(part, limit, replace=False))
        parts.append(part)
    split = Split(*parts)
    units, not_applicable = (make_units or detector_units)(seed, int(split.fit.size), int(embeddings.shape[1]))
    for unit in units:
        unit.fit(embeddings[split.fit])
    names = [name for unit in units for name in unit.names]
    test_unit_ids, test_unit = np.unique(unit_of_record[split.test], return_inverse=True)
    cal_unit_ids, cal_unit = np.unique(unit_of_record[split.cal], return_inverse=True)
    boot = np.random.default_rng([seed, cfg.SEED_BOOTSTRAP])
    fitted = FittedSplit(
        seed=seed,
        split=split,
        units=units,
        names=names,
        not_applicable=not_applicable,
        cal_scores={},
        clean_test_scores={},
        test_unit=test_unit,
        cal_unit=cal_unit,
        test_unit_ids=test_unit_ids,
        test_weights=unit_weights(test_unit, test_unit_ids.size, n_bootstrap, boot),
        cal_weights=unit_weights(cal_unit, cal_unit_ids.size, n_bootstrap, boot),
        pooled=PooledBatches(split.test.size, pooled_sizes, seed=[seed, cfg.SEED_POOLED]) if len(pooled_sizes) else None,
    )
    fitted.cal_scores = fitted.score(embeddings[split.cal])
    fitted.clean_test_scores = fitted.score(embeddings[split.test])
    return fitted


@dataclass
class Cell:
    """One detector on one condition in one split.

    Both statistics are taken over pairs of records from different units
    (``auc_cross``): an auditor of a new document holds no clean chunk of
    it, and counting a modified record against its own clean version, or
    against clean records of its own document, moves the estimate away from
    1/2. NaN when the test fold is a single unit.
    """

    a_plus: float
    a_fold: float
    rep_plus: np.ndarray  # bootstrap replicates
    rep_fold: np.ndarray
    perm_plus: np.ndarray  # each test unit's contribution to a_plus - 1/2 (and to a_fold - 1/2)
    perm_fold: np.ndarray
    # the detector gives every modified vector the score of its clean version
    identical: bool = False
    # "<alpha>" -> {"one" | "two": {"fpr", "tpr", "rep_fpr", "rep_tpr"}}, supported operating points only
    fixed_fpr: dict = field(default_factory=dict)
    # batch size -> {"mw", "ks"}: fraction of modified batches rejected
    pooled: dict = field(default_factory=dict)


def _detector_cache(fitted: FittedSplit, name: str, fpr_levels: Sequence[float]) -> dict:
    """Everything about a detector's clean scores that does not depend on the condition."""
    key = ("detector", name, tuple(fpr_levels))
    if key in fitted.cache:
        return fitted.cache[key]
    cal = fitted.cal_scores[name]
    clean = fitted.clean_test_scores[name]
    order = np.argsort(cal, kind="stable")
    cal_sorted = cal[order]
    cal_weights = fitted.cal_weights[:, order]
    ones = np.ones((1, cal.size))
    entry = {
        "cal_sorted": cal_sorted,
        "cal_weights": cal_weights,
        "u_clean": _pit_rows(clean, cal_sorted, ones)[0],
        "u_clean_rows": _pit_rows(clean, cal_sorted, cal_weights),
        "thresholds": {},
    }
    n_cal, n_test = cal.size, clean.size
    total = fitted.test_weights.sum(axis=1)
    for alpha in fpr_levels:
        if min(n_cal, n_test) < cfg.FPR_SUPPORT / alpha:
            continue
        sides = {}
        for side, level in (("one", alpha), ("two", alpha / 2.0)):
            upper = conformal_thresholds(cal_sorted, np.r_[ones, cal_weights], level, upper=True)
            lower = (conformal_thresholds(cal_sorted, np.r_[ones, cal_weights], level, upper=False)
                     if side == "two" else np.full(upper.shape, -np.inf))
            hit = _beyond(clean, upper, lower)
            sides[side] = {"upper": upper, "lower": lower, "fpr": float(hit[0].mean()),
                           "rep_fpr": np.sum(fitted.test_weights * hit[1:], axis=1) / total}
        entry["thresholds"][f"{alpha:g}"] = sides
    fitted.cache[key] = entry
    return entry


def _beyond(scores: np.ndarray, upper: np.ndarray, lower: np.ndarray) -> np.ndarray:
    """Rejections of each score under each row's thresholds, shape ``(rows, n)``."""
    return (scores[None, :] > upper[:, None]) | (scores[None, :] < lower[:, None])


def evaluate_condition(fitted: FittedSplit, modified_test: np.ndarray, fpr_levels: Sequence[float] = cfg.FPR_LEVELS,
                       pooled: bool = True) -> dict[str, Cell]:
    """Score modified versions of the split's test vectors with every fitted detector.

    ``modified_test[i]`` is the modified version of test record ``i``. Per
    detector the result holds both statistics (over pairs of records from
    different units) with their bootstrap replicates, the per-unit terms of
    the permutation test, the fixed-FPR operating points the folds support,
    and (unless ``pooled`` is false or the split was fitted without batches)
    pooled detection rates.
    """
    scores = fitted.score(modified_test)
    pairs, unit_counts = fitted.test_pairs, fitted.test_unit_counts
    doubled = fitted.cache.setdefault("doubled_weights", np.concatenate([fitted.test_weights, fitted.test_weights], axis=1))
    total = fitted.test_weights.sum(axis=1)
    n_units = fitted.n_test_units
    out: dict[str, Cell] = {}
    for name in fitted.names:
        entry = _detector_cache(fitted, name, fpr_levels)
        clean = fitted.clean_test_scores[name]
        mod = scores[name]
        n = clean.size
        both = np.r_[clean, mod]
        ones = np.ones((1, entry["cal_sorted"].size))
        u_mod = _pit_rows(mod, entry["cal_sorted"], ones)[0]
        u_rows = np.concatenate([entry["u_clean_rows"], _pit_rows(mod, entry["cal_sorted"], entry["cal_weights"])], axis=1)
        cell = Cell(
            a_plus=auc_cross(clean, mod, pairs),
            a_fold=auc_cross(entry["u_clean"], u_mod, pairs),
            rep_plus=auc_cross_replicates(both, doubled, n, pairs, unit_counts),
            rep_fold=auc_cross_replicates(u_rows, doubled, n, pairs, unit_counts),
            perm_plus=paired_rank_contributions(clean, mod, fitted.test_unit, n_units, pairs),
            perm_fold=paired_rank_contributions(entry["u_clean"], u_mod, fitted.test_unit, n_units, pairs),
            identical=bool(np.array_equal(clean, mod)),
        )
        for alpha, sides in entry["thresholds"].items():
            cell.fixed_fpr[alpha] = {}
            for side, thr in sides.items():
                hit = _beyond(mod, thr["upper"], thr["lower"])
                cell.fixed_fpr[alpha][side] = {
                    "fpr": thr["fpr"], "rep_fpr": thr["rep_fpr"],
                    "tpr": float(hit[0].mean()), "rep_tpr": np.sum(fitted.test_weights * hit[1:], axis=1) / total,
                }
        if pooled and fitted.pooled is not None:
            cell.pooled = fitted.pooled.rates(fitted.cal_scores[name], mod)
        out[name] = cell
    return out


def null_control(fitted: FittedSplit) -> dict[str, dict]:
    """Clean calibration scores against clean test scores, per detector.

    ``a_plus`` is 0.5 when the two folds are exchangeable; a value away from
    0.5 measures how much documents differ from each other in this score.
    That is the noise floor of comparisons with calibration scores (fixed
    false-positive rates, pooled detection), not of the paired statistics,
    in which document differences cancel. Replicates resample the documents
    of both folds. ``pooled`` holds the realised level of the batch tests on
    clean test vectors.
    """
    weights = np.concatenate([fitted.cal_weights, fitted.test_weights], axis=1)
    out = {}
    for name in fitted.names:
        cal, clean = fitted.cal_scores[name], fitted.clean_test_scores[name]
        out[name] = {
            "a_plus": auc_plus(cal, clean),
            "rep_plus": weighted_auc(np.r_[cal, clean], weights, cal.size),
            "pooled": fitted.pooled.rates(cal, clean) if fitted.pooled is not None else {},
        }
    return out


# --- aggregation over splits -------------------------------------------------


def interval(replicates: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Central interval of the pooled bootstrap replicates (NaN replicates are ignored).

    Each bound is the order statistic on the outer side of the quantile, so
    a bound far in the tail is never interpolated towards the middle.
    """
    a = (1.0 - level) / 2.0
    x = np.asarray(replicates, dtype=np.float64).reshape(-1)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return (math.nan, math.nan)
    return (float(np.quantile(x, a, method="lower")), float(np.quantile(x, 1.0 - a, method="higher")))


def decide(rep_plus: np.ndarray, rep_fold: np.ndarray, level: float = cfg.DETECTION_LEVEL,
           margin: float = cfg.EQUIVALENCE_MARGIN, alpha: float = cfg.ALPHA, family: int = 1) -> dict:
    """The two decision rules on pooled bootstrap replicates.

    ``detected``: the lower bound of ``A_plus`` is above ``level``, or its
    upper bound is below ``1 - level``, or the lower bound of ``A_fold`` is
    above ``level``; each bound is one-sided at ``alpha / (3 * family)``
    (three ways to detect; ``family`` is the number of detectors when the
    claim is "some detector detects"). ``at_chance``: the 95% intervals of
    both statistics lie inside ``1/2 +- margin`` (all must hold, so no
    correction is needed). Neither may hold: the cell is then undecided.
    A folded statistic far *below* 1/2 (modified scores nearer the middle
    than clean ones) is not a way to detect here; such a cell is undecided.
    Bounds are outer order statistics of the replicates (``interval``).
    """
    a = alpha / (3.0 * family)
    lcb_plus, ucb_plus = interval(rep_plus, 1.0 - 2.0 * a)
    lcb_fold = interval(rep_fold, 1.0 - 2.0 * a)[0]
    if math.isnan(lcb_plus) or math.isnan(lcb_fold):
        return {"detected": False, "how": None, "at_chance": False}
    how = "plus" if lcb_plus > level else "minus" if ucb_plus < 1.0 - level else "fold" if lcb_fold > level else None
    lo_p, hi_p = interval(rep_plus)
    lo_f, hi_f = interval(rep_fold)
    at_chance = bool(0.5 - margin < lo_p and hi_p < 0.5 + margin and 0.5 - margin < lo_f and hi_f < 0.5 + margin)
    return {"detected": how is not None, "how": how, "at_chance": at_chance}


def crossing(deltas: np.ndarray, curves: np.ndarray, level: float) -> np.ndarray:
    """``delta_hat``: where each curve rises above ``level`` for good.

    ``curves`` has one row per curve over the increasing grid ``deltas``.
    The result is the smallest displacement from which the curve stays
    above ``level`` at every larger grid value, interpolated linearly in
    ``log delta`` inside the interval where it crosses. Censored values:
    ``inf`` if the curve is not above ``level`` at the largest grid value,
    ``0`` if it is above at every grid value.
    """
    deltas = np.asarray(deltas, dtype=np.float64)
    curves = np.atleast_2d(np.asarray(curves, dtype=np.float64))
    above = curves > level
    stays = np.logical_and.accumulate(above[:, ::-1], axis=1)[:, ::-1]
    first = deltas.size - stays.sum(axis=1)  # index of the first grid value of the final run above the level
    out = np.full(curves.shape[0], np.inf)
    out[first == 0] = 0.0
    inner = np.flatnonzero((first > 0) & (first < deltas.size))
    if inner.size:
        j = first[inner]
        below, over = curves[inner, j - 1], curves[inner, j]
        frac = (level - below) / (over - below)
        out[inner] = np.exp(np.log(deltas[j - 1]) + frac * (np.log(deltas[j]) - np.log(deltas[j - 1])))
    return out


def crossing_either(deltas: np.ndarray, curves: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """``crossing`` for a statistic that may leave 1/2 in either direction.

    Returns the smaller of ``crossing(curve)`` and ``crossing(1 - curve)``
    per curve, and whether it is the falling one (the curve goes below
    ``1 - level``, which the decision rule counts as detected too).
    """
    curves = np.atleast_2d(np.asarray(curves, dtype=np.float64))
    up, down = crossing(deltas, curves, level), crossing(deltas, 1.0 - curves, level)
    return np.minimum(up, down), down < up


def chain_from_top(deltas: Sequence[float], holds: Sequence[bool]) -> float | None:
    """``delta_detect``: going down from the largest displacement while the rule holds, the last one reached.

    The hypotheses are tested in a fixed order, so no correction is needed
    along the curve. ``None`` if the rule fails at the largest displacement.
    """
    last = None
    for delta, ok in zip(reversed(list(deltas)), reversed(list(holds)), strict=True):
        if not ok:
            break
        last = float(delta)
    return last


def chain_from_bottom(deltas: Sequence[float], holds: Sequence[bool]) -> float | None:
    """``delta_safe``: going up from the smallest displacement while the rule holds, the last one reached."""
    last = None
    for delta, ok in zip(deltas, holds, strict=True):
        if not ok:
            break
        last = float(delta)
    return last


def summarise_cells(cells: Sequence[Cell], n_units: int, n_test_units: float, family: int = 1) -> dict:
    """One (condition, detector) over all splits.

    ``n_units`` is the number of resampling units in the corpus. With fewer
    than ``MIN_UNITS_FOR_INTERVAL`` no interval and no decision is given
    (``interval`` is ``None``): the spread over splits is reported instead
    and a table must say why. ``identical`` says that the detector's score
    did not change for any record in any split. When ``A_plus`` is exactly
    0 or 1 in every replicate the interval would be a single point, so
    ``degenerate`` is set and ``new_unit_bound`` gives the 95% upper bound
    on the rate at which a new document breaks the perfect ordering
    (``n_test_units`` documents were seen without one).

    ``decision`` holds the two rules per detection level for this detector
    alone (used along one detector's curve); ``decision_family`` is the
    primary level with the bounds corrected for ``family`` detectors (used
    for "some detector detects").
    """
    # a split whose test fold is one unit has no pair of different units and gives NaN
    plus = np.array([c.a_plus for c in cells], dtype=np.float64)
    fold = np.array([c.a_fold for c in cells], dtype=np.float64)
    defined = ~(np.isnan(plus) | np.isnan(fold))
    plus, fold = plus[defined], fold[defined]
    row: dict = {
        "n_splits": len(cells), "n_splits_defined": int(defined.sum()),
        "a_plus": math.nan, "a_fold": math.nan, "a_plus_splits": [math.nan] * 3, "a_fold_splits": [math.nan] * 3,
        "interval": None,
        "identical": bool(all(c.identical for c in cells)),
    }
    if plus.size == 0:
        return row
    row.update({
        "a_plus": float(plus.mean()), "a_fold": float(fold.mean()),
        "a_plus_splits": [float(plus.min()), float(np.median(plus)), float(plus.max())],
        "a_fold_splits": [float(fold.min()), float(np.median(fold)), float(fold.max())],
    })
    if n_units < cfg.MIN_UNITS_FOR_INTERVAL:
        return row
    rep_plus = np.concatenate([c.rep_plus for c in cells])
    rep_fold = np.concatenate([c.rep_fold for c in cells])
    row["interval"] = {"a_plus": list(interval(rep_plus)), "a_fold": list(interval(rep_fold))}

    def single_point(values: np.ndarray, replicates: np.ndarray) -> bool:
        return bool(values.min() == values.max() and values[0] in (0.0, 1.0) and np.nanmin(replicates) == np.nanmax(replicates))

    row["degenerate"] = single_point(plus, rep_plus)
    row["degenerate_fold"] = single_point(fold, rep_fold)
    if row["degenerate"] or row["degenerate_fold"]:
        row["new_unit_bound"] = zero_event_bound(int(round(n_test_units)))
    row["decision"] = {f"{level:g}": decide(rep_plus, rep_fold, level=level)
                       for level in (cfg.DETECTION_LEVEL, *cfg.SENSITIVITY_LEVELS)}
    row["decision_family"] = decide(rep_plus, rep_fold, family=family)
    return row
