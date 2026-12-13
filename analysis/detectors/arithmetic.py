# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Arithmetic format invariant: stored vectors that are half-precision quotients.

The invariant
-------------
A vector ``v`` satisfies the *half-precision division invariant* if there is
one IEEE-754 binary16 number ``n`` such that every coordinate is

    ``v_i = RN16(u_i / n)``  for some binary16 number ``u_i``,

where ``RN16`` rounds the exact quotient to binary16, ties to even. This is
what a serving stack produces when it L2-normalises a half-precision vector
``u`` by a half-precision norm ``n``.

Write a normal binary16 value as ``+-M * 2**e`` with an integer significand
``M`` in 1024..2047 (``M = 1024 + fraction field``). The significand of
``RN16(u / n)`` depends only on the two significands:

    ``M_v = RNE(1024 * M_u / M_n)``  if ``M_u >= M_n``  (quotient in [1, 2)),
    ``M_v = RNE(2048 * M_u / M_n)``  otherwise          (quotient in (1/2, 1)),

so signs and exponents play no part. For a fixed ``M_n > 1024`` this map from
1,024 dividend significands to 1,024 quotient significands is not onto:
``(M_n - 1024) * (2048 - M_n) / M_n`` quotient significands (rounded; at most
176, for ``M_n`` near ``1024 * sqrt(2)``; median over divisors 131) are never
produced, and equally many are produced by two dividends. They all lie in the
upper part of the binade, above ``2048 * 1024 / M_n``. A vector that is a
half-precision quotient therefore uses, in every normal coordinate, only
significands from the image of its divisor. A vector whose low mantissa bits
were rewritten after the division does not: under each candidate divisor a
predictable number of its coordinates is *unreachable*.

Only the divisor's significand is identified, not its exponent or sign.
Coordinates that are zero or subnormal are not tested, because which of
those values a division can produce depends on the divisor's exponent. A
divisor that is a power of two (fraction field 0) reaches every significand
and proves nothing; so does fraction 1023.

The test
--------
For a vector and a candidate divisor fraction ``m`` (1,024 candidates, tried
exhaustively) let ``U(m)`` be the number of unreachable coordinates. Under a
*chance model* in which significands are drawn independently from a
reference distribution ``p``, the expected value of ``U(m)`` is

    ``E(m) = (number of normal coordinates) * sum_M p(M) [M unreachable for m]``

and the probability that no coordinate is unreachable is about
``exp(-E(m))``. The *evidence* that a vector is a half-precision quotient is

    ``S = max { E(m) : U(m) = 0 }``,

the expected number of misses by chance under the strongest divisor that
explains every coordinate (the log-likelihood ratio of "quotient by m"
against the chance model). The default reference is the log-uniform law
``p(M) = log2(1 + 1/M)``, which needs no data; ``reference`` accepts another
one, for instance the pooled significand histogram of clean vectors.

A vector is *explained* when ``S >= min_evidence`` (default 20, i.e. a chance
fit has probability about 2e-9 per divisor). ``score`` is 0 for an explained
vector. Otherwise it is the smallest ``U(m)`` over the divisors that could
have given enough evidence (``E(m) >= min_evidence``), plus the number of
coordinates that are not binary16 values at all: the number of coordinates
that even the best divisor cannot account for.

Weak cases are reported, not hidden. If the true divisor's fraction is next
to a power of two (near 0 or near 1023) almost every significand is
reachable, ``E(m)`` is small, and a clean vector cannot be told from a
modified one: it gets a positive score. ``explain`` returns, per vector, the
strongest exact divisor and its evidence so that such vectors can be listed
as "explained with weak evidence" next to the flagged count.

Status of the finding
---------------------
* Established on one file: the 68 committed ``text-embedding-3-large``
  vectors in ``results/empirical/20260505_144136/embeddings_baseline.npy``
  (3,072 dimensions, every value exactly representable in binary16). All 68
  have an informative divisor with ``U = 0``. For 65 the evidence is at least
  20 (median over the 68: 128, a chance probability of about e**-128); for 3
  it is weak (5.9, 5.9 and 15.1; divisor fractions 1020, 1020 and 7). The
  recovered divisor significands all lie within 1.007..1.165 or 1.723..1.996
  times a power of two. The multiplicative variant ``RN16(u * c)`` explains 7
  of the 68 (median 15 misses under the best multiplier, against 17 for the
  same vectors with a random lowest bit). The invariant has **not** been
  confirmed on fresh API calls; until it is, every statement about it is
  scoped to that sample.
* The pooled significand histogram of those vectors follows the log-uniform
  law closely (density per eighth of the binade within 1%), which is why the
  data-free reference reproduces the evidence computed from the pooled
  histogram to within about 10% per vector.
* It is an invariant of bit-exact model output only. Any benign processing
  that re-scales or re-normalises the stored vector destroys it: on the same
  sample, multiplying by 1.001 and rounding back to binary16 leaves 3 of 68
  vectors explained, and re-normalising to unit length in double precision
  before rounding leaves 41 of 68. A store that normalises on write, casts
  through another type with a scale, or quantises makes every clean vector
  look modified, so the detector must only be run where the stored bytes are
  the model's.
* It is evaded by an encoder that knows it and embeds before the division
  (``steganography/adapted.py``), at a cost in payload.

The detector needs no key, no cover and no training set. ``fit`` only checks
that the clean vectors are binary16-exact (otherwise the detector declares
itself not applicable and scores everything 0) and records how the clean
vectors score.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

FRACTION_BITS = 10
N_FRACTIONS = 1 << FRACTION_BITS  # 1,024 significands per binade
MAX_NORMAL_EXPONENT = 30  # biased exponent field of the largest finite binade
DEFAULT_MIN_EVIDENCE = 20.0


# --- exact tables of the binary16 division map -------------------------------


@dataclass(frozen=True)
class DivisionTables:
    """The map (divisor significand, dividend significand) -> quotient significand.

    All arrays are indexed by 10-bit fraction fields (significand - 1024) and
    are read-only.

    Attributes:
        quotient: ``quotient[m, j]`` is the fraction field of ``RN16(u / n)``
            for a dividend with fraction ``j`` and a divisor with fraction ``m``.
        borrow: ``borrow[m, j]`` is True when the dividend significand is
            smaller than the divisor's, in which case the quotient's exponent
            is one less than the difference of the exponents.
        preimages: ``preimages[m, q]`` is the number of dividend fractions
            that produce quotient fraction ``q`` (0, 1 or 2).
        dividend: ``dividend[m, q]`` is the dividend fraction that produces
            ``q`` when there is exactly one, else -1.
        unreachable: ``preimages == 0`` as float64, the form the miss counts
            are computed with.
    """

    quotient: np.ndarray
    borrow: np.ndarray
    preimages: np.ndarray
    dividend: np.ndarray
    unreachable: np.ndarray


@functools.lru_cache(maxsize=1)
def division_tables() -> DivisionTables:
    """Build the tables in exact integer arithmetic (about 10 ms, cached)."""
    divisor = np.arange(N_FRACTIONS, 2 * N_FRACTIONS, dtype=np.int64)[:, None]
    dividend = np.arange(N_FRACTIONS, 2 * N_FRACTIONS, dtype=np.int64)[None, :]
    borrow = dividend < divisor
    # scale so that the exact quotient lies in [1024, 2048), then round to nearest, ties to even
    numerator = dividend << np.where(borrow, FRACTION_BITS + 1, FRACTION_BITS)
    q, r = np.divmod(numerator, divisor)
    q = q + ((2 * r > divisor) | ((2 * r == divisor) & (q % 2 == 1)))
    if q.min() < N_FRACTIONS or q.max() >= 2 * N_FRACTIONS:  # rounding never carries into the next binade
        raise AssertionError("binary16 quotient significand out of range")
    quotient = q - N_FRACTIONS

    rows = np.repeat(np.arange(N_FRACTIONS), N_FRACTIONS)
    flat = rows * N_FRACTIONS + quotient.ravel()
    preimages = np.bincount(flat, minlength=N_FRACTIONS * N_FRACTIONS).reshape(N_FRACTIONS, N_FRACTIONS)
    inverse = np.full(N_FRACTIONS * N_FRACTIONS, -1, dtype=np.int64)
    inverse[flat] = np.tile(np.arange(N_FRACTIONS), N_FRACTIONS)
    inverse = inverse.reshape(N_FRACTIONS, N_FRACTIONS)
    inverse[preimages != 1] = -1

    tables = DivisionTables(
        quotient=quotient.astype(np.int16),
        borrow=borrow,
        preimages=preimages.astype(np.int8),
        dividend=inverse.astype(np.int16),
        unreachable=(preimages == 0).astype(np.float64),
    )
    for array in (tables.quotient, tables.borrow, tables.preimages, tables.dividend, tables.unreachable):
        array.setflags(write=False)
    return tables


def log_uniform_significand_law() -> np.ndarray:
    """``p(M) = log2(1 + 1/M)`` for ``M = 1024..2047``: significands of scale-free data."""
    significand = np.arange(N_FRACTIONS, 2 * N_FRACTIONS, dtype=np.float64)
    return np.log2((significand + 1.0) / significand)


def chance_miss_rate(reference: np.ndarray | None = None) -> np.ndarray:
    """Per divisor fraction, the probability that one coordinate is unreachable by chance.

    ``reference`` is a distribution over the 1,024 significands (it is
    normalised here); ``None`` selects the log-uniform law.
    """
    if reference is None:
        p = log_uniform_significand_law()
    else:
        p = np.asarray(reference, dtype=np.float64).reshape(-1)
        if p.shape != (N_FRACTIONS,) or np.any(p < 0) or not np.isfinite(p).all() or p.sum() <= 0:
            raise ValueError(f"reference must be {N_FRACTIONS} non-negative weights with a positive sum")
    return division_tables().unreachable @ (p / p.sum())


# --- reading vectors as binary16 ---------------------------------------------


def half_fields(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sign, biased exponent and fraction fields of ``x`` cast to binary16, and an exactness mask.

    ``exact`` is True where the value is finite and the cast changes nothing.
    A coordinate is *normal* when ``1 <= exponent <= 30``.
    """
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        half = np.ascontiguousarray(x.astype(np.float16))
        exact = np.isfinite(x) & (half.astype(np.float64) == x)
    raw = half.view(np.uint16).astype(np.int64)
    return raw >> 15, (raw >> FRACTION_BITS) & 0x1F, raw & (N_FRACTIONS - 1), exact


def _scan(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Significand histogram of the exact, normal coordinates of each row, and its count of off-grid coordinates."""
    _, exponent, fraction, exact = half_fields(x)
    normal = exact & (exponent >= 1) & (exponent <= MAX_NORMAL_EXPONENT)
    rows = np.nonzero(normal)[0]
    flat = np.bincount(rows * N_FRACTIONS + fraction[normal], minlength=x.shape[0] * N_FRACTIONS)
    return flat.reshape(x.shape[0], N_FRACTIONS), (~exact).sum(axis=1)


def significand_histogram(x: np.ndarray) -> np.ndarray:
    """Per vector, counts of the fraction fields of its exact, normal binary16 coordinates: shape ``(n, 1024)``."""
    return _scan(np.atleast_2d(np.asarray(x, dtype=np.float64)))[0]


def unreachable_counts(x: np.ndarray) -> np.ndarray:
    """``U[i, m]``: number of normal coordinates of vector ``i`` that no dividend produces under divisor fraction ``m``."""
    counts = significand_histogram(x).astype(np.float64) @ division_tables().unreachable.T
    return np.rint(counts).astype(np.int64)


# --- per-vector analysis -----------------------------------------------------


@dataclass(frozen=True)
class DivisionExplanation:
    """What the divisor search found for each vector (all arrays have one entry per vector).

    Attributes:
        min_evidence: Evidence threshold the analysis was run with.
        n_normal: Coordinates that are exact, normal binary16 values (the ones tested).
        n_off_grid: Coordinates that are not finite binary16 values; no divisor produces them.
        divisor: Fraction field (0..1023) of the strongest divisor under which no
            coordinate is unreachable; 0 is the trivial power-of-two divisor, -1 means
            that no divisor fits because some coordinate is off the binary16 grid.
        evidence: ``S``: expected number of unreachable coordinates by chance under
            ``divisor`` (0 when only uninformative divisors fit).
        best_divisor: Among the divisors that could give enough evidence
            (``E >= min_evidence``), the one with the fewest unreachable coordinates
            (ties: the largest ``E``); -1 when the vector has too few normal coordinates
            for any divisor to be informative.
        misses: Unreachable coordinates under ``best_divisor`` (0 when there is none).
        expected_misses: Chance expectation ``E`` under ``best_divisor`` (0 when there is none).
        score: ``n_off_grid + misses``; 0 for an explained vector.
    """

    min_evidence: float
    n_normal: np.ndarray
    n_off_grid: np.ndarray
    divisor: np.ndarray
    evidence: np.ndarray
    best_divisor: np.ndarray
    misses: np.ndarray
    expected_misses: np.ndarray
    score: np.ndarray

    @property
    def explained(self) -> np.ndarray:
        """Some divisor explains every coordinate with at least ``min_evidence``."""
        return self.evidence >= self.min_evidence

    @property
    def weak(self) -> np.ndarray:
        """Some informative divisor explains every coordinate, but with less than ``min_evidence``."""
        return (self.evidence > 0.0) & (self.evidence < self.min_evidence)

    @property
    def testable(self) -> np.ndarray:
        """At least one divisor could have given ``min_evidence`` on a vector of this size."""
        return self.best_divisor >= 0

    def summary(self) -> dict:
        """Counts and quantiles for a report (JSON-serialisable)."""
        n = int(self.score.size)
        quantiles = np.quantile(self.evidence, [0.0, 0.1, 0.5, 0.9, 1.0]) if n else np.zeros(5)
        return {
            "n": n,
            "min_evidence": float(self.min_evidence),
            "n_explained": int(self.explained.sum()),
            "n_weak_evidence": int(self.weak.sum()),
            "n_flagged": int((self.score > 0).sum()),
            "n_untestable": int((~self.testable).sum()),
            "n_with_off_grid_coordinates": int((self.n_off_grid > 0).sum()),
            "flag_rate": float((self.score > 0).mean()) if n else 0.0,
            "evidence_quantiles": {name: float(q) for name, q in zip(("min", "q10", "median", "q90", "max"), quantiles, strict=True)},
            "weak_rows": [
                {"row": int(i), "divisor_fraction": int(self.divisor[i]), "evidence": float(self.evidence[i]), "score": float(self.score[i])}
                for i in np.flatnonzero(self.weak)
            ],
        }


def explain_division(
    x: np.ndarray,
    min_evidence: float = DEFAULT_MIN_EVIDENCE,
    reference: np.ndarray | None = None,
    block: int = 256,
) -> DivisionExplanation:
    """Search all 1,024 divisor fractions for every row of ``x`` (see the module docstring).

    Cost is one 1,024-bin histogram per vector and one ``(block, 1024) x
    (1024, 1024)`` matrix product per block, whatever the dimension.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n = x.shape[0]
    rate = chance_miss_rate(reference)
    unreachable_t = division_tables().unreachable.T
    out = {name: np.zeros(n, dtype=np.int64) for name in ("n_normal", "n_off_grid", "divisor", "best_divisor", "misses")}
    evidence = np.zeros(n)
    expected_misses = np.zeros(n)
    for start in range(0, n, block):
        part = slice(start, min(start + block, n))
        hist, n_off_grid = _scan(x[part])
        n_normal = hist.sum(axis=1)
        misses = np.rint(hist.astype(np.float64) @ unreachable_t).astype(np.int64)  # (rows, divisors)
        expected = n_normal[:, None] * rate[None, :]
        rows = np.arange(hist.shape[0])

        # Strongest divisor with no miss. Divisors are ranked by their chance miss rate (first index on
        # ties), a fixed table, so the choice does not depend on the vector's length. An off-grid
        # coordinate is a miss under every divisor.
        on_grid = n_off_grid == 0
        strongest = np.where(misses == 0, rate[None, :], -1.0).argmax(axis=1)
        strongest_evidence = np.where(on_grid, expected[rows, strongest], 0.0)
        out["divisor"][part] = np.where(on_grid, np.where(strongest_evidence > 0.0, strongest, 0), -1)
        evidence[part] = strongest_evidence

        # fewest misses among the divisors that could have given enough evidence
        informative = expected >= min_evidence
        any_informative = informative.any(axis=1)
        fewest = np.where(informative, misses, np.iinfo(np.int64).max).min(axis=1)
        best = np.where(informative & (misses == fewest[:, None]), expected, -1.0).argmax(axis=1)
        out["best_divisor"][part] = np.where(any_informative, best, -1)
        out["misses"][part] = np.where(any_informative, misses[rows, best], 0)
        expected_misses[part] = np.where(any_informative, expected[rows, best], 0.0)
        out["n_normal"][part] = n_normal
        out["n_off_grid"][part] = n_off_grid
    return DivisionExplanation(
        min_evidence=float(min_evidence),
        n_normal=out["n_normal"],
        n_off_grid=out["n_off_grid"],
        divisor=out["divisor"],
        evidence=evidence,
        best_divisor=out["best_divisor"],
        misses=out["misses"],
        expected_misses=expected_misses,
        score=(out["n_off_grid"] + out["misses"]).astype(np.float64),
    )


def exact_divisors(vector: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Fractions of the informative divisors under which no coordinate of one vector is unreachable, strongest first.

    "Informative" means a positive chance miss rate (this leaves out the
    power-of-two divisor and fraction 1023, which reach every significand).
    The order is the one ``explain_division`` uses, larger chance miss rate
    first and lower fraction on ties, so the first entry is the divisor that
    ``explain_division`` reports. The result is empty when no such divisor
    exists or when some coordinate is not a finite binary16 value. With the
    default reference it depends on nothing but the vector, which is what an
    encoder and a blind decoder need to agree on a divisor
    (``steganography/adapted.py``).
    """
    hist, n_off_grid = _scan(np.asarray(vector, dtype=np.float64).reshape(1, -1))
    if n_off_grid[0] or not hist.any():
        return np.zeros(0, dtype=np.int64)
    rate = chance_miss_rate(reference)
    fits = np.flatnonzero((division_tables().unreachable @ hist[0].astype(np.float64) == 0) & (rate > 0))
    return fits[np.argsort(-rate[fits], kind="stable")]


# --- detector ----------------------------------------------------------------


class HalfPrecisionDivisionDetector:
    """Score = number of coordinates that no half-precision division accounts for.

    Args:
        min_evidence: Expected number of chance misses a divisor must have for
            "no miss" to count as an explanation. 20 is the threshold of the
            review that found the invariant; it is a constant, not a fitted
            quantity.
        reference: Significand distribution of the chance model (1,024
            weights); ``None`` is the data-free log-uniform law.
        block: Vectors analysed per matrix product (memory bound).

    The score is 0 when some divisor explains every coordinate with at least
    ``min_evidence``, and otherwise counts the coordinates that the best
    informative divisor cannot produce plus those that are not binary16
    values. Vectors with too few normal coordinates for any divisor to be
    informative (fewer than about ``min_evidence / 0.15``) cannot be tested
    and score their off-grid count only.

    ``fit`` learns nothing. It records whether the clean vectors are
    binary16-exact (``applicable_``; if they are not, ``score`` returns
    zeros) and how they score (``clean_scores_``, ``clean_evidence_``,
    ``clean_summary_``), so that the number of clean vectors the invariant
    does not explain is on record. ``score`` may be called without ``fit``.
    """

    def __init__(self, min_evidence: float = DEFAULT_MIN_EVIDENCE, reference: np.ndarray | None = None, block: int = 256) -> None:
        self.min_evidence = float(min_evidence)
        self.reference = reference
        self.block = block
        self.applicable_: bool | None = None
        self.clean_scores_: np.ndarray | None = None
        self.clean_evidence_: np.ndarray | None = None
        self.clean_summary_: dict | None = None

    def explain(self, embeddings: np.ndarray) -> DivisionExplanation:
        """Full result of the divisor search (strongest exact divisor, evidence, misses) per vector."""
        return explain_division(embeddings, self.min_evidence, self.reference, self.block)

    def fit(self, clean_embeddings: np.ndarray) -> HalfPrecisionDivisionDetector:
        x = np.atleast_2d(np.asarray(clean_embeddings, dtype=np.float64))
        self.applicable_ = bool(half_fields(x)[3].all())
        if self.applicable_:
            found = self.explain(x)
            self.clean_scores_ = found.score
            self.clean_evidence_ = found.evidence
            self.clean_summary_ = found.summary()
        else:
            self.clean_scores_ = np.zeros(x.shape[0])
            self.clean_evidence_ = np.zeros(x.shape[0])
            self.clean_summary_ = {"n": int(x.shape[0]), "not_applicable": "clean vectors are not binary16-exact"}
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        if self.applicable_ is False:
            return np.zeros(np.atleast_2d(np.asarray(embeddings)).shape[0])
        return self.explain(embeddings).score

    def evidence(self, embeddings: np.ndarray) -> np.ndarray:
        """``S`` per vector: expected chance misses under the strongest divisor with no miss (lower = more suspicious)."""
        return self.explain(embeddings).evidence
