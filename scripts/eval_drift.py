#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Benign drift: how often do the detectors flag clean vectors they were not calibrated on?

A detector that fires on honest new data cannot be deployed, so every
detection result of ``scripts/eval_detection.py`` has to be read next to the
false-positive rate measured here. No vector in a drift row is modified: all
of them are clean model output. The protocol is that of
``analysis/evalkit.py`` (version 2, constants in ``analysis/eval_config.py``).

Every rung of the ladder is built the same way. A set ``D`` of clean vectors
is put aside. The rest of the home corpus is split by whole documents into
fit / calibration / reference (the protocol's fit / cal / test folds):
detectors are fitted on the first, thresholds and the probability-integral
transform come from the second, and the third is the clean in-distribution
set that ``D`` is compared with. The rungs differ only in what ``D`` is:

``documents``  random documents of the home corpus holding ``1 / TOPIC_CLUSTERS``
               of its records. Nothing drifts here: this is the baseline, on
               which the nominal rate should be met.
``topics``     one topic cluster of the home corpus (k-means on document
               centroids), each cluster held out in turn; reported per
               cluster and as median and range over the clusters, because
               the choice of one cluster would be an analyst's choice.
``long``, ``short``  the long and the short chunks of the ``documents``
               hold-out when the detectors are fitted and calibrated on long
               chunks only (format drift; ``long`` is the control).
``corpus``     the whole other corpus, embedded with the same model, in both
               directions. It changes domain, register and chunk length at
               once and is an upper bound on the cost of drift, not its
               typical value.

Per rung and detector the report gives

* the realised false-positive rate on ``D`` at the conformal thresholds of
  the calibration fold for each level of ``FPR_LEVELS``, one-sided and
  two-sided, with the count and an interval; only where the protocol's
  support rule holds (``FPR_SUPPORT / alpha`` calibration vectors and as many
  drifted ones);
* ``A+`` and ``Af`` of clean ``D`` against the clean reference fold, with
  intervals from the pooled split x document bootstrap in which the
  documents of the reference fold, of the calibration fold and of ``D`` are
  redrawn in the same replicate;
* for context, the same statistics for one payload-free modification
  (``CONTEXT_PERTURBATION``) of the reference vectors at a few displacements
  of the frozen grid, and whether the drift shifts the scores more than each
  of them does;
* what is left after the operator has absorbed the drift: the same
  modification applied to drifted vectors, with thresholds re-calibrated on
  other drifted documents.

Output: ``results/drift/<label>/<timestamp>/`` with ``summary.json`` and
``report.md``.

Examples::

    python scripts/eval_drift.py --label sample_nomic --scale sample \\
        --embeddings data/corpora/emb_sample_nomic-embed-text_latest.npy --chunks data/corpora/chunks_sample.jsonl

    python scripts/eval_drift.py --label nfcorpus_quora_nomic_raw --scale large --jobs 4 --max-fit 4000 \\
        --embeddings data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy --chunks data/corpora/chunks_nfcorpus.jsonl \\
        --name nfcorpus \\
        --embeddings-b data/corpora/emb_quora_nomic-embed-text_latest.npy --chunks-b data/corpora/chunks_quora.jsonl \\
        --name-b quora --cluster-documents-b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import multiprocessing
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis import eval_config as cfg  # noqa: E402
from analysis import evalkit as ek  # noqa: E402
from steganography import channels as ch  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("eval_drift")

# --- constants of this experiment (candidates for analysis/eval_config.py) -------
# number of topic clusters of a corpus, each held out in turn
TOPIC_CLUSTERS = 8
# a corpus with fewer than this many units per cluster is cut into fewer clusters
TOPIC_MIN_UNITS_PER_CLUSTER = 3
# k-means (Lloyd, k-means++ starts) on the L2-normalised mean direction of every unit
TOPIC_KMEANS_SEED = 0
TOPIC_KMEANS_RESTARTS = 10
# share of the records put aside as new documents in the baseline rung: the mean share of a topic cluster
NEW_DOCUMENT_FRACTION = 1.0 / TOPIC_CLUSTERS
# chunks with fewer characters are "short" (title-like) in the format rung
SHORT_CHUNK_CHARS = 150
# the format rung is run only when each length class holds at least this share of the records
LENGTH_MIN_SHARE = 0.1
# the payload-free modification shown for context, and its displacements as indices into DELTA_GRID
CONTEXT_PERTURBATION = "gaussian"
CONTEXT_DELTA_INDICES = (4, 8, 12, 14, 16)
# share of the drifted records used to re-calibrate thresholds; the rest is tested
RECALIBRATION_FRACTION = 0.5
# fit / calibration / reference need a unit each
MIN_INSIDE_UNITS = 3
# seeds of this driver's random streams (combined with the split seed)
SEED_HOLDOUT = 50_000
SEED_DRIFT_SUBSAMPLE = 60_000
SEED_DRIFT_BOOTSTRAP = 70_000
SEED_RECALIBRATION = 80_000

# rung -> column title; the order is the order of the ladder
RUNGS = {
    "documents": "new documents",
    "topics": "held-out topic cluster",
    "long": "long chunks of new documents (fitted on long chunks)",
    "short": "short chunks of new documents (fitted on long chunks)",
    "corpus": "other corpus",
}
# what --rungs selects; the baseline rung is always run
OPTIONAL_RUNGS = ("topics", "length", "corpus")
DETECTOR_ORDER = [name for family in cfg.DETECTOR_FAMILIES.values() for name in family]
VERDICTS = ("drift", "unseparated", "modification")
# set in the parent before the workers are forked
_STATE: dict = {}


def constants() -> dict:
    """The constants of this driver, for ``summary.json``."""
    return {name: (list(value) if isinstance(value, tuple) else value) for name, value in globals().items()
            if name.isupper() and not name.startswith("_") and isinstance(value, int | float | str | tuple | dict)}


def context_deltas() -> list[tuple[int, str, float]]:
    """(index into the frozen grid, key, relative displacement) of every context modification."""
    return [(index, f"{cfg.DELTA_GRID[index]:.3g}", float(cfg.DELTA_GRID[index])) for index in CONTEXT_DELTA_INDICES
            if index < len(cfg.DELTA_GRID)]


# --- inputs --------------------------------------------------------------------


@dataclass
class Corpus:
    """Clean vectors of one corpus with the resampling unit, length and topic cluster of every record."""

    name: str
    embeddings: str
    chunks: str
    emb: np.ndarray
    units: np.ndarray  # 0 .. n_units - 1
    unit: str  # what a unit is
    lengths: np.ndarray | None  # characters per chunk, None when the chunk file has no text
    precision: str
    topics: np.ndarray | None = None  # topic cluster of every record, 0 = the largest

    @property
    def n_units(self) -> int:
        return int(self.units.max()) + 1


def load_corpus(embeddings: Path, chunks: Path, name: str | None, cluster: bool, normalize: str, store_precision: str | None) -> Corpus:
    """Read an ``(embeddings .npy, chunks .jsonl)`` pair of ``scripts/embed_corpora.py``."""
    emb = np.asarray(np.load(embeddings), dtype=np.float64)
    if normalize == "l2":
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        if store_precision:
            emb = ch.to_precision(emb, store_precision)
    docs, lengths = [], []
    with Path(chunks).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(row["doc_id"])
            lengths.append(len(row["text"]) if isinstance(row.get("text"), str) else -1)
    if len(docs) != emb.shape[0]:
        raise SystemExit(f"{chunks}: {len(docs)} document ids for {emb.shape[0]} embeddings")
    groups = np.array(docs)
    if cluster:
        # a cluster never separates two chunks of one document either
        labels = ek.cluster_groups(emb, cfg.CLUSTER_THRESHOLD, groups=groups)
        unit = f"near-duplicate cluster (single linkage, cosine >= {cfg.CLUSTER_THRESHOLD:g})"
    else:
        labels, unit = groups, "document"
    lengths = np.array(lengths)
    return Corpus(name=name or Path(embeddings).stem, embeddings=str(embeddings), chunks=str(chunks), emb=emb,
                  units=np.unique(labels, return_inverse=True)[1], unit=unit, lengths=None if (lengths < 0).any() else lengths,
                  precision=ch.native_precision(emb))


def unit_centroids(emb: np.ndarray, units: np.ndarray) -> np.ndarray:
    """L2-normalised mean direction of the vectors of every unit, shape ``(n_units, dim)``."""
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    member = sparse.csr_matrix((np.ones(units.size), (units, np.arange(units.size))), shape=(int(units.max()) + 1, units.size))
    centroids = member @ (emb / np.where(norms > 0, norms, 1.0))
    length = np.linalg.norm(centroids, axis=1, keepdims=True)
    return centroids / np.where(length > 0, length, 1.0)


def topic_clusters(emb: np.ndarray, units: np.ndarray, n_clusters: int | None = None,
                   seed: int = TOPIC_KMEANS_SEED) -> np.ndarray | None:
    """Topic cluster of every record: k-means on the unit centroids, whole units per cluster.

    The number of clusters is ``n_clusters`` (``TOPIC_CLUSTERS`` unless
    given), or fewer for a corpus with fewer than
    ``TOPIC_MIN_UNITS_PER_CLUSTER`` units per cluster; ``None`` when not
    even two clusters can be formed. Clusters are numbered by decreasing
    number of records.
    """
    k = min(int(TOPIC_CLUSTERS if n_clusters is None else n_clusters), (int(units.max()) + 1) // TOPIC_MIN_UNITS_PER_CLUSTER)
    if k < 2:
        return None
    of_unit = KMeans(n_clusters=k, n_init=TOPIC_KMEANS_RESTARTS, random_state=seed).fit(unit_centroids(emb, units)).labels_
    sizes = np.bincount(of_unit[units], minlength=k)
    rank = np.empty(k, dtype=int)
    rank[np.argsort(-sizes, kind="stable")] = np.arange(k)
    return rank[of_unit][units]


def split_units(units: np.ndarray, fraction: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the records of a random set of whole units, and of the other records.

    Units are taken in random order until they hold at least ``fraction`` of
    the records; at least one unit stays on each side.
    """
    uniq, inverse, counts = np.unique(units, return_inverse=True, return_counts=True)
    if uniq.size < 2:
        raise ValueError("need at least two units to split")
    order = rng.permutation(uniq.size)
    reached = int(np.searchsorted(np.cumsum(counts[order]), fraction * units.size, side="left")) + 1
    taken = np.zeros(uniq.size, dtype=bool)
    taken[order[: min(reached, uniq.size - 1)]] = True
    first = taken[inverse]
    return np.flatnonzero(first), np.flatnonzero(~first)


@dataclass
class DriftSet:
    """Clean vectors put aside in one scenario and split."""

    rung: str
    vectors: np.ndarray
    units: np.ndarray

    @property
    def stream(self) -> int:
        """Number that keeps the random streams of the drift sets of one split apart."""
        return list(RUNGS).index(self.rung)


def scenario(home: Corpus, other: Corpus | None, kind: str, cluster: int | None, seed: int) -> tuple[np.ndarray, list[DriftSet]]:
    """Records of the home corpus on the calibration side, and the sets put aside, for one scenario and split.

    ``kind`` is ``"documents"`` (random documents put aside; with ``other``
    the other corpus is a second drift set of the same fit), ``"topics"``
    (topic cluster ``cluster`` put aside) or ``"length"`` (the same random
    documents as in ``"documents"``; the calibration side keeps long chunks
    only, and the documents put aside are scored as long and short chunks).
    """
    if kind == "topics":
        out = home.topics == cluster
        return np.flatnonzero(~out), [DriftSet("topics", home.emb[out], home.units[out])]
    out = np.zeros(home.units.size, dtype=bool)
    out[split_units(home.units, NEW_DOCUMENT_FRACTION, np.random.default_rng([seed, SEED_HOLDOUT]))[0]] = True
    if kind == "documents":
        drifts = [DriftSet("documents", home.emb[out], home.units[out])]
        if other is not None:
            drifts.append(DriftSet("corpus", other.emb, other.units))
        return np.flatnonzero(~out), drifts
    if kind == "length":
        short = home.lengths < SHORT_CHUNK_CHARS
        return np.flatnonzero(~out & ~short), [DriftSet("long", home.emb[out & ~short], home.units[out & ~short]),
                                               DriftSet("short", home.emb[out & short], home.units[out & short])]
    raise ValueError(f"unknown scenario {kind!r}")


def plan(corpora: Sequence[Corpus], rungs: Sequence[str], n_splits: int) -> tuple[list[tuple[int, str, int | None, int]], list[dict]]:
    """Every fit as ``(home corpus, scenario, topic cluster, seed)``, and per home corpus the rungs not run with the reason."""
    tasks: list[tuple[int, str, int | None, int]] = []
    skipped: list[dict] = [{} for _ in corpora]
    for index, home in enumerate(corpora):
        seeds = range(n_splits)
        tasks += [(index, "documents", None, seed) for seed in seeds]
        if "topics" in rungs:
            if home.topics is None:
                skipped[index]["topics"] = (f"{home.n_units} units do not give two clusters of at least "
                                            f"{TOPIC_MIN_UNITS_PER_CLUSTER} units")
            else:
                for cluster in range(int(home.topics.max()) + 1):
                    held = home.topics == cluster
                    rest = int(np.unique(home.units[~held]).size)
                    if held.any() and rest < MIN_INSIDE_UNITS:
                        skipped[index][f"topics/{cluster + 1}"] = f"only {rest} units are outside this cluster"
                    elif held.any():
                        tasks += [(index, "topics", cluster, seed) for seed in seeds]
        if "length" in rungs:
            if home.lengths is None:
                skipped[index]["length"] = "the chunk file has no text"
            else:
                share = float(np.mean(home.lengths < SHORT_CHUNK_CHARS))
                if min(share, 1.0 - share) < LENGTH_MIN_SHARE:
                    skipped[index]["length"] = (f"{share:.1%} of the chunks are shorter than {SHORT_CHUNK_CHARS} characters; each "
                                                f"length class needs {LENGTH_MIN_SHARE:.0%}")
                else:
                    tasks += [(index, "length", None, seed) for seed in seeds]
        if "corpus" in rungs and len(corpora) < 2:
            skipped[index]["corpus"] = "one corpus was given"
    return tasks, skipped


# --- statistics of one split -----------------------------------------------------


def pit_rows(values: np.ndarray, cal_sorted: np.ndarray, cal_weights: np.ndarray) -> np.ndarray:
    """``evalkit.pit_fold`` of ``values`` under every row of weights on the sorted calibration scores.

    The weighted transform is a private helper of the protocol module; it is
    the one ``evaluate_condition`` uses, so drift rows and modification rows
    are folded by the same code.
    """
    return ek._pit_rows(np.asarray(values, dtype=np.float64).reshape(-1), cal_sorted, cal_weights)


def flagged_rates(cal: np.ndarray, cal_weights: np.ndarray, scores: np.ndarray, weights: np.ndarray,
                  fpr_levels: Sequence[float] | None = None, support: float | None = None) -> dict:
    """Share of clean ``scores`` beyond the conformal thresholds of the calibration scores.

    Returns ``{"<alpha>": {"one" | "two": {"count", "n", "rate", "rep"}}}``
    for every level the sizes support: at least ``support / alpha``
    calibration scores and as many scored vectors (``FPR_SUPPORT`` unless
    given). ``one`` rejects above the upper threshold at level ``alpha``,
    ``two`` beyond either of two thresholds at ``alpha / 2``. ``rep`` holds
    the rate in every bootstrap replicate: the row of ``cal_weights``
    redraws the calibration documents and moves the threshold, the row of
    ``weights`` redraws the documents of the scored vectors.
    """
    fpr_levels = cfg.FPR_LEVELS if fpr_levels is None else fpr_levels
    support = cfg.FPR_SUPPORT if support is None else support
    order = np.argsort(cal, kind="stable")
    cal_sorted = cal[order]
    rows = np.concatenate([np.ones((1, cal.size)), cal_weights[:, order]], axis=0)
    total = weights.sum(axis=1)
    out: dict = {}
    for alpha in fpr_levels:
        if min(cal.size, scores.size) < support / alpha:
            continue
        sides = {}
        for side, level in (("one", alpha), ("two", alpha / 2.0)):
            hit = scores[None, :] > ek.conformal_thresholds(cal_sorted, rows, level, upper=True)[:, None]
            if side == "two":
                hit |= scores[None, :] < ek.conformal_thresholds(cal_sorted, rows, level, upper=False)[:, None]
            sides[side] = {"count": int(hit[0].sum()), "n": int(scores.size), "rate": float(hit[0].mean()),
                           "rep": (np.sum(weights * hit[1:], axis=1) / total).astype(np.float32)}
        out[f"{alpha:g}"] = sides
    return out


def drift_statistics(cal: np.ndarray, reference: np.ndarray, drift: np.ndarray, cal_weights: np.ndarray,
                     reference_weights: np.ndarray, drift_weights: np.ndarray, fpr_levels: Sequence[float] | None = None,
                     support: float | None = None) -> dict:
    """One detector's clean drifted scores against its clean reference scores, in one split.

    ``a_plus`` is the probability that a drifted clean vector scores above a
    reference clean vector, ``a_fold`` the same for the scores folded around
    the middle of the calibration scores; 0.5 means the detector does not
    tell the two sets apart. The two sets hold different records, so their
    documents are resampled independently (``reference_weights``,
    ``drift_weights``), together with the calibration documents
    (``cal_weights``), in every replicate. ``flagged`` is ``flagged_rates``
    of the drifted scores: the realised false-positive rate.
    """
    order = np.argsort(cal, kind="stable")
    cal_sorted, cal_rows = cal[order], cal_weights[:, order]
    both = np.concatenate([reference_weights, drift_weights], axis=1)
    folded = np.concatenate([pit_rows(reference, cal_sorted, cal_rows), pit_rows(drift, cal_sorted, cal_rows)], axis=1)
    return {
        "a_plus": ek.auc_plus(reference, drift),
        "a_fold": ek.auc_fold(reference, drift, cal),
        "rep_plus": ek.weighted_auc(np.r_[reference, drift], both, reference.size).astype(np.float32),
        "rep_fold": ek.weighted_auc(folded, both, reference.size).astype(np.float32),
        # the detector gives one score to every vector of both sets
        "constant": bool(np.ptp(np.r_[reference, drift]) == 0.0),
        "flagged": flagged_rates(cal, cal_weights, drift, drift_weights, fpr_levels, support),
    }


def cell_statistics(cell: ek.Cell, n: int) -> dict:
    """A protocol cell (modified against clean versions of the same records) in the layout of ``drift_statistics``.

    ``flagged`` holds the share of modified vectors beyond the thresholds
    (the protocol's ``tpr``, with the count it stands for) and, as
    ``clean_rate``, the share of their clean versions.
    """
    flagged = {alpha: {side: {"count": int(round(point["tpr"] * n)), "n": int(n), "rate": float(point["tpr"]),
                              "rep": point["rep_tpr"].astype(np.float32), "clean_rate": float(point["fpr"]),
                              "clean_rep": point["rep_fpr"].astype(np.float32)}
                       for side, point in sides.items()} for alpha, sides in cell.fixed_fpr.items()}
    return {"a_plus": cell.a_plus, "a_fold": cell.a_fold, "rep_plus": cell.rep_plus.astype(np.float32),
            "rep_fold": cell.rep_fold.astype(np.float32), "constant": bool(cell.identical), "flagged": flagged}


def recalibrated_split(fitted: ek.FittedSplit, drift_scores: dict[str, np.ndarray], drift_unit: np.ndarray, n_bootstrap: int,
                       rng: np.random.Generator) -> ek.FittedSplit | None:
    """The fitted detectors with calibration and test folds taken from the drifted clean vectors.

    Whole units of the drift set holding ``RECALIBRATION_FRACTION`` of its
    records become the calibration fold, the others the test fold, so that
    ``evalkit.evaluate_condition`` gives what a modification of drifted
    vectors looks like once thresholds are set on drifted clean data. The
    folds of the returned split index the drift set, not the home corpus.
    ``None`` when the drift set has a single unit.
    """
    if np.unique(drift_unit).size < 2:
        return None
    cal, test = split_units(drift_unit, RECALIBRATION_FRACTION, rng)
    test_ids, test_unit = np.unique(drift_unit[test], return_inverse=True)
    cal_ids, cal_unit = np.unique(drift_unit[cal], return_inverse=True)
    return ek.FittedSplit(
        seed=fitted.seed, split=ek.Split(fit=fitted.split.fit, cal=cal, test=test), units=fitted.units, names=fitted.names,
        not_applicable=fitted.not_applicable,
        cal_scores={name: scores[cal] for name, scores in drift_scores.items()},
        clean_test_scores={name: scores[test] for name, scores in drift_scores.items()},
        test_unit=test_unit, cal_unit=cal_unit, test_unit_ids=test_ids,
        test_weights=ek.unit_weights(test_unit, test_ids.size, n_bootstrap, rng),
        cal_weights=ek.unit_weights(cal_unit, cal_ids.size, n_bootstrap, rng), pooled=None,
    )


def make_units(seed: int, n_fit: int, dim: int) -> tuple[list, dict[str, str]]:
    """The configured detector grid, without the legacy pair when switched off, plus the division invariant where it applies."""
    units, not_applicable = ek.detector_units(seed, n_fit, dim)
    if _STATE.get("skip_legacy"):
        legacy = set(cfg.DETECTOR_FAMILIES["legacy"])
        units = [unit for unit in units if not legacy & set(unit.names)]
        not_applicable.update(dict.fromkeys(cfg.DETECTOR_FAMILIES["legacy"], "switched off (--skip-legacy)"))
    if _STATE.get("precision") != "f16":
        not_applicable["division"] = "the vectors are not float16-exact"
    else:
        try:
            from analysis.detectors.arithmetic import HalfPrecisionDivisionDetector
        except ImportError:
            not_applicable["division"] = "analysis/detectors/arithmetic.py is not in this tree"
        else:
            units.append(ek.SingleDetector("division", HalfPrecisionDivisionDetector()))
    return units, not_applicable


def evaluate_split(inside: np.ndarray, units: np.ndarray, drifts: Sequence[DriftSet], seed: int, n_bootstrap: int,
                   max_fit: int | None = None, max_cal: int | None = None, max_test: int | None = None,
                   storage: str | None = None, unit_factory=None) -> dict:
    """One fit on the calibration side and every statistic of its drift sets.

    ``inside`` holds the clean vectors of the calibration side with their
    ``units``. ``max_test`` bounds the reference fold and every drift set
    (records are subsampled). Modified vectors are rounded to ``storage``,
    what the store holds, as in ``eval_detection``.
    """
    fitted = ek.fit_split(inside, units, seed, unit_factory or make_units, max_fit=max_fit, max_cal=max_cal, max_test=max_test,
                          n_bootstrap=n_bootstrap, pooled_sizes=())
    reference = inside[fitted.split.test]
    kind_index = cfg.PERTURBATIONS.index(CONTEXT_PERTURBATION)
    deltas = context_deltas()

    def modified(vectors: np.ndarray, delta_index: int, *stream: int) -> np.ndarray:
        rng = np.random.default_rng([seed, cfg.SEED_PERTURB, kind_index, delta_index, *stream])
        return ch.to_precision(ch.perturb(vectors, CONTEXT_PERTURBATION, cfg.DELTA_GRID[delta_index], rng), storage)

    out: dict = {
        "sizes": {"fit": int(fitted.split.fit.size), "cal": int(fitted.split.cal.size), "test": int(fitted.split.test.size),
                  "test_units": fitted.n_test_units, "cal_units": int(np.unique(fitted.cal_unit).size)},
        "names": fitted.names, "not_applicable": fitted.not_applicable,
        "null": {name: {"a_plus": item["a_plus"], "rep_plus": item["rep_plus"].astype(np.float32)}
                 for name, item in ek.null_control(fitted).items()},
        "reference": {name: flagged_rates(fitted.cal_scores[name], fitted.cal_weights, fitted.clean_test_scores[name],
                                          fitted.test_weights) for name in fitted.names},
        "context": {}, "drift": {}, "drift_sizes": {}, "recal": {}, "recal_sizes": {},
    }
    for delta_index, key, _ in deltas:
        cells = ek.evaluate_condition(fitted, modified(reference, delta_index), pooled=False)
        out["context"][key] = {name: cell_statistics(cell, reference.shape[0]) for name, cell in cells.items()}
    for drift in drifts:
        vectors, drift_units = drift.vectors, drift.units
        if max_test is not None and vectors.shape[0] > max_test:
            keep = np.sort(np.random.default_rng([seed, SEED_DRIFT_SUBSAMPLE, drift.stream]).choice(vectors.shape[0], max_test,
                                                                                                    replace=False))
            vectors, drift_units = vectors[keep], drift_units[keep]
        if vectors.shape[0] == 0:
            continue
        unit_ids, unit = np.unique(drift_units, return_inverse=True)
        weights = ek.unit_weights(unit, unit_ids.size, n_bootstrap, np.random.default_rng([seed, SEED_DRIFT_BOOTSTRAP, drift.stream]))
        scores = fitted.score(vectors)
        out["drift"][drift.rung] = {name: drift_statistics(fitted.cal_scores[name], fitted.clean_test_scores[name], scores[name],
                                                           fitted.cal_weights, fitted.test_weights, weights)
                                    for name in fitted.names}
        out["drift_sizes"][drift.rung] = {"vectors": int(vectors.shape[0]), "units": int(unit_ids.size)}
        recal = recalibrated_split(fitted, scores, unit, n_bootstrap, np.random.default_rng([seed, SEED_RECALIBRATION, drift.stream]))
        if recal is None:
            continue
        tested = vectors[recal.split.test]
        out["recal_sizes"][drift.rung] = {"cal": int(recal.split.cal.size), "test": int(recal.split.test.size),
                                          "cal_units": int(np.unique(recal.cal_unit).size), "test_units": recal.n_test_units}
        out["recal"][drift.rung] = {}
        for delta_index, key, _ in deltas:
            cells = ek.evaluate_condition(recal, modified(tested, delta_index, 1 + drift.stream), pooled=False)
            out["recal"][drift.rung][key] = {name: cell_statistics(cell, tested.shape[0]) for name, cell in cells.items()}
    return out


def run_task(task: tuple[int, str, int | None, int]) -> dict:
    """One fit of the plan (called in a worker process)."""
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(_STATE["threads"])
    except ImportError:  # pragma: no cover - threadpoolctl comes with scikit-learn
        pass
    index, kind, cluster, seed = task
    corpora, args = _STATE["corpora"], _STATE["args"]
    t0 = time.perf_counter()
    home = corpora[index]
    other = corpora[1 - index] if len(corpora) == 2 and "corpus" in _STATE["rungs"] else None
    inside, drifts = scenario(home, other, kind, cluster, seed)
    n_inside = int(np.unique(home.units[inside]).size)
    if n_inside < MIN_INSIDE_UNITS:
        return {"task": task, "skipped": f"{n_inside} units on the calibration side", "seconds": 0.0}
    result = evaluate_split(home.emb[inside], home.units[inside], drifts, seed, _STATE["n_bootstrap"], max_fit=args.max_fit,
                            max_cal=args.max_cal, max_test=args.max_test, storage=_STATE["storage"])
    result.update(task=task, seconds=time.perf_counter() - t0)
    return result


# --- aggregation over splits -----------------------------------------------------


def rate_summary(points: Sequence[dict], with_interval: bool) -> dict:
    """A flagged rate over splits: mean rate, counts summed over splits, and the pooled-replicate interval."""
    rates = np.array([p["rate"] for p in points])
    out = {"rate": float(rates.mean()), "count": int(sum(p["count"] for p in points)), "n": int(sum(p["n"] for p in points)),
           "n_splits": len(points), "splits": [float(rates.min()), float(np.median(rates)), float(rates.max())],
           "interval": list(ek.interval(np.concatenate([p["rep"] for p in points]))) if with_interval else None}
    if "clean_rate" in points[0]:
        out["clean_rate"] = float(np.mean([p["clean_rate"] for p in points]))
        out["clean_interval"] = list(ek.interval(np.concatenate([p["clean_rep"] for p in points]))) if with_interval else None
    return out


def flagged_summary(per_split: Sequence[dict], with_interval: bool) -> dict:
    """``rate_summary`` per level and side; a level is kept only when every split supports it."""
    return {alpha: {side: rate_summary([s[alpha][side] for s in per_split], with_interval) for side in ("one", "two")}
            for alpha in per_split[0] if all(alpha in s for s in per_split)}


def shift_range(row: dict) -> dict:
    """``max(|A+ - 1/2|, |Af - 1/2|)`` of a row, and the range its two 95% intervals leave for it.

    ``low`` is zero when both intervals hold 0.5: no shift is established.
    Without intervals (too few units) only the value is given.
    """
    value = max(abs(row["a_plus"] - 0.5), abs(row["a_fold"] - 0.5))
    if row["interval"] is None:
        return {"value": float(value), "low": None, "high": None}
    (lo_p, hi_p), (lo_f, hi_f) = row["interval"]["a_plus"], row["interval"]["a_fold"]
    return {"value": float(value), "low": float(max(lo_p - 0.5, 0.5 - hi_p, lo_f - 0.5, 0.5 - hi_f, 0.0)),
            "high": float(max(hi_p - 0.5, 0.5 - lo_p, hi_f - 0.5, 0.5 - lo_f))}


def compare_shifts(drift: dict, modification: dict) -> str | None:
    """Which shift is larger, read off the two ranges of ``shift_range``.

    ``"drift"`` when the whole range of the drift row lies above that of the
    modification row, ``"modification"`` in the opposite case,
    ``"unseparated"`` when the ranges overlap, ``None`` without intervals.
    """
    if drift["low"] is None or modification["low"] is None:
        return None
    if drift["low"] > modification["high"]:
        return "drift"
    if modification["low"] > drift["high"]:
        return "modification"
    return "unseparated"


def summarise_rows(stats: Sequence[dict], n_units: int, row_units: float, family: int) -> dict:
    """One detector on one row (a drift set or a modification) over the splits that have it.

    The two statistics, their pooled intervals and the protocol's decision
    rules come from ``evalkit.summarise_cells``; ``n_units`` below
    ``MIN_UNITS_FOR_INTERVAL`` gives no interval and no decision.
    """
    cells = [ek.Cell(a_plus=s["a_plus"], a_fold=s["a_fold"], rep_plus=s["rep_plus"], rep_fold=s["rep_fold"], perm_plus=np.zeros(0),
                     perm_fold=np.zeros(0), identical=s["constant"]) for s in stats]
    row = ek.summarise_cells(cells, n_units, row_units, family=family)
    row["shift"] = shift_range(row)
    row["flagged"] = flagged_summary([s["flagged"] for s in stats], row["interval"] is not None)
    return row


def spread(values: Sequence[float]) -> dict:
    return {"median": float(np.median(values)), "min": float(np.min(values)), "max": float(np.max(values)), "n": len(values)}


def rows_spread(rows: Sequence[dict]) -> dict:
    """Median and range, over the topic clusters, of one detector's rows."""
    out = {"a_plus": spread([r["a_plus"] for r in rows]), "a_fold": spread([r["a_fold"] for r in rows]),
           "shift": spread([r["shift"]["value"] for r in rows]), "flagged": {}}
    for alpha in sorted({a for r in rows for a in r["flagged"]}, key=float, reverse=True):
        supported = [r["flagged"][alpha] for r in rows if alpha in r["flagged"]]
        out["flagged"][alpha] = {side: spread([p[side]["rate"] for p in supported]) for side in ("one", "two")}
    return out


def _mean_sizes(dicts: Sequence[dict]) -> dict:
    return {key: round(float(np.mean([d[key] for d in dicts]))) for key in dicts[0]}


def aggregate_home(index: int, corpora: Sequence[Corpus], results: Sequence[dict], skipped: dict) -> dict:
    """Everything about one home corpus: its scenarios (fits), its rungs, and the topic clusters taken together."""
    home = corpora[index]
    skipped = dict(skipped)
    scenarios: dict[str, list[dict]] = {}
    for result in results:
        home_index, kind, cluster, _ = result["task"]
        if home_index != index:
            continue
        key = kind if cluster is None else f"{kind}/{cluster + 1}"
        if "skipped" in result:
            skipped.setdefault(key, f"some splits were not run ({result['skipped']})")
            continue
        scenarios.setdefault(key, []).append(result)
    out: dict = {"name": home.name, "other": corpora[1 - index].name if len(corpora) == 2 else None, "n_units": home.n_units,
                 "skipped": skipped, "scenarios": {}, "rungs": {}, "topics": None}
    for key, runs in scenarios.items():
        names = [name for name in runs[0]["names"] if all(name in r["names"] for r in runs)]
        test_units = float(np.mean([r["sizes"]["test_units"] for r in runs]))
        with_interval = home.n_units >= cfg.MIN_UNITS_FOR_INTERVAL
        null = {}
        for name in names:
            values = np.array([r["null"][name]["a_plus"] for r in runs])
            replicates = np.concatenate([r["null"][name]["rep_plus"] for r in runs])
            null[name] = {"a_plus": float(values.mean()),
                          "a_plus_splits": [float(values.min()), float(np.median(values)), float(values.max())],
                          "interval": list(ek.interval(replicates)) if with_interval else None}
        context = {dkey: {name: summarise_rows([r["context"][dkey][name] for r in runs], home.n_units, test_units, len(names))
                          for name in names} for dkey in runs[0]["context"]}
        out["scenarios"][key] = {
            "n_splits": len(runs), "detectors": names, "not_applicable": runs[0]["not_applicable"],
            "sizes": _mean_sizes([r["sizes"] for r in runs]),
            "reference": {name: flagged_summary([r["reference"][name] for r in runs], with_interval) for name in names},
            "null": null, "context": context, "seconds": float(np.mean([r["seconds"] for r in runs])),
        }
        for rung in sorted({rung for r in runs for rung in r["drift"]}, key=list(RUNGS).index):
            present = [r for r in runs if rung in r["drift"]]
            units = float(np.mean([r["drift_sizes"][rung]["units"] for r in present]))
            # the interval rule looks at the smaller of the two populations that are resampled
            n_units = min(home.n_units, int(units))
            rows = {name: summarise_rows([r["drift"][rung][name] for r in present], n_units, units, len(names)) for name in names}
            again = [r for r in present if rung in r["recal"]]
            recal = {}
            if again:
                recal_units = float(np.mean([r["recal_sizes"][rung]["test_units"] for r in again]))
                recal = {dkey: {name: summarise_rows([r["recal"][rung][dkey][name] for r in again], int(units), recal_units, len(names))
                                for name in names} for dkey in again[0]["recal"][rung]}
            out["rungs"][key if rung == "topics" else rung] = {
                "rung": rung, "scenario": key, "n_splits": len(present), "sizes": _mean_sizes([r["drift_sizes"][rung] for r in present]),
                "detectors": rows, "recal": recal, "recal_sizes": _mean_sizes([r["recal_sizes"][rung] for r in again]) if again else None,
                "comparison": {name: {dkey: compare_shifts(rows[name]["shift"], context[dkey][name]["shift"]) for dkey in context}
                               for name in names},
            }
    ladder = list(RUNGS)
    out["rungs"] = dict(sorted(out["rungs"].items(), key=lambda item: (ladder.index(item[1]["rung"]), len(item[0]), item[0])))
    clusters = [key for key, entry in out["rungs"].items() if entry["rung"] == "topics"]
    if clusters:
        shared = [name for name in out["rungs"][clusters[0]]["detectors"] if all(name in out["rungs"][c]["detectors"] for c in clusters)]
        primary = f"{cfg.DETECTION_LEVEL:g}"
        together: dict = {}
        for name in shared:
            rows = [out["rungs"][c]["detectors"][name] for c in clusters]
            entry = rows_spread(rows)
            decided = [r["decision"][primary] for r in rows if "decision" in r]
            entry["decision"] = {"n": len(decided), "detected": sum(d["detected"] for d in decided),
                                 "at_chance": sum(d["at_chance"] for d in decided)}
            dkeys = list(out["rungs"][clusters[0]]["comparison"][name])
            entry["comparison"] = {dkey: {v: sum(out["rungs"][c]["comparison"][name][dkey] == v for c in clusters) for v in VERDICTS}
                                   for dkey in dkeys}
            with_recal = [c for c in clusters if out["rungs"][c]["recal"]]
            entry["recal"] = {dkey: rows_spread([out["rungs"][c]["recal"][dkey][name] for c in with_recal])
                              for dkey in (dkeys if with_recal else [])}
            together[name] = entry
        out["topics"] = {"clusters": clusters, "detectors": together}
    return out


# --- report ------------------------------------------------------------------------


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _rate_cell(point: dict | None, clean: bool = False) -> str:
    """A flagged rate with its count and interval; ``clean`` prints the rate of the clean versions instead."""
    if point is None:
        return "n/s"
    if clean:
        interval = point["clean_interval"]
        return _pct(point["clean_rate"]) + (f" [{_pct(interval[0])}, {_pct(interval[1])}]" if interval else "")
    text = f"{_pct(point['rate'])} ({point['count']}/{point['n']})"
    if point["interval"]:
        return text + f" [{_pct(point['interval'][0])}, {_pct(point['interval'][1])}]"
    return text + f" ({_pct(point['splits'][0])}–{_pct(point['splits'][2])})"


def _auc_cell(row: dict | None, stat: str) -> str:
    if row is None:
        return "n/a"
    if row["identical"]:
        return "="
    value = row[stat]
    if row["interval"] is None:
        lo, _, hi = row[f"{stat}_splits"]
        return f"{value:.3f} ({lo:.3f}–{hi:.3f})"
    if row.get("degenerate") and stat == "a_plus":
        return f"{value:.3f}†"
    lo, hi = row["interval"][stat]
    return f"{value:.3f} [{lo:.3f}, {hi:.3f}]"


def _spread_cell(entry: dict | None, fmt=lambda v: f"{v:.3f}") -> str:
    if entry is None:
        return "n/s"
    return f"{fmt(entry['median'])} ({fmt(entry['min'])}–{fmt(entry['max'])})"


def _decision_cell(row: dict | None) -> str:
    """The protocol's two decision rules for one row, in words (the margin and the level are part of the text)."""
    if row is None:
        return "n/a"
    if row["identical"]:
        return "="
    if "decision" not in row:
        return "no decision"
    decision = row["decision"][f"{cfg.DETECTION_LEVEL:g}"]
    if decision["detected"]:
        return f"separated at {cfg.DETECTION_LEVEL:g} ({decision['how']})"
    if decision["at_chance"]:
        return f"within {cfg.EQUIVALENCE_MARGIN:g} of 0.5"
    return "undecided"


def verdict_words(per_delta: dict[str, str | None]) -> str:
    """A row of comparisons (context displacement -> verdict) as a sentence fragment."""
    if any(v is None for v in per_delta.values()):
        return "no decision (too few units for intervals)"
    groups = {verdict: [key for key, v in per_delta.items() if v == verdict] for verdict in VERDICTS}
    if len(groups["drift"]) == len(per_delta):
        return "larger than every modification shown"
    if len(groups["modification"]) == len(per_delta):
        return "smaller than every modification shown"
    if len(groups["unseparated"]) == len(per_delta):
        return "not separated from any modification shown"
    parts = []
    for verdict, phrase in (("drift", "larger than"), ("unseparated", "not separated from"), ("modification", "smaller than")):
        if groups[verdict]:
            parts.append(f"{phrase} delta = {', '.join(groups[verdict])}")
    return "; ".join(parts)


def majority_words(counts: dict[str, dict[str, int]]) -> str:
    """The comparisons of several topic clusters (context displacement -> clusters per verdict) as a sentence fragment."""
    if not any(sum(c.values()) for c in counts.values()):
        return "no decision (too few units for intervals)"
    parts = []
    for verdict, phrase in (("drift", "larger than"), ("unseparated", "not separated from"), ("modification", "smaller than")):
        keys = [key for key, c in counts.items() if c[verdict] > sum(c.values()) / 2]
        if keys:
            parts.append(f"{phrase} delta = {', '.join(keys)}")
    split = [key for key, c in counts.items() if not any(c[v] > sum(c.values()) / 2 for v in VERDICTS)]
    if split:
        parts.append(f"no majority at delta = {', '.join(split)}")
    return "in more than half of the clusters: " + "; ".join(parts)


def _columns(home: dict) -> list[tuple[str, str]]:
    """(rung, column title) for the rungs with results; the topic clusters share one column."""
    columns = []
    for rung, title in RUNGS.items():
        if rung == "topics" and home["topics"]:
            columns.append((rung, f"{title}: median (range) over {len(home['topics']['clusters'])}"))
        elif rung != "topics" and rung in home["rungs"]:
            columns.append((rung, f"{title} `{home['other']}`" if rung == "corpus" else title))
    return columns


def _table(md: list[str], first: str, titles: Sequence[str], rows: Sequence[tuple[str, Sequence[str]]]) -> None:
    md += [f"| {first} | " + " | ".join(titles) + " |", "|---|" + "---:|" * len(titles)]
    md += [f"| {label} | " + " | ".join(cells) + " |" for label, cells in rows]
    md.append("")


def _home_report(md: list[str], summary: dict, home: dict, number: int) -> None:
    primary = f"{cfg.DETECTION_LEVEL:g}"
    base = home["scenarios"]["documents"]
    detectors = sorted(base["detectors"], key=lambda d: (DETECTOR_ORDER.index(d) if d in DETECTOR_ORDER else len(DETECTOR_ORDER), d))
    columns = _columns(home)
    titles = [title for _, title in columns]
    topics = home["topics"]["detectors"] if home["topics"] else {}
    n_clusters = len(home["topics"]["clusters"]) if home["topics"] else 0
    deltas = list(base["context"])
    levels = [f"{alpha:g}" for alpha in summary["config"]["FPR_LEVELS"]]

    def rung_row(rung: str, name: str) -> dict | None:
        return home["rungs"].get(rung, {}).get("detectors", {}).get(name)

    md.append(f"\n## {number}. Detectors fitted and calibrated on `{home['name']}`\n")
    for rung, reason in home["skipped"].items():
        md.append(f"- Not run: `{rung}` ({reason}).")
    if home["skipped"]:
        md.append("")

    md.append(f"### {number}.1 Sizes\n")
    md.append("Means over splits. The reference fold is the clean in-distribution set every drift set and every modification is "
              "compared with.\n")
    md += ["| rung | splits | fit | calibration (units) | reference (units) | drifted clean vectors (units) | re-calibration / test |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for key, entry in home["rungs"].items():
        sizes = home["scenarios"][entry["scenario"]]["sizes"]
        recal = entry["recal_sizes"]
        md.append(f"| {key} | {entry['n_splits']} | {sizes['fit']} | {sizes['cal']} ({sizes['cal_units']}) | {sizes['test']} "
                  f"({sizes['test_units']}) | {entry['sizes']['vectors']} ({entry['sizes']['units']}) | "
                  + (f"{recal['cal']} / {recal['test']}" if recal else "—") + " |")
    md.append("")

    md.append(f"### {number}.2 Realised false-positive rate on clean drifted vectors\n")
    md.append("Share of clean vectors beyond the conformal threshold of the calibration fold: rate (flagged / scored, summed over the "
              "splits; a drifted vector is scored once per split) [95% interval from the pooled split x document bootstrap, "
              "threshold recomputed in every replicate], or (smallest–largest split) where a set has too few units for an interval."
              f" `n/s`: fewer than {summary['fpr_support']:g} / alpha vectors in the calibration fold or in the scored set (sizes in "
              f"{number}.1); for the topic clusters the number of clusters that support the level is given. The reference column is "
              "the same rate on the in-distribution reference fold of the `documents` fits.\n")
    for alpha in levels:
        supported = any(alpha in (rung_row(rung, name) or {}).get("flagged", {}) for rung in home["rungs"] for name in detectors)
        if not supported:
            sizes = base["sizes"]
            md.append(f"**alpha = {alpha}**: not supported for any rung (needs {summary['fpr_support'] / float(alpha):.0f} calibration "
                      f"vectors and as many drifted ones; the calibration fold has about {sizes['cal']}).\n")
            continue
        for side, label in (("one", "one-sided"), ("two", "two-sided")):
            md.append(f"**alpha = {alpha}, {label} threshold**\n")
            rows = []
            for name in detectors:
                cells = [_rate_cell(base["reference"][name].get(alpha, {}).get(side))]
                for rung, _ in columns:
                    if rung == "topics":
                        entry = topics.get(name, {}).get("flagged", {}).get(alpha, {}).get(side)
                        cells.append("n/s" if entry is None else f"{_spread_cell(entry, _pct)}; {entry['n']} of {n_clusters} clusters")
                    else:
                        cells.append(_rate_cell((rung_row(rung, name) or {}).get("flagged", {}).get(alpha, {}).get(side)))
                rows.append((name, cells))
            _table(md, "detector", ["reference (in distribution)", *titles], rows)

    md.append(f"### {number}.3 Score shift: clean drifted vectors against the clean reference fold\n")
    md.append("0.5: the detector does not tell the drifted clean vectors from the reference ones. `A+` above 0.5: drifted clean "
              "vectors score as more anomalous. `=`: the detector gives every vector of both sets the same score. `†`: every pair is "
              "ordered the same way in every replicate. The first column is the protocol's null control (calibration fold against "
              "reference fold), which shows how much documents of one population differ from each other.\n")
    for stat, label in (("a_plus", "A+"), ("a_fold", "Af")):
        md.append(f"**{label}**\n")
        rows = []
        for name in detectors:
            cells = []
            if stat == "a_plus":
                null = base["null"][name]
                cells.append(f"{null['a_plus']:.3f} [{null['interval'][0]:.3f}, {null['interval'][1]:.3f}]" if null["interval"]
                             else f"{null['a_plus']:.3f} ({null['a_plus_splits'][0]:.3f}–{null['a_plus_splits'][2]:.3f})")
            for rung, _ in columns:
                cells.append(_spread_cell(topics[name][stat]) if rung == "topics" and name in topics
                             else "n/a" if rung == "topics" else _auc_cell(rung_row(rung, name), stat))
            rows.append((name, cells))
        _table(md, "detector", (["calibration vs reference"] if stat == "a_plus" else []) + titles, rows)
    md.append(f"**The protocol's decision rules applied to the drift alone** (`separated at {primary}`: the rule that calls a "
              f"modification detected holds for clean drifted vectors; `within {cfg.EQUIVALENCE_MARGIN:g} of 0.5`: both 95% intervals "
              "lie inside that margin; `undecided`: neither; clusters with too few units for intervals are not counted)\n")
    rows = []
    for name in detectors:
        cells = []
        for rung, _ in columns:
            if rung == "topics":
                d = topics.get(name, {}).get("decision")
                cells.append("n/a" if d is None else "no decision" if d["n"] == 0 else
                             f"separated at {primary}: {d['detected']} of {d['n']}; within {cfg.EQUIVALENCE_MARGIN:g} of 0.5: "
                             f"{d['at_chance']} of {d['n']}")
            else:
                cells.append(_decision_cell(rung_row(rung, name)))
        rows.append((name, cells))
    _table(md, "detector", [f"{RUNGS[rung]}: number of clusters" if rung == "topics" else title for rung, title in columns], rows)

    if home["topics"]:
        md.append(f"### {number}.4 Topic clusters one by one\n")
        md.append("Each cluster is held out in turn; the detectors see none of its documents. Cells of the first table: A+ of the "
                  "cluster's clean vectors against the reference fold.\n")
        head = [f"`{d}`" for d in detectors]
        rows = []
        for key in home["topics"]["clusters"]:
            entry = home["rungs"][key]
            rows.append((f"{key} ({entry['sizes']['vectors']} vectors, {entry['sizes']['units']} units)",
                         [_auc_cell(entry["detectors"].get(d), "a_plus") for d in detectors]))
        _table(md, "cluster", head, rows)
        for alpha in levels:
            if not any(alpha in home["rungs"][key]["detectors"][d]["flagged"] for key in home["topics"]["clusters"]
                       for d in home["rungs"][key]["detectors"]):
                continue
            md.append(f"Realised false-positive rate at alpha = {alpha}, one-sided threshold:\n")
            rows = [(key, [_rate_cell(home["rungs"][key]["detectors"].get(d, {}).get("flagged", {}).get(alpha, {}).get("one"))
                           for d in detectors]) for key in home["topics"]["clusters"]]
            _table(md, "cluster", head, rows)

    md.append(f"### {number}.5 Context: a payload-free modification on the same scale\n")
    md.append(f"`{summary['constants']['CONTEXT_PERTURBATION']}` noise of relative size delta added to the reference vectors of the "
              f"`documents` fits and rounded to {summary['storage'] or 'float64'}; each modified vector is compared with its own clean "
              "version. `=`: the detector's score does not change.\n")
    for stat, label in (("a_plus", "A+"), ("a_fold", "Af")):
        md.append(f"**{label}**\n")
        _table(md, "detector", [f"delta = {d}" for d in deltas],
               [(name, [_auc_cell(base["context"][d][name], stat) for d in deltas]) for name in detectors])
    for alpha in levels:
        if not any(alpha in base["context"][deltas[0]][name]["flagged"] for name in detectors):
            continue
        for side, label in (("one", "one-sided"), ("two", "two-sided")):
            md.append(f"**Flagged at alpha = {alpha}, {label} threshold** (first column: the clean reference vectors)\n")
            rows = []
            for name in detectors:
                points = [base["context"][d][name]["flagged"].get(alpha, {}).get(side) for d in deltas]
                rows.append((name, [_rate_cell(points[0], clean=True)] + [_rate_cell(p) for p in points]))
            _table(md, "detector", ["clean", *(f"delta = {d}" for d in deltas)], rows)

    md.append(f"### {number}.6 Does benign drift shift the scores more than the modification does?\n")
    md.append("Shift of a row: `max(|A+ - 0.5|, |Af - 0.5|)`. The drift is called larger (`>`) when the whole range that its two 95% "
              "intervals leave for the shift lies above the range of the modification, smaller (`<`) in the opposite case, and not "
              "separated (`~`) when the ranges overlap. Each rung is compared with the modification rows of its own fits. A `>` "
              "means that the detector's scores separate clean drifted vectors from clean reference vectors more than they "
              "separate vectors modified at that displacement from their clean versions.\n")
    symbols = {"drift": ">", "unseparated": "~", "modification": "<"}
    for rung, title in columns:
        keys = home["topics"]["clusters"] if rung == "topics" else [rung]
        if all(v is None for key in keys for verdicts in home["rungs"][key]["comparison"].values() for v in verdicts.values()):
            md.append(f"**{title}**: no decision, because a set has fewer than {cfg.MIN_UNITS_FOR_INTERVAL} units and no interval is "
                      "given. Shift under drift (point values): "
                      + ", ".join(f"`{name}` " + (_spread_cell(topics[name]["shift"]) if rung == "topics" else
                                                  f"{rung_row(rung, name)['shift']['value']:.3f}")
                                  for name in detectors if (name in topics if rung == "topics" else rung_row(rung, name))) + ".\n")
            continue
        if rung == "topics":
            md.append(f"**{title}** (cells: number of clusters with `>` / `~` / `<`, of those with enough units for intervals)\n")
            rows = []
            for name in detectors:
                if name not in topics:
                    rows.append((name, ["n/a"] * (len(deltas) + 2)))
                    continue
                counts = topics[name]["comparison"]
                same = all(home["rungs"][c]["detectors"][name]["identical"] for c in home["topics"]["clusters"])
                words = "the detector gives every vector the same score" if same else majority_words(counts)
                rows.append((name, [_spread_cell(topics[name]["shift"]),
                                    *(f"{counts[d]['drift']} / {counts[d]['unseparated']} / {counts[d]['modification']}" for d in deltas),
                                    words]))
            _table(md, "detector", ["shift under drift: median (range)", *(f"delta = {d}" for d in deltas), "benign drift is ..."], rows)
            continue
        md.append(f"**{title}**\n")
        rows = []
        for name in detectors:
            row = rung_row(rung, name)
            if row is None:
                rows.append((name, ["n/a"] * (len(deltas) + 2)))
                continue
            verdicts = home["rungs"][rung]["comparison"][name]
            shift = row["shift"]
            text = f"{shift['value']:.3f}" + (f" [{shift['low']:.3f}, {shift['high']:.3f}]" if shift["low"] is not None else "")
            words = "the detector gives every vector the same score" if row["identical"] else verdict_words(verdicts)
            rows.append((name, [text, *(symbols.get(verdicts[d], "?") for d in deltas), words]))
        _table(md, "detector", ["shift under drift", *(f"delta = {d}" for d in deltas), "benign drift is ..."], rows)

    md.append(f"### {number}.7 After re-calibration on drifted clean data\n")
    md.append(f"What is left once the operator has absorbed the drift: the detectors stay fitted on `{home['name']}`, the calibration "
              f"fold is replaced by {summary['constants']['RECALIBRATION_FRACTION']:.0%} of the drifted clean records (whole units), "
              "and the modification is applied to the other drifted records and compared with their clean versions. Cells: A+.\n")
    for rung, title in columns:
        md.append(f"**{title}**\n")
        rows = []
        for name in detectors:
            if rung == "topics":
                recal = topics.get(name, {}).get("recal", {})
                rows.append((name, [_spread_cell(recal[d]["a_plus"]) if d in recal else "n/a" for d in deltas]))
            else:
                recal = home["rungs"][rung]["recal"]
                rows.append((name, [_auc_cell(recal.get(d, {}).get(name), "a_plus") for d in deltas]))
        _table(md, "detector", [f"delta = {d}" for d in deltas], rows)
        for alpha in levels:
            if rung == "topics":
                if not any(alpha in topics.get(name, {}).get("recal", {}).get(deltas[0], {}).get("flagged", {}) for name in detectors):
                    continue
                md.append(f"Flagged at alpha = {alpha}, one-sided threshold re-calibrated on the cluster: median (range) over the "
                          "clusters that support the level\n")
                rows = [(name, [_spread_cell(topics[name]["recal"][d]["flagged"].get(alpha, {}).get("one"), _pct) for d in deltas])
                        for name in detectors if name in topics]
                _table(md, "detector", [f"delta = {d}" for d in deltas], rows)
                continue
            recal = home["rungs"][rung]["recal"]
            if not recal or not any(alpha in recal[deltas[0]][name]["flagged"] for name in detectors if name in recal[deltas[0]]):
                continue
            md.append(f"Flagged at alpha = {alpha}, one-sided threshold re-calibrated on drifted clean data (first column: the clean "
                      "drifted test vectors, which should be near alpha)\n")
            rows = []
            for name in detectors:
                points = [recal[d].get(name, {}).get("flagged", {}).get(alpha, {}).get("one") for d in deltas]
                rows.append((name, [_rate_cell(points[0], clean=True)] + [_rate_cell(p) for p in points]))
            _table(md, "detector", ["clean", *(f"delta = {d}" for d in deltas)], rows)


def write_report(out_dir: Path, summary: dict) -> None:
    const = summary["constants"]
    md = [f"# Benign drift: `{summary['label']}`\n"]
    md.append("- Question: how often do detectors fitted and calibrated on clean vectors flag *clean* vectors of documents, topics or "
              "a corpus they were not calibrated on? No vector in a drift row is modified.")
    md.append(f"- Normalisation: {summary['normalize']}"
              + (f", stored as {summary['store_precision']}" if summary["store_precision"] else "")
              + ". Modified vectors (context rows only) are stored as " + (summary["storage"] or "float64 (the vectors need it)") + ".")
    sizes = summary["homes"][0]["scenarios"]["documents"]["sizes"]
    md.append(f"- Protocol v{cfg.PROTOCOL_VERSION}: {summary['n_splits']} splits per fit configuration, fit / calibration / reference = "
              f"{' / '.join(f'{f:.0%}' for f in cfg.SPLIT_FRACTIONS)} of the records left after the drift set is put aside (for "
              f"`{summary['homes'][0]['name']}` about {sizes['fit']} / {sizes['cal']} / {sizes['test']} vectors); "
              f"{summary['n_bootstrap']} bootstrap replicates per split. Configuration commit `{summary['git']['commit']}`"
              + (" (working tree had uncommitted changes)" if summary["git"]["dirty"] else "") + ".")
    md.append("- Rungs. `documents`: random documents holding "
              f"{const['NEW_DOCUMENT_FRACTION']:.3g} of the records are put aside (the baseline; nothing drifts). `topics`: one topic "
              f"cluster is put aside, each in turn (k-means with k = {const['TOPIC_CLUSTERS']}, seed {const['TOPIC_KMEANS_SEED']}, "
              f"{const['TOPIC_KMEANS_RESTARTS']} restarts, on the L2-normalised mean direction of every unit; fewer clusters when a "
              f"corpus has fewer than {const['TOPIC_MIN_UNITS_PER_CLUSTER']} units per cluster). `long`, `short`: the detectors are "
              f"fitted and calibrated on chunks of at least {const['SHORT_CHUNK_CHARS']} characters and score the long and the short "
              "chunks of the `documents` hold-out (`long` is the control). `corpus`: the whole other corpus under the same model; it "
              "changes domain, register and chunk length at once, so it is an upper bound on the cost of drift and not its typical "
              "value.")
    md.append("- `A+`: probability that a drifted (or modified) vector scores above a clean reference vector in the detector's "
              "declared direction. `Af`: the same for the score folded around the middle of the clean calibration scores. 0.5 means "
              "no difference for both.")
    md.append("- Intervals: 95%, from the pooled split x document bootstrap of the protocol; the units of the reference fold, of the "
              "calibration fold and of the drift set are redrawn in every replicate. With fewer than "
              f"{cfg.MIN_UNITS_FOR_INTERVAL} units no interval and no decision is given, and the spread over splits is shown instead.")
    for name, reason in summary["not_applicable"].items():
        md.append(f"- `{name}` is not applicable: {reason}.")
    if summary["overrides"]:
        md.append(f"- **Deviations from the frozen configuration**: {summary['overrides']}.")

    md.append("\n## 0. Corpora\n")
    md += ["| corpus | file | vectors | dim | units | native precision | norm | chunk length (median characters) | short chunks |",
           "|---|---|---:|---:|---|---|---:|---:|---:|"]
    for corpus in summary["corpora"]:
        md.append(f"| `{corpus['name']}` | `{corpus['embeddings']}` | {corpus['n_vectors']} | {corpus['dim']} | {corpus['n_units']} x "
                  f"{corpus['unit']} | {corpus['precision']} | {corpus['norm']['mean']:.6g} ± {corpus['norm']['sd']:.2e} | "
                  + (f"{corpus['length']['median']:.0f} | {corpus['length']['short_share']:.1%} |" if corpus["length"] else "— | — |"))
    md.append("")
    for corpus in summary["corpora"]:
        if corpus["topics"]:
            md.append(f"- Topic clusters of `{corpus['name']}`: records per cluster "
                      + ", ".join(str(v) for v in corpus["topics"]["records"]) + "; units per cluster "
                      + ", ".join(str(v) for v in corpus["topics"]["units"]) + ".")
    for number, home in enumerate(summary["homes"], start=1):
        _home_report(md, summary, home, number)
    md.append(f"\nRun time: {summary['seconds']:.0f} s wall clock with {summary['jobs']} worker(s); {summary['n_fits']} fits, "
              f"{summary['fit_seconds_mean']:.1f} s per fit on one core (mean).")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _json_safe(value: object) -> object:
    """Plain Python values; infinite and undefined numbers as strings / null, so that the file is strict JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        value = float(value)
        if not math.isfinite(value):
            return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


# --- main ------------------------------------------------------------------------


def describe(corpus: Corpus) -> dict:
    """What the summary records about an input."""
    norms = np.linalg.norm(corpus.emb, axis=1)
    info = {
        "name": corpus.name, "embeddings": corpus.embeddings, "chunks": corpus.chunks, "n_vectors": int(corpus.emb.shape[0]),
        "dim": int(corpus.emb.shape[1]), "n_units": corpus.n_units, "unit": corpus.unit, "precision": corpus.precision,
        "norm": {"mean": float(norms.mean()), "sd": float(norms.std())}, "length": None, "topics": None,
    }
    if corpus.lengths is not None:
        info["length"] = {"median": float(np.median(corpus.lengths)), "short_share": float(np.mean(corpus.lengths < SHORT_CHUNK_CHARS))}
    if corpus.topics is not None:
        k = int(corpus.topics.max()) + 1
        info["topics"] = {"n_clusters": k, "records": np.bincount(corpus.topics, minlength=k).tolist(),
                          "units": [int(np.unique(corpus.units[corpus.topics == c]).size) for c in range(k)]}
    return info


def run(args: argparse.Namespace) -> int:
    if (args.embeddings_b is None) != (args.chunks_b is None):
        raise SystemExit("--embeddings-b and --chunks-b go together")
    corpora = [load_corpus(args.embeddings, args.chunks, args.name, args.cluster_documents, args.normalize, args.store_precision)]
    if args.embeddings_b is not None:
        corpora.append(load_corpus(args.embeddings_b, args.chunks_b, args.name_b, args.cluster_documents_b, args.normalize,
                                   args.store_precision))
        if corpora[0].emb.shape[1] != corpora[1].emb.shape[1]:
            raise SystemExit("the two inputs have different dimensions: they are not embeddings of one model")
        if corpora[0].name == corpora[1].name:
            raise SystemExit("the two inputs need different names (--name / --name-b)")
    rungs = tuple(OPTIONAL_RUNGS if args.rungs is None else args.rungs)
    scale = cfg.SCALES[args.scale]
    n_splits = args.splits or scale["n_splits"]
    n_bootstrap = args.bootstrap or scale["n_bootstrap"]
    frozen_support = cfg.FPR_SUPPORT
    if args.fpr_support:
        # the protocol reads the constant when it evaluates a condition
        cfg.FPR_SUPPORT = args.fpr_support
    overrides = ", ".join(f"{k} = {v}" for k, v in (("splits", args.splits), ("bootstrap replicates", args.bootstrap),
                                                    (f"FPR_SUPPORT (frozen value {frozen_support})", args.fpr_support)) if v)
    if "topics" in rungs:
        for corpus in corpora:
            corpus.topics = topic_clusters(corpus.emb, corpus.units)
    # the widest of the inputs' precisions decides what the store holds, as in eval_detection
    precision = max((c.precision for c in corpora), key=("f16", "f32", "f64").index)
    storage = None if precision == "f64" else (args.store_precision or cfg.STORE_PRECISION)
    tasks, skipped = plan(corpora, rungs, n_splits)
    jobs = max(1, min(args.jobs, len(tasks)))
    for corpus in corpora:
        log.info("%s: %d x %d, %d units (%s), native precision %s", corpus.name, *corpus.emb.shape, corpus.n_units, corpus.unit,
                 corpus.precision)
    log.info("%s: %d fits (%d splits x %d replicates), %d worker(s)", args.label, len(tasks), n_splits, n_bootstrap, jobs)
    _STATE.update(corpora=corpora, args=args, rungs=rungs, precision=precision, storage=storage, n_bootstrap=n_bootstrap,
                  skip_legacy=args.skip_legacy, threads=1 if jobs > 1 else None)
    t0 = time.perf_counter()
    results = []
    try:
        if jobs == 1:
            for task in tasks:
                results.append(run_task(task))
                log.info("fit %d of %d %s: %.1f s", len(results), len(tasks), task, results[-1]["seconds"])
        else:
            with multiprocessing.get_context("fork").Pool(jobs) as pool:
                for result in pool.imap_unordered(run_task, tasks):
                    results.append(result)
                    log.info("fit %d of %d %s: %.1f s", len(results), len(tasks), result["task"], result["seconds"])
            results.sort(key=lambda r: tasks.index(r["task"]))
        cfg_dict = cfg.as_dict()
    finally:
        cfg.FPR_SUPPORT = frozen_support
    seconds = time.perf_counter() - t0

    done = [r for r in results if "skipped" not in r]
    homes = [aggregate_home(index, corpora, results, skipped[index]) for index in range(len(corpora))]
    for home in homes:
        if "documents" not in home["scenarios"]:
            raise SystemExit(f"{home['name']}: too few units for the baseline rung ({home['skipped']})")
    # a detector is listed as not applicable when no fit ran it; one that some fits ran shows `n/a` where it is missing
    not_applicable = {name: reason for name, reason in done[0]["not_applicable"].items()
                      if all(name in r["not_applicable"] for r in done)}
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "results" / "drift" / args.label / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp": timestamp, "label": args.label, "protocol_version": cfg.PROTOCOL_VERSION,
        "corpora": [describe(c) for c in corpora], "normalize": args.normalize, "store_precision": args.store_precision,
        "storage": storage, "precision": precision, "rungs": ["documents", *rungs], "skip_legacy": bool(args.skip_legacy),
        "scale": args.scale, "n_splits": n_splits, "n_bootstrap": n_bootstrap, "overrides": overrides,
        "fpr_support": args.fpr_support or frozen_support,
        "max_fit": args.max_fit, "max_cal": args.max_cal, "max_test": args.max_test,
        "context_deltas": [delta for _, _, delta in context_deltas()],
        "with_intervals": {c.name: bool(c.n_units >= cfg.MIN_UNITS_FOR_INTERVAL) for c in corpora},
        "constants": constants(), "config": cfg_dict, "git": cfg.git_state(PROJECT_ROOT),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "not_applicable": not_applicable,
        "jobs": jobs, "seconds": seconds, "n_fits": len(done), "fit_seconds_mean": float(np.mean([r["seconds"] for r in done])),
        "homes": homes,
    }
    write_report(out_dir, summary)
    (out_dir / "summary.json").write_text(json.dumps(_json_safe(summary), indent=1, allow_nan=False), encoding="utf-8")
    log.info("wrote %s (%.0f s)", out_dir, seconds)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--embeddings", type=Path, required=True, help="emb_<corpus>_<model>.npy of the first corpus")
    parser.add_argument("--chunks", type=Path, required=True, help="chunks_<corpus>.jsonl of the first corpus (doc_id, text)")
    parser.add_argument("--name", default=None, help="Name of the first corpus in the report (default: the file stem).")
    parser.add_argument("--cluster-documents", action="store_true", dest="cluster_documents",
                        help="Merge the documents of the first corpus into near-duplicate clusters and use the cluster as the unit "
                             "(for corpora whose documents are single chunks).")
    parser.add_argument("--embeddings-b", type=Path, default=None, dest="embeddings_b",
                        help="Second corpus under the same model: adds the `corpus` rung in both directions.")
    parser.add_argument("--chunks-b", type=Path, default=None, dest="chunks_b")
    parser.add_argument("--name-b", default=None, dest="name_b")
    parser.add_argument("--cluster-documents-b", action="store_true", dest="cluster_documents_b")
    parser.add_argument("--rungs", nargs="*", choices=OPTIONAL_RUNGS, default=None,
                        help="Rungs to run besides the baseline `documents` (default: all that apply; none after the flag: baseline only).")
    parser.add_argument("--normalize", choices=["none", "l2"], default="none")
    parser.add_argument("--store-precision", choices=["f16", "f32"], default=None, dest="store_precision",
                        help="With --normalize l2: round normalised vectors to this precision (what a float32 store holds).")
    parser.add_argument("--scale", choices=sorted(cfg.SCALES), default="sample", help="Number of splits and bootstrap replicates.")
    parser.add_argument("--max-fit", type=int, default=None, dest="max_fit")
    parser.add_argument("--max-cal", type=int, default=None, dest="max_cal")
    parser.add_argument("--max-test", type=int, default=None, dest="max_test", help="Bounds the reference fold and every drift set.")
    parser.add_argument("--jobs", type=int, default=1, help="Fits evaluated in parallel (one thread each).")
    parser.add_argument("--skip-legacy", action="store_true", dest="skip_legacy", help="Do not run the legacy pair (iforest, ocsvm).")
    parser.add_argument("--splits", type=int, default=None, help="Override the number of splits (smoke tests; recorded as a deviation).")
    parser.add_argument("--bootstrap", type=int, default=None, help="Override the bootstrap replicates (recorded as a deviation).")
    parser.add_argument("--fpr-support", type=int, default=None, dest="fpr_support",
                        help="Override FPR_SUPPORT, the vectors per 1 / alpha a fixed rate needs (smoke tests; recorded as a deviation).")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
