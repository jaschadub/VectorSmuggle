#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Scheme-aware supervised steganalysis (protocol version 3).

Question: can an analyst who knows the embedding algorithm of a channel but
not its key, and who holds labelled examples, tell clean vectors from
modified ones on documents that were not used for training?

How. Splits, seeds, bootstrap sizes, decision levels, the sender's key and
every channel operating point are those of ``analysis/eval_config.py``; the
operating points are built by ``channel_points`` of
``scripts/eval_detection.py``, so a row here and the row of the same name
there describe the same encoder. Per split (by source document):

* ``fit`` documents, clean vectors only: the reference statistics of the
  structural features are estimated here (per-coordinate mean and spread,
  smallest-variance directions, typical norm).
* ``cal`` documents are the analyst's labelled examples: each clean vector
  and a modified version the analyst makes itself with the channel's
  algorithm, its own key (``ANALYST_KEY``), its own estimate of the model's
  near-constant coordinates and minor directions, and a random payload. The
  classifiers are trained here, on features that are out of sample for the
  reference statistics, as they are at test time.
* ``test`` documents: clean vectors against the sender's modified versions
  (``eval_config.KEY``, a distinct random payload per vector, a per-record
  id, the sender's own estimate of the model's structure). This is the
  *different key* row and the estimand of the question. The *same key* row
  lets the same classifier score the same test vectors modified with the
  analyst's key; where it is higher, the classifier has learned the key and
  not the scheme.

Every modified vector is rounded to the storage precision of its row before
any feature is computed. Two classifiers: gradient boosting on structural
features (``StructuralFeatures``) and logistic regression on the
standardised raw coordinates, which can only see a shift of the mean and is
kept as the baseline a reader expects.

Statistics. ``A+`` is the probability that the classifier scores a modified
test vector above a clean test vector of another document (pairs inside one
document are left out, as in the protocol). The point estimate is the mean
over splits,
the interval comes from resampling whole test documents in every split and
pooling the replicates (``evalkit.summarise_cells``, which calls
``evalkit.interval`` and ``evalkit.decide``). A verdict is "detected" or
"not detected by <classifiers> at n = ..., upper bound ..."; it speaks for
these classifiers at these sample sizes only.

Controls, run through the same pipeline: clean against clean with shuffled
labels (must be at 0.5 within its interval); payload-free perturbations
large enough to be visible (every classifier must detect them) and QIM with
one dither for all records (the batch-level lattice statistic must detect
it; a classifier sees it only under the key it was trained with, which is
what the key-separation table is for). A positive control that is not
detected is a failure of the test and voids that classifier's "not detected"
rows for channels of the same noise shape; it is reported as such. For the
QIM rows the report also gives the batch-level lattice statistic at the
public step on clean and on modified batches.

Output: ``results/steganalysis/<label>/<timestamp>/`` with ``summary.json``
and ``report.md``.

Examples::

    python scripts/eval_steganalysis.py --label openai_sample --scale sample \\
        --embeddings results/empirical/20260505_144136/embeddings_baseline.npy \\
        --sample-chunks results/empirical/20260505_144136/sample_chunks.json

    python scripts/eval_steganalysis.py --label nfcorpus_nomic_l2 --scale large --normalize l2 \\
        --store-precision f32 --embeddings data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy \\
        --chunks data/corpora/chunks_nfcorpus.jsonl --jobs 4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import multiprocessing
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis import eval_config as cfg  # noqa: E402
from analysis import evalkit as ek  # noqa: E402
from analysis.detectors.geometry import MahalanobisPCADetector, MinorDirectionDetector  # noqa: E402
from analysis.detectors.supervised import lattice_residue_statistic, steganalysis_features  # noqa: E402
from steganography import channels as ch  # noqa: E402


def _load_detection_driver():
    """``scripts/eval_detection.py`` as a module (``scripts`` is not a package)."""
    name = "eval_detection"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / "eval_detection.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# its ``channel_points`` and ``load_groups`` are used unchanged
detection = _load_detection_driver()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("eval_steganalysis")

# --- constants of this experiment (all of them are written into summary.json) ---

EXPERIMENT = "steganalysis"
# The analyst's own key. The sender's is ``eval_config.KEY``.
ANALYST_KEY = "eval-steganalysis-analyst-key"
CLASSIFIERS = ("structural_gbt", "linear_raw")
GBT_PARAMS = {"max_iter": 200, "learning_rate": 0.1, "max_leaf_nodes": 31, "early_stopping": False}
# Smallest leaf of a tree: this many training vectors, or a tenth of the training set where that is less
# (with the library default of 20 no tree can split on the 68-vector corpus).
GBT_MIN_SAMPLES_LEAF = 20
GBT_LEAF_DIVISOR = 10
LOGISTIC_PARAMS = {"C": 1.0, "max_iter": 2000}
# width of the low-bit histogram of ``steganalysis_features``
LOW_BITS = 4
# least-variable coordinates / smallest-variance directions that enter as individual features
LOWVAR_FEATURES = max(cfg.LOWVAR_Q)
MINOR_FEATURES = max(cfg.MINOR_Q)
# coordinates whose position inside the public lattice cell is a feature (QIM rows only)
LATTICE_COORDS = 32
# positive controls: payload-free perturbations at this relative displacement ...
CONTROL_DELTA = 0.3
# ... of these classes: a shift of the mean, then the class with the noise shape of each channel family
CONTROL_PERTURBATIONS = ("shared_offset", *dict.fromkeys(cfg.MATCHING_CLASS.values()))
# ... and QIM with one dither for all records at this entry of ``eval_config.QIM_POINTS``
CONTROL_SHARED_DITHER_POINT = 1
# batch-level lattice statistic: disjoint batches of the test fold
RESIDUE_BATCH_SIZE = 16
RESIDUE_MAX_BATCHES = 50
RESIDUE_PAIRS = 500
# random streams of a split (the sender's payloads use ``eval_config.SEED_ADDED``, as in eval_detection)
SEED_TRAIN = 50_000
SEED_SAME_KEY = 51_000
SEED_CONTROL = 52_000
SEED_NULL = 53_000
SEED_RESIDUE = 54_000
SEED_RECORDS = 55_000

KEY_MODES = ("different", "same")
NO_KEY = "n/a"
NULL_NAME = "control: clean vs clean, shuffled labels"
_FLOAT_VIEWS = {"f16": (np.float16, np.uint16, 10), "f32": (np.float32, np.uint32, 23), "f64": (np.float64, np.uint64, 52)}
# set in the parent before the workers are forked
_STATE: dict = {}


def constants() -> dict:
    """The module-level constants above as JSON-serialisable values."""

    def plain(value: object) -> object:
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        return [plain(v) for v in value] if isinstance(value, tuple | list) else value

    return {name: plain(value) for name, value in globals().items()
            if name.isupper() and not name.startswith("_") and name != "PROJECT_ROOT"}


# --- features --------------------------------------------------------------------


def bit_plane_fractions(x: np.ndarray, precision: str) -> np.ndarray:
    """Fraction of ones in every mantissa bit plane of each vector at ``precision``, lowest bit first."""
    ftype, utype, mantissa = _FLOAT_VIEWS[precision]
    raw = np.ascontiguousarray(np.asarray(x, dtype=np.float64).astype(ftype)).view(utype)
    return np.column_stack([((raw >> utype(bit)) & utype(1)).mean(axis=1) for bit in range(mantissa)])


def grid_distances(x: np.ndarray) -> np.ndarray:
    """Mean relative distance of a vector's components to the nearest float16 and float32 value (two columns).

    Zero for a vector that is exact at that precision. It generalises the
    grid check to output that is close to a coarser grid without being on
    it (float32 values that went through a decimal representation, say).
    """
    x = np.asarray(x, dtype=np.float64)
    size = np.abs(x)
    columns = []
    for precision in ("f16", "f32"):
        with np.errstate(over="ignore"):
            gap = np.abs(ch.to_precision(x, precision) - x)
        columns.append(np.divide(gap, size, out=np.zeros_like(gap), where=(size > 0) & np.isfinite(gap)).mean(axis=1))
    return np.column_stack(columns)


def dyadic_bands(n: int) -> list[tuple[int, int]]:
    """``[0, 1), [1, 2), [2, 4), [4, 8), ...`` up to ``n``."""
    edges = [0, 1]
    while edges[-1] < n:
        edges.append(min(2 * edges[-1], n))
    return list(zip(edges[:-1], edges[1:], strict=True))


def lattice_coordinates(dim: int) -> np.ndarray:
    """The ``LATTICE_COORDS`` evenly spaced coordinates whose lattice position is a feature."""
    return np.unique(np.linspace(0, dim - 1, min(LATTICE_COORDS, dim)).round().astype(np.int64))


def lattice_residues(x: np.ndarray, spacing: float, coordinates: np.ndarray) -> np.ndarray:
    """Position of chosen coordinates inside a cell of the public symbol lattice, in ``[0, 1)``.

    ``spacing`` is the sub-lattice spacing of a QIM channel relative to the
    vector norm (``QIMChannel.symbol_spacing(1.0, dim)``), which the scheme
    makes public. With a dither per record the position is uniform for clean
    and modified vectors alike. With one dither for all records it is one
    constant per coordinate, which a classifier that has seen vectors made
    with that key can learn, and which says nothing under another key.
    """
    x = np.asarray(x, dtype=np.float64)
    unit = x[:, coordinates] / np.linalg.norm(x, axis=1, keepdims=True)
    return np.mod(unit / spacing, 1.0)


class StructuralFeatures:
    """Per-vector structural features; every reference statistic comes from clean fitting vectors.

    Families (``families_`` maps each to its columns, ``names_`` lists the columns):

    ``summary``     ``steganalysis_features`` at the native precision of the
                    clean vectors: norm, its distance from the median clean
                    norm, moments (the mean is the coordinate sum), zeros,
                    repeated values, off-grid components, low-bit histogram.
    ``bit_planes``  fraction of ones in every mantissa bit plane.
    ``grid``        mean relative distance to the float16 and float32 grids.
    ``lowvar``      z-score of each of the ``LOWVAR_FEATURES`` least-variable
                    coordinates, and the largest squared one over the first
                    ``q`` for ``q`` in ``eval_config.LOWVAR_Q`` (the score of
                    ``LowVarianceCoordinateDetector``).
    ``quadratic``   mean squared z-score over all coordinates (the score of
                    ``DiagonalMahalanobisDetector``) and the score of
                    ``MahalanobisPCADetector`` as configured in ``evalkit``.
    ``minor``       z-score along each of the ``MINOR_FEATURES``
                    smallest-variance directions and the largest squared one
                    over the first ``q`` for ``q`` in ``eval_config.MINOR_Q``
                    (the scores of ``evalkit.MinorUnit``).
    ``spectrum``    mean squared whitened projection in dyadic bands of the
                    eigen-directions ordered by increasing variance: the
                    quadratic statistic a zero-mean change of variance moves.
    ``division``    ``HalfPrecisionDivisionDetector`` for float16-exact
                    output, where that module is in the tree.

    ``minor`` and ``spectrum`` need more fitting vectors than
    ``eval_config.MINOR_MIN_FIT_PER_DIM`` per dimension, as in ``evalkit``;
    families that are left out are in ``not_applicable_`` with the reason and
    must be named in a report. No feature of a vector depends on the other
    rows passed to ``transform``.
    """

    def __init__(self, precision: str, use_division: bool = True, block: int = 4096) -> None:
        self.precision = precision
        self.use_division = use_division
        self.block = block
        self.not_applicable_: dict[str, str] = {}
        self.families_: dict[str, list[str]] = {}
        self.names_: list[str] = []

    def fit(self, clean: np.ndarray) -> StructuralFeatures:
        x = np.asarray(clean, dtype=np.float64)
        n, dim = x.shape
        self.reference_norm_ = float(np.median(np.linalg.norm(x, axis=1)))
        std = x.std(axis=0)
        self.mean_ = x.mean(axis=0)
        # the floor of LowVarianceCoordinateDetector and DiagonalMahalanobisDetector
        self.std_ = np.maximum(std, max(float(np.median(std)) * 1e-6, 1e-300))
        self.lowvar_ = np.argsort(std, kind="stable")[: min(LOWVAR_FEATURES, dim)]
        self.pca_ = MahalanobisPCADetector(n_components=max(1, min(cfg.PCA_COMPONENTS, n // 3))).fit(x)
        self.minor_ = None
        self.not_applicable_ = {}
        if n > cfg.MINOR_MIN_FIT_PER_DIM * dim:
            self.minor_ = MinorDirectionDetector(n_directions=dim).fit(x)
        else:
            reason = (f"needs more than {cfg.MINOR_MIN_FIT_PER_DIM} fitting vectors per dimension "
                      f"({n} vectors, {dim} dimensions)")
            self.not_applicable_.update(minor=reason, spectrum=reason)
        self.division_ = None
        if self.precision != "f16":
            self.not_applicable_["division"] = "the vectors are not float16-exact"
        elif not self.use_division:
            self.not_applicable_["division"] = "switched off (--no-division)"
        else:
            try:
                from analysis.detectors.arithmetic import HalfPrecisionDivisionDetector
            except ImportError:
                self.not_applicable_["division"] = "analysis/detectors/arithmetic.py is not in this tree"
            else:
                self.division_ = HalfPrecisionDivisionDetector().fit(x)
        self.families_ = {family: names for family, names, _ in self._blocks(x[:1])}
        self.names_ = [name for names in self.families_.values() for name in names]
        return self

    def _blocks(self, x: np.ndarray) -> list[tuple[str, list[str], np.ndarray]]:
        view = self.precision if self.precision in ("f16", "f32") else None
        summary = steganalysis_features(x, view, LOW_BITS, self.reference_norm_)
        planes = bit_plane_fractions(x, self.precision)
        z = (x - self.mean_) / self.std_
        low = z[:, self.lowvar_]
        low_max = np.column_stack([np.max(low[:, :q] ** 2, axis=1) for q in cfg.LOWVAR_Q])
        blocks = [
            ("summary", [f"summary{i}" for i in range(summary.shape[1])], summary),
            ("bit_planes", [f"plane{i}" for i in range(planes.shape[1])], planes),
            ("grid", ["to_f16", "to_f32"], grid_distances(x)),
            ("lowvar", [f"lowvar_z{i}" for i in range(low.shape[1])] + [f"lowvar{q}" for q in cfg.LOWVAR_Q], np.hstack([low, low_max])),
            ("quadratic", ["diag", "pca"], np.column_stack([np.mean(z**2, axis=1), self.pca_.score(x)])),
        ]
        if self.minor_ is not None:
            w = self.minor_.z_scores(x)  # columns in order of increasing variance
            head = w[:, :MINOR_FEATURES]
            head_max = np.column_stack([np.max(w[:, :q] ** 2, axis=1) for q in cfg.MINOR_Q])
            bands = dyadic_bands(w.shape[1])
            blocks.append(("minor", [f"minor_z{i}" for i in range(head.shape[1])] + [f"minor{q}" for q in cfg.MINOR_Q],
                           np.hstack([head, head_max])))
            blocks.append(("spectrum", [f"band{lo}_{hi}" for lo, hi in bands],
                           np.column_stack([np.mean(w[:, lo:hi] ** 2, axis=1) for lo, hi in bands])))
        if self.division_ is not None:
            blocks.append(("division", ["division"], np.asarray(self.division_.score(x), dtype=np.float64)[:, None]))
        return blocks

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Feature matrix, one row per vector, columns as in ``names_``."""
        x = np.asarray(x, dtype=np.float64)
        # A zero vector or a value beyond the float range of the store gives an undefined feature. It becomes
        # NaN below (the boosted trees treat NaN as missing and refuse infinities), so the warnings say nothing new.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            parts = [np.hstack([block for _, _, block in self._blocks(x[start : start + self.block])])
                     for start in range(0, x.shape[0], self.block)]
        out = np.vstack(parts) if parts else np.zeros((0, len(self.names_)))
        return np.where(np.isfinite(out), out, np.nan)


# --- classifiers and per-split statistics -------------------------------------------


def make_classifier(kind: str, n_train: int, seed: int):
    """The classifier of that name for a training set of ``n_train`` vectors."""
    if kind == "structural_gbt":
        leaf = max(1, min(GBT_MIN_SAMPLES_LEAF, n_train // GBT_LEAF_DIVISOR))
        return HistGradientBoostingClassifier(**GBT_PARAMS, min_samples_leaf=leaf, random_state=seed)
    if kind == "linear_raw":
        return make_pipeline(StandardScaler(), LogisticRegression(**LOGISTIC_PARAMS))
    raise ValueError(f"unknown classifier: {kind}")


def make_cell(negative: np.ndarray, positive: np.ndarray, weights_negative: np.ndarray, weights_positive: np.ndarray,
              unit_negative: np.ndarray, unit_positive: np.ndarray, n_units: int, paired: bool = False) -> ek.Cell:
    """Held-out scores of one classifier in one split as a protocol cell.

    ``A+`` is taken over pairs of records from different units
    (``evalkit.auc_cross``; ``unit_*`` number the unit of every scored
    record): a modified record is never compared with its own clean
    version or with clean records of its own document. ``weights_*`` hold
    the bootstrap multiplicity of every scored record (whole documents are
    resampled). A classifier's score has a declared direction, so the
    folded statistic of the protocol is not used: both slots of the cell
    hold ``A+`` and ``evalkit.decide`` then reads "lower bound above the
    level" or "upper bound below one minus the level" (the scores are
    informative with the order inverted). ``paired`` says that
    ``positive[i]`` is the modified version of ``negative[i]`` and adds
    the terms of the sign-flip permutation test.
    """
    pairs = ek.unit_pairs(unit_negative, unit_positive, n_units)
    # how often every unit was drawn in every replicate, read off its records on either side
    counts = np.zeros((weights_negative.shape[0], n_units))
    counts[:, unit_negative] = weights_negative
    counts[:, unit_positive] = weights_positive
    a = ek.auc_cross(negative, positive, pairs)
    rep = ek.auc_cross_replicates(np.r_[negative, positive], np.concatenate([weights_negative, weights_positive], axis=1),
                                  negative.size, pairs, counts)
    perm = ek.paired_rank_contributions(negative, positive, unit_negative, n_units, pairs) if paired else np.zeros(0)
    return ek.Cell(a_plus=a, a_fold=a, rep_plus=rep, rep_fold=rep, perm_plus=perm, perm_fold=perm,
                   identical=bool(paired and np.array_equal(negative, positive)))


@dataclass
class SplitData:
    """What every condition of a split shares."""

    seed: int
    cal: np.ndarray
    test: np.ndarray
    extractor: StructuralFeatures
    cal_features: np.ndarray
    test_features: np.ndarray
    weights: np.ndarray  # bootstrap multiplicities of the test records, (replicates, records)
    test_unit: np.ndarray
    n_test_units: int


def evaluate(sp: SplitData, train_modified: np.ndarray, test_modified: dict[str, np.ndarray],
             extra: Callable[[np.ndarray], np.ndarray] | None = None,
             labels: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[dict[tuple[str, str], ek.Cell], dict]:
    """Train every classifier on the calibration fold and score the test fold.

    ``train_modified[i]`` is the modified version of calibration record
    ``i``; ``test_modified`` maps a key mode to the modified versions of the
    test records. ``extra`` adds scheme-specific columns to the structural
    features. With ``labels`` (boolean arrays over the calibration and the
    test records) only unmodified records with a false label count as
    negatives and only "modified" records with a true label as positives:
    the shuffled-label control passes the clean vectors on both sides.
    Returns the cells per (classifier, key mode) and the sizes.
    """
    if labels is None:
        train_neg = train_pos = np.arange(sp.cal.shape[0])
        test_neg = test_pos = np.arange(sp.test.shape[0])
    else:
        train_neg, train_pos = np.flatnonzero(~labels[0]), np.flatnonzero(labels[0])
        test_neg, test_pos = np.flatnonzero(~labels[1]), np.flatnonzero(labels[1])

    def structural(x: np.ndarray) -> np.ndarray:
        base = sp.cal_features if x is sp.cal else sp.test_features if x is sp.test else sp.extractor.transform(x)
        return base if extra is None else np.hstack([base, extra(x)])

    inputs = {
        "structural_gbt": lambda: (structural(sp.cal), structural(train_modified), structural(sp.test),
                                   {key: structural(x) for key, x in test_modified.items()}),
        "linear_raw": lambda: (sp.cal, train_modified, sp.test, test_modified),
    }
    cells: dict[tuple[str, str], ek.Cell] = {}
    not_converged = {}
    for kind in CLASSIFIERS:
        train_clean, train_mod, test_clean, test_mods = inputs[kind]()
        x = np.vstack([train_clean[train_neg], train_mod[train_pos]])
        y = np.r_[np.zeros(train_neg.size), np.ones(train_pos.size)]
        model = make_classifier(kind, x.shape[0], sp.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(x, y)
        if kind == "linear_raw":
            not_converged[kind] = bool(np.max(model[-1].n_iter_) >= LOGISTIC_PARAMS["max_iter"])
        negative = model.decision_function(test_clean[test_neg])
        for key, modified in test_mods.items():
            positive = model.decision_function(modified[test_pos])
            cells[(kind, key)] = make_cell(negative, positive, sp.weights[:, test_neg], sp.weights[:, test_pos],
                                           sp.test_unit[test_neg], sp.test_unit[test_pos], sp.n_test_units, paired=labels is None)
    sizes = {"train": [int(train_neg.size), int(train_pos.size)], "test": [int(test_neg.size), int(test_pos.size)],
             "not_converged": not_converged}
    return cells, sizes


def residue_batches(units: np.ndarray, seed: int) -> list[np.ndarray]:
    """Disjoint batches of ``RESIDUE_BATCH_SIZE`` test records, documents kept together where the size allows."""
    n = units.size
    size = min(RESIDUE_BATCH_SIZE, n)
    if size < 2:
        return []
    uniq, inverse = np.unique(units, return_inverse=True)
    rank = np.random.default_rng([seed, SEED_RESIDUE]).permutation(uniq.size)
    order = np.argsort(rank[inverse], kind="stable")
    return [order[i * size : (i + 1) * size] for i in range(min(n // size, RESIDUE_MAX_BATCHES))]


def residue_test(clean: np.ndarray, modified: np.ndarray, spacing: float, batches: list[np.ndarray], seed: int,
                 n_bootstrap: int) -> tuple[ek.Cell, np.ndarray, np.ndarray]:
    """The batch-level lattice statistic on clean and on modified versions of the same batches.

    The statistic is near 0.25 without a lattice shared by the batch and
    near 0 with one, so the cell holds its negative: ``A+`` is then the
    probability that a modified batch reads lower than a clean one. Batches
    are the resampling unit.
    """
    stat = [np.array([lattice_residue_statistic(x[b], spacing, pairs=RESIDUE_PAIRS, seed=seed, relative_to_norm=True) for b in batches])
            for x in (clean, modified)]
    count = len(batches)
    weights = ek.unit_weights(np.arange(count), count, n_bootstrap, np.random.default_rng([seed, SEED_RESIDUE, 1]))
    return make_cell(-stat[0], -stat[1], weights, weights, np.arange(count), np.arange(count), count, paired=True), stat[0], stat[1]


# --- one split -------------------------------------------------------------------------


def limit_records(groups: np.ndarray, max_records: int | None, seed: int = SEED_RECORDS) -> np.ndarray:
    """Indices of the records kept under ``--max-records``: whole documents in a seeded random order.

    Documents are added while the total stays within the bound; a document
    that does not fit is passed over. At least three documents are kept
    (the protocol needs three folds), even beyond the bound.
    """
    groups = np.asarray(groups)
    if max_records is None or groups.size <= max_records:
        return np.arange(groups.size)
    uniq, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    keep = np.zeros(uniq.size, dtype=bool)
    total = 0
    for g in np.random.default_rng(seed).permutation(uniq.size):
        if total + counts[g] <= max_records or keep.sum() < 3:
            keep[g] = True
            total += int(counts[g])
    return np.flatnonzero(keep[inverse])


def _no_units(seed: int, n_fit: int, dim: int) -> tuple[list, dict[str, str]]:
    """``evalkit.fit_split`` is used for its split and resampling plan only."""
    return [], {}


def _encode(channel, covers: np.ndarray, key: str, record_ids: np.ndarray, store: str, rng: np.random.Generator):
    """A distinct random payload per vector, encoded and rounded to the storage precision."""
    payload = ch.random_payload(rng, covers.shape[0], channel.capacity_bits(covers.shape[1]))
    return ch.to_precision(ch.encode_batch(channel, covers, payload, key, record_ids=record_ids), store), payload


def _stats(clean: np.ndarray, modified: np.ndarray, precision: str) -> dict:
    return {"delta_mean": float(ch.relative_displacement(clean, modified).mean()),
            "on_native_grid": float(ch.on_grid(modified, precision).mean()) if precision != "f64" else 1.0}


def run_split(seed: int) -> dict:
    """Everything for one split: reference statistics, every condition, per-cell statistics."""
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(_STATE["threads"])
    except ImportError:  # pragma: no cover - threadpoolctl comes with scikit-learn
        pass
    emb, units, record_ids, args = _STATE["emb"], _STATE["units"], _STATE["record_ids"], _STATE["args"]
    precision, storage, n_bootstrap = _STATE["precision"], _STATE["storage"], _STATE["n_bootstrap"]
    dim = emb.shape[1]
    t0 = time.perf_counter()
    plan = ek.fit_split(emb, units, seed, _no_units, split_mode=args.split_mode, n_bootstrap=n_bootstrap, pooled_sizes=())
    split = plan.split
    fit, cal, test = emb[split.fit], emb[split.cal], emb[split.test]
    if min(cal.shape[0], test.shape[0]) < 2:
        raise ValueError(f"split {seed}: {cal.shape[0]} calibration and {test.shape[0]} test vectors; both classes need two or more")
    cal_ids, test_ids = record_ids[split.cal], record_ids[split.test]
    extractor = StructuralFeatures(precision, use_division=not args.no_division).fit(fit)
    sp = SplitData(seed=seed, cal=cal, test=test, extractor=extractor, cal_features=extractor.transform(cal),
                   test_features=extractor.transform(test), weights=plan.test_weights, test_unit=plan.test_unit,
                   n_test_units=plan.n_test_units)
    batches = residue_batches(plan.test_unit, seed)
    conditions: list[dict] = []
    cells: dict[str, dict] = {}
    residue: dict[str, dict] = {}

    def record(name: str, info: dict, train_modified: np.ndarray, test_modified: dict[str, np.ndarray], stats: dict,
               extra: Callable | None = None, labels: tuple | None = None) -> None:
        cells[name], sizes = evaluate(sp, train_modified, test_modified, extra, labels)
        conditions.append({"name": name, "info": info, "stats": {**stats, **sizes}})

    def record_residue(name: str, delta_rel: float, levels: int, modified: np.ndarray) -> None:
        if not batches:
            return
        spacing = ch.QIMChannel(delta_rel=delta_rel, levels=levels).symbol_spacing(1.0, dim)
        cell, clean_stat, modified_stat = residue_test(test, modified, spacing, batches, seed, n_bootstrap)
        residue[name] = {"cell": cell, "clean": clean_stat, "modified": modified_stat, "spacing": spacing}

    # negative control: the same pipeline on clean vectors with labels assigned at random
    rng = np.random.default_rng([seed, SEED_NULL])
    labels = tuple(rng.permutation(part.shape[0]) < part.shape[0] // 2 for part in (cal, test))
    record(NULL_NAME, {"family": "null", "role": "negative_control"}, cal, {NO_KEY: test}, _stats(test, test, precision), labels=labels)

    # positive controls: payload-free perturbations, one draw for the calibration and the test records
    for kind_index, kind in enumerate(CONTROL_PERTURBATIONS):
        rng = np.random.default_rng([seed, SEED_CONTROL, kind_index])
        moved = ch.to_precision(ch.perturb(np.vstack([cal, test]), kind, CONTROL_DELTA, rng), storage)
        record(f"control: {kind} delta={CONTROL_DELTA:g}", {"family": "perturbation", "role": "positive_control", "kind": kind},
               moved[: cal.shape[0]], {NO_KEY: moved[cal.shape[0] :]}, _stats(test, moved[cal.shape[0] :], precision))

    # The sender estimates the model's structure from its own covers (the test vectors), exactly as in
    # eval_detection; the analyst from the clean vectors it holds (the fit and calibration documents).
    held = np.vstack([fit, cal])
    skips = {"sender": ch.low_variance_coordinates(test, cfg.SKIP_COORDS), "analyst": ch.low_variance_coordinates(held, cfg.SKIP_COORDS)}
    protects: dict[str, np.ndarray | None] = {"sender": None, "analyst": None}
    room = len(skips["sender"]) + cfg.PROTECT_DIRECTIONS <= dim - 2  # a channel needs directions left to work in
    if cfg.PROTECT_DIRECTIONS > 0 and not args.no_protect and min(test.shape[0], held.shape[0]) > dim and room:
        for who, covers in (("sender", test), ("analyst", held)):
            protects[who] = np.vstack([ch.axis_directions(dim, skips[who]), ch.minor_directions(covers, cfg.PROTECT_DIRECTIONS)])
    points = {who: detection.channel_points(dim, precision, skips[who], protects[who]) for who in ("sender", "analyst")}
    coordinates = lattice_coordinates(dim)

    def run_channel(index: int, name: str, info: dict, sender, analyst, store: str, role: str) -> None:
        stego, payload = _encode(sender, test, cfg.KEY, test_ids, store, np.random.default_rng([seed, cfg.SEED_ADDED, index]))
        decoded = ch.decode_batch(sender, stego, cfg.KEY, record_ids=test_ids, covers=None if sender.blind else test)
        same, _ = _encode(sender, test, ANALYST_KEY, test_ids, store, np.random.default_rng([seed, SEED_SAME_KEY, index]))
        train, _ = _encode(analyst, cal, ANALYST_KEY, cal_ids, store, np.random.default_rng([seed, SEED_TRAIN, index]))
        # the plain QIM encoders quantise stored coordinates; a `protect` encoder works in a frame the analyst does not hold
        lattice = isinstance(sender, ch.QIMChannel)
        extra = partial(lattice_residues, spacing=sender.symbol_spacing(1.0, dim), coordinates=coordinates) if lattice else None
        stats = {**_stats(test, stego, precision), "bits_tested": int(payload.size),
                 "bit_errors": int(np.sum(np.asarray(payload, dtype=np.uint8) != np.asarray(decoded, dtype=np.uint8)))}
        record(name, {**info, "role": role, "payload_bytes": sender.capacity_bits(dim) // 8, "blind": bool(sender.blind),
                      "storage": store, "lattice_features": lattice},
               train, {"different": stego, "same": same}, stats, extra)
        if info["family"] == "qim":
            record_residue(name, info["delta_rel"], info["levels"], stego)

    # positive control: QIM with one dither for all records (the encoder that leaves the near-constant coordinates alone)
    delta_rel, levels = cfg.QIM_POINTS[CONTROL_SHARED_DITHER_POINT]
    shared = {who: ch.QIMChannel(delta_rel=delta_rel, levels=levels, precision=precision, exclude=skips[who], shared_dither=True)
              for who in ("sender", "analyst")}
    run_channel(len(points["sender"]), f"control: qim delta={delta_rel:g} M={levels} store={precision} shared dither",
                {"family": "qim", "delta_rel": delta_rel, "levels": levels, "encoder": "skip", "skipped": len(skips["sender"])},
                shared["sender"], shared["analyst"], precision, "positive_control")
    for index, (sent, made) in enumerate(zip(points["sender"], points["analyst"], strict=True)):
        name, info, sender, store = sent
        if name != made[0]:  # pragma: no cover - both lists come from the same configuration
            raise RuntimeError(f"operating points differ: {name!r} / {made[0]!r}")
        run_channel(index, name, info, sender, made[2], store, "channel")
    return {
        "seed": seed,
        "sizes": {"fit": int(split.fit.size), "cal": int(split.cal.size), "test": int(split.test.size),
                  "fit_units": int(np.unique(units[split.fit]).size) if args.split_mode == "document" else int(split.fit.size),
                  "cal_units": int(np.unique(plan.cal_unit).size), "test_units": plan.n_test_units,
                  "residue_batches": len(batches)},
        "features": {"families": {family: len(names) for family, names in extractor.families_.items()},
                     "not_applicable": extractor.not_applicable_},
        "test_unit_ids": plan.test_unit_ids,
        "conditions": conditions,
        "cells": cells,
        "residue": residue,
        "protect": protects["sender"] is not None,
        "seconds": time.perf_counter() - t0,
    }


# --- aggregation -------------------------------------------------------------------------


def aggregate(per_split: list[dict], n_units: int, residue_units: int, seed: int = 0) -> dict:
    """Rows per (condition, classifier, key mode), key separation, and the lattice statistic, over all splits."""
    order: list[str] = []
    info: dict[str, dict] = {}
    for s in per_split:
        for c in s["conditions"]:
            if c["name"] not in info:
                order.append(c["name"])
                info[c["name"]] = dict(c["info"])
    flips = np.random.default_rng([seed, cfg.SEED_PERMUTATION]).choice(np.array([-1.0, 1.0], dtype=np.float32),
                                                                        size=(cfg.N_PERMUTATIONS, n_units))
    conditions: dict[str, dict] = {}
    table: list[dict] = []
    separation: list[dict] = []
    for cond in order:
        present = [s for s in per_split if cond in s["cells"]]
        per = [next(c["stats"] for c in s["conditions"] if c["name"] == cond) for s in present]
        test_units = float(np.mean([s["sizes"]["test_units"] for s in present]))
        entry = {**info[cond], "n_splits": len(present),
                 **{k: float(np.mean([p[k] for p in per])) for k in ("delta_mean", "on_native_grid")},
                 "n_train": [round(float(np.mean([p["train"][i] for p in per]))) for i in (0, 1)],
                 "n_test": [round(float(np.mean([p["test"][i] for p in per]))) for i in (0, 1)],
                 "train_units": round(float(np.mean([s["sizes"]["cal_units"] for s in present]))),
                 "test_units": round(test_units)}
        if "bits_tested" in per[0]:
            entry["bits_tested"] = int(sum(p["bits_tested"] for p in per))
            entry["bit_errors"] = int(sum(p["bit_errors"] for p in per))
        conditions[cond] = entry
        for kind in CLASSIFIERS:
            keys = [key for (k, key) in present[0]["cells"][cond] if k == kind]
            for key in keys:
                cells = [s["cells"][cond][(kind, key)] for s in present]
                row = {"condition": cond, "classifier": kind, "key": key,
                       **ek.summarise_cells(cells, n_units, test_units, family=len(CLASSIFIERS)), "p_plus": None,
                       "not_converged": int(sum(bool(p["not_converged"].get(kind)) for p in per))}
                if cells[0].perm_plus.size:
                    total = np.zeros(n_units)
                    for s, cell in zip(present, cells, strict=True):
                        total[s["test_unit_ids"]] += cell.perm_plus / len(present)
                    row["p_plus"] = ek.permutation_p_value(total, flips)
                table.append(row)
            if set(keys) == set(KEY_MODES):
                same = np.array([s["cells"][cond][(kind, "same")].a_plus for s in present])
                diff = np.array([s["cells"][cond][(kind, "different")].a_plus for s in present])
                item = {"condition": cond, "classifier": kind, "difference": float(np.mean(same - diff)),
                        "difference_splits": [float((same - diff).min()), float((same - diff).max())], "interval": None,
                        "key_dependent": None}
                if n_units >= cfg.MIN_UNITS_FOR_INTERVAL:
                    # both key modes are scored by one classifier on the same resampled documents
                    reps = np.concatenate([s["cells"][cond][(kind, "same")].rep_plus - s["cells"][cond][(kind, "different")].rep_plus
                                           for s in present])
                    lo, hi = ek.interval(reps)
                    item.update(interval=[lo, hi], key_dependent=bool(lo > 0.0 or hi < 0.0))
                separation.append(item)
    residue: list[dict] = []
    for cond in order:
        present = [s for s in per_split if cond in s["residue"]]
        if not present:
            continue
        clean = np.concatenate([s["residue"][cond]["clean"] for s in present])
        modified = np.concatenate([s["residue"][cond]["modified"] for s in present])
        count = float(np.mean([s["sizes"]["residue_batches"] for s in present]))
        residue.append({"condition": cond, "spacing": float(present[0]["residue"][cond]["spacing"]),
                        "batches_per_split": round(count),
                        "clean": [float(clean.mean()), float(clean.min()), float(clean.max())],
                        "modified": [float(modified.mean()), float(modified.min()), float(modified.max())],
                        **ek.summarise_cells([s["residue"][cond]["cell"] for s in present], residue_units, count)})
    return {"conditions": conditions, "table": table, "key_separation": separation, "residue": residue}


def detected(row: dict) -> bool | None:
    """The protocol's rule for one row; ``None`` where the corpus does not support a decision."""
    if row["interval"] is None:
        return None
    return bool(row.get("decision_family", row["decision"][f"{cfg.DETECTION_LEVEL:g}"])["detected"])


def _how(row: dict) -> str | None:
    return row.get("decision_family", row["decision"][f"{cfg.DETECTION_LEVEL:g}"])["how"]


def _sample(entry: dict) -> str:
    """The n of a condition, in words."""
    return (f"n = {entry['n_test'][0]}+{entry['n_test'][1]} clean+modified test vectors of {entry['test_units']} units per split, "
            f"{entry['n_splits']} splits, trained on {entry['n_train'][0]}+{entry['n_train'][1]} vectors of {entry['train_units']} units")


def _bound(row: dict, void: bool = False) -> str:
    """One classifier's result with the bound a verdict rests on."""
    lo, hi = row["interval"]["a_plus"]
    if detected(row):
        if _how(row) == "minus":
            return f"{row['classifier']} with the order inverted (A+ {row['a_plus']:.2f}, upper bound {hi:.2f})"
        return f"{row['classifier']} (A+ {row['a_plus']:.2f}, lower bound {lo:.2f})"
    note = "; void: it failed the positive control of this noise shape" if void else ""
    return f"{row['classifier']} (A+ {row['a_plus']:.2f}, upper bound {hi:.2f}{note})"


def verdict(rows: list[dict], entry: dict, void: list[str]) -> dict:
    """What the decision rules say about one channel: the different-key rows of all classifiers.

    ``void`` names the classifiers that did not detect the positive control
    with the noise shape of this channel. Their "not detected" says nothing
    about the channel: it is marked, and it does not count towards "at
    chance". The bounds quoted are the ends of the 95% interval.
    """
    if rows[0]["interval"] is None:
        return {"text": "no decision: too few units for an interval", "detected_by": [], "at_chance": None}
    level = f"{cfg.DETECTION_LEVEL:g}"
    hits = [r for r in rows if detected(r)]
    misses = [r for r in rows if not detected(r)]
    valid = [r for r in misses if r["classifier"] not in void]
    parts = []
    if hits:
        parts.append("detected by " + ", ".join(_bound(r) for r in hits))
    if misses:
        parts.append(f"not detected at level {level} by " + ", ".join(_bound(r, r["classifier"] in void) for r in misses))
    text = "; ".join(parts) + f" at {_sample(entry)}"
    at_chance = bool(not hits and valid and all(r["decision"][level]["at_chance"] for r in valid))
    if not hits:
        if not valid:
            text += "; no classifier that passed its positive control tested this channel"
        elif at_chance:
            text += f"; at chance within {cfg.EQUIVALENCE_MARGIN:g} for " + ", ".join(r["classifier"] for r in valid)
        else:
            text += f"; not shown to be at chance within {cfg.EQUIVALENCE_MARGIN:g}"
    return {"text": text, "detected_by": [r["classifier"] for r in hits], "at_chance": at_chance}


def control_outcomes(agg: dict) -> dict:
    """Did each control come out as it must? ``None`` where the corpus does not support a decision.

    A positive control that is not detected, and a negative control that is
    not at 0.5 within its interval, are failures of the test, not findings
    about a channel. Every classifier is required to detect every
    payload-free control. For the shared-dither control the required test
    is the batch-level lattice statistic: a single vector shows a shared
    dither only to a classifier that has learned that key's lattice, so the
    classifier rows of that control are shown for key separation and are
    not required. ``failed`` lists, per classifier, the payload-free
    controls it missed; ``void_families`` the channel families whose noise
    shape a classifier missed.
    """
    rows: dict[str, list[dict]] = {}
    for r in agg["table"]:
        rows.setdefault(r["condition"], []).append(r)
    residue = {r["condition"]: r for r in agg["residue"]}
    out: dict = {"negative": {}, "positive": {}, "failed": {kind: [] for kind in CLASSIFIERS}, "void_families": {}}
    for cond, entry in agg["conditions"].items():
        if entry["role"] == "negative_control":
            for r in rows[cond]:
                if r["interval"] is None:
                    out["negative"][r["classifier"]] = None
                else:
                    lo, hi = r["interval"]["a_plus"]
                    out["negative"][r["classifier"]] = bool(lo <= 0.5 <= hi and not detected(r))
        elif entry["role"] == "positive_control":
            payload_free = entry["family"] == "perturbation"
            tests = [{"test": r["classifier"] if r["key"] == NO_KEY else f"{r['classifier']}, {r['key']} key",
                      "classifier": r["classifier"], "key": r["key"], "required": payload_free, "detected": detected(r)}
                     for r in rows[cond]]
            if cond in residue:
                tests.append({"test": "batch lattice statistic", "classifier": None, "key": None, "required": True,
                              "detected": detected(residue[cond])})
            required = [t["detected"] for t in tests if t["required"]]
            decided = [flag for flag in required if flag is not None]
            out["positive"][cond] = {"tests": tests, "detected": (any(decided) if decided else None),
                                     "missed_by": [t["test"] for t in tests if t["required"] and t["detected"] is False]}
            if payload_free:
                for t in tests:
                    if t["detected"] is False:
                        out["failed"][t["classifier"]].append(cond)
                        for family, kind in cfg.MATCHING_CLASS.items():
                            if kind == entry["kind"]:
                                out["void_families"].setdefault(family, []).append(t["classifier"])
    return out


# --- report ----------------------------------------------------------------------------------


def _cell(row: dict | None) -> str:
    if row is None:
        return "n/a"
    if row["identical"]:
        return "="
    # the detection driver's cell: more decimals when the bounds would print like the estimate
    return detection._cell(row, "a_plus")


def _n(entry: dict) -> str:
    return (f"{entry['n_train'][0]}+{entry['n_train'][1]} ({entry['train_units']}) / {entry['n_test'][0]}+{entry['n_test'][1]} "
            f"({entry['test_units']}) × {entry['n_splits']}")


def _outcome(flag: bool | None, good: str, bad: str) -> str:
    return "no decision" if flag is None else good if flag else bad


def write_report(out_dir: Path, summary: dict) -> None:
    table = {(r["condition"], r["classifier"], r["key"]): r for r in summary["table"]}
    cond = summary["conditions"]
    sizes = summary["sizes"]
    controls = summary["controls"]
    with_intervals = summary["n_units"] >= cfg.MIN_UNITS_FOR_INTERVAL
    primary = f"{cfg.DETECTION_LEVEL:g}"
    families = summary["features"]["families"]

    md = [f"# Scheme-aware steganalysis: `{summary['label']}`\n"]
    md.append("Question: can an analyst who knows the embedding algorithm of a channel but not its key, and who holds labelled "
              "examples, tell clean vectors from modified ones on documents not seen in training?\n")
    md.append(f"- Embeddings: `{summary['embeddings']}` ({summary['n_vectors']} of {summary['n_vectors_total']} x {summary['dim']}"
              + (f", whole documents drawn at random under --max-records {summary['max_records']}" if summary["max_records"] else "")
              + f"), normalisation: {summary['normalize']}"
              + (f", stored as {summary['store_precision']}" if summary["store_precision"] else "")
              + f". Native precision of the clean vectors: {summary['native_precision']}.")
    md.append("- Every modified vector is rounded to the storage type of its row before any feature is computed; payload-free "
              "controls are stored as " + (summary["storage"] or "float64 (the vectors need it)") + ".")
    md.append(f"- Resampling unit: {summary['unit']} ({summary['n_units']} in the corpus). Split mode: **{summary['split_mode']}**"
              + (" (chunks of one document on both sides: this estimates detection on new chunks of documents the classifier has "
                 "seen, as in the original paper, not on new documents)" if summary["split_mode"] == "chunk" else ""))
    md.append(f"- Protocol v{cfg.PROTOCOL_VERSION}: {summary['n_splits']} splits (seeds 0 to {summary['n_splits'] - 1}), fit / calibration "
              f"/ test = {' / '.join(f'{f:.0%}' for f in cfg.SPLIT_FRACTIONS)} of the records by whole units; per split about "
              f"{sizes['fit']} fit vectors ({sizes['fit_units']} units), {sizes['cal']} calibration vectors ({sizes['cal_units']} units) "
              f"and {sizes['test']} test vectors ({sizes['test_units']} units); {summary['n_bootstrap']} bootstrap replicates per split. "
              f"Configuration commit `{summary['git']['commit']}`"
              + (" (working tree had uncommitted changes)" if summary["git"]["dirty"] else "") + ".")
    md.append("- Roles: the reference statistics of the structural features come from the clean fit vectors. The classifiers are "
              "trained on the calibration vectors and on modified versions of them that the analyst makes with the channel's "
              f"algorithm and its own key (`{ANALYST_KEY}`). They are tested on the clean test vectors against modified versions "
              f"made with the sender's key (`{cfg.KEY}`): the **different key** rows, which answer the question. The **same key** "
              "rows score test vectors modified with the analyst's key and are shown only for comparison.")
    md.append(f"- `structural_gbt`: gradient boosting on {sum(families.values())} structural features ("
              + ", ".join(f"{family} {count}" for family, count in families.items())
              + "); QIM rows that say so add the position of " + str(LATTICE_COORDS) + " coordinates inside the public lattice cell. "
              "`linear_raw`: logistic regression on the standardised raw coordinates; it separates classes by a shift of the "
              "mean only and cannot see a zero-mean change, however large.")
    for name, reason in summary["features"]["not_applicable"].items():
        md.append(f"- Feature family `{name}` is not applicable: {reason}.")
    md.append("- `A+`: probability that the classifier scores a modified test vector above a clean test vector of another unit "
              "(pairs inside one document, and a vector against its own clean version, are left out; 0.50 is chance). Statistics "
              "are those of the protocol (`evalkit.summarise_cells`, which calls `evalkit.interval` and `evalkit.decide`); the "
              "folded statistic is not used, because a classifier's score has a direction.")
    if with_intervals:
        md.append("- Cells: mean over splits [conservative 95% interval: the central 95% of the single-split bootstrap replicates "
                  "of the test folds, pooled over splits; not a standard error]. `†`: exactly 0 or 1 in every split and every "
                  f"replicate (no pair among the about {sizes['test_units']} test units of a split is ordered the other way), so "
                  "no interval is printed. `=`: identical scores for both versions.")
        md.append(f"- Decisions: *detected* when the lower bound of A+ is above {primary} (or its upper bound below "
                  f"{1 - cfg.DETECTION_LEVEL:g}: informative with the order inverted), each bound one-sided at "
                  f"{cfg.ALPHA:g} / (3 x {len(CLASSIFIERS)} classifiers); *at chance* when the 95% interval lies within "
                  f"{cfg.EQUIVALENCE_MARGIN:g} of 0.5. \"Not detected\" therefore means \"not shown to exceed {primary}\", not "
                  "\"no difference\". In verdicts, \"lower bound\" and \"upper bound\" are the ends of the 95% interval. A "
                  "verdict speaks for these classifiers at these sample sizes only.")
    else:
        md.append(f"- **No intervals and no decisions**: {summary['n_units']} units do not support an interval for the new-unit "
                  "estimand. Cells: mean over splits (smallest–largest split). Nothing below is a finding about detectability; "
                  "run with `--split-mode chunk` for the original paper's same-documents setting, which is labelled as such.")
    md.append("- Column `n`: training vectors clean+modified (units) / test vectors clean+modified (units) × splits, per split.")
    if summary["overrides"]:
        md.append(f"- **Deviations from the frozen configuration**: {summary['overrides']}.")

    md.append("\n## 1. Controls\n")
    md.append("The same pipeline on conditions whose outcome is known. If a control does not come out as it must, the test has "
              "failed, and that is not a finding about any channel.\n")
    md.append("### Negative control: clean against clean, labels assigned at random\n")
    md += ["| classifier | n | A+ | permitted outcome | outcome |", "|---|---|---:|---|---|"]
    for kind in CLASSIFIERS:
        row = table[(NULL_NAME, kind, NO_KEY)]
        md.append(f"| {kind} | {_n(cond[NULL_NAME])} | {_cell(row)} | 0.5 inside the interval, not detected | "
                  + _outcome(controls["negative"][kind], "as required", "**FAILED: the pipeline separates identical populations**") + " |")
    md.append("\n### Positive controls\n")
    md.append(f"Payload-free perturbations at a relative displacement of {CONTROL_DELTA:g}, one for a shift of the mean "
              "(`shared_offset`) and one with the noise shape of each channel family ("
              + ", ".join(f"`{kind}` for {family}" for family, kind in cfg.MATCHING_CLASS.items())
              + "); and QIM with one dither shared by all records. Each must be detected.\n")
    md += ["| control | test | required | n | A+ | outcome |", "|---|---|:---:|---|---:|---|"]
    residue = {r["condition"]: r for r in summary["residue"]}
    for name, item in controls["positive"].items():
        for test in item["tests"]:
            if test["classifier"] is None:
                row = residue[name]
                n = f"{row['batches_per_split']} batch(es) of {RESIDUE_BATCH_SIZE} × {row['n_splits']}"
            else:
                row, n = table[(name, test["classifier"], test["key"])], _n(cond[name])
            outcome = _outcome(test["detected"], "detected", "**NOT DETECTED: the test failed**" if test["required"] else "not detected")
            md.append(f"| {name} | {test['test']} | {'yes' if test['required'] else 'no'} | {n} | {_cell(row)} | {outcome} |")
    md.append("")
    md.append("- The classifier rows of the shared-dither control are not required: one vector shows a shared dither only to a "
              "classifier that has learned that key's lattice (the lattice position of a coordinate is one constant per key). "
              "They show what key separation looks like when a classifier learns a key; the test that needs no key is the "
              "batch-level statistic.")
    if not with_intervals:
        md.append("- **No decision on any control**: too few units for an interval. Without decided positive controls this run "
                  "does not show that the pipeline can detect anything.")
    for name, item in controls["positive"].items():
        if item["detected"] is False:
            md.append(f"- **FAILED: `{name}` was not detected by any required test.** This is a failure of the test, not a property "
                      "of a channel.")
    for kind, failed in controls["failed"].items():
        if failed:
            md.append(f"- **`{kind}` FAILED {len(failed)} of {len(CONTROL_PERTURBATIONS)} payload-free positive controls** ("
                      + "; ".join(failed) + "). This is a failure of that test, not a property of a channel: where `" + kind
                      + "` reports \"not detected\" for a channel of the same noise shape, the result is void.")
    if with_intervals and not any(controls["failed"].values()):
        md.append("- Every classifier detected every payload-free positive control.")

    channels = [(name, c) for name, c in cond.items() if c["role"] == "channel"]
    md.append("\n## 2. Channels, different key\n")
    md.append("Distinct random payload per vector, per-record ids. Bit errors are those of the sender's vectors after rounding to "
              "the storage type, over all test vectors of all splits. \"On grid\": fraction of modified vectors whose values are "
              "all on the clean vectors' value grid.\n")
    md += ["| channel | blind | payload B/vector | bit errors / bits | delta | on grid | n | " + " | ".join(f"A+ {k}" for k in CLASSIFIERS)
           + " | verdict |", "|---|:---:|---:|---:|---:|---:|---|" + "---:|" * len(CLASSIFIERS) + "---|"]
    for name, c in channels:
        if c["bit_errors"] == 0:
            ber = f"0 / {c['bits_tested']:.2e} (BER < {ek.zero_event_bound(c['bits_tested']):.1e})"
        else:
            ber = f"{c['bit_errors']} / {c['bits_tested']:.2e} (BER {c['bit_errors'] / c['bits_tested']:.1e})"
        md.append(f"| {name} | {'yes' if c['blind'] else 'no'} | {c['payload_bytes']} | {ber} | {c['delta_mean']:.2g} | "
                  f"{c['on_native_grid']:.2f} | {_n(c)} | " + " | ".join(_cell(table.get((name, k, "different"))) for k in CLASSIFIERS)
                  + f" | {summary['verdicts'][name]['text']} |")

    md.append("\n## 3. Key separation\n")
    md.append("The same classifier, trained with the analyst's key, on test vectors modified with the sender's key (different) and "
              "with the analyst's key (same). The difference has its own interval from the same bootstrap replicates. A "
              "difference above zero means the classifier learned something that holds for one key only; where the two columns "
              "agree, what it learned belongs to the scheme.\n")
    md += ["| condition | classifier | n | A+ different key | A+ same key | same − different | reading |",
           "|---|---|---|---:|---:|---:|---|"]
    for item in summary["key_separation"]:
        name, kind = item["condition"], item["classifier"]
        if item["interval"] is None:
            diff = f"{item['difference']:+.2f} ({item['difference_splits'][0]:+.2f}–{item['difference_splits'][1]:+.2f})"
            reading = "no decision"
        else:
            diff = f"{item['difference']:+.2f} [{item['interval'][0]:+.2f}, {item['interval'][1]:+.2f}]"
            reading = ("no difference resolved" if not item["key_dependent"] else
                       "key-dependent: higher with the training key" if item["difference"] > 0 else
                       "key-dependent: lower with the training key")
        md.append(f"| {name} | {kind} | {_n(cond[name])} | {_cell(table[(name, kind, 'different')])} | "
                  f"{_cell(table[(name, kind, 'same')])} | {diff} | {reading} |")

    md.append("\n## 4. Batch-level lattice statistic (QIM)\n")
    if summary["residue"]:
        md.append(f"`lattice_residue_statistic` at the public sub-lattice spacing (relative to the norm), on disjoint batches of "
                  f"{RESIDUE_BATCH_SIZE} test vectors and on the sender's modified versions of the same batches ({RESIDUE_PAIRS} "
                  "random pairs per batch): about 0.25 without a lattice shared by the batch, near 0 with one. `A+` here is the "
                  "probability that a modified batch reads lower than a clean one, with batches as the resampling unit"
                  + (f" and the same decision rule (one test: bounds one-sided at {cfg.ALPHA:g} / 3)"
                     if summary["residue_units"] >= cfg.MIN_UNITS_FOR_INTERVAL else
                     f" ({summary['residue_units']} disjoint batches in the corpus: no interval and no decision)")
                  + ". The lattice of a `protect` encoder lies in a rotated frame that the analyst does not hold, so the "
                  "statistic on stored coordinates is not expected to see it even if it were shared.\n")
        md += ["| condition | spacing | batches × splits | clean: mean (min–max) | modified: mean (min–max) | A+ (batches) | verdict |",
               "|---|---:|---|---:|---:|---:|---|"]
        for r in summary["residue"]:
            flag = detected(r)
            text = _outcome(flag, "shared lattice detected", "no shared lattice detected"
                            + ("" if r["interval"] is None else f" (upper bound {r['interval']['a_plus'][1]:.2f})"))
            md.append(f"| {r['condition']} | {r['spacing']:.3g} | {r['batches_per_split']} × {r['n_splits']} | "
                      f"{r['clean'][0]:.3f} ({r['clean'][1]:.3f}–{r['clean'][2]:.3f}) | "
                      f"{r['modified'][0]:.3f} ({r['modified'][1]:.3f}–{r['modified'][2]:.3f}) | {_cell(r)} | {text} |")
    else:
        md.append("Not run: a test fold holds fewer than two vectors.")

    md.append("\n## 5. What this run does not cover\n")
    md.append("- One training key and one modified version per labelled vector; no learning curve over the number of labelled "
              "examples; no channel-specific feature beyond the lattice position for QIM.")
    md.append("- The classifiers see one vector at a time. Pooled detection over a batch of modified vectors is given only for the "
              "lattice statistic here and for the unsupervised detectors in `eval_detection.py`.")
    md.append(f"- Paired sign-flip permutation p-values ({cfg.N_PERMUTATIONS} permutations, units as blocks) are in `summary.json` "
              "(`p_plus`) for every paired row.")
    not_converged = sorted({r["condition"] for r in summary["table"] if r["not_converged"]})
    if not_converged:
        md.append(f"- The logistic regression stopped at its iteration limit ({LOGISTIC_PARAMS['max_iter']}) in at least one split "
                  f"of {len(not_converged)} condition(s): " + "; ".join(not_converged) + ".")
    md.append(f"\nRun time: {summary['seconds']:.0f} s wall clock with {summary['jobs']} worker(s); "
              f"{summary['split_seconds_mean']:.0f} s per split on one core (mean).")
    (out_dir / "report.md").write_text("\n".join(md) + "\n")


def json_safe(value: object) -> object:
    """Infinite and undefined numbers as strings / null, so that the file is strict JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


# --- main ------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> int:
    emb = np.load(args.embeddings).astype(np.float64)
    if args.normalize == "l2":
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        if args.store_precision:
            emb = ch.to_precision(emb, args.store_precision)
    precision = ch.native_precision(emb)
    groups, unit = detection.load_groups(args, emb)
    n_total = emb.shape[0]
    # record ids stay those of the full matrix, so a record gets the same dither or keystream whatever the bound
    record_ids = limit_records(groups, args.max_records)
    emb, groups = emb[record_ids], np.asarray(groups)[record_ids]
    n, dim = emb.shape
    n_units = int(np.unique(groups).size) if args.split_mode == "document" else n
    if args.split_mode == "chunk":
        unit = "chunk"
    scale = cfg.SCALES[args.scale]
    n_splits = args.splits or scale["n_splits"]
    n_bootstrap = args.bootstrap or scale["n_bootstrap"]
    overrides = ", ".join(f"{k} = {v}" for k, v in (("splits", args.splits), ("bootstrap replicates", args.bootstrap)) if v)
    log.info("%s: %d of %d x %d, %d units (%s), native precision %s, %d splits x %d replicates", args.label, n, n_total, dim, n_units,
             unit, precision, n_splits, n_bootstrap)

    jobs = max(1, min(args.jobs, n_splits))
    # what the store holds: float32 unless the vectors need more (then they are kept as they are)
    storage = None if precision == "f64" else (args.store_precision or cfg.STORE_PRECISION)
    _STATE.update(emb=emb, units=groups, record_ids=record_ids, args=args, precision=precision, storage=storage,
                  n_bootstrap=n_bootstrap, threads=1 if jobs > 1 else None)
    t0 = time.perf_counter()
    if jobs == 1:
        per_split = []
        for seed in range(n_splits):
            per_split.append(run_split(seed))
            log.info("split %d: %.0f s", seed, per_split[-1]["seconds"])
    else:
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            per_split = []
            for result in pool.imap(run_split, range(n_splits)):
                per_split.append(result)
                log.info("split %d: %.0f s", result["seed"], result["seconds"])
    seconds = time.perf_counter() - t0

    residue_units = n // RESIDUE_BATCH_SIZE
    agg = aggregate(per_split, n_units, residue_units)
    controls = control_outcomes(agg)
    rows: dict[str, list[dict]] = {}
    for r in agg["table"]:
        if r["key"] == "different":
            rows.setdefault(r["condition"], []).append(r)
    verdicts = {name: verdict(rows[name], c, controls["void_families"].get(c["family"], []))
                for name, c in agg["conditions"].items() if c["role"] == "channel"}
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.results_root or PROJECT_ROOT / "results") / EXPERIMENT / args.label / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp": timestamp, "label": args.label, "experiment": EXPERIMENT, "protocol_version": cfg.PROTOCOL_VERSION,
        "embeddings": str(args.embeddings), "normalize": args.normalize, "store_precision": args.store_precision,
        "storage": storage, "native_precision": precision,
        "n_vectors": n, "n_vectors_total": n_total, "max_records": args.max_records, "dim": dim, "n_units": n_units, "unit": unit,
        "split_mode": args.split_mode, "scale": args.scale, "n_splits": n_splits, "n_bootstrap": n_bootstrap, "overrides": overrides,
        "sizes": {k: round(float(np.mean([s["sizes"][k] for s in per_split]))) for k in per_split[0]["sizes"]},
        "classifiers": list(CLASSIFIERS), "features": per_split[0]["features"],
        "protect_splits": int(sum(s["protect"] for s in per_split)), "residue_units": residue_units,
        "constants": constants(), "config": cfg.as_dict(), "git": cfg.git_state(PROJECT_ROOT),
        "jobs": jobs, "seconds": seconds, "split_seconds_mean": float(np.mean([s["seconds"] for s in per_split])),
        "conditions": agg["conditions"], "controls": controls, "verdicts": verdicts, "key_separation": agg["key_separation"],
        "residue": agg["residue"], "table": agg["table"],
    }
    write_report(out_dir, summary)
    (out_dir / "summary.json").write_text(json.dumps(json_safe(summary), indent=1, allow_nan=False))
    log.info("wrote %s (%.0f s)", out_dir, seconds)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--chunks", type=Path, help="chunks_<corpus>.jsonl from embed_corpora.py")
    parser.add_argument("--sample-chunks", type=Path, dest="sample_chunks", help="sample_chunks.json from build_sample_chunks.py")
    parser.add_argument("--cluster-documents", action="store_true", dest="cluster_documents",
                        help="Merge documents into near-duplicate clusters and use the cluster as the unit "
                             "(for corpora whose documents are single chunks).")
    parser.add_argument("--normalize", choices=["none", "l2"], default="none")
    parser.add_argument("--store-precision", choices=["f16", "f32"], default=None, dest="store_precision",
                        help="With --normalize l2: round normalised vectors to this precision (what a float32 store holds).")
    parser.add_argument("--scale", choices=sorted(cfg.SCALES), default="sample", help="Number of splits and bootstrap replicates.")
    parser.add_argument("--split-mode", choices=["document", "chunk"], default="document", dest="split_mode")
    parser.add_argument("--max-records", type=int, default=None, dest="max_records",
                        help="Bound the cost: keep whole documents, drawn in a seeded random order, up to this many records.")
    parser.add_argument("--jobs", type=int, default=1, help="Splits evaluated in parallel (one thread each).")
    parser.add_argument("--no-protect", action="store_true", dest="no_protect", help="Do not run the `protect` encoders.")
    parser.add_argument("--no-division", action="store_true", dest="no_division",
                        help="Leave the half-precision division feature out even where it applies.")
    parser.add_argument("--splits", type=int, default=None, help="Override the number of splits (smoke tests; recorded as a deviation).")
    parser.add_argument("--bootstrap", type=int, default=None, help="Override the bootstrap replicates (recorded as a deviation).")
    parser.add_argument("--results-root", type=Path, default=None, dest="results_root",
                        help="Directory that receives steganalysis/<label>/<timestamp>/ (default: results/ of the repository).")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
