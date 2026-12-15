# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Frozen configuration of the detector evaluation (protocol version 2).

Everything an analyst could otherwise tune after seeing results lives here
as a plain constant: split fractions, seeds, bootstrap sizes, the
displacement grid, decision levels, the detector grid and every channel
operating point. ``scripts/eval_detection.py`` embeds ``as_dict()`` and the
git commit it ran from in each ``summary.json``, so a result can be traced
to the configuration that produced it. Change a value here in its own
commit, before the runs that use it, never between a run and its report.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

PROTOCOL_VERSION = 2

# --- splits and resampling ---------------------------------------------------
# fit / calibration / test, as fractions of the records, by whole documents
SPLIT_FRACTIONS = (0.5, 0.2, 0.3)
# seeds are 0 .. n_splits - 1; bootstrap replicates are drawn per split
SCALES = {
    "sample": {"n_splits": 20, "n_bootstrap": 200},
    "large": {"n_splits": 10, "n_bootstrap": 100},
}
# Below this many resampling units (documents) in the corpus no interval is printed.
MIN_UNITS_FOR_INTERVAL = 30
# single-linkage threshold on cosine similarity for corpora whose documents are single chunks
CLUSTER_THRESHOLD = 0.9

# --- displacement grid and perturbation classes --------------------------------
DELTA_GRID = tuple(10.0 ** (-4.0 + k / 4.0) for k in range(17))
PERTURBATIONS = ("gaussian", "uniform", "shared_offset", "scaling", "sparse_rotation", "multiplicative", "dense_rotation")
# the payload-free class with the noise shape of each channel family
MATCHING_CLASS = {"qim": "uniform", "low_bit": "multiplicative", "arc_givens": "dense_rotation"}
# a grid point counts as reached when the realised displacement is at least this fraction of the target
REACHED_FRACTION = 0.95

# --- decision rules ------------------------------------------------------------
DETECTION_LEVEL = 0.75
SENSITIVITY_LEVELS = (0.6, 0.9)
EQUIVALENCE_MARGIN = 0.05
ALPHA = 0.05
N_PERMUTATIONS = 2000

# --- fixed false-positive rates --------------------------------------------------
FPR_LEVELS = (0.05, 0.01)
# an operating point is reported only with at least this many / alpha calibration and clean test vectors
FPR_SUPPORT = 100

# --- pooled (batch-level) detection ----------------------------------------------
POOLED_SIZES = (100, 1000, 10000)
POOLED_ALPHA = 1e-3
POOLED_BATCHES = 200

# --- detector grid -----------------------------------------------------------------
# legacy detectors keep the original paper's settings
IFOREST = {"n_estimators": 200, "contamination": 0.05, "random_state": 42}
OCSVM = {"kernel": "rbf", "nu": 0.05, "gamma": "scale"}
SVM_MAX_FIT = 3000
KNN_K = (1, 5)
LOWVAR_Q = (4, 32)
MINOR_Q = (1, 8, 32)
# the minor-direction check is run only with more than this many fitting vectors per dimension
MINOR_MIN_FIT_PER_DIM = 2
PCA_COMPONENTS = 64  # capped at n_fit // 3
DETECTOR_FAMILIES = {
    "legacy": ("iforest", "ocsvm"),
    "knn": tuple(f"knn{k}" for k in KNN_K),
    "pca": ("pca",),
    "coordinate": tuple(f"lowvar{q}" for q in LOWVAR_Q) + ("diag",),
    "minor": tuple(f"minor{q}" for q in MINOR_Q),
    "format": ("norm", "grid", "repeats", "division"),
}

# --- encoders and channel operating points --------------------------------------------
KEY = "eval-detection-key"
# storage type of the payload-free and legacy rows (what a float32 store returns)
STORE_PRECISION = "f32"
# number of least-variable coordinates the informed encoders leave untouched
SKIP_COORDS = 8
# number of smallest-variance directions of its covers the `protect` encoders keep fixed
PROTECT_DIRECTIONS = 8
# the original full-circle encoder at the fractions of pairs used in the paper's Table 9
ARC_LEGACY_POINTS = (("3.4%", 52 / 1536), ("13%", 205 / 1536), ("27%", 410 / 1536), ("100%", 1.0))
ARC_LEGACY_BITS = 10
ARC_LEGACY_EPS = math.pi
# (eps, bits per pair, storage: "f32" or "native")
ARC_POINTS = ((0.005, 10, "f32"), (0.02, 10, "f32"), (0.05, 5, "native"), (0.2, 7, "native"))
# (lattice step relative to the norm, number of cosets)
QIM_POINTS = ((0.005, 2), (0.01, 4), (0.02, 4), (0.05, 16))
# number of low mantissa bits replaced, by native precision of the model output
LOW_BIT_K = {"f16": (1, 2, 3, 4, 5, 6), "f32": (4, 8, 12, 14, 16), "f64": (16, 24, 32)}
# the naive variant on float16-exact output: edit float32 low bits, leaving the model's grid
LOW_BIT_OFF_GRID_K = 8

# seeds of the random streams of a split (offsets added to the split seed)
SEED_SUBSAMPLE = 10_000
SEED_PERTURB = 1_000
SEED_ADDED = 3_000
SEED_BOOTSTRAP = 20_000
SEED_POOLED = 30_000
SEED_PERMUTATION = 40_000


def as_dict() -> dict:
    """The whole configuration as JSON-serialisable values."""
    out = {}
    for name, value in globals().items():
        if name.isupper():
            out[name] = _plain(value)
    return out


def _plain(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(v) for v in value]
    return value


def git_state(repo: Path | None = None) -> dict:
    """Commit and cleanliness of the working tree the run was started from."""
    repo = repo or Path(__file__).resolve().parent.parent

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}
