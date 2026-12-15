# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Concrete statistical detectors used as defensive baselines.

Each detector implements a uniform interface:
    fit(clean_embeddings)
    score(embeddings) -> per-vector anomaly score (higher = more anomalous)

The two original detectors (Isolation Forest, One-Class SVM) additionally
offer ``decide(embeddings, threshold)``.

Detectors are intentionally simple and reproducible so they can serve as
peer-review-friendly comparison baselines for steganographic evasion claims.

``invariants`` holds checks that need no density model (norm, value grid,
repeated values),
``geometry`` the usual stronger baselines for embedding spaces (k-nearest
neighbour distance, Mahalanobis distance in a PCA subspace, z-scores along
the smallest-variance directions), and ``supervised`` the scheme-aware
steganalysis test and the re-embedding check.
"""

from .geometry import KNNDistanceDetector, MahalanobisPCADetector, MinorDirectionDetector
from .invariants import (
    DiagonalMahalanobisDetector,
    LowVarianceCoordinateDetector,
    NormInvariantDetector,
    PrecisionGridDetector,
    RepeatedValueDetector,
)
from .isolation_forest_detector import IsolationForestDetector
from .one_class_svm_detector import OneClassSVMDetector

__all__ = [
    "DiagonalMahalanobisDetector",
    "IsolationForestDetector",
    "KNNDistanceDetector",
    "LowVarianceCoordinateDetector",
    "MahalanobisPCADetector",
    "MinorDirectionDetector",
    "NormInvariantDetector",
    "OneClassSVMDetector",
    "PrecisionGridDetector",
    "RepeatedValueDetector",
]
