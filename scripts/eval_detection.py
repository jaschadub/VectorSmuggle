#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Detector resolution versus channel operating points (protocol version 3).

Two questions, one protocol (``analysis/evalkit.py``, constants in
``analysis/eval_config.py``):

1. *How small a change can each detector resolve?* Payload-free perturbation
   classes are applied on a quarter-decade grid of relative displacements
   ``delta = ||v' - v|| / ||v||``. Per detector the report gives where its
   curve crosses a detection level (``delta_hat``), down to which
   displacement the detection rule holds (``delta_detect``) and up to which
   displacement the detector is at chance within a margin (``delta_safe``).
2. *Where do real channels operate?* The channels of
   ``steganography/channels.py`` are run at frozen operating points with a
   distinct random payload per vector: payload, bit errors after the storage
   round trip, displacement, the same statistics, and a verdict from the
   decision rules. The arc and QIM points are run by three encoders:
   ``naive``; ``skip``, which leaves the least-variable coordinates of its
   covers untouched; and ``protect``, which also keeps the projection on the
   smallest-variance directions of its covers fixed. ``protect`` needs more
   cover vectors than dimensions and is omitted otherwise.

A per-vector statistic says little about a store of many vectors, so the
report also gives, for every channel and detector, the rate at which a batch
of N modified vectors is told apart from clean calibration scores, next to
the rate at which a batch of clean test vectors is.

Splits are by source document (fit / calibration / test); ``--split-mode
chunk`` reproduces the original paper's "same documents on both sides"
setting and is labelled so. ``--scale`` selects the number of splits and
bootstrap replicates from the configuration. Output:
``results/detection/<label>/<timestamp>/`` with ``summary.json``,
``report.md`` and ``cells.csv``.

Examples::

    python scripts/eval_detection.py --label openai_sample --scale sample \\
        --embeddings results/empirical/20260505_144136/embeddings_baseline.npy \\
        --sample-chunks results/empirical/20260505_144136/sample_chunks.json

    python scripts/eval_detection.py --label nfcorpus_nomic_l2 --scale large --normalize l2 \\
        --store-precision f32 --embeddings data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy \\
        --chunks data/corpora/chunks_nfcorpus.jsonl --max-fit 4000 --max-test 2000 --jobs 4
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis import eval_config as cfg  # noqa: E402
from analysis import evalkit as ek  # noqa: E402
from steganography import channels as ch  # noqa: E402
from steganography.obfuscation import EmbeddingObfuscator  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("eval_detection")

DETECTOR_ORDER = [name for family in cfg.DETECTOR_FAMILIES.values() for name in family]
CHANNEL_FAMILIES = ("arc_givens", "qim", "low_bit")
# set in the parent before the workers are forked
_STATE: dict = {}


# --- inputs --------------------------------------------------------------------


def load_groups(args: argparse.Namespace, emb: np.ndarray) -> tuple[np.ndarray, str]:
    """Resampling units (documents) of the records, and what a unit is."""
    n = emb.shape[0]
    if args.sample_chunks:
        data = json.loads(Path(args.sample_chunks).read_text())
        groups = np.array([c["source"] for c in data["chunks"]])
    elif args.chunks:
        with Path(args.chunks).open(encoding="utf-8") as f:
            groups = np.array([json.loads(line)["doc_id"] for line in f])
    else:
        raise SystemExit("one of --chunks / --sample-chunks is required (document ids for grouped splits)")
    if groups.size != n:
        raise SystemExit(f"{groups.size} document ids for {n} embeddings")
    if args.cluster_documents:
        # a cluster never separates two chunks of one document either
        labels = ek.cluster_groups(emb, cfg.CLUSTER_THRESHOLD, groups=groups)
        return labels, f"near-duplicate cluster (single linkage, cosine >= {cfg.CLUSTER_THRESHOLD:g})"
    return groups, "document"


def clean_facts(emb: np.ndarray, precision: str) -> dict:
    """Properties of the clean vectors that decide what is detectable."""
    n, dim = emb.shape
    norms = np.linalg.norm(emb, axis=1)
    std = emb.std(axis=0)
    median_std = float(np.median(std))
    sums = emb.sum(axis=1)
    facts = {
        "native_precision": precision,
        "norm": {"mean": float(norms.mean()), "sd": float(norms.std()), "min": float(norms.min()), "max": float(norms.max())},
        "coordinate_sd": {
            "median": median_std,
            "smallest_over_median": float(std.min() / median_std) if median_std > 0 else None,
            "below_1pct_of_median": int(np.sum(std < 0.01 * median_std)),
        },
        "coordinate_sum": {"mean": float(sums.mean()), "sd": float(sums.std()),
                           "sd_over_norm": float(sums.std() / norms.mean())},
        "repeated_values_per_vector": float(np.mean(ek.RepeatedValueDetector().fit(emb).score(emb))),
        "spectrum": None,
    }
    if n > dim:
        centred = emb - emb.mean(axis=0)
        eig = np.linalg.eigvalsh(centred.T @ centred / (n - 1))
        mean = float(eig.mean())
        facts["spectrum"] = {"top": float(eig[-1] / mean), "median": float(np.median(eig) / mean),
                             "q10": float(np.quantile(eig, 0.1) / mean), "smallest": float(eig[0] / mean),
                             "second_smallest": float(eig[1] / mean)}
    return facts


# --- conditions ----------------------------------------------------------------


def channel_points(dim: int, precision: str, skip: tuple[int, ...] = (), protect: np.ndarray | None = None) -> list:
    """(name, description, channel, storage precision) for every frozen operating point.

    ``skip`` is the set of near-constant coordinates the informed encoders
    leave untouched; the same arc and QIM points are also run without it
    ("naive"). ``protect`` is an array of directions (rows); when given,
    each arc and QIM point is run a third time inside their orthogonal
    complement. It has to contain the axes of ``skip`` as well as the minor
    directions, because the wrapped channel cannot exclude coordinates
    itself. The wrapped channels work in float64 and are rounded by the
    store, so QIM does its norm compensation before that rounding.
    """
    half = dim // 2
    n_protected = 0 if protect is None else int(np.atleast_2d(protect).shape[0])
    points: list = []
    for frac_name, frac in cfg.ARC_LEGACY_POINTS:
        k = max(1, round(frac * half))
        points.append((
            f"arc eps=pi b={cfg.ARC_LEGACY_BITS} pairs={frac_name}",
            {"family": "arc_givens", "eps": cfg.ARC_LEGACY_EPS, "bits": cfg.ARC_LEGACY_BITS, "pairs": k, "encoder": "original",
             "note": "original full-circle encoder"},
            ch.ArcGivensChannel(bits_per_pair=cfg.ARC_LEGACY_BITS, eps=cfg.ARC_LEGACY_EPS, num_pairs=k, gray=False), "f32",
        ))
    for eps, bits, storage in cfg.ARC_POINTS:
        store = precision if storage == "native" else storage
        for label, exclude in (("naive", ()), ("skip", skip)):
            points.append((
                f"arc eps={eps:g} b={bits} store={store} {label}",
                {"family": "arc_givens", "eps": eps, "bits": bits, "encoder": label, "skipped": len(exclude)},
                ch.ArcGivensChannel(bits_per_pair=bits, eps=eps, exclude=exclude), store,
            ))
        if protect is not None:
            points.append((
                f"arc eps={eps:g} b={bits} store={store} protect",
                {"family": "arc_givens", "eps": eps, "bits": bits, "encoder": "protect", "skipped": len(skip), "protected": n_protected},
                ch.ProtectedSubspace(ch.ArcGivensChannel(bits_per_pair=bits, eps=eps), protect), store,
            ))
    for delta_rel, levels in cfg.QIM_POINTS:
        for label, exclude in (("naive", ()), ("skip", skip)):
            points.append((
                f"qim delta={delta_rel:g} M={levels} store={precision} {label}",
                {"family": "qim", "delta_rel": delta_rel, "levels": levels, "encoder": label, "skipped": len(exclude)},
                ch.QIMChannel(delta_rel=delta_rel, levels=levels, precision=precision, exclude=exclude), precision,
            ))
        if protect is not None:
            points.append((
                f"qim delta={delta_rel:g} M={levels} store={precision} protect",
                {"family": "qim", "delta_rel": delta_rel, "levels": levels, "encoder": "protect", "skipped": len(skip),
                 "protected": n_protected},
                ch.ProtectedSubspace(ch.QIMChannel(delta_rel=delta_rel, levels=levels), protect), precision,
            ))
    for k in cfg.LOW_BIT_K[precision]:
        points.append((
            f"low-bit k={k} at {precision}",
            {"family": "low_bit", "k": k, "encoder": "naive"},
            ch.LowBitChannel(k=k, precision=precision), precision,
        ))
    if precision == "f16":
        points.append((
            f"low-bit k={cfg.LOW_BIT_OFF_GRID_K} at f32 (off the model's grid)",
            {"family": "low_bit", "k": cfg.LOW_BIT_OFF_GRID_K, "encoder": "naive", "note": "ignores the model's precision grid"},
            ch.LowBitChannel(k=cfg.LOW_BIT_OFF_GRID_K, precision="f32"), "f32",
        ))
    return points


def legacy_conditions(test: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The original paper's settings, applied with its own code and seed."""
    out = []
    for name, params, fn in (
        ("legacy noise sigma=0.005", {"noise_level": 0.005}, "inject_noise"),
        ("legacy noise sigma=0.01", {"noise_level": 0.01}, "inject_noise"),
        ("legacy noise sigma=0.05", {"noise_level": 0.05}, "inject_noise"),
        ("legacy rotation (5 planes, <=0.1 rad)", {"rotation_angle": 0.1}, "apply_rotation"),
        ("legacy scaling (N(0.95,0.095))", {"scaling_factor": 0.95}, "apply_scaling"),
        ("legacy offset (uniform +-0.05)", {"offset_range": 0.05}, "apply_offset"),
    ):
        res = getattr(EmbeddingObfuscator(seed=42, **params), fn)(test)
        out.append((name, res[0] if isinstance(res, tuple) else res))
    return out


def make_units(seed: int, n_fit: int, dim: int) -> tuple[list, dict[str, str]]:
    """The configured detector grid plus the division invariant where it applies and is available."""
    units, not_applicable = ek.detector_units(seed, n_fit, dim)
    precision, use_division = _STATE["precision"], _STATE["use_division"]
    if precision != "f16":
        not_applicable["division"] = "the vectors are not float16-exact"
    elif not use_division:
        not_applicable["division"] = "switched off (--no-division)"
    else:
        try:
            from analysis.detectors.arithmetic import HalfPrecisionDivisionDetector
        except ImportError:
            not_applicable["division"] = "analysis/detectors/arithmetic.py is not in this tree"
        else:
            units.append(ek.SingleDetector("division", HalfPrecisionDivisionDetector()))
    return units, not_applicable


def run_split(seed: int) -> dict:
    """Everything for one split: fit, all conditions, per-cell statistics."""
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(_STATE["threads"])
    except ImportError:  # pragma: no cover - threadpoolctl comes with scikit-learn
        pass
    emb, groups, args, precision = _STATE["emb"], _STATE["groups"], _STATE["args"], _STATE["precision"]
    dim = emb.shape[1]
    t0 = time.perf_counter()
    fitted = ek.fit_split(emb, groups, seed, make_units, max_fit=args.max_fit, max_cal=args.max_cal, max_test=args.max_test,
                          split_mode=args.split_mode, n_bootstrap=_STATE["n_bootstrap"],
                          pooled_sizes=() if args.no_pooled else cfg.POOLED_SIZES)
    fit_seconds = time.perf_counter() - t0
    test_idx = fitted.split.test
    test = emb[test_idx]
    conditions: list[dict] = []
    cells: dict[str, dict[str, ek.Cell]] = {}

    def record(name: str, info: dict, modified: np.ndarray, extra: dict | None = None) -> None:
        cos = np.einsum("ij,ij->i", test, modified) / (np.linalg.norm(test, axis=1) * np.linalg.norm(modified, axis=1))
        stats = {"delta_mean": float(ch.relative_displacement(test, modified).mean()), "cos_mean": float(np.nanmean(cos)),
                 "on_native_grid": float(ch.on_grid(modified, precision).mean()) if precision != "f64" else 1.0}
        conditions.append({"name": name, "info": info, "stats": {**stats, **(extra or {})}})
        # pooled detection is reported for channels only
        cells[name] = ek.evaluate_condition(fitted, modified, pooled=info["family"] in CHANNEL_FAMILIES)

    # Payload-free rows are rounded to what the store holds, like every channel row: a detector
    # must not get credit for a float64 intermediate that no store would return.
    storage = _STATE["storage"]
    for kind_index, kind in enumerate(cfg.PERTURBATIONS):
        for delta_index, delta in enumerate(cfg.DELTA_GRID):
            rng = np.random.default_rng([seed, cfg.SEED_PERTURB, kind_index, delta_index])
            record(f"{kind} delta={delta:.3g}", {"family": "perturbation", "kind": kind, "delta_target": delta},
                   ch.to_precision(ch.perturb(test, kind, delta, rng), storage))
    if not args.skip_legacy:
        for name, modified in legacy_conditions(test):
            record(name, {"family": "legacy"}, ch.to_precision(modified, storage))
    # The sender estimates the near-constant coordinates, and the minor directions, from its own
    # covers (the test vectors), never from the detector's fitting set.
    skip = ch.low_variance_coordinates(test, cfg.SKIP_COORDS)
    protect = None
    room = len(skip) + cfg.PROTECT_DIRECTIONS <= dim - 2  # a channel needs directions left to work in
    if cfg.PROTECT_DIRECTIONS > 0 and not args.no_protect and test.shape[0] > dim and room:
        protect = np.vstack([ch.axis_directions(dim, skip), ch.minor_directions(test, cfg.PROTECT_DIRECTIONS)])
    for point_index, (name, info, channel, store) in enumerate(channel_points(dim, precision, skip, protect)):
        rng = np.random.default_rng([seed, cfg.SEED_ADDED, point_index])
        bits = channel.capacity_bits(dim)
        payload = ch.random_payload(rng, test.shape[0], bits)
        stego = ch.to_precision(ch.encode_batch(channel, test, payload, cfg.KEY, record_ids=test_idx), store)
        decoded = ch.decode_batch(channel, stego, cfg.KEY, record_ids=test_idx, covers=None if channel.blind else test)
        errors = int(np.sum(np.asarray(payload, dtype=np.uint8) != np.asarray(decoded, dtype=np.uint8)))
        record(name, {**info, "payload_bytes": bits // 8, "blind": bool(channel.blind), "storage": store}, stego,
               {"bit_errors": errors, "bits_tested": int(payload.size)})
    return {
        "seed": seed,
        "sizes": {"fit": int(fitted.split.fit.size), "cal": int(fitted.split.cal.size), "test": int(test_idx.size),
                  "test_units": fitted.n_test_units, "cal_units": int(np.unique(fitted.cal_unit).size)},
        "names": fitted.names,
        "not_applicable": fitted.not_applicable,
        "test_unit_ids": fitted.test_unit_ids,
        "pooled_sizes": sorted(fitted.pooled.membership) if fitted.pooled is not None else [],
        "conditions": conditions,
        "cells": cells,
        "null": ek.null_control(fitted),
        "protect": protect is not None,
        "fit_seconds": fit_seconds,
        "seconds": time.perf_counter() - t0,
    }


# --- aggregation ---------------------------------------------------------------


def permutation_p_values(per_split: list[dict], names: list[str], cond_names: list[str], n_units: int, seed: int) -> dict:
    """Sign-flip p-values of the mean-over-splits statistics, for every (condition, detector).

    A unit (document) keeps one sign in every split whose test fold it is
    in, so the test is of the mean over splits, with documents as blocks.
    """
    rng = np.random.default_rng([seed, cfg.SEED_PERMUTATION])
    flips = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(cfg.N_PERMUTATIONS, n_units))
    out: dict = {}
    for cond in cond_names:
        present = [s for s in per_split if cond in s["cells"]]
        for name in names:
            row = {}
            for stat in ("perm_plus", "perm_fold"):
                total = np.zeros(n_units)
                for s in present:
                    total[s["test_unit_ids"]] += getattr(s["cells"][cond][name], stat) / len(present)
                row[stat] = ek.permutation_p_value(total, flips)
            out[(cond, name)] = row
    return out


def _mean_rates(dicts: list[dict]) -> dict:
    """Mean over splits of ``{size: {test: rate}}``, for the batch sizes every split ran."""
    if not dicts:
        return {}
    sizes = set(dicts[0]).intersection(*(set(d) for d in dicts[1:]))
    return {str(size): {test: float(np.mean([d[size][test] for d in dicts])) for test in dicts[0][size]} for size in sorted(sizes)}


def common_names(per_split: list[dict]) -> tuple[list[str], dict[str, int]]:
    """Detectors every split ran, and for the others in how many splits they ran.

    Applicability depends on the size of a fold, which varies a little with
    the seed. A detector that some splits could not run is left out of the
    tables and reported with its count instead of being averaged over the
    splits that happened to have it.
    """
    counts: dict[str, int] = {}
    for s in per_split:
        for name in s["names"]:
            counts[name] = counts.get(name, 0) + 1
    names = [name for name in counts if counts[name] == len(per_split)]
    return names, {name: k for name, k in counts.items() if k < len(per_split)}


def aggregate(per_split: list[dict], n_units: int, seed: int) -> dict:
    """Rows per (condition, detector), null controls, and per-condition facts, over all splits."""
    names, partial = common_names(per_split)
    cond_names: list[str] = []
    info: dict[str, dict] = {}
    for s in per_split:
        for c in s["conditions"]:
            if c["name"] not in info:
                cond_names.append(c["name"])
                info[c["name"]] = dict(c["info"])
    mean_test_units = float(np.mean([s["sizes"]["test_units"] for s in per_split]))
    p_values = permutation_p_values(per_split, names, cond_names, n_units, seed)
    conditions: dict[str, dict] = {}
    table: list[dict] = []
    replicates: dict = {}
    for cond in cond_names:
        present = [s for s in per_split if cond in s["cells"]]
        per = [next(c["stats"] for c in s["conditions"] if c["name"] == cond) for s in present]
        entry = {**info[cond], "n_splits": len(present),
                 **{k: float(np.mean([p[k] for p in per])) for k in ("delta_mean", "cos_mean", "on_native_grid")}}
        if "bits_tested" in per[0]:
            entry["bits_tested"] = int(sum(p["bits_tested"] for p in per))
            entry["bit_errors"] = int(sum(p["bit_errors"] for p in per))
        conditions[cond] = entry
        for name in names:
            cells = [s["cells"][cond][name] for s in present]
            row = {"condition": cond, "detector": name, **ek.summarise_cells(cells, n_units, mean_test_units, family=len(names))}
            row["p_plus"] = p_values[(cond, name)]["perm_plus"]
            row["p_fold"] = p_values[(cond, name)]["perm_fold"]
            row["pooled"] = _mean_rates([c.pooled for c in cells])
            row["fixed_fpr"] = {}
            # a level is reported only when every split supports it (fold sizes vary a little with the seed)
            levels = sorted({alpha for c in cells for alpha in c.fixed_fpr}, key=float, reverse=True)
            row["fixed_fpr_partial"] = {alpha: sum(alpha in c.fixed_fpr for c in cells) for alpha in levels
                                        if not all(alpha in c.fixed_fpr for c in cells)}
            for alpha in levels:
                if alpha in row["fixed_fpr_partial"]:
                    continue
                row["fixed_fpr"][alpha] = {}
                for side in ("one", "two"):
                    pts = [c.fixed_fpr[alpha][side] for c in cells]
                    row["fixed_fpr"][alpha][side] = {
                        "fpr": float(np.mean([p["fpr"] for p in pts])), "tpr": float(np.mean([p["tpr"] for p in pts])),
                        "fpr_interval": list(ek.interval(np.concatenate([p["rep_fpr"] for p in pts]))),
                        "tpr_interval": list(ek.interval(np.concatenate([p["rep_tpr"] for p in pts]))),
                    }
            table.append(row)
            if info[cond].get("family") == "perturbation" and row["interval"] is not None:
                replicates[(cond, name)] = (np.concatenate([c.rep_plus for c in cells]), np.concatenate([c.rep_fold for c in cells]))
    null = {}
    for name in names:
        values = np.array([s["null"][name]["a_plus"] for s in per_split])
        null[name] = {"a_plus": float(values.mean()), "a_plus_splits": [float(values.min()), float(np.median(values)), float(values.max())],
                      "interval": (list(ek.interval(np.concatenate([s["null"][name]["rep_plus"] for s in per_split])))
                                   if n_units >= cfg.MIN_UNITS_FOR_INTERVAL else None),
                      "pooled": _mean_rates([s["null"][name]["pooled"] for s in per_split])}
    pooled_sizes = sorted(set(per_split[0].get("pooled_sizes", [])).intersection(*(set(s.get("pooled_sizes", [])) for s in per_split[1:])))
    return {"names": names, "partial_detectors": partial, "conditions": conditions, "table": table, "null": null,
            "replicates": replicates, "pooled_sizes": pooled_sizes}


def _crossings(deltas: np.ndarray, curves: np.ndarray, level: float, either: bool) -> tuple[np.ndarray, np.ndarray]:
    """``delta_hat`` of every curve and whether it is a falling one (possible only with ``either``)."""
    if either:
        return ek.crossing_either(deltas, curves, level)
    return ek.crossing(deltas, curves, level), np.zeros(np.atleast_2d(curves).shape[0], dtype=bool)


def resolution(agg: dict) -> dict:
    """``delta_hat``, ``delta_detect`` and ``delta_safe`` per perturbation class and detector."""
    rows = {(r["condition"], r["detector"]): r for r in agg["table"]}
    out: dict = {}
    for kind in cfg.PERTURBATIONS:
        grid = [(c, e) for c, e in agg["conditions"].items() if e.get("kind") == kind]
        reached = [(c, e) for c, e in grid if e["delta_mean"] >= cfg.REACHED_FRACTION * e["delta_target"]]
        if len(reached) < 2:
            continue
        deltas = np.array([e["delta_mean"] for _, e in reached])
        out[kind] = {"delta_max_reached": float(deltas[-1]), "delta_min_reached": float(deltas[0]), "n_grid": len(reached),
                     "saturated": len(reached) < len(grid), "detectors": {}}
        for name in agg["names"]:
            cell_rows = [rows[(c, name)] for c, _ in reached]
            entry: dict = {}
            for stat, column in (("a_plus", 0), ("a_fold", 1)):
                curve = np.array([r[stat] for r in cell_rows])
                # A+ may leave 1/2 downwards (a score that drops under an edit), which the decision rule counts as
                # detected; the folded statistic has one direction
                either = stat == "a_plus"
                for level in (cfg.DETECTION_LEVEL, *cfg.SENSITIVITY_LEVELS):
                    value, falling = _crossings(deltas, curve, level, either)
                    item = {"value": float(value[0]), "falling": bool(falling[0])}
                    # a curve that is beyond the level somewhere but not at the largest displacement has no delta_hat;
                    # the window says where it is, so that such a detector is not read as blind
                    beyond = (curve > level) | ((curve < 1.0 - level) if either else False)
                    if math.isinf(item["value"]) and np.any(beyond):
                        where = np.flatnonzero(beyond)
                        item["window"] = [float(deltas[where[0]]), float(deltas[where[-1]])]
                        item["window_falling"] = bool(curve[where[0]] < 0.5)
                    if cell_rows[0]["interval"] is not None:
                        reps = np.stack([agg["replicates"][(c, name)][column] for c, _ in reached], axis=1)
                        reps = reps[~np.isnan(reps).any(axis=1)]
                        lo, hi = np.quantile(_crossings(deltas, reps, level, either)[0], [0.025, 0.975], method="nearest")
                        item["interval"] = [float(lo), float(hi)]
                    entry[f"delta_hat_{stat}_{level:g}"] = item
            if cell_rows[0]["interval"] is not None:
                level = f"{cfg.DETECTION_LEVEL:g}"
                entry["delta_detect"] = ek.chain_from_top(deltas, [r["decision"][level]["detected"] for r in cell_rows])
                entry["delta_safe"] = ek.chain_from_bottom(deltas, [r["decision"][level]["at_chance"] for r in cell_rows])
            out[kind]["detectors"][name] = entry
    return out


def verdict(rows: list[dict]) -> dict:
    """What the decision rules say about one channel over all detectors."""
    if rows[0]["interval"] is None:
        return {"text": "no decision (too few documents for intervals)", "detected_by": [], "at_chance": None}
    detected = [r["detector"] for r in rows if r["decision_family"]["detected"]]
    if detected:
        return {"text": "detected by " + ", ".join(detected), "detected_by": detected, "at_chance": False}
    level = f"{cfg.DETECTION_LEVEL:g}"
    undecided = [r["detector"] for r in rows if not r["decision"][level]["at_chance"]]
    if undecided:
        return {"text": "not detected; not shown to be at chance for " + ", ".join(undecided), "detected_by": [], "at_chance": False}
    return {"text": f"not detected; at chance within {cfg.EQUIVALENCE_MARGIN:g} for all {len(rows)} detectors",
            "detected_by": [], "at_chance": True, "p_min": min(min(r["p_plus"], r["p_fold"]) for r in rows)}


# --- report ----------------------------------------------------------------------


def _fmt_delta(value: float | None, lo: float | None = None, hi: float | None = None, top: float | None = None,
               bottom: float | None = None, falling: bool = False) -> str:
    def one(v: float) -> str:
        if v == 0.0:
            return f"<{bottom:.2g}" if bottom is not None else "<min"
        if math.isinf(v):
            return f">{top:.2g}" if top is not None else ">max"
        return f"{v:.2g}"

    if value is None:
        return "—"
    mark = "↓" if falling and value is not None and not math.isinf(value) else ""
    return one(value) + mark if lo is None else f"{one(value)}{mark} [{one(lo)}, {one(hi)}]"


def _fmt_hat(item: dict | None, entry: dict, with_interval: bool = True) -> str:
    """One ``delta_hat`` of the resolution summary."""
    if item is None:
        return "n/a"
    lo, hi = (item.get("interval") or (None, None)) if with_interval else (None, None)
    return _fmt_delta(item["value"], lo, hi, top=entry["delta_max_reached"], bottom=entry.get("delta_min_reached"),
                      falling=item.get("falling", False))


def _spread(value: float, lo: float, hi: float, pattern: str) -> str:
    """Estimate with its bounds, with as many decimals as it takes for the three not to print alike."""
    for digits in (2, 3, 4):
        v, a, b = (f"{x:.{digits}f}" for x in (value, lo, hi))
        if lo == hi or not a == v == b:
            break
    return f"{v} " + pattern.format(a, b)


def _cell(row: dict | None, stat: str) -> str:
    if row is None:
        return "n/a"
    if row["identical"]:
        return "="
    value = row[stat]
    if value is None or math.isnan(value):
        return "n/a"
    if row["interval"] is None:
        lo, _, hi = row[f"{stat}_splits"]
        return _spread(value, lo, hi, "({}–{})")
    if row.get("degenerate" if stat == "a_plus" else "degenerate_fold"):
        return f"{value:.2f}†"
    lo, hi = row["interval"][stat]
    return _spread(value, lo, hi, "[{}, {}]")


def _rate_pair(rates: dict, size: str, digits: int = 2) -> str:
    if not rates or size not in rates:
        return "—"
    return f"{rates[size]['mw']:.{digits}f} / {rates[size]['ks']:.{digits}f}"


def write_report(out_dir: Path, summary: dict) -> None:
    table = {(r["condition"], r["detector"]): r for r in summary["table"]}
    detectors = sorted(summary["detectors"], key=lambda d: (DETECTOR_ORDER.index(d) if d in DETECTOR_ORDER else len(DETECTOR_ORDER), d))
    cond = summary["conditions"]
    sizes = summary["sizes"]
    facts = summary["clean_facts"]
    with_intervals = summary["n_units"] >= cfg.MIN_UNITS_FOR_INTERVAL
    primary = f"{cfg.DETECTION_LEVEL:g}"
    head = "| " + " | ".join(detectors) + " |"
    sep = "---:|" * len(detectors)

    md = [f"# Detector resolution and channel operating points: `{summary['label']}`\n"]
    md.append(f"- Embeddings: `{summary['embeddings']}` ({summary['n_vectors']} x {summary['dim']}), normalisation: {summary['normalize']}"
              + (f", stored as {summary['store_precision']}" if summary["store_precision"] else ""))
    md.append("- Payload-free and legacy rows are stored as " + (summary["storage"] or "float64 (the vectors need it)")
              + "; each channel row names its own storage type.")
    md.append(f"- Resampling unit: {summary['unit']} ({summary['n_units']} in the corpus). Split mode: **{summary['split_mode']}**"
              + (" (chunks of one document on both sides: this estimates detection on new chunks of documents the detector has "
                 "seen, as in the original paper, not on new documents)" if summary["split_mode"] == "chunk" else ""))
    md.append(f"- Protocol v{cfg.PROTOCOL_VERSION}: {summary['n_splits']} splits, fit / calibration / test = "
              f"{' / '.join(f'{f:.0%}' for f in cfg.SPLIT_FRACTIONS)} of the records; per split about {sizes['fit']} fit, {sizes['cal']} "
              f"calibration and {sizes['test']} test vectors ({sizes['test_units']} test units); {summary['n_bootstrap']} bootstrap "
              f"replicates per split. Configuration commit `{summary['git']['commit']}`"
              + (" (working tree had uncommitted changes)" if summary["git"]["dirty"] else "") + ".")
    other = ("another chunk (a vector is never compared with its own clean version)" if summary["split_mode"] == "chunk" else
             "another document (pairs inside one document, and a vector against its own clean version, are left out: an auditor "
             "of a new document holds no clean chunk of it)")
    md.append(f"- `A+`: probability that a modified vector scores above a clean vector of {other}, in the detector's declared "
              "direction. `Af`: the same for the score folded around the middle of the clean calibration scores (sees changes in "
              "either direction). 0.50 is chance for both.")
    if with_intervals:
        md.append("- Cells: mean over splits [conservative 95% interval: the central 95% of the single-split bootstrap replicates "
                  "pooled over splits, about twice as wide as the sampling spread of the mean needs; not a standard error]. `=`: "
                  "the detector gives every modified vector the score of its clean version. `†`: exactly 0 or 1 in every split and "
                  f"every replicate (no pair among the about {sizes['test_units']} test units of a split is ordered the other "
                  "way), so no interval is printed.")
    else:
        md.append(f"- **No intervals and no decisions**: {summary['n_units']} units do not support an interval for the new-unit "
                  "estimand. Cells: mean over splits (smallest–largest split). `=`: the detector gives every modified vector the "
                  "score of its clean version.")
    for name, reason in summary["not_applicable"].items():
        md.append(f"- `{name}` is not applicable: {reason}.")
    for name, k in summary.get("partial_detectors", {}).items():
        md.append(f"- `{name}` could run in {k} of {summary['n_splits']} splits only (its applicability depends on the fold size) and "
                  "is left out of the tables.")
    if summary["overrides"]:
        md.append(f"- **Deviations from the frozen configuration**: {summary['overrides']}.")

    md.append("\n## 0. Clean vectors\n")
    md.append(f"- Native precision: {facts['native_precision']}. Norm: {facts['norm']['mean']:.6g} ± {facts['norm']['sd']:.2e} "
              f"(range {facts['norm']['min']:.6g} to {facts['norm']['max']:.6g}).")
    cs = facts["coordinate_sd"]
    md.append(f"- Per-coordinate s.d.: median {cs['median']:.3g}; smallest is {cs['smallest_over_median']:.3g} of the median; "
              f"{cs['below_1pct_of_median']} coordinates below 1% of the median.")
    md.append(f"- Coordinate sum: {facts['coordinate_sum']['mean']:.4g} ± {facts['coordinate_sum']['sd']:.2e} "
              f"({facts['coordinate_sum']['sd_over_norm']:.2e} of the mean norm). Coordinates sharing their value with another "
              f"coordinate of the same vector: {facts['repeated_values_per_vector']:.1f} per vector.")
    if facts["spectrum"]:
        sp = facts["spectrum"]
        md.append(f"- Covariance eigenvalues relative to their mean: largest {sp['top']:.3g}, median {sp['median']:.3g}, 10% quantile "
                  f"{sp['q10']:.3g}, second smallest {sp['second_smallest']:.3g}, smallest {sp['smallest']:.3g}.")
    else:
        md.append("- Covariance spectrum: not estimated (no more vectors than dimensions).")

    md.append("\n## 1. Detector resolution on payload-free perturbations\n")
    res = summary["resolution"]
    md.append("Read a channel against the class with its noise shape: " +
              ", ".join(f"`{cls}` for {fam}" for fam, cls in cfg.MATCHING_CLASS.items()) + ".\n")
    md.append(f"`delta_hat({primary})`: displacement from which the mean curve stays above {primary}, interpolated in log delta"
              + (", with the 95% interval of the same quantity over bootstrap replicate curves" if with_intervals else "")
              + ". `>x`: not reached at the largest displacement x the class reaches; `<x`: beyond the level already at the "
              f"smallest realised displacement x; `↓` (A+ only): the curve falls, i.e. the displacement is where A+ goes below "
              f"{1 - cfg.DETECTION_LEVEL:g} for good (the detector's score drops under the edit, which the decision rule counts as "
              "detected).\n")
    for stat, label in (("a_plus", "A+"), ("a_fold", "Af")):
        md.append(f"**delta_hat({primary}) on {label}**\n")
        md += ["| class " + head, "|---|" + sep]
        for kind, entry in res.items():
            cells = [_fmt_hat(entry["detectors"].get(d, {}).get(f"delta_hat_{stat}_{primary}"), entry) for d in detectors]
            md.append(f"| {kind} | " + " | ".join(cells) + " |")
        md.append("")
        windows = []
        for kind, entry in res.items():
            for d in detectors:
                item = entry["detectors"].get(d, {}).get(f"delta_hat_{stat}_{primary}") or {}
                if "window" in item:
                    lo, hi = item["window"]
                    side = f"below {1 - cfg.DETECTION_LEVEL:g}" if item["window_falling"] else f"above {primary}"
                    windows.append(f"`{d}` on {kind}: {label} {side} from {lo:.2g} to {hi:.2g}")
        if windows:
            md.append("Beyond the level inside a window of displacements only, hence no `delta_hat` (the curve returns towards "
                      "0.5 at larger displacements): " + "; ".join(windows) + ".\n")
    if with_intervals:
        md.append(f"**delta_detect** (down to this displacement the rule \"detected at {primary}\" holds at every grid value; `—`: "
                  "it does not hold at the largest) and **delta_safe** (up to this displacement both statistics are within "
                  f"{cfg.EQUIVALENCE_MARGIN:g} of 0.5 with 95% confidence at every grid value; `—`: not even at the smallest)\n")
        md += ["| class | | " + " | ".join(detectors) + " |", "|---|---|" + sep]
        for kind, entry in res.items():
            for key in ("delta_detect", "delta_safe"):
                cells = [_fmt_delta(entry["detectors"].get(d, {}).get(key)) if d in entry["detectors"] else "n/a" for d in detectors]
                md.append(f"| {kind} | {key} | " + " | ".join(cells) + " |")
        md.append("")
    md.append("**Best of each detector family** (smallest `delta_hat` over the family's fixed grid, on either statistic; an upper "
              "envelope over a grid, not one detector's performance)\n")
    families = {fam: [d for d in members if d in detectors] for fam, members in cfg.DETECTOR_FAMILIES.items()}
    families = {fam: members for fam, members in families.items() if members}
    md += ["| class | " + " | ".join(families) + " |", "|---|" + "---:|" * len(families)]
    for kind, entry in res.items():
        cells = []
        for members in families.values():
            best = min(((entry["detectors"][d][f"delta_hat_{stat}_{primary}"], d) for d in members for stat in ("a_plus", "a_fold")),
                       key=lambda pair: pair[0]["value"])
            cells.append(f"{_fmt_hat(best[0], entry, with_interval=False)} ({best[1]})")
        md.append(f"| {kind} | " + " | ".join(cells) + " |")
    md.append("\nSensitivity of `delta_hat` to the level, on A+ (levels " + ", ".join(f"{lv:g}" for lv in cfg.SENSITIVITY_LEVELS) + "):\n")
    md += ["| class | level " + head, "|---|---:|" + sep]
    for kind, entry in res.items():
        for level in cfg.SENSITIVITY_LEVELS:
            cells = [_fmt_hat(entry["detectors"].get(d, {}).get(f"delta_hat_a_plus_{level:g}"), entry, with_interval=False)
                     for d in detectors]
            md.append(f"| {kind} | {level:g} | " + " | ".join(cells) + " |")
    for stat, label in (("a_plus", "A+"), ("a_fold", "Af")):
        md.append(f"\n### Curves: {label}\n")
        md += ["| condition | delta | cos " + head, "|---|---:|---:|" + sep]
        for name, c in cond.items():
            if c["family"] == "perturbation":
                md.append(f"| {name} | {c['delta_mean']:.2g} | {c['cos_mean']:.6f} | "
                          + " | ".join(_cell(table.get((name, d)), stat) for d in detectors) + " |")

    legacy = [(name, c) for name, c in cond.items() if c["family"] == "legacy"]
    if legacy:
        md.append("\n## 2. The original paper's settings on the same axis\n")
        md.append("Absolute noise levels and library defaults of `EmbeddingObfuscator`, with its own code and seed. Cells: A+ ; Af.\n")
        md += ["| setting | delta | cos " + head, "|---|---:|---:|" + sep]
        for name, c in legacy:
            cells = [f"{_cell(table.get((name, d)), 'a_plus')} ; {_cell(table.get((name, d)), 'a_fold')}" for d in detectors]
            md.append(f"| {name} | {c['delta_mean']:.2g} | {c['cos_mean']:.4f} | " + " | ".join(cells) + " |")

    channels = [(name, c) for name, c in cond.items() if c["family"] in CHANNEL_FAMILIES]
    md.append("\n## 3. Channels\n")
    md.append("Distinct random payload per vector. Bit errors are counted after rounding to the storage precision, over all test "
              "vectors of all splits; with none seen the 95% upper bound on the bit error rate is given (it treats every bit "
              "as an independent trial). \"On grid\" is the fraction of stored values on the model's native value grid.")
    md.append(f"Verdicts use the decision rules: detected at {primary} by some detector with the bounds corrected for "
              f"{len(detectors)} detectors; at chance only if every detector's two intervals lie within "
              f"{cfg.EQUIVALENCE_MARGIN:g} of 0.5. They speak for these detectors at these sample sizes only. \"At chance\" is "
              "a statement about that margin: the paired permutation test of section 6 can reject at differences far inside "
              "it.\n")
    md += ["| channel | blind | payload B/vector | bit errors / bits | delta | cos | on grid | verdict |",
           "|---|:---:|---:|---:|---:|---:|---:|---|"]
    for name, c in channels:
        if c["bit_errors"] == 0:
            ber = f"0 / {c['bits_tested']:.2e} (BER < {ek.zero_event_bound(c['bits_tested']):.1e})"
        else:
            ber = f"{c['bit_errors']} / {c['bits_tested']:.2e} (BER {c['bit_errors'] / c['bits_tested']:.1e})"
        md.append(f"| {name} | {'yes' if c['blind'] else 'no'} | {c['payload_bytes']} | {ber} | {c['delta_mean']:.2g} | "
                  f"{c['cos_mean']:.6f} | {c['on_native_grid']:.2f} | {summary['verdicts'][name]['text']} |")
    for stat, label in (("a_plus", "A+"), ("a_fold", "Af")):
        md.append(f"\n**{label}**\n")
        md += ["| channel " + head, "|---|" + sep]
        for name, _ in channels:
            md.append(f"| {name} | " + " | ".join(_cell(table.get((name, d)), stat) for d in detectors) + " |")

    md.append("\n## 4. Fixed false-positive rates\n")
    supported = sorted({alpha for r in summary["table"] for alpha in r["fixed_fpr"]}, key=float, reverse=True)
    md.append("Threshold: the conformal quantile of the calibration scores (one-sided), or one such quantile in each tail at half "
              f"the level (two-sided). A level is reported only with at least {cfg.FPR_SUPPORT} / alpha calibration vectors and as "
              "many clean test vectors. False-positive rates relevant to a store of millions of vectors (1e-4 and below) cannot be "
              "evaluated on a corpus of this size.\n")
    partial_levels: dict[str, int] = {}
    for r in summary["table"]:
        partial_levels.update(r.get("fixed_fpr_partial", {}))
    unsupported = [f"{a:g}" for a in cfg.FPR_LEVELS if f"{a:g}" not in supported and f"{a:g}" not in partial_levels]
    if unsupported:
        md.append(f"Not supported here (about {sizes['cal']} calibration and {sizes['test']} test vectors): alpha = "
                  + ", ".join(unsupported) + ".\n")
    for alpha, k in partial_levels.items():
        md.append(f"alpha = {alpha}: the folds of {k} of {summary['n_splits']} splits support it (fold sizes vary with the seed); a "
                  "level is reported only when every split does.\n")
    for alpha in supported:
        for side, label in (("one", "one-sided"), ("two", "two-sided")):
            md.append(f"**alpha = {alpha}, {label}**: realised false-positive rate on clean test vectors, then detection rate per "
                      "channel, each with its 95% interval (threshold recomputed in every bootstrap replicate)\n")
            md += ["| " + head, "|---|" + sep]
            any_cond = channels[0][0] if channels else next(iter(cond))
            cells = []
            for d in detectors:
                point = table[(any_cond, d)]["fixed_fpr"][alpha][side]
                cells.append(f"{point['fpr']:.3f} [{point['fpr_interval'][0]:.3f}, {point['fpr_interval'][1]:.3f}]")
            md.append("| *clean (realised FPR)* | " + " | ".join(cells) + " |")
            for name, _ in channels:
                cells = []
                for d in detectors:
                    point = table[(name, d)]["fixed_fpr"][alpha][side]
                    cells.append(f"{point['tpr']:.2f} [{point['tpr_interval'][0]:.2f}, {point['tpr_interval'][1]:.2f}]")
                md.append(f"| {name} | " + " | ".join(cells) + " |")
            md.append("")

    md.append("\n## 5. Pooled detection\n")
    if summary["pooled_requested"]:
        md.append("An auditor of a store sees many vectors. Cells: fraction of "
                  f"{cfg.POOLED_BATCHES} random batches of N vectors that a two-sided Mann-Whitney test / a Kolmogorov-Smirnov test "
                  f"of nominal level {cfg.POOLED_ALPHA:g} rejects against the clean calibration scores, mean over splits. The first "
                  "row is the same audit on batches of *clean* test vectors: it is the level the audit actually has here "
                  "(calibration and test documents differ), and a detection rate means something only where it is well above it. "
                  "Every vector of a batch is modified. Batches are drawn without replacement from the test fold, so a size above "
                  "the fold is not run.\n")
        for size in summary["pooled_unsupported"]:
            md.append(f"**N = {size}**: not run; it needs {size} test vectors and a split has about {sizes['test']}.\n")
        for size in summary["pooled_sizes"]:
            md.append(f"**N = {size}**\n")
            md += ["| " + head, "|---|" + sep]
            md.append("| *clean batches (realised level)* | "
                      + " | ".join(_rate_pair(summary["null"][d]["pooled"], str(size), digits=3) for d in detectors) + " |")
            for name, _ in channels:
                md.append(f"| {name} | " + " | ".join(_rate_pair(table[(name, d)]["pooled"], str(size)) for d in detectors) + " |")
            md.append("")
    else:
        md.append("Not run (`--no-pooled`).\n")

    md.append("\n## 6. Null controls\n")
    md.append("Clean calibration scores against clean test scores (A+; 0.50 when documents are exchangeable). A value away from "
              "0.50 is how much documents differ from each other in that score. It is the noise floor of the comparisons with "
              "calibration scores (sections 4 and 5), not of sections 1 to 3, which compare test records with each other.\n")
    md += ["| " + head, "|---|" + sep]
    cells = []
    for d in detectors:
        item = summary["null"][d]
        cells.append(_spread(item["a_plus"], *item["interval"], "[{}, {}]") if item["interval"]
                     else _spread(item["a_plus"], item["a_plus_splits"][0], item["a_plus_splits"][2], "({}–{})"))
    md.append("| *calibration vs test* | " + " | ".join(cells) + " |")
    md.append(f"\nPaired sign-flip permutation p-values ({cfg.N_PERMUTATIONS} permutations, units as blocks, statistic: mean over "
              "splits) are in `cells.csv` for every cell (`p_plus`, `p_fold`), and the smallest one of each channel reported as at "
              "chance is in `summary.json`. They test the sharp hypothesis that the edit changes no score at all. In this paired "
              "design the test rejects at differences in A+ of a few ten-thousandths, far inside the equivalence margin, so a "
              "small p-value next to an \"at chance\" verdict is not a contradiction.")
    md.append(f"\nRun time: {summary['seconds']:.0f} s wall clock with {summary['jobs']} worker(s); "
              f"{summary['split_seconds_mean']:.0f} s per split on one core (mean).")
    (out_dir / "report.md").write_text("\n".join(md) + "\n")


def write_cells(out_dir: Path, summary: dict) -> None:
    """Every (condition, detector) as one CSV row."""
    with (out_dir / "cells.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "family", "delta_mean", "detector", "n_splits", "n_splits_defined", "a_plus", "a_plus_lo",
                         "a_plus_hi", "a_fold", "a_fold_lo", "a_fold_hi", "a_plus_split_min", "a_plus_split_max", "identical",
                         "degenerate", "detected_single", "how", "detected_family", "at_chance", "p_plus", "p_fold"])
        primary = f"{cfg.DETECTION_LEVEL:g}"
        for r in summary["table"]:
            c = summary["conditions"][r["condition"]]
            iv = r["interval"] or {"a_plus": ["", ""], "a_fold": ["", ""]}
            decision = r.get("decision", {}).get(primary, {})
            writer.writerow([r["condition"], c["family"], f"{c['delta_mean']:.6g}", r["detector"], r["n_splits"],
                             r.get("n_splits_defined", r["n_splits"]), f"{r['a_plus']:.4f}", *iv["a_plus"], f"{r['a_fold']:.4f}",
                             *iv["a_fold"], r["a_plus_splits"][0], r["a_plus_splits"][2], r["identical"], r.get("degenerate", ""),
                             decision.get("detected", ""), decision.get("how", ""), r.get("decision_family", {}).get("detected", ""),
                             decision.get("at_chance", ""), f"{r['p_plus']:.4g}", f"{r['p_fold']:.4g}"])


def _json_safe(value: object) -> object:
    """Infinite and undefined numbers as strings / null, so that the file is strict JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


# --- main ------------------------------------------------------------------------


def run(args: argparse.Namespace) -> int:
    if args.store_precision and args.normalize != "l2":
        # otherwise only the modified rows would be rounded and every detector would see the cast, not the edit
        raise SystemExit("--store-precision needs --normalize l2 (it is the type the normalised vectors are stored in)")
    emb = np.load(args.embeddings).astype(np.float64)
    if args.normalize == "l2":
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        if args.store_precision:
            emb = ch.to_precision(emb, args.store_precision)
    precision = ch.native_precision(emb)
    groups, unit = load_groups(args, emb)
    n, dim = emb.shape
    n_units = int(np.unique(groups).size) if args.split_mode == "document" else n
    if args.split_mode == "chunk":
        unit = "chunk"
    scale = cfg.SCALES[args.scale]
    n_splits = args.splits or scale["n_splits"]
    n_bootstrap = args.bootstrap or scale["n_bootstrap"]
    overrides = ", ".join(f"{k} = {v}" for k, v in (("splits", args.splits), ("bootstrap replicates", args.bootstrap)) if v)
    log.info("%s: %d x %d, %d units (%s), native precision %s, %d splits x %d replicates", args.label, n, dim, n_units, unit,
             precision, n_splits, n_bootstrap)

    jobs = max(1, min(args.jobs, n_splits))
    # what the store holds: float32 unless the vectors need more (then they are kept as they are)
    storage = None if precision == "f64" else (args.store_precision or cfg.STORE_PRECISION)
    _STATE.update(emb=emb, groups=groups, args=args, precision=precision, storage=storage, n_bootstrap=n_bootstrap,
                  use_division=not args.no_division, threads=1 if jobs > 1 else None)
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

    agg = aggregate(per_split, n_units, seed=0)
    res = resolution(agg)
    rows = {(r["condition"], r["detector"]): r for r in agg["table"]}
    verdicts = {name: verdict([rows[(name, d)] for d in agg["names"]])
                for name, c in agg["conditions"].items() if c["family"] in CHANNEL_FAMILIES}
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "results" / "detection" / args.label / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp": timestamp, "label": args.label, "protocol_version": cfg.PROTOCOL_VERSION,
        "embeddings": str(args.embeddings), "normalize": args.normalize, "store_precision": args.store_precision,
        "storage": storage,
        "n_vectors": n, "dim": dim, "n_units": n_units, "unit": unit, "split_mode": args.split_mode,
        "scale": args.scale, "n_splits": n_splits, "n_bootstrap": n_bootstrap, "overrides": overrides,
        "max_fit": args.max_fit, "max_cal": args.max_cal, "max_test": args.max_test,
        "sizes": {k: float(np.mean([s["sizes"][k] for s in per_split])) for k in per_split[0]["sizes"]},
        "detectors": agg["names"], "partial_detectors": agg["partial_detectors"],
        "not_applicable": {name: why for s in per_split for name, why in s["not_applicable"].items()
                           if name not in agg["names"] and name not in agg["partial_detectors"]},
        "protect_splits": int(sum(s["protect"] for s in per_split)),
        "pooled_sizes": agg["pooled_sizes"],
        "pooled_unsupported": [] if args.no_pooled else [size for size in cfg.POOLED_SIZES if size not in agg["pooled_sizes"]],
        "pooled_requested": not args.no_pooled,
        "clean_facts": clean_facts(emb, precision),
        "config": cfg.as_dict(), "git": cfg.git_state(PROJECT_ROOT),
        "jobs": jobs, "seconds": seconds, "split_seconds_mean": float(np.mean([s["seconds"] for s in per_split])),
        "conditions": agg["conditions"], "resolution": res, "verdicts": verdicts, "null": agg["null"], "table": agg["table"],
    }
    summary["sizes"] = {k: round(v) for k, v in summary["sizes"].items()}
    write_cells(out_dir, summary)
    write_report(out_dir, summary)
    (out_dir / "summary.json").write_text(json.dumps(_json_safe(summary), indent=1, allow_nan=False))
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
    parser.add_argument("--max-fit", type=int, default=None, dest="max_fit")
    parser.add_argument("--max-cal", type=int, default=None, dest="max_cal")
    parser.add_argument("--max-test", type=int, default=None, dest="max_test")
    parser.add_argument("--jobs", type=int, default=1, help="Splits evaluated in parallel (one thread each).")
    parser.add_argument("--skip-legacy", action="store_true", dest="skip_legacy")
    parser.add_argument("--no-protect", action="store_true", dest="no_protect", help="Do not run the `protect` encoders.")
    parser.add_argument("--no-division", action="store_true", dest="no_division",
                        help="Do not run the half-precision division detector even where it applies.")
    parser.add_argument("--no-pooled", action="store_true", dest="no_pooled", help="Skip pooled detection.")
    parser.add_argument("--splits", type=int, default=None, help="Override the number of splits (smoke tests; recorded as a deviation).")
    parser.add_argument("--bootstrap", type=int, default=None, help="Override the bootstrap replicates (recorded as a deviation).")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
