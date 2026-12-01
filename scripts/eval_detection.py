#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Detector resolution versus channel operating points.

Two questions, one protocol (``analysis/evalkit.py``):

1. *How small a change can each detector resolve?* Payload-free perturbation
   classes are applied at a grid of relative displacements
   ``delta = ||v' - v|| / ||v||`` and every detector's two-sided AUC is
   recorded. The smallest ``delta`` a detector separates reliably is its
   resolution ``delta*``. A channel is to be read against the class with its
   own noise shape: ``multiplicative`` for low-bit, ``dense_rotation`` for
   the arc channel, ``gaussian`` (isotropic noise) for QIM.
2. *Where do real channels operate?* The channels of
   ``steganography/channels.py`` are run at several operating points with a
   distinct random payload per vector; capacity, bit error rate after the
   storage round trip, displacement and the same detector AUCs are recorded.
   The arc and QIM points are run by three encoders: ``naive``; ``skip``,
   which leaves the least-variable coordinates of its covers untouched; and
   ``protect``, which in addition keeps the projection on the
   smallest-variance directions of its covers fixed
   (``ProtectedSubspace``). ``protect`` needs more cover vectors than
   dimensions and is omitted otherwise.

A per-vector AUC says little about a store of many vectors, so the report
also gives, for every channel row and detector, the per-vector deflection
``d'`` and the number of vectors at which a test on the mean score reaches
90% power at a 5% false-positive rate (``analysis.evalkit.pooled_power``).

Detectors: the set of ``analysis.evalkit.default_detectors`` and, when the
embeddings are float16-exact and ``analysis/detectors/arithmetic.py`` is
present, the half-precision division invariant (``division``).

The settings of the original paper (absolute noise levels, the library
defaults of ``EmbeddingObfuscator``) are included as labelled rows so the old
tables can be read against the new axis.

Splits are by source document (train / calibration / test), repeated over
``--splits`` seeds. Output: ``results/detection/<label>/<timestamp>/``.

Examples::

    python scripts/eval_detection.py --label openai_sample \\
        --embeddings results/empirical/20260505_144136/embeddings_baseline.npy \\
        --sample-chunks results/empirical/20260505_144136/sample_chunks.json

    python scripts/eval_detection.py --label nfcorpus_nomic_l2 --normalize l2 \\
        --embeddings data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy \\
        --chunks data/corpora/chunks_nfcorpus.jsonl --splits 5 --max-train 3000 --max-test 2000
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis import evalkit as ek  # noqa: E402
from steganography import channels as ch  # noqa: E402
from steganography.obfuscation import EmbeddingObfuscator  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("eval_detection")

DELTAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
PERTURBATIONS = ["gaussian", "shared_offset", "scaling", "sparse_rotation", "multiplicative", "dense_rotation"]
# Rows added after the first version of this script (these perturbation kinds and the
# "protect" encoders) draw from a second random stream, so that the rows of earlier
# runs are reproduced exactly whether or not the added rows are present.
ADDED_PERTURBATIONS = ("multiplicative", "dense_rotation")
RESOLUTION_AUC = 0.75
KEY = "eval-detection-key"
POOLED_FPR = 0.05
POOLED_POWER = 0.9  # the power at which analysis.evalkit.summarise reports n_for_power_90
POOLED_DRAWS = 2000
RESOLVED_Z = 2.0  # a shift of the mean score counts as resolved from this |z| (mean over splits) upwards
DETECTOR_ORDER = ["iforest", "ocsvm", "knn", "mahalanobis", "diag", "lowvar", "minor", "norm", "grid", "division"]


def load_groups(args: argparse.Namespace, n: int) -> np.ndarray:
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
    return groups


def stats_for(clean: np.ndarray, modified: np.ndarray) -> dict:
    cos = np.einsum("ij,ij->i", clean, modified) / (np.linalg.norm(clean, axis=1) * np.linalg.norm(modified, axis=1))
    return {
        "delta_mean": float(ch.relative_displacement(clean, modified).mean()),
        "cos_mean": float(cos.mean()),
    }


def detector_factories(seed: int, precision: str, use_division: bool = True) -> dict:
    """The standard detector set, plus the division invariant where it applies and is available."""
    factories = ek.default_detectors(seed)
    if use_division and precision == "f16":
        try:
            from analysis.detectors.arithmetic import HalfPrecisionDivisionDetector
        except ImportError:
            log.info("analysis/detectors/arithmetic.py is not available: no `division` detector")
        else:
            factories["division"] = HalfPrecisionDivisionDetector
    return factories


def channel_points(
    dim: int,
    precision: str,
    skip: tuple[int, ...] = (),
    protect: np.ndarray | None = None,
) -> list[tuple[str, dict, ch.Channel, str]]:
    """(name, description, channel, storage precision) for every operating point.

    ``skip`` is the set of near-constant coordinates the informed encoders
    leave untouched; the same arc and QIM points are also run without it
    ("naive") to show what a per-coordinate test catches. ``protect`` is an
    array of directions (rows); when given, each arc and QIM point is run a
    third time inside their orthogonal complement ("protect"). It should
    contain the axes of ``skip`` (``channels.axis_directions``) as well as
    the minor directions, because the wrapped channel cannot exclude
    coordinates itself. The wrapped channels work in float64 and are rounded
    by the store, so QIM does its norm compensation before that rounding.
    """
    half = dim // 2
    n_protected = 0 if protect is None else int(np.atleast_2d(protect).shape[0])
    points: list[tuple[str, dict, ch.Channel, str]] = []
    # the original full-circle encoder at the fractions of pairs used in the paper's Table 9
    for frac_name, frac in (("3.4%", 52 / 1536), ("13%", 205 / 1536), ("27%", 410 / 1536), ("100%", 1.0)):
        k = max(1, round(frac * half))
        points.append((
            f"arc eps=pi b=10 pairs={frac_name}",
            {"family": "arc_givens", "eps": math.pi, "bits": 10, "pairs": k, "note": "original full-circle encoder"},
            ch.ArcGivensChannel(bits_per_pair=10, eps=math.pi, num_pairs=k, gray=False), "f32",
        ))
    for eps, bits, store in ((0.005, 10, "f32"), (0.02, 10, "f32"), (0.05, 5, precision), (0.2, 7, precision)):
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
    for delta_rel, levels in ((0.005, 2), (0.01, 4), (0.02, 4), (0.05, 16)):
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
    low_k = {"f16": (1, 2, 3, 4, 5, 6), "f32": (4, 8, 12, 14, 16), "f64": (16, 24, 32)}[precision]
    for k in low_k:
        points.append((
            f"low-bit k={k} at {precision}",
            {"family": "low_bit", "k": k},
            ch.LowBitChannel(k=k, precision=precision), precision,
        ))
    if precision == "f16":
        # the naive variant: edit float32 low bits of a model whose output is float16-exact
        points.append((
            "low-bit k=8 at f32 (off the model's grid)",
            {"family": "low_bit", "k": 8, "note": "ignores the model's precision grid"},
            ch.LowBitChannel(k=8, precision="f32"), "f32",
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


def run(args: argparse.Namespace) -> int:
    emb = np.load(args.embeddings).astype(np.float64)
    groups = load_groups(args, emb.shape[0])
    raw_norms = np.linalg.norm(emb, axis=1)
    if args.normalize == "l2":
        emb = emb / raw_norms[:, None]
        if args.store_precision:
            emb = ch.to_precision(emb, args.store_precision)
    precision = ch.native_precision(emb)
    n, dim = emb.shape
    log.info("%s: %d x %d, %d documents, native precision %s, norm %.4f +- %.2e", args.label, n, dim,
             np.unique(groups).size, precision, np.linalg.norm(emb, axis=1).mean(), np.linalg.norm(emb, axis=1).std())

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "results" / "detection" / args.label / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[ek.ConditionResult] = []
    meta: dict[str, dict] = {}
    minor_active: list[bool] = []
    minor_k = 0
    protect_splits = 0
    detector_names: list[str] = []

    def record(name: str, info: dict, clean: np.ndarray, modified: np.ndarray, fitted: ek.FittedSplit) -> None:
        entry = meta.setdefault(name, {**info, "per_split": []})
        entry["per_split"].append({**stats_for(clean, modified), "on_native_grid": float(ch.on_grid(modified, precision).mean())
                                   if precision != "f64" else 1.0, **info.get("_split_extra", {})})
        results.extend(ek.score_condition(fitted, name, modified, pooled_fpr=POOLED_FPR, pooled_draws=POOLED_DRAWS))

    for seed in range(args.splits):
        t0 = time.perf_counter()
        factories = detector_factories(seed, precision, use_division=not args.no_division)
        fitted = ek.fit_split(emb, groups, seed, factories, max_train=args.max_train, max_test=args.max_test)
        detector_names = list(fitted.detectors)
        test_idx = fitted.split.test
        test = emb[test_idx]
        rng = np.random.default_rng(1000 + seed)
        rng_added = np.random.default_rng(3000 + seed)  # see ADDED_PERTURBATIONS
        minor_active.append(not fitted.detectors["minor"].underdetermined_)
        minor_k = int(fitted.detectors["minor"].n_directions)
        log.info("split %d: train=%d cal=%d test=%d (fit %.1fs)%s", seed, fitted.split.train.size, fitted.split.cal.size,
                 test_idx.size, time.perf_counter() - t0,
                 "" if minor_active[-1] else "; `minor` is inactive (no more training vectors than dimensions)")

        record("clean (null)", {"family": "null"}, test, test.copy(), fitted)
        for kind in PERTURBATIONS:
            source = rng_added if kind in ADDED_PERTURBATIONS else rng
            for delta in DELTAS:
                modified = ch.perturb(test, kind, delta, source)
                record(f"{kind} delta={delta:g}", {"family": "perturbation", "kind": kind, "delta_target": delta}, test, modified, fitted)
        if not args.skip_legacy:
            for name, modified in legacy_conditions(test):
                record(name, {"family": "legacy"}, test, modified, fitted)
        # The sender estimates the near-constant coordinates, and the minor directions, from its
        # own covers (the test vectors), never from the detector's training set.
        skip = ch.low_variance_coordinates(test, args.skip_coords)
        protect = None
        if args.protect_directions > 0 and test.shape[0] > dim:
            protect = np.vstack([ch.axis_directions(dim, skip), ch.minor_directions(test, args.protect_directions)])
            protect_splits += 1
        for name, info, channel, store in channel_points(dim, precision, skip, protect):
            cap = channel.capacity_bits(dim)
            payload = ch.random_payload(rng_added if info.get("encoder") == "protect" else rng, test.shape[0], cap)
            stego = ch.to_precision(ch.encode_batch(channel, test, payload, KEY, record_ids=test_idx), store)
            decoded = ch.decode_batch(channel, stego, KEY, record_ids=test_idx, covers=None if channel.blind else test)
            info = {**info, "capacity_bytes": cap // 8, "blind": channel.blind, "storage": store,
                    "_split_extra": {"ber": ch.bit_error_rate(payload, decoded)}}
            record(name, info, test, stego, fitted)
        log.info("split %d done in %.1fs (%d conditions)", seed, time.perf_counter() - t0, len(meta))

    table = ek.summarise(results)
    conditions = {}
    for name, entry in meta.items():
        per = entry.pop("per_split")
        entry.pop("_split_extra", None)
        conditions[name] = {**entry, **{k: float(np.mean([p[k] for p in per])) for k in per[0]}}
    summary = {
        "timestamp": timestamp, "label": args.label, "embeddings": str(args.embeddings), "normalize": args.normalize,
        "n_vectors": n, "dim": dim, "n_documents": int(np.unique(groups).size), "native_precision": precision,
        "raw_norm_mean": float(raw_norms.mean()), "raw_norm_std": float(raw_norms.std()),
        "splits": args.splits, "max_train": args.max_train, "max_test": args.max_test,
        "split_fractions": [0.4, 0.2, 0.4], "deltas": DELTAS, "resolution_auc": RESOLUTION_AUC,
        "perturbations": PERTURBATIONS, "skip_coords": args.skip_coords,
        "protect_directions": args.protect_directions, "protect_splits": protect_splits,
        "detectors": detector_names, "minor_n_directions": minor_k, "minor_active_splits": int(sum(minor_active)),
        "pooled": {"sizes": list(ek.POOLED_SIZES), "target_fpr": POOLED_FPR, "power": POOLED_POWER, "n_draws": POOLED_DRAWS,
                   "resolved_z": RESOLVED_Z},
        "conditions": conditions, "table": table,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_report(out_dir, summary)
    log.info("wrote %s", out_dir)
    return 0


def _cell(row: dict | None) -> str:
    if row is None:
        return "—"
    return f"{row['auc_two_sided_mean']:.2f}±{row['auc_two_sided_sd']:.2f}"


def _value_and_error(value: float, error: float) -> str:
    """``value±error`` with one number format for both, chosen from the size of the value."""
    spec = ".0f" if abs(value) >= 100.0 else ".2f" if abs(value) >= 0.005 else ".0e"
    return f"{'+' if value > 0 else ''}{value:{spec}}±{error:{spec}}"


def _pooled_cell(row: dict | None, sizes: list[int]) -> str:
    """``d' ± s.e. / N90`` for one (condition, detector); see the legend in ``write_report``."""
    if row is None or "pooled_power_mean" not in row:
        return "—"
    d, se, z, n90 = row["deflection_mean"], row["deflection_se_mean"], row["shift_z_mean"], row["n_for_power_90"]
    if d is None:
        # The clean score is constant in some split and the modified one is not: any deviation is
        # evidence, whatever its z-score, and the power curve says how many vectors show one.
        shown, positive, resolved = "inf", row["pooled_power_mean"][str(sizes[-1])] > 0.5, True
    elif d == 0.0 and se == 0.0:
        return "0 / –"
    else:
        shown, positive = _value_and_error(d, se), d > 0.0
        resolved = z is None or abs(z) >= RESOLVED_Z
    if not resolved:
        return f"{shown} / n.s."
    if not positive:
        return f"{shown} / –"
    if n90 is None:
        return f"{shown} / >{sizes[-1]}"
    if n90 <= sizes[0]:
        return f"{shown} / ≤{sizes[0]}"
    return f"{shown} / {float(f'{n90:.2g}'):.0f}"


def write_report(out_dir: Path, summary: dict) -> None:
    table = {(r["condition"], r["detector"]): r for r in summary["table"]}
    detectors = sorted({r["detector"] for r in summary["table"]},
                       key=lambda d: (DETECTOR_ORDER.index(d) if d in DETECTOR_ORDER else len(DETECTOR_ORDER), d))
    cond = summary["conditions"]
    any_row = summary["table"][0]
    md = [f"# Detector resolution and channel operating points: `{summary['label']}`\n"]
    md.append(f"- Embeddings: `{summary['embeddings']}` ({summary['n_vectors']} x {summary['dim']}, "
              f"{summary['n_documents']} documents), normalisation: {summary['normalize']}, "
              f"native precision: {summary['native_precision']}, raw norm {summary['raw_norm_mean']:.3f} ± {summary['raw_norm_std']:.1e}")
    md.append(f"- Protocol: {summary['splits']} document-level splits (train/cal/test = 40/20/40); per split about "
              f"{any_row['n_train']} train, {any_row['n_cal']} calibration, {any_row['n_test']} test vectors")
    md.append("- Cells: two-sided AUC, mean ± s.d. over splits (0.50 = chance). `norm`, `grid` and `lowvar` are format "
              "invariants; `diag` is a per-coordinate z-score; `minor` is the largest z-score over the "
              f"{summary['minor_n_directions']} smallest-variance directions of the training covariance.")
    if summary["minor_active_splits"] < summary["splits"]:
        md.append(f"- **`minor` is inactive in {summary['splits'] - summary['minor_active_splits']} of {summary['splits']} "
                  f"splits**: it needs more training vectors than dimensions ({any_row['n_train']} vectors, {summary['dim']} "
                  "dimensions here). It then scores every vector zero, so its 0.50 is \"not run\", not \"not detected\".")
    if "division" in detectors:
        md.append("- `division` is the half-precision division invariant (`analysis/detectors/arithmetic.py`): it needs no "
                  "training data, and it holds only for vectors stored bit for bit as the model returned them.")
    elif summary["native_precision"] == "f16":
        md.append("- The `division` detector was not run (module absent or `--no-division`).")
    md.append(f"- Encoders marked `skip` leave the {summary['skip_coords']} least-variable coordinates of their own covers "
              "untouched; `naive` ones do not.")
    if summary["protect_splits"]:
        md.append(f"- Encoders marked `protect` also keep the projection on the {summary['protect_directions']} smallest-variance "
                  "directions of their own covers fixed (`ProtectedSubspace`); they compute in float64 and are rounded by the "
                  "store. Their decoder is given the sender's direction array as well as the key, so `blind` and the BER of "
                  f"these rows hold for a receiver with that side information. Run in {summary['protect_splits']} of "
                  f"{summary['splits']} splits.\n")
    elif summary["protect_directions"] > 0:
        md.append("- No `protect` encoder rows: estimating minor directions needs more cover (test) vectors than dimensions "
                  f"({any_row['n_test']} vectors, {summary['dim']} dimensions here).\n")
    else:
        md.append("- No `protect` encoder rows (`--protect-directions 0`).\n")

    head = "| condition | delta | cos | " + " | ".join(detectors) + " |"
    sep = "|---|---:|---:|" + "---:|" * len(detectors)

    md.append("## 1. Payload-free perturbations by relative displacement\n")
    md += [head, sep]
    for name, c in cond.items():
        if c["family"] in ("null", "perturbation"):
            cells = " | ".join(_cell(table.get((name, d))) for d in detectors)
            md.append(f"| {name} | {c['delta_mean']:.2g} | {c['cos_mean']:.6f} | {cells} |")

    md.append("\n### Detector resolution\n")
    md.append(f"Smallest tested delta at which the mean two-sided AUC reaches {summary['resolution_auc']}:\n")
    md += ["| perturbation | " + " | ".join(detectors) + " |", "|---|" + "---:|" * len(detectors)]
    for kind in summary.get("perturbations", PERTURBATIONS):
        cells = []
        for d in detectors:
            hit = [c["delta_mean"] for name, c in cond.items() if c.get("kind") == kind
                   and table[(name, d)]["auc_two_sided_mean"] >= summary["resolution_auc"]]
            cells.append(f"{min(hit):.2g}" if hit else "none")
        md.append(f"| {kind} | " + " | ".join(cells) + " |")
    md.append("\nRead a channel against the class with its noise shape: `multiplicative` for low-bit, `dense_rotation` for "
              "arc, `gaussian` for QIM.")

    legacy = [(name, c) for name, c in cond.items() if c["family"] == "legacy"]
    if legacy:
        md.append("\n## 2. The original paper's settings on the same axis\n")
        md.append("One-sided AUC is what the original tables report; two-sided is shown next to it.\n")
        md += ["| setting | delta | cos | " + " | ".join(f"{d} 1s / 2s" for d in detectors) + " |", sep]
        for name, c in legacy:
            cells = []
            for d in detectors:
                r = table[(name, d)]
                cells.append(f"{r['auc_one_sided_mean']:.2f} / {r['auc_two_sided_mean']:.2f}")
            md.append(f"| {name} | {c['delta_mean']:.2g} | {c['cos_mean']:.3f} | " + " | ".join(cells) + " |")

    md.append("\n## 3. Channels\n")
    md.append("Distinct random payload per vector; BER is measured after rounding to the storage precision, over all test vectors.\n")
    md += ["| channel | blind | bytes/vector | BER | delta | cos | on grid | " + " | ".join(detectors) + " |",
           "|---|:---:|---:|---:|---:|---:|---:|" + "---:|" * len(detectors)]
    for name, c in cond.items():
        if c["family"] in ("arc_givens", "qim", "low_bit"):
            cells = " | ".join(_cell(table.get((name, d))) for d in detectors)
            md.append(f"| {name} | {'yes' if c['blind'] else 'no'} | {c['capacity_bytes']} | {c['ber']:.1e} | {c['delta_mean']:.2g} | "
                      f"{c['cos_mean']:.6f} | {c['on_native_grid']:.2f} | {cells} |")

    pooled = summary.get("pooled")
    if pooled:
        sizes = pooled["sizes"]
        md.append("\n## 4. Pooled detection\n")
        md.append("An auditor of a store sees many vectors, not one. Cells: per-vector deflection `d'` = (mean modified score − "
                  "mean clean score) / s.d. of the clean score, two-sided scores, mean over splits ± its mean within-split "
                  f"standard error; then the number of vectors at which a test on the mean score reaches {pooled['power']:.0%} power "
                  f"at a {pooled['target_fpr']:.0%} false-positive rate, read off the mean power curve over splits at batch sizes "
                  f"{', '.join(str(n) for n in sizes)} ({pooled['n_draws']} resampled batches each).\n")
        md.append(f"- `n.s.`: the shift of the mean score is within {pooled['resolved_z']:g} of its own standard errors of zero "
                  f"(paired z-score, mean over splits). With about {any_row['n_test']} test vectors per split nothing smaller is "
                  "resolved, and no vector count is given: the power curve would extrapolate sampling noise. The standard error "
                  "shown is that of `d'`, which also carries the uncertainty of the clean spread.")
        md.append(f"- `>{sizes[-1]}`: resolved, but the power target is not reached at the largest size; `≤{sizes[0]}`: reached at "
                  "the smallest. `–`: the modified scores are *closer* to the calibration median than clean ones (negative `d'`), "
                  "against which a one-sided test on the mean has no power. `inf`: the clean score is constant.")
        md.append("- The counts assume a batch in which every vector is modified, independent records, and an auditor who knows "
                  "the clean distribution of the batch mean; sizes beyond the number of test vectors resample those vectors. "
                  "For a normal batch mean the count is about 8.6 / d'².\n")
        md += ["| channel | " + " | ".join(detectors) + " |", "|---|" + "---:|" * len(detectors)]
        for name, c in cond.items():
            if c["family"] in ("null", "arc_givens", "qim", "low_bit"):
                md.append(f"| {name} | " + " | ".join(_pooled_cell(table.get((name, d)), sizes) for d in detectors) + " |")
    (out_dir / "report.md").write_text("\n".join(md) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--chunks", type=Path, help="chunks_<corpus>.jsonl from embed_corpora.py")
    parser.add_argument("--sample-chunks", type=Path, dest="sample_chunks", help="sample_chunks.json from build_sample_chunks.py")
    parser.add_argument("--normalize", choices=["none", "l2"], default="none")
    parser.add_argument("--store-precision", choices=["f16", "f32"], default=None, dest="store_precision",
                        help="With --normalize l2: round normalised vectors to this precision (what a float32 store holds).")
    parser.add_argument("--splits", type=int, default=20)
    parser.add_argument("--max-train", type=int, default=None, dest="max_train")
    parser.add_argument("--max-test", type=int, default=None, dest="max_test")
    parser.add_argument("--skip-legacy", action="store_true", dest="skip_legacy")
    parser.add_argument("--skip-coords", type=int, default=8, dest="skip_coords",
                        help="Number of least-variable coordinates the informed encoders leave untouched.")
    parser.add_argument("--protect-directions", type=int, default=8, dest="protect_directions",
                        help="Number of smallest-variance directions of its covers the `protect` encoders keep fixed "
                             "(0 disables them; they also need more test vectors than dimensions).")
    parser.add_argument("--no-division", action="store_true", dest="no_division",
                        help="Do not run the half-precision division detector even where it applies.")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
