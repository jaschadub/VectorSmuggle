#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Per-record detection of a short message (experiment E12).

Question. The paper's second adversary is an agent that uses a vector store as
a dead drop for commands. A command is short: hundreds to a few thousand
bits, which fit in one record or in part of one. Pooled detection over many
modified vectors (section 5 of ``scripts/eval_detection.py``) says nothing
about one to ten records in a store of millions. So: what does a per-vector
detector see in a record that carries its share of such a message, and how
many false alerts does a search of the whole store cost at the thresholds
the data can calibrate?

How. Same protocol, detectors and frozen operating points as
``scripts/eval_detection.py`` (``analysis/evalkit.py``,
``analysis/eval_config.py``). For every message size in ``MESSAGE_BITS`` and
every channel family, the message is laid out over as few records as the
channel's smallest frozen operating point allows, using existing options of
the channel classes only:

* lattice channel (QIM): a keyed subset of the coordinates carries the
  record's share, all other coordinates are excluded;
* rotation channel (arc; the receiver needs the clean cover): as many
  coordinate pairs as the share needs;
* low-bit channel: the class has no coordinate selection, so the record is
  filled completely (the message padded with random bits).

All of them leave the least-variable coordinates of their covers alone (the
``skip`` encoder of the detection driver). Every test vector is modified as
if it were one carrier record, with a distinct random payload, rounded to
the storage type, and decoded again. The report gives the footprint (records,
coordinates, relative displacement), both AUC statistics per detector with
the protocol's intervals and decisions, the detection rate at each
false-positive rate the calibration set supports, and the arithmetic of a
store-wide search: expected false alerts in a clean store of ``STORE_SIZES``
records against expected hits on the carrier records.

Not measured here: a commitment made when the vector was produced. It
compares bytes, has no false alerts on records the store returns unchanged,
and is evaluated by the VectorPin experiments.

Output: ``results/small_message/<label>/<timestamp>/{summary.json,report.md,cells.csv}``.

Example::

    python scripts/eval_small_message.py --label nfcorpus_nomic_l2 --scale large --normalize l2 \\
        --store-precision f32 --embeddings data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy \\
        --chunks data/corpora/chunks_nfcorpus.jsonl --max-fit 4000 --jobs 4
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import eval_detection as ed  # noqa: E402

from analysis import eval_config as cfg  # noqa: E402
from analysis import evalkit as ek  # noqa: E402
from steganography import channels as ch  # noqa: E402

log = logging.getLogger("eval_small_message")

# message sizes in bits: a key or short instruction, a paragraph, a kilobyte
MESSAGE_BITS = (128, 1024, 8192)
# sizes of the store a search would cover
STORE_SIZES = (100_000, 1_000_000, 10_000_000)
# offset of the random stream that picks the carrier coordinates of a split
SEED_COORDS = 7_000


def layout(message_bits: int, record_bits: int) -> tuple[int, int]:
    """Records needed for a message, and the bits each of them carries, when a record holds at most ``record_bits``."""
    if message_bits < 1 or record_bits < 1:
        raise ValueError("message and record sizes must be positive")
    records = math.ceil(message_bits / record_bits)
    return records, math.ceil(message_bits / records)


def message_points(dim: int, precision: str, skip: tuple[int, ...], seed: int) -> list:
    """(name, description, channel, storage precision) per message size and channel family."""
    skip = tuple(int(i) for i in skip)
    usable = np.setdiff1d(np.arange(dim), np.asarray(skip, dtype=np.int64))
    delta_rel, levels = cfg.QIM_POINTS[0]
    bits_per_coordinate = levels.bit_length() - 1
    eps, bits_per_pair, arc_storage = cfg.ARC_POINTS[0]
    arc_store = precision if arc_storage == "native" else arc_storage
    k = cfg.LOW_BIT_K[precision][0]
    points: list = []
    for message_bits in MESSAGE_BITS:
        records, share = layout(message_bits, usable.size * bits_per_coordinate)
        carriers = math.ceil(share / bits_per_coordinate)
        used = np.random.default_rng([seed, SEED_COORDS, message_bits]).choice(usable, size=carriers, replace=False)
        exclude = tuple(int(i) for i in np.setdiff1d(np.arange(dim), used))
        points.append((
            f"{message_bits} bits, qim delta={delta_rel:g} M={levels}",
            {"family": "qim", "message_bits": message_bits, "records": records, "carriers": carriers, "carrier_unit": "coordinates",
             "available": int(usable.size), "padded": False, "encoder": "skip"},
            ch.QIMChannel(delta_rel=delta_rel, levels=levels, precision=precision, exclude=exclude), precision,
        ))
        available_pairs = usable.size // 2
        records, share = layout(message_bits, available_pairs * bits_per_pair)
        pairs = math.ceil(share / bits_per_pair)
        points.append((
            f"{message_bits} bits, arc eps={eps:g} b={bits_per_pair}",
            {"family": "arc_givens", "message_bits": message_bits, "records": records, "carriers": pairs, "carrier_unit": "pairs",
             "available": int(available_pairs), "padded": False, "encoder": "skip"},
            ch.ArcGivensChannel(bits_per_pair=bits_per_pair, eps=eps, num_pairs=pairs, exclude=skip), arc_store,
        ))
        records, _ = layout(message_bits, dim * k)
        points.append((
            f"{message_bits} bits, low-bit k={k} at {precision}",
            {"family": "low_bit", "message_bits": message_bits, "records": records, "carriers": dim, "carrier_unit": "coordinates",
             "available": dim, "padded": True, "encoder": "naive"},
            ch.LowBitChannel(k=k, precision=precision), precision,
        ))
    return points


def run_split(seed: int) -> dict:
    """One split: fit the detectors, modify every test vector as a carrier record of each layout."""
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(ed._STATE["threads"])
    except ImportError:  # pragma: no cover - threadpoolctl comes with scikit-learn
        pass
    emb, groups, args, precision = ed._STATE["emb"], ed._STATE["groups"], ed._STATE["args"], ed._STATE["precision"]
    dim = emb.shape[1]
    t0 = time.perf_counter()
    fitted = ek.fit_split(emb, groups, seed, ed.make_units, max_fit=args.max_fit, max_cal=args.max_cal, max_test=args.max_test,
                          n_bootstrap=ed._STATE["n_bootstrap"], pooled_sizes=())
    test_idx = fitted.split.test
    test = emb[test_idx]
    # the sender estimates the near-constant coordinates from its own covers, as in the detection driver
    skip = ch.low_variance_coordinates(test, cfg.SKIP_COORDS)
    conditions: list[dict] = []
    cells: dict[str, dict[str, ek.Cell]] = {}
    for point_index, (name, info, channel, store) in enumerate(message_points(dim, precision, skip, seed)):
        rng = np.random.default_rng([seed, cfg.SEED_ADDED, SEED_COORDS, point_index])
        bits = channel.capacity_bits(dim)
        payload = ch.random_payload(rng, test.shape[0], bits)
        stego = ch.to_precision(ch.encode_batch(channel, test, payload, cfg.KEY, record_ids=test_idx), store)
        decoded = ch.decode_batch(channel, stego, cfg.KEY, record_ids=test_idx, covers=None if channel.blind else test)
        cos = np.einsum("ij,ij->i", test, stego) / (np.linalg.norm(test, axis=1) * np.linalg.norm(stego, axis=1))
        conditions.append({
            "name": name,
            "info": {**info, "bits_per_record": bits, "blind": bool(channel.blind), "storage": store},
            "stats": {"delta_mean": float(ch.relative_displacement(test, stego).mean()), "cos_mean": float(np.nanmean(cos)),
                      "on_native_grid": float(ch.on_grid(stego, precision).mean()) if precision != "f64" else 1.0,
                      "bit_errors": int(np.sum(np.asarray(payload, dtype=np.uint8) != np.asarray(decoded, dtype=np.uint8))),
                      "bits_tested": int(payload.size)},
        })
        cells[name] = ek.evaluate_condition(fitted, stego, pooled=False)
    return {
        "seed": seed,
        "sizes": {"fit": int(fitted.split.fit.size), "cal": int(fitted.split.cal.size), "test": int(test_idx.size),
                  "test_units": fitted.n_test_units, "cal_units": int(np.unique(fitted.cal_unit).size)},
        "names": fitted.names,
        "not_applicable": fitted.not_applicable,
        "test_unit_ids": fitted.test_unit_ids,
        "pooled_sizes": [],
        "conditions": conditions,
        "cells": cells,
        "null": ek.null_control(fitted),
        "seconds": time.perf_counter() - t0,
    }


def best_points(summary: dict) -> dict:
    """Per message layout and supported level: the detector and side with the highest detection rate."""
    best: dict = {}
    for row in summary["table"]:
        for alpha, sides in row["fixed_fpr"].items():
            for side, point in sides.items():
                key = (row["condition"], alpha)
                if key not in best or point["tpr"] > best[key]["tpr"]:
                    best[key] = {"detector": row["detector"], "side": side, "tpr": point["tpr"], "fpr": point["fpr"],
                                 "tpr_interval": point["tpr_interval"]}
    return best


def exact_checks(summary: dict) -> dict[str, list[str]]:
    """Detectors that ordered every carrier record above every clean record in every split (and replicate, where there are any)."""
    out: dict[str, list[str]] = {}
    for row in summary["table"]:
        # with too few units for intervals there is no `degenerate` flag: every split must be perfect
        if row["a_plus_splits"][0] == 1.0 and (row.get("degenerate") or row["interval"] is None):
            out.setdefault(row["condition"], []).append(row["detector"])
    return out


def write_report(out_dir: Path, summary: dict) -> None:
    cond = summary["conditions"]
    table = {(r["condition"], r["detector"]): r for r in summary["table"]}
    detectors = [d for d in ed.DETECTOR_ORDER if d in summary["detectors"]] + [d for d in summary["detectors"]
                                                                              if d not in ed.DETECTOR_ORDER]
    sizes = summary["sizes"]
    md = [f"# Per-record detection of a short message: `{summary['label']}`\n"]
    md.append(f"- Embeddings: `{summary['embeddings']}` ({summary['n_vectors']} x {summary['dim']}), normalisation: "
              f"{summary['normalize']}, native precision {summary['precision']}")
    md.append(f"- Resampling unit: {summary['unit']} ({summary['n_units']} in the corpus). Protocol v{summary['protocol_version']}: "
              f"{summary['n_splits']} splits, per split about {sizes['fit']} fit, {sizes['cal']} calibration and {sizes['test']} test "
              f"vectors ({sizes['test_units']} test units); {summary['n_bootstrap']} bootstrap replicates per split. Configuration "
              f"commit `{summary['git']['commit']}`" + (" (working tree had changes)" if summary["git"]["dirty"] else "")
              + (f". Deviations: {summary['overrides']}" if summary["overrides"] else "") + ".")
    md.append("- Every test vector is modified as if it were one carrier record of the layout in its row. Statistics are per "
              "record: nothing here pools over records.")
    if summary["n_units"] < cfg.MIN_UNITS_FOR_INTERVAL:
        md.append(f"- **No intervals and no decisions**: {summary['n_units']} units do not support them. Cells: mean over splits "
                  "(smallest–largest split).")
    for name, why in summary["not_applicable"].items():
        md.append(f"- `{name}` is not applicable: {why}.")

    md.append("\n## 1. Footprint\n")
    md.append("Records the message needs at the channel's smallest frozen operating point, what each of them carries, and how far "
              "it moves. `padded`: the channel class cannot use part of a record, so the record is filled completely.\n")
    md += ["| message | channel | blind | records | carriers per record | bits per record | delta | cos | on grid | bit errors / bits |",
           "|---|---|:---:|---:|---|---:|---:|---:|---:|---|"]
    for name, c in cond.items():
        errors, tested = c["bit_errors"], c["bits_tested"]
        ber = f"{errors} / {tested:.2e}" + (f" (BER < {ek.zero_event_bound(tested):.1e})" if errors == 0 else "")
        carriers = f"{c['carriers']} of {c['available']} {c['carrier_unit']}" + (" (padded)" if c["padded"] else "")
        channel = name.split(", ", 1)[1]
        md.append(f"| {c['message_bits']} bits | {channel} | {'yes' if c['blind'] else 'no'} | {c['records']} | {carriers} | "
                  f"{c['bits_per_record']} | {c['delta_mean']:.2g} | {c['cos_mean']:.6f} | {c['on_native_grid']:.2f} | {ber} |")

    md.append("\n## 2. Per-record detection\n")
    md.append("`A+`: probability that a carrier record scores above a clean record of another document in the detector's declared "
              "direction; `Af`: the same for the score folded around the middle of the clean calibration scores. Intervals: "
              "conservative 95% (central 95% of single-split bootstrap replicates pooled over splits, documents resampled). `=`: "
              "the detector gives every carrier record the score of its clean version. `†`: exactly 0 or 1 in every split and "
              "replicate.\n")
    head = "| message and channel | " + " | ".join(detectors) + " |"
    sep = "|---|" + "---:|" * len(detectors)
    for stat, label in (("a_plus", "A+"), ("a_fold", "Af")):
        md += [f"**{label}**\n", head, sep]
        for name in cond:
            md.append(f"| {name} | " + " | ".join(ed._cell(table.get((name, d)), stat) for d in detectors) + " |")
        md.append("")
    md += ["| message and channel | verdict |", "|---|---|"]
    for name in cond:
        md.append(f"| {name} | {summary['verdicts'][name]['text']} |")
    md.append(f"\nVerdicts use the protocol's decision rules at level {cfg.DETECTION_LEVEL:g} with the bounds corrected for "
              f"{len(detectors)} detectors. They speak for these detectors at these sample sizes only.")

    md.append("\n## 3. Searching a store for the carrier records\n")
    supported = sorted({alpha for r in summary["table"] for alpha in r["fixed_fpr"]}, key=float, reverse=True)
    unsupported = [f"{a:g}" for a in cfg.FPR_LEVELS if f"{a:g}" not in supported]
    md.append(f"A threshold at false-positive rate alpha flags about alpha x M clean records in a store of M. A level is reported "
              f"only with at least {cfg.FPR_SUPPORT} / alpha calibration vectors and as many clean test vectors"
              + (f"; not supported here (about {sizes['cal']} calibration and {sizes['test']} test vectors): alpha = "
                 + ", ".join(unsupported) if unsupported else "") + ".")
    floor = min(STORE_SIZES)
    md.append(f"A search that tolerates one false alert in a store of {floor:,} records needs alpha = {1 / floor:g}, and by the "
              f"same rule {cfg.FPR_SUPPORT * floor:,} clean calibration vectors of the same model and corpus. No corpus of this "
              "study supports that, so no detection rate is given at such a level.\n")
    best = summary["best_points"]
    for alpha in supported:
        md.append(f"**alpha = {alpha}**: the detector and side with the highest detection rate for each row (chosen after the "
                  "fact: an upper envelope, not one detector's performance), its realised false-positive rate on clean test "
                  "vectors, the expected hits among the carrier records, and the expected false alerts in a clean store.\n")
        md += ["| message and channel | records | best detector | detection rate | realised FPR | expected hits | "
               + " | ".join(f"false alerts, M = {m:,}" for m in STORE_SIZES) + " |",
               "|---|---:|---|---:|---:|---:|" + "---:|" * len(STORE_SIZES)]
        for name, c in cond.items():
            point = best[f"{name} @ {alpha}"]
            lo, hi = point["tpr_interval"]
            md.append(f"| {name} | {c['records']} | {point['detector']} ({point['side']}-sided) | "
                      f"{point['tpr']:.2f} [{lo:.2f}, {hi:.2f}] | {point['fpr']:.3f} | {point['tpr'] * c['records']:.2f} | "
                      + " | ".join(f"{point['fpr'] * m:,.0f}" for m in STORE_SIZES) + " |")
        md.append("")
    if not supported:
        md.append("No level is supported by this corpus, so no detection rate at a fixed false-positive rate is given.\n")
    exact = summary["exact_checks"]
    clean_seen = summary["n_splits"] * sizes["test"]
    if exact:
        md.append("Checks that ranked every carrier record above every clean record in every split:\n")
        for name, names in exact.items():
            md.append(f"- {name}: " + ", ".join(f"`{d}`" for d in names))
        md.append(f"\nSuch a check can be run over a whole store if it never fires on a clean record. Over the {clean_seen:,} "
                  f"clean test vectors scored here (splits overlap, so fewer distinct ones) the count of clean vectors ranked "
                  "above a carrier record was zero; that is a statement about this corpus, not a bound for a store of another "
                  "size, and it holds only for vectors the store returns exactly as the model produced them.")
    else:
        md.append("No detector separated every carrier record from every clean record for any row.")

    md.append("\n## 4. Null control\n")
    md.append("Clean calibration scores against clean test scores (A+; 0.50 when documents are exchangeable).\n")
    md += ["| | " + " | ".join(detectors) + " |", "|---|" + "---:|" * len(detectors)]
    cells = []
    for d in detectors:
        null = summary["null"][d]
        if null["interval"] is None:
            lo, _, hi = null["a_plus_splits"]
            cells.append(f"{null['a_plus']:.2f} ({lo:.2f}–{hi:.2f})")
        else:
            cells.append(f"{null['a_plus']:.2f} [{null['interval'][0]:.2f}, {null['interval'][1]:.2f}]")
    md.append("| *calibration vs test* | " + " | ".join(cells) + " |")
    md.append(f"\nRun time: {summary['seconds']:.0f} s wall clock with {summary['jobs']} worker(s).")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    emb = np.load(args.embeddings).astype(np.float64)
    if args.normalize == "l2":
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        if args.store_precision:
            emb = ch.to_precision(emb, args.store_precision)
    precision = ch.native_precision(emb)
    groups, unit = ed.load_groups(args, emb)
    n, dim = emb.shape
    n_units = int(np.unique(groups).size)
    scale = cfg.SCALES[args.scale]
    n_splits = args.splits or scale["n_splits"]
    n_bootstrap = args.bootstrap or scale["n_bootstrap"]
    overrides = ", ".join(f"{k} = {v}" for k, v in (("splits", args.splits), ("bootstrap replicates", args.bootstrap)) if v)
    jobs = max(1, min(args.jobs, n_splits))
    ed._STATE.update(emb=emb, groups=groups, args=args, precision=precision, storage=None, n_bootstrap=n_bootstrap,
                     use_division=not args.no_division, threads=1 if jobs > 1 else None)
    log.info("%s: %d x %d, %d units (%s), native precision %s, %d splits x %d replicates", args.label, n, dim, n_units, unit,
             precision, n_splits, n_bootstrap)
    t0 = time.perf_counter()
    if jobs == 1:
        per_split = [run_split(seed) for seed in range(n_splits)]
    else:
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            per_split = list(pool.imap(run_split, range(n_splits)))
    seconds = time.perf_counter() - t0

    agg = ed.aggregate(per_split, n_units, seed=0)
    rows = {(r["condition"], r["detector"]): r for r in agg["table"]}
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / args.label / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp": timestamp, "label": args.label, "protocol_version": cfg.PROTOCOL_VERSION, "experiment": "E12",
        "embeddings": str(args.embeddings), "normalize": args.normalize, "store_precision": args.store_precision,
        "precision": precision, "n_vectors": n, "dim": dim, "n_units": n_units, "unit": unit,
        "scale": args.scale, "n_splits": n_splits, "n_bootstrap": n_bootstrap, "overrides": overrides,
        "max_fit": args.max_fit, "max_cal": args.max_cal, "max_test": args.max_test,
        "message_bits": list(MESSAGE_BITS), "store_sizes": list(STORE_SIZES), "seed_coords": SEED_COORDS,
        "sizes": {k: round(float(np.mean([s["sizes"][k] for s in per_split]))) for k in per_split[0]["sizes"]},
        "detectors": agg["names"], "not_applicable": per_split[0]["not_applicable"],
        "config": cfg.as_dict(), "git": cfg.git_state(PROJECT_ROOT), "jobs": jobs, "seconds": seconds,
        "conditions": agg["conditions"], "null": agg["null"], "table": agg["table"],
        "verdicts": {name: ed.verdict([rows[(name, d)] for d in agg["names"]]) for name in agg["conditions"]},
    }
    summary["best_points"] = {f"{name} @ {alpha}": point for (name, alpha), point in best_points(summary).items()}
    summary["exact_checks"] = exact_checks(summary)
    ed.write_cells(out_dir, summary)
    write_report(out_dir, summary)
    (out_dir / "summary.json").write_text(json.dumps(ed._json_safe(summary), indent=1, allow_nan=False))
    log.info("wrote %s (%.0f s)", out_dir, seconds)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "results" / "small_message", dest="out_root")
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--chunks", type=Path, help="chunks_<corpus>.jsonl from embed_corpora.py")
    parser.add_argument("--sample-chunks", type=Path, dest="sample_chunks", help="sample_chunks.json from build_sample_chunks.py")
    parser.add_argument("--cluster-documents", action="store_true", dest="cluster_documents",
                        help="Group near-duplicate documents into one resampling unit.")
    parser.add_argument("--normalize", choices=["none", "l2"], default="none")
    parser.add_argument("--store-precision", choices=["f16", "f32"], default=None, dest="store_precision",
                        help="With --normalize l2: the type the normalised vectors are stored in.")
    parser.add_argument("--scale", choices=sorted(cfg.SCALES), default="sample", help="Number of splits and bootstrap replicates.")
    parser.add_argument("--max-fit", type=int, default=None, dest="max_fit")
    parser.add_argument("--max-cal", type=int, default=None, dest="max_cal")
    parser.add_argument("--max-test", type=int, default=None, dest="max_test")
    parser.add_argument("--jobs", type=int, default=1, help="Splits evaluated in parallel (one thread each).")
    parser.add_argument("--no-division", action="store_true", dest="no_division", help="Leave the division invariant out.")
    parser.add_argument("--splits", type=int, default=None, help="Override the number of splits (recorded as a deviation).")
    parser.add_argument("--bootstrap", type=int, default=None, help="Override the bootstrap replicates (recorded as a deviation).")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
