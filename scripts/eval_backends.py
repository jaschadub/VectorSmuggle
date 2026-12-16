#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""What a vector engine returns for a vector it was given, and which channels survive it (experiment E7).

Question. The payload figures of the channels in ``steganography/channels.py``
are measured on arrays in memory. A real store sits between the writer and
the reader, and it may hand back something else than it was given: another
type, a normalised vector, a rounded or quantised one. So, for every engine
and collection configuration: what does a read by id return for what was
written (same type? same bits? normalised?), does it change again when the
returned vectors are written back, and what is the bit error rate of every
channel decoded from what came back? Every payload statement of the paper is
conditional on this table.

How. Engines are driven through ``vector_backends/engines.py``, which hands
each native client the float32 array it is given and normalises nothing. The
collection configurations are ``engines.STANDARD_CONFIGS``: a cosine and a
dot-product (or L2) collection where the engine has both, and quantised
configurations with and without retained originals. For each of two inputs
(``--normalize both``, the default),

* ``raw`` (``--normalize none``): the model output as it is in the embeddings file,
* ``unit`` (``--normalize l2``): the same vectors L2-normalised and stored as float32,

``--n`` records are drawn from the file, and one collection per
configuration receives them clean and once more per channel operating
point: the frozen points of ``analysis/eval_config.py``, built by
``channel_points`` of ``scripts/eval_detection.py`` (same row names), for the
input's native precision and for float32 and float16 storage. Every stego
vector carries its own random payload and has its own record id, which is
also the per-record nonce of the blind channels. Then:

1. every record is read back by id through the engine's native client and
   compared with what was written: the type returned, the number of vectors
   that are bit-exact (as returned, and after narrowing the returned numbers
   to float32), the largest absolute difference, whether vectors off unit
   norm came back normalised;
2. every channel is decoded from the returned values: blind channels from
   the returned values and the record id alone, the rotation channel with
   the sender's cover vector, which its receiver needs anyway. Bit errors
   are counted over all vectors; with none seen the 95% upper bound
   ``1 - 0.05 ** (1 / bits)`` is given;
3. the returned vectors are written unchanged into a second collection of the
   same configuration (what a migration or a restore does; ``--rewrite-mode
   inplace`` upserts them into the same collection instead), read back and
   compared with the first read, and the channels are decoded again;
4. for stores that keep only codes, the size of the code in bits per vector
   is reported: no reader of such a store recovers more than that per vector.

No vector is normalised or cast by this script or by the engine wrapper,
with one exception that every affected row names: collections whose client
accepts only the storage type (``harness cast`` column).

Each engine is optional. One that cannot start (library or image missing,
container not ready in time) is recorded with the reason and skipped, and so
is a configuration an engine refuses. Containers are started one at a time
from images already present, bound to 127.0.0.1, with a memory limit, under
a name starting with ``vsb-``, and removed afterwards, also on failure
(a run that was killed outright can leave one behind: the next run then
skips the container engines and says why; ``--remove-leftovers`` removes
containers with that name prefix first).

Output: ``results/backends/<label>/<timestamp>/{summary.json,report.md}``,
rewritten after every engine so that a run that is stopped keeps what it has.

Examples::

    python scripts/eval_backends.py --label sample_nomic --engines embedded --n 68 \\
        --embeddings data/corpora/emb_sample_nomic-embed-text_latest.npy

    python scripts/eval_backends.py --label nfcorpus_nomic \\
        --embeddings data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy --chunks data/corpora/chunks_nfcorpus.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import platform
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis import eval_config as cfg  # noqa: E402
from analysis import evalkit as ek  # noqa: E402
from steganography import channels as ch  # noqa: E402
from vector_backends import engines as eg  # noqa: E402


def _load_detection_driver():
    """``scripts/eval_detection.py`` as a module (``scripts`` is not a package)."""
    name = "eval_detection"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / "eval_detection.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# its ``channel_points`` is used unchanged, so a row here and the row of the same name there are the same channel
detection = _load_detection_driver()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("eval_backends")
# client libraries that report every request or their own start-up at INFO
for _noisy in ("faiss.loader", "httpx", "urllib3", "chromadb", "weaviate", "pymilvus"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
# this client logs every refused connection with a traceback while its server is still starting
logging.getLogger("opensearch").setLevel(logging.CRITICAL)

# --- constants of this experiment (all of them are written into summary.json) ---

EXPERIMENT = "backends"
# records per group (the clean vectors, and each channel operating point) in every collection
N_RECORDS = 200
# cover vectors of the same file from which the sender estimates near-constant coordinates and minor directions
POOL_SIZE = 4000
SEED = 0
# offsets of the random streams (added to the seed)
SEED_SELECT = 50_000
SEED_POOL = 51_000
# the two inputs: the model output as it is, and the same vectors L2-normalised and stored as float32
INPUT_VARIANTS = ("raw", "unit")
# values of --normalize and the inputs they select
NORMALIZE = {"none": ("raw",), "l2": ("unit",), "both": INPUT_VARIANTS}
# storage types whose frozen operating points are run; "native" is the precision of the input vectors
POINT_PRECISIONS = ("native", "f32", "f16")
ENCODERS = ("original", "naive", "skip", "protect")
FAMILIES = ("arc_givens", "qim", "low_bit")
REWRITE_MODES = ("new", "inplace")
# containers: name prefix, CPU limit and relative CPU weight (Docker's default weight is 1024)
CONTAINER_PREFIX = "vsb-"
CONTAINER_CPUS = 2.0
CONTAINER_CPU_SHARES = 256
# A written vector counts as "off unit norm" when its norm differs from 1 by more than UNIT_TOL (ten times what
# float32 rounding leaves), and as "returned normalised" when what came back is at least 1 / NORMALISED_RATIO times
# closer to the written vector scaled to unit length than to the written vector itself.
UNIT_TOL = 1e-6
NORMALISED_RATIO = 0.1
# estimated memory of this process (bytes) above which the run is refused: reduce --n
MEMORY_BUDGET = 2.5e9
_WIDTHS = ("f16", "f32", "f64")
_WIDTH_NAMES = {"f16": "float16", "f32": "float32", "f64": "float64"}


# --- inputs --------------------------------------------------------------------


@dataclass
class Group:
    """The records of one collection that share a channel operating point (or carry nothing: ``clean``)."""

    name: str
    info: dict
    channel: Any
    ids: list[str]
    payload: np.ndarray | None
    start: int
    stop: int


@dataclass
class Variant:
    """One input (``raw`` or ``unit``): its cover vectors, everything written for it, and how it splits into groups."""

    name: str
    covers: np.ndarray
    precision: str
    written: np.ndarray
    metadata: list[str]
    groups: list[Group] = field(default_factory=list)
    facts: dict = field(default_factory=dict)

    @property
    def ids(self) -> list[str]:
        return [i for g in self.groups for i in g.ids]


def select_rows(total: int, n: int, pool: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows written to the engines, and the rows the sender estimates its exclusions from (a superset)."""
    if n < 1:
        raise ValueError("at least one record is needed")
    n = min(n, total)
    rows = np.sort(np.random.default_rng([seed, SEED_SELECT]).choice(total, size=n, replace=False))
    extra = np.random.default_rng([seed, SEED_POOL]).choice(total, size=min(max(pool, 0), total), replace=False)
    return rows, np.unique(np.concatenate([rows, extra]))


def as_float32_values(x: np.ndarray) -> tuple[np.ndarray, bool]:
    """``x`` as float64 numbers that float32 holds exactly, and whether a cast was needed to get there."""
    x = np.asarray(x, dtype=np.float64)
    narrowed = x.astype(np.float32).astype(np.float64)
    return narrowed, not np.array_equal(narrowed, x)


def input_vectors(emb: np.ndarray, variant: str) -> tuple[np.ndarray, bool]:
    """The vectors of one input as float32 values (held in float64), and whether the file's values had to be cast."""
    emb = np.asarray(emb, dtype=np.float64)
    if variant == "raw":
        return as_float32_values(emb)
    if variant == "unit":
        return as_float32_values(emb / np.linalg.norm(emb, axis=1, keepdims=True))[0], False
    raise ValueError(f"unknown input {variant!r} (expected one of {INPUT_VARIANTS})")


def build_points(dim: int, native: str, skip: tuple[int, ...], protect: np.ndarray | None, precisions: tuple[str, ...],
                 encoders: tuple[str, ...], families: tuple[str, ...]) -> list[tuple[str, dict, Any, str]]:
    """The frozen operating points for several storage types, without repeats.

    ``channel_points`` of the detection driver gives the points of one
    precision. Its rows for the input's native precision are the rows of the
    detection tables; the rows of another precision are the same frozen
    settings applied by a sender who targets a store of that type. A point
    that only repeats the channel and storage type of an earlier one under
    another name is left out.
    """
    resolved: list[str] = []
    for p in precisions:
        p = native if p == "native" else p
        if p not in _WIDTHS[:2]:
            raise ValueError(f"no operating points for storage type {p!r}")
        if p not in resolved:
            resolved.append(p)
    points: list[tuple[str, dict, Any, str]] = []
    names: set[str] = set()
    settings: set[tuple[str, str]] = set()
    for p in resolved:
        for name, info, channel, store in detection.channel_points(dim, p, skip, protect):
            if info["family"] not in families or info.get("encoder", "naive") not in encoders or name in names:
                continue
            # a wrapped channel has no value-based repr; its name already carries everything
            setting = (name if isinstance(channel, ch.ProtectedSubspace) else repr(channel), store)
            if setting in settings:
                continue
            names.add(name)
            settings.add(setting)
            points.append((name, {**info, "points_of": p, "native_points": p == native}, channel, store))
    return points


def build_variant(name: str, covers: np.ndarray, pool: np.ndarray, args: argparse.Namespace) -> Variant:
    """Encode every operating point over the covers of one input; nothing here depends on an engine."""
    n, dim = covers.shape
    precision = ch.native_precision(pool)
    skip = ch.low_variance_coordinates(pool, cfg.SKIP_COORDS)
    protect, protect_note = None, None
    if "protect" in args.encoders:
        room = len(skip) + cfg.PROTECT_DIRECTIONS <= dim - 2
        if cfg.PROTECT_DIRECTIONS > 0 and pool.shape[0] > dim and room:
            protect = np.vstack([ch.axis_directions(dim, skip), ch.minor_directions(pool, cfg.PROTECT_DIRECTIONS)])
        else:
            protect_note = f"the `protect` encoders need more cover vectors than dimensions ({pool.shape[0]} for {dim})"
    points = build_points(dim, precision, skip, protect, args.point_precisions, args.encoders, args.families)
    norms = np.linalg.norm(covers, axis=1)
    groups = [Group("clean", {"family": "clean", "storage": precision}, None, eg.make_ids(n, f"{name}/clean"), None, 0, n)]
    blocks = [covers.astype(np.float32)]
    t0 = time.perf_counter()
    for index, (point_name, info, channel, store) in enumerate(points):
        ids = eg.make_ids(n, f"{name}/{point_name}")
        bits = int(channel.capacity_bits(dim))
        payload = ch.random_payload(np.random.default_rng([args.seed, cfg.SEED_ADDED, INPUT_VARIANTS.index(name), index]), n, bits)
        stego = ch.to_precision(ch.encode_batch(channel, covers, payload, cfg.KEY, record_ids=ids), store)
        decoded = ch.decode_batch(channel, stego, cfg.KEY, record_ids=ids, covers=None if channel.blind else covers)
        info = {**info, "payload_bits": bits, "blind": bool(channel.blind), "storage": store,
                "delta_mean": float(ch.relative_displacement(covers, stego).mean()),
                "reference": {"bits": int(payload.size), "errors": count_errors(payload, decoded)}}
        start = len(groups) * n
        groups.append(Group(point_name, info, channel, ids, payload, start, start + n))
        blocks.append(stego.astype(np.float32))
    written = np.ascontiguousarray(np.concatenate(blocks, axis=0))
    metadata = [f"{g}:{i}" for g in range(len(groups)) for i in range(n)]
    facts = {"native_precision": precision, "norm": [float(norms.min()), float(norms.max())], "n": n, "dim": dim,
             "n_groups": len(groups), "records": int(written.shape[0]), "skip": [int(i) for i in skip],
             "protected_directions": 0 if protect is None else int(protect.shape[0]), "protect_note": protect_note,
             "estimated_from": int(pool.shape[0]), "encode_seconds": time.perf_counter() - t0}
    return Variant(name=name, covers=covers, precision=precision, written=written, metadata=metadata, groups=groups, facts=facts)


# --- comparison of what came back with what was written -----------------------------


def count_errors(sent: np.ndarray, received: np.ndarray) -> int:
    return int(np.sum(np.asarray(sent, dtype=np.uint8) != np.asarray(received, dtype=np.uint8)))


def compare(reference: np.ndarray, returned: np.ndarray) -> dict:
    """Counts and extremes that say what came back for a block of vectors.

    ``reference`` holds the numbers that were handed to the engine (or, for
    the re-write step, the numbers of the first read), ``returned`` the
    numbers the client gave back; both as float64, which holds every
    float16, float32 and float64 value exactly. A vector is *bit-exact as
    returned* when every returned number has the bit pattern of the
    reference number, and *bit-exact as float32* when that holds after both
    are narrowed to float32 (a client that parses the decimal text of a
    float32 into a float64 passes the second test only).
    """
    w = np.ascontiguousarray(np.atleast_2d(reference), dtype=np.float64)
    r = np.ascontiguousarray(np.atleast_2d(returned), dtype=np.float64)
    if w.shape != r.shape:
        raise ValueError(f"{r.shape} returned for {w.shape} written")
    with np.errstate(over="ignore", invalid="ignore"):
        w32, r32 = w.astype(np.float32), r.astype(np.float32)
    exact = np.all(w.view(np.uint64) == r.view(np.uint64), axis=1)
    exact32 = np.all(w32.view(np.uint32) == r32.view(np.uint32), axis=1)
    nw, nr = np.linalg.norm(w, axis=1), np.linalg.norm(r, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        direction = np.linalg.norm(r / nr[:, None] - w / nw[:, None], axis=1)
        relative = np.linalg.norm(r - w, axis=1) / nw
    direction = np.where(np.isfinite(direction), direction, np.inf)
    relative = np.where(np.isfinite(relative), relative, np.inf)
    off_unit = np.abs(nw - 1.0) > UNIT_TOL
    with np.errstate(divide="ignore", invalid="ignore"):
        to_unit = np.linalg.norm(r - w / nw[:, None], axis=1)
    to_unit = np.where(np.isfinite(to_unit), to_unit, np.inf)
    normalised = off_unit & (to_unit <= NORMALISED_RATIO * np.linalg.norm(r - w, axis=1))
    with np.errstate(over="ignore"):
        w16 = w.astype(np.float16).astype(np.float64)
    changes16 = np.any(w16 != w, axis=1)
    narrowed = r32.astype(np.float64)
    deviation = np.abs(nw - 1.0)
    return {
        "n": int(w.shape[0]),
        "exact_as_returned": int(exact.sum()),
        "exact_as_float32": int(exact32.sum()),
        "max_abs_diff": float(np.max(np.abs(r - w), initial=0.0)),
        "max_abs_diff_float32": float(np.max(np.abs(narrowed - w32.astype(np.float64)), initial=0.0)),
        "reference_width": ch.native_precision(w),
        "returned_width": ch.native_precision(r),
        "narrowed_width": ch.native_precision(narrowed),
        "norm_reference": [float(nw.min()), float(nw.max())],
        "norm_returned": [float(nr.min()), float(nr.max())],
        "off_unit": int(off_unit.sum()),
        "normalised": int(normalised.sum()),
        "float16_would_change": int(changes16.sum()),
        "rounded_to_float16": int((changes16 & np.all(narrowed == w16, axis=1)).sum()),
        "direction_change_max": float(direction.max()),
        "relative_change_max": float(relative.max()),
        # how far from unit norm a written vector was: the largest such distance among the vectors returned with their
        # float32 bits, and the smallest among those returned normalised (None when there is no such vector)
        "unit_distance_kept_max": float(deviation[exact32].max()) if exact32.any() else None,
        "unit_distance_normalised_min": float(deviation[normalised].min()) if normalised.any() else None,
    }


def merge_stats(blocks: list[dict]) -> dict:
    """``compare`` results of several blocks as one."""
    if not blocks:
        raise ValueError("nothing to merge")
    out = {key: sum(b[key] for b in blocks)
           for key in ("n", "exact_as_returned", "exact_as_float32", "off_unit", "normalised", "float16_would_change",
                       "rounded_to_float16")}
    for key in ("max_abs_diff", "max_abs_diff_float32", "direction_change_max", "relative_change_max"):
        out[key] = max(b[key] for b in blocks)
    for key in ("reference_width", "returned_width", "narrowed_width"):
        out[key] = max((b[key] for b in blocks), key=_WIDTHS.index)
    for key, pick in (("unit_distance_kept_max", max), ("unit_distance_normalised_min", min)):
        values = [b[key] for b in blocks if b[key] is not None]
        out[key] = pick(values) if values else None
    for key in ("norm_reference", "norm_returned"):
        out[key] = [min(b[key][0] for b in blocks), max(b[key][1] for b in blocks)]
    return out


def describe_transform(s: dict) -> str:
    """One phrase for a ``compare`` result: what the store did to the vectors."""
    n = s["n"]
    if s["exact_as_returned"] == n:
        return "returned bit for bit"
    if s["exact_as_float32"] == n:
        return "same float32 values, delivered as other float64 numbers"
    parts = []
    if s["off_unit"] and s["normalised"] == s["off_unit"]:
        parts.append("normalised to unit length")
    elif s["normalised"]:
        parts.append(f"normalised to unit length for {s['normalised']} of {s['off_unit']} vectors off unit norm")
    if s["narrowed_width"] == "f16" and s["reference_width"] != "f16":
        parts.append("rounded to float16" if s["rounded_to_float16"] == s["float16_would_change"] and not parts
                     else "returned on the float16 grid")
    changed = n - s["exact_as_float32"]
    tail = f"{changed} of {n} vectors changed, direction by up to {s['direction_change_max']:.1e}"
    return "; ".join([*parts, tail])


def normalised_text(s: dict) -> str:
    if s["off_unit"] == 0:
        return "n/a (unit norm written)"
    if s["normalised"] == s["off_unit"]:
        return f"yes ({s['normalised']} / {s['off_unit']})"
    if s["normalised"] == 0:
        return f"no (0 / {s['off_unit']})"
    return f"partly ({s['normalised']} / {s['off_unit']})"


def brief(s: dict) -> dict:
    """The fields of a ``compare`` result that are kept per group (the collection keeps all of them)."""
    return {key: s[key] for key in ("n", "exact_as_returned", "exact_as_float32", "max_abs_diff", "off_unit", "normalised")}


def decode_group(group: Group, returned: np.ndarray, covers: np.ndarray) -> dict:
    """Bit errors of one channel decoded from the returned values (blind) or from them and the sender's covers."""
    decoded = ch.decode_batch(group.channel, returned, cfg.KEY, record_ids=group.ids, covers=None if group.channel.blind else covers)
    return {"bits": int(group.payload.size), "errors": count_errors(group.payload, decoded)}


# --- one collection ---------------------------------------------------------------


def _plain(value: object) -> object:
    """Engine descriptions as JSON values (anything else is shown as text)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return str(value)


def read_groups(engine: eg.Engine, collection: str, variant: Variant) -> tuple[list[np.ndarray], str, int]:
    """Every group read back by id: the returned values, the native type, and the number of metadata mismatches."""
    blocks, native, mismatches = [], "nothing returned", 0
    for g in variant.groups:
        got = engine.read(collection, g.ids)
        native = got.native_type
        blocks.append(np.asarray(got.vectors, dtype=np.float64))
        mismatches += sum(a != b for a, b in zip(got.metadata, variant.metadata[g.start:g.stop], strict=True))
    return blocks, native, mismatches


def run_collection(engine: eg.Engine, config: eg.EngineConfig, variant: Variant, collection: str, rewrite_mode: str) -> dict:
    """Write, read, compare, decode, write back, read, compare, decode: one configuration with one input."""
    dim = variant.covers.shape[1]
    ids = variant.ids
    t0 = time.perf_counter()
    live: list[str] = []
    try:
        live.append(collection)
        engine.create(collection, dim, config.metric, **config.options)
        engine.write(collection, ids, variant.written, variant.metadata)
        engine.finalize(collection)
        first, native, mismatches = read_groups(engine, collection, variant)
        described = _plain(engine.describe(collection))
        write_seconds = time.perf_counter() - t0

        # what is written back is what came back; an engine that takes float32 gets the returned numbers as float32
        back = np.concatenate(first, axis=0)
        with np.errstate(over="ignore", invalid="ignore"):
            back32 = back.astype(np.float32)
        rewrite_cast = None if np.array_equal(back32.astype(np.float64), back) else "float32"
        del back
        target = collection
        if rewrite_mode == "new":
            engine.drop(collection)
            live.remove(collection)
            target = collection + "b"
            live.append(target)
            engine.create(target, dim, config.metric, **config.options)
        engine.write(target, ids, back32, variant.metadata)
        engine.finalize(target)
        again, native_again, mismatches_again = read_groups(engine, target, variant)
        described_again = _plain(engine.describe(target))
    finally:
        for name in live:
            try:
                engine.drop(name)
            except Exception as e:  # noqa: BLE001 - cleaning up must not hide the result or the first error
                log.warning("could not drop %s: %s", name, e)

    groups, write_stats, again_stats, drift_stats = [], [], [], []
    for g, r1, r2 in zip(variant.groups, first, again, strict=True):
        w = variant.written[g.start:g.stop].astype(np.float64)
        s1, s2, s12 = compare(w, r1), compare(r1, r2), compare(w, r2)
        write_stats.append(s1)
        again_stats.append(s2)
        drift_stats.append(s12)
        row = {"name": g.name, "write": brief(s1), "rewrite": brief(s2)}
        if g.channel is not None:
            row["ber_write"] = decode_group(g, r1, variant.covers)
            row["ber_rewrite"] = decode_group(g, r2, variant.covers)
        groups.append(row)
    return {
        "status": "ok", "records": int(variant.written.shape[0]), "returned_type": native, "returned_type_rewrite": native_again,
        "metadata_mismatches": int(mismatches), "metadata_mismatches_rewrite": int(mismatches_again),
        "describe": described, "describe_rewrite": described_again,
        "harness_cast": described.get("harness_cast"), "code_bits": described.get("code_bits"),
        "codebook_bits": described.get("codebook_bits"),
        "write": merge_stats(write_stats), "rewrite": merge_stats(again_stats), "rewrite_vs_written": merge_stats(drift_stats),
        "rewrite_mode": rewrite_mode, "rewrite_cast": rewrite_cast, "groups": groups,
        "write_seconds": write_seconds, "seconds": time.perf_counter() - t0,
    }


def run_engine(name: str, engine: eg.Engine, configs: list[eg.EngineConfig], variants: list[Variant], rewrite_mode: str,
               counter: list[int]) -> list[dict]:
    """All configurations of one started engine with all inputs; a failing configuration is recorded and the rest go on."""
    rows = []
    for config in configs:
        for variant in variants:
            counter[0] += 1
            collection = f"vsb{counter[0]:04d}{variant.name[0]}"
            base = {"engine": name, "config": config.as_dict(), "input": variant.name}
            records = int(variant.written.shape[0])
            if records < config.min_records:
                rows.append({**base, "status": "skipped", "reason": f"needs at least {config.min_records} records, the collection would "
                                                                      f"hold {records}"})
                continue
            try:
                result = run_collection(engine, config, variant, collection, rewrite_mode)
            except eg.ConfigUnsupported as e:
                result = {"status": "unsupported", "reason": str(e)}
            except Exception as e:  # noqa: BLE001 - one failing configuration must not end the run
                log.exception("%s / %s / %s / %s failed", name, config.label, config.metric, variant.name)
                result = {"status": "error", "reason": f"{type(e).__name__}: {str(e)[:400]}"}
            rows.append({**base, **result})
            if result["status"] == "ok":
                log.info("%s | %s | %s | %s: %s (%.1f s)", name, config.label, config.metric, variant.name,
                         describe_transform(result["write"]), result["seconds"])
            else:
                log.info("%s | %s | %s | %s: %s: %s", name, config.label, config.metric, variant.name, result["status"],
                         result["reason"][:200])
    return rows


# --- report ----------------------------------------------------------------------


CLASSES = (("arc_givens", "f32", "rotation, float32"), ("arc_givens", "f16", "rotation, float16"),
           ("qim", "f32", "QIM, float32"), ("qim", "f16", "QIM, float16"),
           ("low_bit", "f32", "low-bit, float32"), ("low_bit", "f16", "low-bit, float16"))
KEEPS = {"float32": "the vectors", "codes": "codes only", "float32+codes": "the vectors and a quantised index"}


def fmt_ber(ber: dict | None) -> str:
    """Bit errors over bits tested, with the rate or, when no error was seen, its 95% upper bound."""
    if not ber or not ber["bits"]:
        return "—"
    if ber["errors"] == 0:
        return f"0 / {ber['bits']:.2e} (BER < {ek.zero_event_bound(ber['bits']):.1e})"
    return f"{ber['errors']} / {ber['bits']:.2e} (BER {ber['errors'] / ber['bits']:.2g})"


def class_cell(points: list[tuple[dict, dict]]) -> str:
    """Points decoded without a bit error over points run, and the worst bit error rate when there is one."""
    if not points:
        return "—"
    intact = sum(ber["errors"] == 0 for _, ber in points)
    cell = f"{intact} / {len(points)}"
    if intact < len(points):
        cell += f" (worst BER {max(ber['errors'] / ber['bits'] for _, ber in points):.2g})"
    return cell


def best_payload(points: list[tuple[dict, dict]], blind: bool) -> str:
    """Largest payload among the points of one kind that were decoded without a bit error (ties: the smaller displacement)."""
    kind = [(info, ber) for info, ber in points if info["blind"] == blind]
    if not kind:
        return "—"
    ok = [(info, ber) for info, ber in kind if ber["errors"] == 0]
    if not ok:
        return "none"
    info, ber = max(ok, key=lambda pair: (pair[0]["payload_bits"], -pair[0]["delta_mean"]))
    return f"{info['payload_bits']} at displacement {info['delta_mean']:.2g}: {info['name']} (0 / {ber['bits']:.1e} bits)"


def code_cap(row: dict) -> float | None:
    """Bits per vector a code-only collection can hold: the code of a record plus its share of what all records share."""
    if row.get("code_bits") is None or row.get("codebook_bits") is None:
        return None
    return row["code_bits"] + row["codebook_bits"] / row["records"]


def class_points(points: list[tuple[dict, dict]], family: str, storage: str) -> list[tuple[dict, dict]]:
    return [(info, ber) for info, ber in points if info["family"] == family and info["storage"] == storage]


def survival_cells(points: list[tuple[dict, dict]]) -> list[str]:
    cells = [class_cell(class_points(points, family, storage)) for family, storage, _ in CLASSES]
    return [*cells, best_payload(points, blind=True), best_payload(points, blind=False)]


def survival_record(points: list[tuple[dict, dict]]) -> dict:
    """The numbers behind ``survival_cells``, for ``summary.json``."""
    record: dict = {"classes": {}, "largest_payload": {}}
    for family, storage, label in CLASSES:
        members = class_points(points, family, storage)
        record["classes"][label] = None if not members else {
            "points": len(members), "without_bit_error": sum(ber["errors"] == 0 for _, ber in members),
            "worst_ber": max(ber["errors"] / ber["bits"] for _, ber in members),
            "errors": sum(ber["errors"] for _, ber in members), "bits": sum(ber["bits"] for _, ber in members)}
    for key, blind in (("blind", True), ("non_blind", False)):
        ok = [(info, ber) for info, ber in points if info["blind"] == blind and ber["errors"] == 0]
        if ok:
            info, ber = max(ok, key=lambda pair: (pair[0]["payload_bits"], -pair[0]["delta_mean"]))
            record["largest_payload"][key] = {"channel": info["name"], "payload_bits": info["payload_bits"],
                                              "delta_mean": info["delta_mean"], "bits_tested": ber["bits"], "errors": 0}
        else:
            record["largest_payload"][key] = None
    return record


def row_points(row: dict, infos: dict[str, dict], key: str) -> list[tuple[dict, dict]]:
    """(description, bit errors) of every channel group of one result row, for ``ber_write`` or ``ber_rewrite``."""
    return [(infos[g["name"]], g[key]) for g in row["groups"] if key in g]


def write_report(out_dir: Path, summary: dict) -> None:
    variants = summary["inputs"]
    infos = {name: {g["name"]: g for g in v["groups"]} for name, v in variants.items()}
    rows = summary["rows"]
    ok = [r for r in rows if r["status"] == "ok"]

    def where(r: dict) -> str:
        return f"{r['engine']} | {r['config']['label']} | {r['config']['metric']}"

    md = [f"# What each engine returns for a vector it was given: `{summary['label']}`\n"]
    if not summary["complete"]:
        md.append("**This run was not finished: the engines listed below are the ones that had been run when it stopped.**\n")
    md.append(f"- Embeddings: `{summary['embeddings']}` ({summary['n_vectors']} x {summary['dim']}); {summary['n_records']} records "
              f"drawn with seed {summary['seed']}" + (f"; chunks file `{summary['chunks']}` ({summary['n_documents']} documents among "
                                                       "the records)" if summary["chunks"] else "") + ".")
    for name, v in variants.items():
        what = ("model output as stored in the file" if name == "raw" else "the same vectors L2-normalised, as float32")
        cast = " (**cast to float32 by this script**: the file holds wider values)" if v.get("input_cast") else ""
        md.append(f"- Input `{name}`: {what}{cast}; narrowest exact type {_WIDTH_NAMES[v['native_precision']]}, norms "
                  f"{v['norm'][0]:.6g} to {v['norm'][1]:.6g}; {v['n_groups']} groups of {v['n']} records = {v['records']} records per "
                  "collection (the clean vectors and one group per channel operating point).")
        if v.get("protect_note"):
            md.append(f"  - {v['protect_note']}; those rows are absent for this input.")
    md.append(f"- Channels: the frozen operating points of `analysis/eval_config.py` (protocol v{cfg.PROTOCOL_VERSION}), built by "
              "`channel_points` of `scripts/eval_detection.py`, for storage types "
              + ", ".join(f"`{p}`" for p in summary["point_precisions"]) + " (`native`: the input's own precision; those are the rows "
              "of the detection tables). Distinct random payload per vector; the record id is the per-record nonce.")
    md.append("- The engine wrapper hands the native client the float32 array it is given and normalises nothing. Rows with an entry "
              "under *harness cast* are the exception: that client accepts only the collection's storage type.")
    md.append("- *Bit-exact as returned*: every returned number has the bit pattern of the number written. *Bit-exact as float32*: "
              "the same after narrowing the returned numbers to float32. *Normalised*: of the written vectors whose norm differs from "
              f"1 by more than {UNIT_TOL:g}, how many came back at least {1 / NORMALISED_RATIO:g} times closer to their unit-length "
              "version than to themselves.")
    mode = ("into a new collection of the same configuration" if summary["rewrite_mode"] == "new"
            else "into the same collection (upsert under the same ids)")
    md.append(f"- Re-write: every returned vector is written back unchanged {mode}, read again and compared with the first read.")
    host = summary["host"]
    md.append(f"- Configuration commit `{summary['git']['commit']}`"
              + (" (working tree had uncommitted changes)" if summary["git"]["dirty"] else "") + f"; host: {host['platform']}, "
              f"Python {host['python']}, numpy {host['numpy']}, Docker {host['docker'] or 'not used'}.")
    if summary["deviations"]:
        md.append(f"- **Deviations from the defaults of this script**: {summary['deviations']}.")

    md.append("\n## 1. Engines\n")
    md += ["| engine | runs as | client | server | image | status |", "|---|---|---|---|---|---|"]
    for e in summary["engines"]:
        v = e.get("versions") or {}
        image = f"`{v['image']}` ({(v.get('image_id') or '')[7:19]})" if v.get("image") else "—"
        status = "run" if e["status"] == "ok" else f"**not run**: {e['reason']}"
        md.append(f"| {e['engine']} | {e['kind']} | {v.get('client') or '—'} | {v.get('server') or '—'} | {image} | {status} |")

    md.append("\n## 2. What is returned for what was written\n")
    md.append("Over all records of a collection (clean and stego). *Keeps*: what the configuration is documented or built to keep. "
              "*Largest difference*: largest absolute difference between a returned and a written number. The last two columns are "
              "the re-write step: vectors whose returned numbers differ from the first read, and the largest such difference.\n")
    md += ["| engine | configuration | metric | keeps | input | harness cast | records | returned type | values fit | bit-exact as "
           "returned | bit-exact as float32 | largest difference | normalised | what happened | re-write: changed again | largest "
           "difference |", "|---|---|---|---|---|---|---:|---|---|---:|---:|---:|---|---|---:|---:|"]
    for r in ok:
        s, s2 = r["write"], r["rewrite"]
        md.append(f"| {r['engine']} | {r['config']['label']} | {r['config']['metric']} | {KEEPS.get(r['config']['originals'], '?')} | "
                  f"{r['input']} | {r['harness_cast'] or '—'} | {s['n']} | {r['returned_type']} | {_WIDTH_NAMES[s['returned_width']]} | "
                  f"{s['exact_as_returned']} / {s['n']} | {s['exact_as_float32']} / {s['n']} | {s['max_abs_diff']:.2g} | "
                  f"{normalised_text(s)} | {describe_transform(s)} | {s2['n'] - s2['exact_as_returned']} / {s2['n']} | "
                  f"{s2['max_abs_diff']:.2g} |")
    bad_meta = [r for r in ok if r["metadata_mismatches"] or r["metadata_mismatches_rewrite"]]
    if ok:
        md.append("\nThe metadata string written with every record came back unchanged for every record"
                  + (" except in: " + "; ".join(f"{where(r)} | {r['input']} ({r['metadata_mismatches']} after the write, "
                                                 f"{r['metadata_mismatches_rewrite']} after the re-write)" for r in bad_meta)
                     if bad_meta else "") + ".")

    partial = [r for r in ok if r["write"]["normalised"] and r["write"]["unit_distance_kept_max"] is not None]
    if partial:
        md.append("\nCollections that normalised some vectors and returned others with the bits written. *Distance*: "
                  "`| ||v|| - 1 |` of the written vector. The engine's tolerance lies between the two numbers when the first is the "
                  "smaller one.\n")
        md += ["| engine | configuration | metric | input | largest distance returned bit-exact | smallest distance returned "
               "normalised |", "|---|---|---|---|---:|---:|"]
        for r in partial:
            s = r["write"]
            md.append(f"| {where(r)} | {r['input']} | {s['unit_distance_kept_max']:.2g} | {s['unit_distance_normalised_min']:.2g} |")

    md.append("\n## 3. Channels decoded from what the engine returned\n")
    md.append("Cells of the six class columns: operating points decoded **without a bit error** over operating points run, and the "
              "worst bit error rate of the class when some point has errors (bits tested per point: the payload bits per vector "
              "times the records per group; sections 5 and 6 have every count). *Rotation* is the non-blind channel: its decoder is given "
              "the sender's cover vectors. *QIM* and *low-bit* are blind: decoded from the returned numbers and the record id. "
              "*Largest payload*: the largest payload in bits per vector among the operating points of that kind that came back "
              "without a bit error, with its mean relative displacement and the bits tested; it is a statement about these frozen "
              "points, this store configuration and this input only, and it includes points whose displacement is far above what "
              "a covert channel would use. The first row of each input decodes the vectors as written, without any store; `=` in "
              "a later row: the same cell as in that first row.\n")
    header = ("| engine | configuration | metric | input | " + " | ".join(label for _, _, label in CLASSES)
              + " | largest payload, blind (bits/vector) | largest payload, non-blind (bits/vector) |")
    rule = "|---|---|---|---|" + "---:|" * len(CLASSES) + "---|---|"
    no_store = {name: survival_cells([(infos[name][g["name"]], g["reference"]) for g in v["groups"] if "reference" in g])
                for name, v in variants.items()}

    def cells_of(r: dict, key: str) -> str:
        cells = survival_cells(row_points(r, infos[r["input"]], key))
        return " | ".join("=" if cell == first else cell for cell, first in zip(cells, no_store[r["input"]], strict=True))

    for phase, key, title in (("write", "ber_write", "After the write"), ("rewrite", "ber_rewrite", "After the re-write")):
        md.append(f"**{title}**\n")
        shown = ok
        if phase == "rewrite":
            shown = [r for r in ok if survival_cells(row_points(r, infos[r["input"]], "ber_rewrite"))
                     != survival_cells(row_points(r, infos[r["input"]], "ber_write"))]
            if not shown:
                md.append("No row differs from the table above.\n")
                continue
            md.append("Rows that differ from the table above:\n")
        md += [header, rule]
        for name in variants:
            md.append(f"| *no store* | *vectors as written* | | {name} | " + " | ".join(no_store[name]) + " |")
        for r in shown:
            md.append(f"| {where(r)} | {r['input']} | {cells_of(r, key)} |")
        md.append("")

    coded = [r for r in ok if r["config"]["originals"] == "codes"]
    md.append("## 4. Stores that keep only codes\n")
    if coded:
        md.append("*Code*: bits the store keeps per record, where the engine wrapper knows the layout. *Shared*: bits of what the "
                  "store derives from the written vectors and keeps once for all records (trained centroids, value ranges). *Cap*: "
                  "code + shared / records. Whatever the channel, the returned vectors of this collection carry at most that many "
                  "bits per vector; the shared part matters only while the collection is small. *Bit-exact*: vectors returned with "
                  "the float32 bits written. *Largest payload attempted*: the largest payload among the operating points run. A "
                  "quantiser that the store trains is trained on all records of the collection, that is on the clean vectors and "
                  "on every channel's stego versions of the same covers, which are near-duplicates of each other; a store of "
                  "unrelated vectors is quantised more coarsely.\n")
        md += ["| engine | configuration | metric | input | records | code (bits/vector) | shared (bits) | cap (bits/vector) | "
               "bit-exact | largest payload attempted (bits/vector) | largest payload without a bit error, blind | non-blind |",
               "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
        for r in coded:
            points = row_points(r, infos[r["input"]], "ber_write")
            attempted = max((info["payload_bits"] for info, _ in points), default=0)
            cap = code_cap(r)
            unknown = "not known to the wrapper"
            md.append(f"| {where(r)} | {r['input']} | {r['records']} | {unknown if r['code_bits'] is None else r['code_bits']} | "
                      f"{unknown if r['codebook_bits'] is None else r['codebook_bits']} | {unknown if cap is None else f'{cap:.0f}'} | "
                      f"{r['write']['exact_as_float32']} / {r['write']['n']} | {attempted} | {best_payload(points, True)} | "
                      f"{best_payload(points, False)} |")
        short = [r for r in coded if (r["describe"].get("training_recommended") or 0) > (r["describe"].get("trained_on") or 0)]
        if short:
            md.append("\nQuantisers trained on fewer vectors than their library recommends put centroids on single vectors and hand "
                      "those vectors back exactly, so these rows say little about the same configuration at a realistic size: "
                      + "; ".join(f"{where(r)} | {r['input']} (trained on {r['describe']['trained_on']}, recommended "
                                  f"{r['describe']['training_recommended']})" for r in short) + ".")
    else:
        md.append("No such configuration was run.")

    md.append("\n## 5. Operating points\n")
    md.append("Payload, mean relative displacement `||v' - v|| / ||v||` of the stored stego vector against its cover, and the bit "
              "errors when the vectors are decoded as written, without a store. *Points of*: the storage type whose frozen points "
              "the row belongs to; `*` marks the input's native precision.\n")
    for name, v in variants.items():
        md.append(f"**Input `{name}`**\n")
        md += ["| channel | points of | stored as | blind | payload bits/vector | displacement | bit errors / bits, no store |",
               "|---|---|---|:---:|---:|---:|---|"]
        for g in v["groups"]:
            if "reference" not in g:
                continue
            md.append(f"| {g['name']} | {g['points_of']}{'*' if g['native_points'] else ''} | {g['storage']} | "
                      f"{'yes' if g['blind'] else 'no'} | {g['payload_bits']} | {g['delta_mean']:.2g} | {fmt_ber(g['reference'])} |")
        md.append("")

    md.append("## 6. Per operating point, for collections that did not return every vector bit for bit\n")
    detailed = [r for r in ok if r["write"]["exact_as_float32"] < r["write"]["n"] or r["rewrite"]["exact_as_float32"] < r["rewrite"]["n"]]
    exact = len(ok) - len(detailed)
    differing = [f"{where(r)} | {r['input']}" for r in ok if r not in detailed
                 and any(g[key] != infos[r["input"]][g["name"]]["reference"] for g in r["groups"] if "ber_write" in g
                         for key in ("ber_write", "ber_rewrite"))]
    md.append(f"{exact} of {len(ok)} collections returned every vector with the float32 bits that were written, after the write and "
              "after the re-write, and are not repeated here. "
              + ("Every channel decoded from them has exactly the bit errors of the *no store* column of section 5 (checked for "
                 "each of them). " if not differing else
                 "**Their bit errors differ from the *no store* column of section 5 in: " + "; ".join(differing) + "** (see "
                 "`summary.json`). ")
              + "*Bit-exact*: vectors of the group returned bit-exact as float32, of the vectors written.\n")
    for r in detailed:
        md.append(f"**{where(r)} | input `{r['input']}`** ({describe_transform(r['write'])})\n")
        md += ["| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after "
               "the re-write |", "|---|---:|---|---:|---|"]
        for g in r["groups"]:
            s, s2 = g["write"], g["rewrite"]
            md.append(f"| {g['name']} | {s['exact_as_float32']} / {s['n']} | {fmt_ber(g.get('ber_write'))} | "
                      f"{s2['n'] - s2['exact_as_returned']} / {s2['n']} | {fmt_ber(g.get('ber_rewrite'))} |")
        md.append("")

    md.append("## 7. Not run\n")
    missing = [e for e in summary["engines"] if e["status"] != "ok"]
    other = [r for r in rows if r["status"] != "ok"]
    if not missing and not other:
        md.append("Every selected engine started and every configuration ran.")
    for e in missing:
        md.append(f"- Engine `{e['engine']}`: {e['reason']}")
    for r in other:
        md.append(f"- {where(r)} | input `{r['input']}`: {r['status']}: {r['reason']}")
    seconds = sum(e.get("seconds", 0.0) for e in summary["engines"])
    md.append(f"\nRun time: {seconds:.0f} s in the engines (start, write, read, re-write, stop), "
              f"{sum(v['encode_seconds'] for v in variants.values()):.0f} s to encode the channels.")
    (out_dir / "report.md").write_text("\n".join(md) + "\n")


def _json_safe(value: object) -> object:
    """Infinite and undefined numbers as strings / null, so that the file is strict JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def write_outputs(out_dir: Path, summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_report(out_dir, summary)
    (out_dir / "summary.json").write_text(json.dumps(_json_safe(summary), indent=1, allow_nan=False))


# --- main ------------------------------------------------------------------------


def resolve_engines(spec: str) -> list[str]:
    """Engine keys from a comma-separated list; ``embedded``, ``docker`` and ``all`` stand for their members."""
    names: list[str] = []
    for item in (part.strip() for part in spec.split(",")):
        members = {"all": tuple(eg.ENGINES), "embedded": eg.EMBEDDED_ENGINES, "docker": eg.DOCKER_ENGINES}.get(item, (item,))
        for name in members:
            if name not in eg.ENGINES:
                raise SystemExit(f"unknown engine {name!r}; known: {', '.join(eg.ENGINES)}, or embedded / docker / all")
            if name not in names:
                names.append(name)
    return names


def _choices(value: str, allowed: tuple[str, ...], what: str) -> tuple[str, ...]:
    items = tuple(part.strip() for part in value.split(",") if part.strip())
    unknown = [item for item in items if item not in allowed]
    if unknown or not items:
        raise SystemExit(f"{what}: expected a comma-separated subset of {', '.join(allowed)}, got {value!r}")
    return items


def docker_version() -> str | None:
    try:
        return eg.docker("version", "--format", "{{.Server.Version}}", timeout=20).strip() or None
    except eg.EngineUnavailable:
        return None


def estimated_memory(records: int, dim: int) -> float:
    """Rough peak of this process in bytes.

    Per number: the written float32 matrix of each input, the float32 copy that is written back, up to three float64
    copies of what was read, and about eight bytes inside an embedded engine.
    """
    return records * dim * (4.0 * len(INPUT_VARIANTS) + 4.0 + 3 * 8.0 + 8.0)


def _terminate(signum: int, _frame: object) -> None:
    # unwind through the context managers, so that a running container is removed
    raise SystemExit(128 + signum)


def run(args: argparse.Namespace) -> int:
    """The whole experiment; a termination or hang-up signal ends it through the clean-up of the running engine."""
    previous = {signum: signal.signal(signum, _terminate) for signum in (signal.SIGTERM, signal.SIGHUP)}
    try:
        return _run(args)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _run(args: argparse.Namespace) -> int:
    emb_all = np.load(args.embeddings, mmap_mode="r")
    if emb_all.ndim != 2:
        raise SystemExit(f"{args.embeddings}: expected a matrix (records, dimensions), got shape {emb_all.shape}")
    total, dim = emb_all.shape
    rows, pool_rows = select_rows(total, args.n, args.pool_size, args.seed)
    n_documents = None
    if args.chunks:
        with Path(args.chunks).open(encoding="utf-8") as f:
            documents = [json.loads(line)["doc_id"] for line in f]
        if len(documents) != total:
            raise SystemExit(f"{len(documents)} chunks for {total} embeddings")
        n_documents = len({documents[i] for i in rows})
    pool = np.asarray(emb_all[pool_rows], dtype=np.float64)
    position = np.searchsorted(pool_rows, rows)

    variants: list[Variant] = []
    for name in args.inputs:
        pool_v, cast = input_vectors(pool, name)
        variant = build_variant(name, pool_v[position], pool_v, args)
        variant.facts["input_cast"] = "float32" if cast else None
        variants.append(variant)
        log.info("input %s: %d groups x %d records x %d dimensions, native precision %s, encoded in %.0f s", name,
                 len(variant.groups), len(rows), dim, variant.precision, variant.facts["encode_seconds"])
    records = max(v.written.shape[0] for v in variants)
    if estimated_memory(records, dim) > MEMORY_BUDGET:
        raise SystemExit(f"{records} records of {dim} dimensions per collection need about {estimated_memory(records, dim) / 1e9:.1f} GB "
                         f"in this process (budget {MEMORY_BUDGET / 1e9:.1f} GB): lower --n")

    engines = resolve_engines(args.engines)
    defaults = {"n": N_RECORDS, "pool_size": POOL_SIZE, "seed": SEED, "normalize": "both", "point_precisions": POINT_PRECISIONS,
                "encoders": ENCODERS, "families": FAMILIES, "rewrite_mode": REWRITE_MODES[0], "config_filter": None,
                "engines": "all"}
    deviations = ", ".join(f"{key} = {getattr(args, key)}" for key, value in defaults.items()
                           if getattr(args, key) != value and not (key == "n" and args.n >= total))
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / args.label / timestamp
    summary: dict = {
        "experiment": EXPERIMENT, "timestamp": timestamp, "label": args.label, "protocol_version": cfg.PROTOCOL_VERSION,
        "complete": False, "embeddings": str(args.embeddings), "chunks": str(args.chunks) if args.chunks else None,
        "n_vectors": int(total), "dim": int(dim), "n_records": int(len(rows)), "n_documents": n_documents, "seed": args.seed,
        "normalize": args.normalize,
        "rows_selected": [int(i) for i in rows], "pool_size": int(pool_rows.size),
        "point_precisions": list(args.point_precisions), "encoders": list(args.encoders), "families": list(args.families),
        "rewrite_mode": args.rewrite_mode, "config_filter": args.config_filter, "engines_requested": engines,
        "deviations": deviations,
        "constants": {"N_RECORDS": N_RECORDS, "POOL_SIZE": POOL_SIZE, "SEED": SEED, "SEED_SELECT": SEED_SELECT, "SEED_POOL": SEED_POOL,
                      "INPUT_VARIANTS": list(INPUT_VARIANTS), "NORMALIZE": {k: list(v) for k, v in NORMALIZE.items()},
                      "POINT_PRECISIONS": list(POINT_PRECISIONS), "ENCODERS": list(ENCODERS),
                      "FAMILIES": list(FAMILIES), "REWRITE_MODES": list(REWRITE_MODES), "CONTAINER_PREFIX": CONTAINER_PREFIX,
                      "CONTAINER_CPUS": CONTAINER_CPUS, "CONTAINER_CPU_SHARES": CONTAINER_CPU_SHARES, "UNIT_TOL": UNIT_TOL,
                      "NORMALISED_RATIO": NORMALISED_RATIO, "MEMORY_BUDGET": MEMORY_BUDGET},
        "container": {"cpus": args.container_cpus, "cpu_shares": CONTAINER_CPU_SHARES, "start_timeout": args.start_timeout},
        "config": cfg.as_dict(), "git": cfg.git_state(PROJECT_ROOT),
        "host": {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
                 "docker": docker_version() if any(eg.ENGINES[e].kind == "docker" for e in engines) else None},
        "inputs": {v.name: {**v.facts, "groups": [{"name": g.name, **g.info} for g in v.groups]} for v in variants},
        "standard_configs": [c.as_dict() for c in eg.STANDARD_CONFIGS],
        "engines": [], "rows": [],
    }

    if args.remove_leftovers and any(eg.ENGINES[e].kind == "docker" for e in engines):
        removed = eg.remove_evaluation_containers(CONTAINER_PREFIX)
        if removed:
            log.info("removed leftover containers: %s", ", ".join(removed))
    counter = [0]
    infos = {name: {g["name"]: g for g in entry["groups"]} for name, entry in summary["inputs"].items()}
    for name in engines:
        cls = eg.ENGINES[name]
        configs = [c for c in eg.standard_configs(name)
                   if args.config_filter is None or args.config_filter.lower() in f"{c.label} {c.metric}".lower()]
        entry: dict = {"engine": name, "kind": cls.kind, "status": "ok", "reason": None, "versions": None, "configurations": len(configs)}
        summary["engines"].append(entry)
        if not configs:
            entry.update(status="skipped", reason="no configuration matches --config-filter")
            continue
        kwargs = ({"container_prefix": CONTAINER_PREFIX, "cpus": args.container_cpus, "cpu_shares": CONTAINER_CPU_SHARES,
                   "start_timeout": args.start_timeout} if cls.kind == "docker" else {})
        t0 = time.perf_counter()
        try:
            with eg.open_engine(name, **kwargs) as engine:
                entry["versions"] = engine.versions()
                entry["start_seconds"] = time.perf_counter() - t0
                log.info("%s started in %.0f s: %s", name, entry["start_seconds"], entry["versions"])
                new_rows = run_engine(name, engine, configs, variants, args.rewrite_mode, counter)
                for row in new_rows:
                    if row["status"] == "ok":
                        row["survival"] = {phase: survival_record(row_points(row, infos[row["input"]], key))
                                           for phase, key in (("write", "ber_write"), ("rewrite", "ber_rewrite"))}
                summary["rows"] += new_rows
        except eg.EngineUnavailable as e:
            entry.update(status="unavailable", reason=str(e))
            log.warning("%s is not available: %s", name, e)
        except Exception as e:  # noqa: BLE001 - an engine that breaks is recorded; the others still run
            log.exception("%s failed", name)
            entry.update(status="error", reason=f"{type(e).__name__}: {str(e)[:400]}")
        entry["seconds"] = time.perf_counter() - t0
        write_outputs(out_dir, summary)
    summary["complete"] = True
    write_outputs(out_dir, summary)
    log.info("wrote %s", out_dir)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--embeddings", type=Path, required=True, help="emb_<corpus>_<model>.npy (records x dimensions)")
    parser.add_argument("--chunks", type=Path, default=None,
                        help="chunks_<corpus>.jsonl of the embeddings (checked against their number; documents are counted)")
    parser.add_argument("--normalize", choices=sorted(NORMALIZE), default="both",
                        help="none: input `raw`, the vectors as they are in the file; l2: input `unit`, L2-normalised and stored as "
                             "float32; both (default): each collection is run once with either input.")
    parser.add_argument("--n", type=int, default=N_RECORDS, help="Records per group (clean vectors, and each channel point).")
    parser.add_argument("--engines", default="all",
                        help=f"Comma-separated engine keys ({', '.join(eg.ENGINES)}), or embedded / docker / all.")
    parser.add_argument("--config-filter", default=None, dest="config_filter",
                        help="Only configurations whose 'label metric' contains this text (recorded as a deviation).")
    parser.add_argument("--point-precisions", default=",".join(POINT_PRECISIONS), dest="point_precisions",
                        help="Storage types whose frozen operating points are run (native = the input's precision).")
    parser.add_argument("--encoders", default=",".join(ENCODERS), help="Encoder rounds of the arc and QIM points to run.")
    parser.add_argument("--families", default=",".join(FAMILIES), help="Channel families to run.")
    parser.add_argument("--rewrite-mode", choices=REWRITE_MODES, default=REWRITE_MODES[0], dest="rewrite_mode",
                        help="Write the returned vectors into a new collection of the same configuration, or back in place.")
    parser.add_argument("--pool-size", type=int, default=POOL_SIZE, dest="pool_size",
                        help="Cover vectors from which the sender estimates near-constant coordinates and minor directions.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--container-cpus", type=float, default=CONTAINER_CPUS, dest="container_cpus")
    parser.add_argument("--start-timeout", type=float, default=None, dest="start_timeout",
                        help="Seconds to wait for a container to be ready (default: per engine).")
    parser.add_argument("--remove-leftovers", action="store_true", dest="remove_leftovers",
                        help=f"Remove containers named {CONTAINER_PREFIX}* left over by a killed run before starting.")
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "results" / EXPERIMENT, dest="out_root")
    args = parser.parse_args(argv)
    args.inputs = NORMALIZE[args.normalize]
    args.point_precisions = _choices(args.point_precisions, POINT_PRECISIONS, "--point-precisions")
    args.encoders = _choices(args.encoders, ENCODERS, "--encoders")
    args.families = _choices(args.families, FAMILIES, "--families")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
