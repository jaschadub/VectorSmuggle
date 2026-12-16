#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""What a reader recovers who may only search and see scores (experiment E8).

Question. The threat model distinguishes readers by what a store returns to
them. A reader of stored bytes (a fetch by id, a dump, a backup) decodes
whatever the store kept: that is ``scripts/eval_backends.py``. This script
measures the next reader, one that never receives a stored vector: it may
only run similarity searches with query vectors of its choice and see the
ids and scores that come back. Does it recover the payload the blind
channels of ``steganography/channels.py`` put into the vector field, at what
cost in queries, and which property of the interface stops it where it does
not? The answer says what restricting an interface (an application API, the
tool surface of an agent) to "search with scores" does and does not protect.

How. A Qdrant server is started in a local container through
``vector_backends/engines.py`` (the code ``eval_backends.py`` uses: loopback
ports, a memory limit, a name starting with ``vsq-``, removed afterwards,
also on failure). Every collection is created by this script and receives,
for the chosen input,

* ``--n`` stego records per blind channel operating point: the frozen points
  of ``analysis/eval_config.py`` as ``channel_points`` of
  ``scripts/eval_detection.py`` builds them (same row names as there and in
  ``eval_backends.py``), each record on its own cover vector, with its own
  random payload and its own record id, which is the per-record nonce;
* ``--n-background`` clean records of other chunks. No clean copy of a stego
  record's cover is in the collection.

The reader asks in one of three ways (``--access``):

``filter``  one query per coordinate, a multiple of a basis vector, with a
            result-set filter on the ids of a page of ``--page-size``
            records, so that every answer holds the whole page. A Euclidean
            collection needs one more query (the origin).
``basis``   the same queries without a filter: an answer holds the
            ``--page-size`` best records of the collection, whichever they
            are, and a coordinate of a record is read only when the record
            happens to be in the answer.
``near``    no filter, but the reader holds a vector near the record it
            wants (here: the clean cover as float32, which a reader that can
            embed the record's text has; a blind decoder needs no cover, so
            this is extra knowledge of the reader, not of the decoder). One
            reference query at that vector and one query per coordinate that
            differs from it in that coordinate, by a step relative to its
            norm. Coordinates whose answer does not hold the record are
            asked again with the next step of ``HOMING_STEPS``.

``reconstruct`` turns the query vectors and the scores into coordinates. It
is a pure function of those two arrays; the unit tests run it against a
simulated float32 scorer. The existing decoders then run on the
reconstruction, with unread coordinates set to zero, and nothing else is
done to it. The conditions are crossed:

(i)   ``filter``, ``basis``, ``near``;
(ii)  dot-product, cosine and Euclidean collections;
(iii) scores as returned (float32) and rounded to 4 decimals, with every
      query vector multiplied by each of ``QUERY_SCALES``. The engine does
      not round; rounding is applied here to the returned scores and stands
      for an interface in front of the engine that does;
(iv)  a collection without quantisation searched exactly, and one with
      scalar (int8) quantisation and its index, searched with rescoring from
      the original vectors and without (scores then come from the codes).

For every condition the report gives the queries per vector next to the
formula of the cost table, the relative error of the reconstruction and the
number of coordinates and vectors recovered bit for bit as float32, the bit
errors of every channel decoded from the reconstruction over the bits
tested (with the 95% upper bound ``1 - 0.05 ** (1 / bits)`` when none is
seen), and next to them the bit errors a reader of the stored vectors gets
from the same records of the same collection (a read by id).

Stated per condition, by rules fixed here: a channel is read *as stored*
when the scores give no more bit errors than the stored vectors, *with bit
errors* when they give more but fewer than ``NOT_RECOVERED_BER`` of the
bits, and *not recovered* otherwise; a channel the stored vectors do not
give either is counted as lost in the store. What stops the reader is named
by comparison with the condition that differs in one property only (full
precision instead of rounding, rescoring instead of codes, the filter
instead of none); what remains without any of the three is the float32
arithmetic of the score itself (``attribute``).

Every row is one fixed reader. A row where the payload is not recovered
shows that this reader fails, not that no reader of scores succeeds: more
queries averaged against rounding, or the probes of ``near`` used together
with the filter, are not run.

Output: ``results/query_reader/<label>/<timestamp>/{summary.json,report.md}``,
rewritten after every collection so that a run that is stopped keeps what
it has.

Examples::

    python scripts/eval_query_reader.py --label nfcorpus_nomic \\
        --embeddings data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy --chunks data/corpora/chunks_nfcorpus.jsonl

    python scripts/eval_query_reader.py --label smoke --n 2 --n-near 1 --n-background 40 --encoders naive \\
        --point-precisions native --embeddings data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import platform
import signal
import sys
import time
from collections import Counter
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


def _load_backends_driver():
    """``scripts/eval_backends.py`` as a module (``scripts`` is not a package)."""
    name = "eval_backends"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / "eval_backends.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# its row selection, inputs, operating points (``channel_points`` of the detection driver) and comparison are used unchanged
backends = _load_backends_driver()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("eval_query_reader")
for _noisy in ("httpx", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# --- constants of this experiment (all of them are written into summary.json) ---

EXPERIMENT = "query_reader"
# engines of ``vector_backends/engines.py`` this script may drive; the last one is the client library's own
# re-implementation without a server (it ignores quantisation and search parameters): for tests, not for results
ENGINES = ("qdrant", "qdrant-rest", "qdrant-local")
# stego records per channel operating point, of which N_NEAR are also read without a filter from a vector near them
N_RECORDS = 8
N_NEAR = 2
# clean records of other chunks in every collection
N_BACKGROUND = 100
# cover vectors of the same file from which the sender estimates near-constant coordinates and minor directions
POOL_SIZE = 4000
SEED = 0
# offset of the random stream that assigns the selected rows to the channel points and the background
SEED_ASSIGN = 52_000
INPUT_VARIANTS = backends.INPUT_VARIANTS
NORMALIZE = backends.NORMALIZE
# the input run by default: L2-normalised float32. On it a cosine collection keeps most written vectors bit for bit, so
# its rows measure the score interface; with ``none`` they mostly measure the normalisation of the store at the write.
DEFAULT_NORMALIZE = "l2"
POINT_PRECISIONS = backends.POINT_PRECISIONS
ENCODERS = ("naive", "skip", "protect")
FAMILIES = ("qim", "low_bit")
METRICS = eg.METRICS
ACCESS = ("filter", "basis", "near")
# collections: the label of the configuration in ``engines.STANDARD_CONFIGS`` whose options are used (for every metric)
STORES = {"exact": "default (float32)", "sq": "scalar int8 quantization"}
# how each collection is searched: name -> query parameters of ``engines.QdrantEngine``
SEARCHES = {
    "exact": {"exact": {"exact": True}},
    "sq": {"rescore": {"quantization": {"ignore": False, "rescore": True}},
           "no rescore": {"quantization": {"ignore": False, "rescore": False}}},
}
# Every query vector is multiplied by each of these. 8 and 2**20 are factors of the threat review's score-rounding
# experiment (Euclidean distance and dot product). 2**40 turns every coordinate above 2**-30 in magnitude into an inner
# product of at least 2**10, where neighbouring float32 numbers lie further apart than a rounding to 4 decimals moves one.
QUERY_SCALES = (1.0, 8.0, 2.0**20, 2.0**40)
# None: scores as returned; an integer: rounded to that many decimals before the reader sees them
SCORE_DECIMALS = (None, 4)
# records per answer: the limit of every query and the number of ids in a filter
PAGE_SIZE = 10
# queries per batch request
BATCH = 128
# steps of the ``near`` probes, relative to the norm of the reader's vector (the values of the threat review)
HOMING_STEPS = (4.0, 1.0, 0.25, 0.0625)
# The order they are tried in. Under an inner product the score is <c, v> + step * v_i: the larger the step, the more of
# the score's 24 bits carry the coordinate. Under Euclidean distance the squared score is |v - c|^2 - 2 * step *
# (v_i - c_i) + step^2: the smaller the step, the smaller the number whose rounding the coordinate is read against.
HOMING_ORDER = {"dot": "largest first", "cosine": "largest first", "l2": "smallest first"}
# Qdrant returns the Euclidean distance itself, not its square (``engines.QdrantEngine.score_kind``)
L2_SCORE_SQUARED = False
# a channel counts as not recovered from this fraction of wrong bits on
NOT_RECOVERED_BER = 0.05
# containers: name prefix, CPU limit and relative CPU weight (Docker's default weight is 1024); the memory limit is the
# engine class's (3g)
CONTAINER_PREFIX = "vsq-"
CONTAINER_CPUS = 2.0
CONTAINER_CPU_SHARES = 256
# estimated memory of this process (bytes) above which the run is refused
MEMORY_BUDGET = 2.5e9

ACCESS_LABELS = {"filter": "id filter", "basis": "no filter", "near": "no filter, vector near the record"}
METRIC_LABELS = {"dot": "dot product", "cosine": "cosine", "l2": "Euclidean"}
SEARCH_LABELS = {"exact": "no quantisation, exact search", "rescore": "int8 quantisation, rescoring",
                 "no rescore": "int8 quantisation, no rescoring"}
FACTORS = {
    "rounding": "the rounding of the scores",
    "quantisation": "scores computed from the quantised codes (no rescoring)",
    "no filter": "no result-set filter",
    "arithmetic": "the float32 arithmetic of the score",
    "store": "the store changed the vector at the write (normalisation)",
    "written": "the channel does not decode from the vectors as written either",
    "undetermined": "not determined (the comparison condition was not run)",
}
_WIDTH_NAMES = {"f16": "float16", "f32": "float32", "f64": "float64"}
_RANK = {"lost": 0, "errors": 1, "same": 2, "store": 2}


# --- the reader: query vectors, and coordinates from scores (pure functions) ---------


def axis_probes(dim: int, axes: np.ndarray, step: float, reference: np.ndarray | None = None, scale: float = 1.0) -> np.ndarray:
    """Query vectors that differ from a reference in one coordinate each, as float32.

    Row ``i`` is ``scale * (reference + step * e_axes[i])``, computed in
    float32 like the reference query ``scale * reference`` itself, so that a
    row and the reference query are equal in every other coordinate. Without
    a reference the rows are multiples of basis vectors.
    """
    axes = np.asarray(axes, dtype=np.int64).reshape(-1)
    base = np.zeros(dim, dtype=np.float32) if reference is None else np.asarray(reference, dtype=np.float32).reshape(dim)
    queries = np.repeat(base[None, :], axes.size, axis=0)
    queries[np.arange(axes.size), axes] += np.float32(step)
    return queries * np.float32(scale)


def reference_query(dim: int, reference: np.ndarray | None = None, scale: float = 1.0) -> np.ndarray:
    """The reference query of ``axis_probes`` as one row: ``scale * reference``, or the origin."""
    base = np.zeros(dim, dtype=np.float32) if reference is None else np.asarray(reference, dtype=np.float32).reshape(dim)
    return (base * np.float32(scale))[None, :]


def round_scores(scores: np.ndarray, decimals: int | None) -> np.ndarray:
    """The scores as an interface that rounds to ``decimals`` decimals shows them (``None``: as returned)."""
    scores = np.asarray(scores, dtype=np.float64)
    return scores if decimals is None else np.round(scores, decimals)


def reconstruct(metric: str, queries: np.ndarray, scores: np.ndarray, reference: int | None = None,
                squared: bool = L2_SCORE_SQUARED) -> np.ndarray:
    """Coordinates of stored vectors from the scores of chosen query vectors.

    Args:
        metric: ``dot``, ``cosine`` or ``l2``: what the score is.
        queries: ``(m, d)``, the query vectors as they were sent.
        scores: ``(records, m)``, the score of each record for each query;
            ``nan`` where the answer did not hold the record.
        reference: Row of ``queries`` that is the reference query, or
            ``None`` when the reference is the origin and was not sent
            (inner-product metrics: its score is zero).
        squared: For ``l2``: the score is the squared distance.

    Every other query must differ from the reference in exactly one
    coordinate ``a``, by ``delta``. Then, with ``s`` the score of that query
    and ``s0`` that of the reference,

    * ``dot``: ``s - s0 = delta * v_a``;
    * ``cosine``: the same for ``s * |q|``, which is the inner product of
      the query with the unit vector the engine scores, so the result is
      that unit vector (what a store that normalises at the write holds);
    * ``l2``: ``s**2 - s0**2 = delta**2 - 2 * delta * (v_a - q0_a)``.

    Returns ``(records, d)`` float64 with ``nan`` for coordinates no query
    determined. Where several queries address one coordinate, the first
    with a score counts. Nothing is rounded, snapped or searched for here:
    this is the arithmetic of the reader and nothing else.
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r} (expected one of {', '.join(METRICS)})")
    q = np.asarray(queries, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if q.ndim != 2 or s.ndim != 2 or s.shape[1] != q.shape[0]:
        raise ValueError(f"expected queries (m, d) and scores (records, m), got {q.shape} and {s.shape}")
    count, dim = q.shape
    if reference is None:
        if metric == "l2":
            raise ValueError("a Euclidean score gives a coordinate only against the score of a reference query: send the origin")
        ref_q, ref_s = np.zeros(dim), np.zeros(s.shape[0])
    else:
        if not 0 <= reference < count:
            raise ValueError(f"reference row {reference} is not one of the {count} queries")
        ref_q = q[reference]
    if metric == "cosine":
        s = s * np.linalg.norm(q, axis=1)
    elif metric == "l2" and not squared:
        s = s * s
    if reference is not None:
        ref_s = s[:, reference]
    out = np.full((s.shape[0], dim), np.nan)
    for i in range(count):
        if i == reference:
            continue
        diff = q[i] - ref_q
        axes = np.flatnonzero(diff)
        if axes.size != 1:
            raise ValueError(f"query {i} differs from the reference in {axes.size} coordinates; a probe differs in exactly one")
        a = int(axes[0])
        delta = float(diff[a])
        if metric == "l2":
            value = ref_q[a] + (ref_s + delta * delta - s[:, i]) / (2.0 * delta)
        else:
            value = (s[:, i] - ref_s) / delta
        take = np.isnan(out[:, a]) & np.isfinite(value)
        out[take, a] = value[take]
    return out


def homing_steps(metric: str, steps: tuple[float, ...] = HOMING_STEPS) -> tuple[float, ...]:
    """The steps of the ``near`` probes in the order they are tried for this metric (``HOMING_ORDER``)."""
    return tuple(sorted(steps, reverse=HOMING_ORDER[metric] == "largest first"))


def expected_queries(metric: str, access: str, dim: int, targets: int, page_size: int) -> tuple[int, str]:
    """Queries the cost table gives for one condition, and the formula as text (T records, page size k, dimension d)."""
    extra = 1 if metric == "l2" else 0
    per_pass, name = dim + extra, "(d + 1)" if extra else "d"
    if access == "filter":
        return per_pass * math.ceil(targets / page_size), f"{name} x ceil(T / k)"
    if access == "basis":
        return per_pass, f"{name}, whatever T"
    if access == "near":
        return (dim + 1) * targets, "(d + 1) x T, plus repeats"
    raise ValueError(f"unknown access {access!r} (expected one of {', '.join(ACCESS)})")


# --- asking the engine ---------------------------------------------------------------


@dataclass
class Cost:
    """Queries sent, and the batch requests they travelled in."""

    queries: int = 0
    requests: int = 0


@dataclass
class Block:
    """The queries of one reconstruction and the scores they returned.

    ``scores[r, i]`` is the score of record ``index[r]`` (a position among
    the stego records of the collection) for ``queries[i]``, ``nan`` where
    the answer did not hold that record.
    """

    queries: np.ndarray
    reference: int | None
    scores: np.ndarray
    index: np.ndarray


def ask(engine: eg.Engine, collection: str, queries: np.ndarray, wanted: list[str], limit: int, filtered: bool, params: dict,
        batch: int, cost: Cost) -> np.ndarray:
    """Send the queries and return the scores of the wanted records, shape ``(len(wanted), len(queries))``.

    With ``filtered`` the result set is restricted to the wanted ids. A
    record that an answer does not hold gets ``nan``.
    """
    out = np.full((len(wanted), len(queries)), np.nan)
    position = {rid: row for row, rid in enumerate(wanted)}
    for start in range(0, len(queries), batch):
        answers = engine.query_batch(collection, queries[start:start + batch], limit, ids=wanted if filtered else None, **params)
        cost.requests += 1
        cost.queries += len(answers)
        for offset, hits in enumerate(answers):
            for hit in hits:
                row = position.get(hit.id)
                if row is not None:
                    out[row, start + offset] = hit.score
    return out


def read_pages(engine: eg.Engine, collection: str, metric: str, ids: list[str], dim: int, scale: float, page_size: int,
               filtered: bool, params: dict, batch: int, cost: Cost) -> Block:
    """Accesses ``filter`` and ``basis``: one multiple of a basis vector per coordinate (and the origin for ``l2``).

    With the filter the queries are repeated for every page of
    ``page_size`` ids. Without it they are sent once and each answer holds
    the ``page_size`` best records of the collection.
    """
    probes = axis_probes(dim, np.arange(dim), 1.0, None, scale)
    reference = None
    if metric == "l2":
        probes, reference = np.vstack([reference_query(dim), probes]), 0
    if filtered:
        scores = np.vstack([ask(engine, collection, probes, ids[start:start + page_size], page_size, True, params, batch, cost)
                            for start in range(0, len(ids), page_size)])
    else:
        scores = ask(engine, collection, probes, ids, page_size, False, params, batch, cost)
    return Block(probes, reference, scores, np.arange(len(ids)))


def read_near(engine: eg.Engine, collection: str, metric: str, record_id: str, position: int, near: np.ndarray, scale: float,
              top_k: int, params: dict, batch: int, cost: Cost, steps: tuple[float, ...] = HOMING_STEPS) -> tuple[Block, dict]:
    """Access ``near``: probes around a vector the reader holds, for one record, without a filter.

    One reference query at ``scale * near``; then one query per coordinate,
    ``scale * (near + step * |near| * e_i)``. Coordinates whose answer does
    not hold the record are asked again with the next step. Returns the
    block and how many coordinates each step read.
    """
    dim = near.shape[0]
    norm = float(np.linalg.norm(np.asarray(near, dtype=np.float64)))
    queries = [reference_query(dim, near, scale)]
    scores = [ask(engine, collection, queries[0], [record_id], top_k, False, params, batch, cost)]
    used: dict[str, int] = {}
    todo = np.arange(dim)
    if np.isfinite(scores[0][0, 0]):
        for step in homing_steps(metric, steps):
            probes = axis_probes(dim, todo, step * norm, near, scale)
            got = ask(engine, collection, probes, [record_id], top_k, False, params, batch, cost)
            queries.append(probes)
            scores.append(got)
            seen = np.isfinite(got[0])
            used[f"{step:g}"] = int(seen.sum())
            todo = todo[~seen]
            if todo.size == 0:
                break
    return Block(np.vstack(queries), 0, np.hstack(scores), np.array([position])), used


# --- inputs ----------------------------------------------------------------------------


@dataclass
class Input:
    """One input (``raw`` or ``unit``): the stego records of every channel point, and the clean background records."""

    name: str
    precision: str
    covers: np.ndarray
    written: np.ndarray
    ids: list[str]
    groups: list[Any]
    background: np.ndarray
    background_ids: list[str]
    facts: dict = field(default_factory=dict)


def blind_points(pool: np.ndarray, args: argparse.Namespace) -> tuple[list, dict]:
    """The frozen operating points of the blind channels for vectors like ``pool``, and what they were built from.

    ``build_points`` of ``eval_backends.py`` is used unchanged; the sender
    estimates near-constant coordinates and minor directions from ``pool``.
    """
    dim = pool.shape[1]
    precision = ch.native_precision(pool)
    skip = ch.low_variance_coordinates(pool, cfg.SKIP_COORDS)
    protect, note = None, None
    if "protect" in args.encoders:
        room = len(skip) + cfg.PROTECT_DIRECTIONS <= dim - 2
        if cfg.PROTECT_DIRECTIONS > 0 and pool.shape[0] > dim and room:
            protect = np.vstack([ch.axis_directions(dim, skip), ch.minor_directions(pool, cfg.PROTECT_DIRECTIONS)])
        else:
            note = f"the `protect` encoders need more cover vectors than dimensions ({pool.shape[0]} for {dim})"
    points = [p for p in backends.build_points(dim, precision, skip, protect, args.point_precisions, args.encoders, args.families)
              if p[2].blind]
    facts = {"native_precision": precision, "skip": [int(i) for i in skip],
             "protected_directions": 0 if protect is None else int(protect.shape[0]), "protect_note": note,
             "estimated_from": int(pool.shape[0])}
    return points, facts


def build_input(name: str, vectors: np.ndarray, pool: np.ndarray, args: argparse.Namespace) -> Input:
    """Encode every blind operating point over its own ``args.n`` cover vectors; nothing here depends on an engine.

    ``vectors`` holds the cover vectors in the order they are used: the
    first ``args.n`` for the first point, and so on, then the background.
    """
    points, facts = blind_points(pool, args)
    n, dim = args.n, vectors.shape[1]
    need = len(points) * n + args.n_background
    if vectors.shape[0] < need:
        raise ValueError(f"{len(points)} channel points x {n} records + {args.n_background} background records need {need} vectors, "
                         f"got {vectors.shape[0]}")
    groups, blocks, ids = [], [], []
    t0 = time.perf_counter()
    for index, (point_name, info, channel, store) in enumerate(points):
        covers = vectors[index * n:(index + 1) * n]
        group_ids = eg.make_ids(n, f"{name}/{point_name}")
        bits = int(channel.capacity_bits(dim))
        payload = ch.random_payload(np.random.default_rng([args.seed, cfg.SEED_ADDED, INPUT_VARIANTS.index(name), index]), n, bits)
        stego = ch.to_precision(ch.encode_batch(channel, covers, payload, cfg.KEY, record_ids=group_ids), store)
        decoded = ch.decode_batch(channel, stego, cfg.KEY, record_ids=group_ids)
        info = {**info, "payload_bits": bits, "blind": True, "storage": store, "records": n,
                "delta_mean": float(ch.relative_displacement(covers, stego).mean()),
                "reference": {"bits": int(payload.size), "errors": backends.count_errors(payload, decoded)}}
        groups.append(backends.Group(point_name, info, channel, group_ids, payload, index * n, (index + 1) * n))
        blocks.append(stego.astype(np.float32))
        ids += group_ids
    total = len(points) * n
    covers = np.ascontiguousarray(vectors[:total])
    written = np.ascontiguousarray(np.concatenate(blocks, axis=0)) if blocks else np.zeros((0, dim), dtype=np.float32)
    background = np.ascontiguousarray(vectors[total:total + args.n_background], dtype=np.float32)
    norms = np.linalg.norm(vectors[:need], axis=1)
    facts = {**facts, "dim": dim, "n": n, "n_groups": len(groups), "stego_records": total, "background_records": int(background.shape[0]),
             "records": total + int(background.shape[0]), "norm": [float(norms.min()), float(norms.max())],
             "encode_seconds": time.perf_counter() - t0}
    return Input(name=name, precision=facts["native_precision"], covers=covers, written=written, ids=ids, groups=groups,
                 background=background, background_ids=eg.make_ids(int(background.shape[0]), f"{name}/clean"), facts=facts)


# --- what a reconstruction is worth -----------------------------------------------------


def channel_status(errors: int, raw_errors: int, bits: int) -> str:
    """``store``: the stored vectors do not give the channel either; else ``same``, ``errors`` or ``lost`` (module docstring)."""
    if raw_errors >= NOT_RECOVERED_BER * bits:
        return "store"
    if errors <= raw_errors:
        return "same"
    return "errors" if errors < NOT_RECOVERED_BER * bits else "lost"


def errors_per_vector(group: Any, values: np.ndarray, members: np.ndarray) -> np.ndarray:
    """Wrong bits of each given record of a group, decoded from ``values`` (one row per record) and the record ids alone."""
    ids = [group.ids[i] for i in members]
    with np.errstate(all="ignore"):
        decoded = ch.decode_batch(group.channel, values, cfg.KEY, record_ids=ids)
    return np.sum(np.asarray(decoded, dtype=np.uint8) != group.payload[members], axis=1)


def measure(reconstruction: np.ndarray, index: np.ndarray, stored: np.ndarray, groups: list, raw_errors: list[np.ndarray]) -> dict:
    """A reconstruction against the stored values, and every channel decoded from it.

    ``reconstruction[r]`` belongs to the stego record at position
    ``index[r]``; ``stored`` holds what a read by id returned for all stego
    records and ``raw_errors[g]`` the wrong bits per record of group ``g``
    decoded from those. Unread coordinates (``nan``) are set to zero for
    the comparison and for the decoders.
    """
    index = np.asarray(index, dtype=np.int64)
    target = np.ascontiguousarray(stored[index], dtype=np.float64)
    unread = ~np.isfinite(reconstruction)
    filled = np.ascontiguousarray(np.where(unread, 0.0, reconstruction))
    with np.errstate(over="ignore", invalid="ignore"):
        got32, want32 = filled.astype(np.float32), target.astype(np.float32)
    exact = (got32.view(np.uint32) == want32.view(np.uint32)) & ~unread
    norms = np.linalg.norm(target, axis=1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        relative = np.linalg.norm(filled - target, axis=1) / norms
    relative = np.where(np.isfinite(relative), relative, np.inf)
    channels = []
    for group, raw in zip(groups, raw_errors, strict=True):
        local = np.flatnonzero((index >= group.start) & (index < group.stop))
        if local.size == 0:
            continue
        members = index[local] - group.start
        errors = int(errors_per_vector(group, filled[local], members).sum())
        bits, raw_count = int(group.payload[members].size), int(raw[members].sum())
        channels.append({"name": group.name, "vectors": int(local.size), "bits": bits, "errors": errors, "raw_errors": raw_count,
                         "status": channel_status(errors, raw_count, bits)})
    return {
        "reconstruction": {
            "vectors": int(index.size), "coordinates": int(unread.size), "unread": int(unread.sum()),
            "bit_exact_coordinates": int(exact.sum()), "bit_exact_vectors": int(np.all(exact, axis=1).sum()),
            "relative_error_median": float(np.median(relative)) if index.size else None,
            "relative_error_max": float(relative.max()) if index.size else None,
        },
        "channels": channels,
    }


def condition_key(row: dict) -> tuple:
    return (row["input"], row["metric"], row["store"], row["search"], row["access"], row["scale"], row["decimals"])


def attribute(rows: list[dict], changed_at_write: dict[str, bool] | None = None) -> None:
    """Add ``outcome`` to every condition: whether the scores give the payload, and what stops the reader where not.

    A property of the interface (rounding, scores from codes, no filter)
    is named for a channel when the condition without that property, all
    else equal, reads the channel better; the missing filter also whenever
    it left coordinates unread. The float32 arithmetic of the score is
    named when the condition without any of the three does not read the
    channel as stored either. A channel that only the condition without
    any of them reads better is put down to the properties present,
    together. A channel the stored vectors
    do not give either is put down to the store when ``changed_at_write``
    says the store returned other bits than were written for it (the
    default), and to the channel otherwise.
    """
    changed_at_write = changed_at_write or {}
    by_key = {condition_key(r): r for r in rows}
    statuses = {key: {c["name"]: c["status"] for c in r["channels"]} for key, r in by_key.items()}

    def without(row: dict, changes: dict) -> tuple:
        return condition_key({**row, **changes})

    for row in rows:
        present = {}
        if row["decimals"] is not None:
            present["rounding"] = {"decimals": None}
        if row["search"] == "no rescore":
            present["quantisation"] = {"search": "rescore"}
        if row["access"] != "filter":
            present["no filter"] = {"access": "filter"}
        merged: dict = {}
        for change in present.values():
            merged.update(change)
        base = statuses.get(without(row, merged))
        # coordinates that an unfiltered answer did not hold are the missing filter at work, whatever else applies
        unread = row["access"] != "filter" and row["reconstruction"]["unread"] > 0
        counts = Counter(c["status"] for c in row["channels"])
        causes: Counter = Counter()
        for channel in row["channels"]:
            name, status = channel["name"], channel["status"]
            if status == "store":
                causes["store" if changed_at_write.get(name, True) else "written"] += 1
                continue
            if status == "same":
                continue
            factors = {factor for factor, change in present.items()
                       if _RANK.get(statuses.get(without(row, change), {}).get(name), -1) > _RANK[status]}
            if unread:
                factors.add("no filter")
            if base is None or name not in base:
                if not factors:
                    factors.add("undetermined")
            else:
                if not factors and _RANK[base[name]] > _RANK[status]:
                    factors.update(present)
                if _RANK[base[name]] < _RANK["same"]:
                    factors.add("arithmetic")
            causes.update(factors)
        readable = counts["same"] + counts["errors"] + counts["lost"]
        recovered = "n/a" if readable == 0 else "yes" if counts["same"] == readable else "no" if counts["lost"] == readable else "partly"
        worst = max((c["errors"] / c["bits"] for c in row["channels"] if c["status"] in ("errors", "lost")), default=None)
        row["outcome"] = {"recovered": recovered, "same": counts["same"], "errors": counts["errors"], "lost": counts["lost"],
                          "store": counts["store"], "worst_ber": worst,
                          "stopped_by": {factor: int(n) for factor, n in sorted(causes.items(), key=lambda item: -item[1])}}


# --- one collection ------------------------------------------------------------------------


def store_options(store: str) -> dict:
    """Collection options of a store kind: those of the configuration of that label in ``engines.STANDARD_CONFIGS``."""
    for config in eg.standard_configs("qdrant"):
        if config.label == STORES[store]:
            return dict(config.options)
    raise KeyError(f"no standard Qdrant configuration is labelled {STORES[store]!r}")


def run_collection(engine: eg.Engine, collection: str, variant: Input, metric: str, store: str, args: argparse.Namespace) -> dict:
    """Create and fill one collection, read it by id, then read it through scores under every condition."""
    dim, ids, groups = variant.covers.shape[1], variant.ids, variant.groups
    options = store_options(store)
    t0 = time.perf_counter()
    try:
        engine.create(collection, dim, metric, **options)
        engine.write(collection, ids + variant.background_ids, np.concatenate([variant.written, variant.background], axis=0))
        engine.finalize(collection)
        described = backends._plain(engine.describe(collection))
        stored = np.asarray(engine.read(collection, ids).vectors, dtype=np.float64)
        written = variant.written.astype(np.float64)
        raw_errors, group_facts, compared = [], [], []
        for g in groups:
            members = np.arange(g.stop - g.start)
            raw = errors_per_vector(g, stored[g.start:g.stop], members)
            stats = backends.compare(written[g.start:g.stop], stored[g.start:g.stop])
            raw_errors.append(raw)
            compared.append(stats)
            group_facts.append({"name": g.name, "bits": int(g.payload.size), "raw_errors": int(raw.sum()),
                                "returned_bit_exact": stats["exact_as_float32"], "normalised": stats["normalised"],
                                "off_unit": stats["off_unit"], "records": stats["n"]})
        merged = backends.merge_stats(compared)
        setup_seconds = time.perf_counter() - t0
        near_index = np.concatenate([np.arange(g.start, min(g.stop, g.start + args.n_near)) for g in groups]).astype(np.int64)
        accesses = [access for access in args.access if access != "near" or near_index.size]

        rows = []
        for search, params in SEARCHES[store].items():
            unit_scores: dict[str, np.ndarray] = {}
            for scale in args.scales:
                for access in accesses:
                    cost, extra = Cost(), {}
                    t1 = time.perf_counter()
                    if access == "near":
                        blocks, steps_used = [], Counter()
                        for position in near_index:
                            block, used = read_near(engine, collection, metric, ids[position], int(position),
                                                    variant.covers[position].astype(np.float32), scale, args.page_size, params,
                                                    args.batch, cost)
                            blocks.append(block)
                            steps_used.update(used)
                        extra["coordinates_read_per_step"] = dict(steps_used)
                        targets = int(near_index.size)
                    else:
                        block = read_pages(engine, collection, metric, ids, dim, scale, args.page_size, access == "filter", params,
                                           args.batch, cost)
                        blocks, targets = [block], len(ids)
                        if scale == 1.0:
                            unit_scores[access] = block.scores
                        elif access in unit_scores:
                            both = np.isfinite(block.scores) & np.isfinite(unit_scores[access])
                            extra["scores_vs_unit_queries"] = {
                                "compared": int(both.sum()),
                                "identical": int(np.sum(block.scores[both] == unit_scores[access][both])),
                                "scaled_exactly": int(np.sum(block.scores[both] == unit_scores[access][both] * scale))}
                    query_seconds = time.perf_counter() - t1
                    expected, formula = expected_queries(metric, access, dim, targets, args.page_size)
                    index = np.concatenate([b.index for b in blocks]) if blocks else np.zeros(0, dtype=np.int64)
                    for decimals in args.decimals:
                        parts = [reconstruct(metric, b.queries, round_scores(b.scores, decimals), b.reference) for b in blocks]
                        reconstruction = np.concatenate(parts, axis=0) if parts else np.zeros((0, dim))
                        rows.append({
                            "input": variant.name, "metric": metric, "store": store, "search": search, "access": access,
                            "scale": float(scale), "decimals": decimals,
                            "cost": {"targets": targets, "page_size": args.page_size, "queries": cost.queries,
                                     "requests": cost.requests, "queries_per_vector": cost.queries / targets if targets else None,
                                     "formula": formula, "formula_queries": expected, "seconds": query_seconds},
                            **measure(reconstruction, index, stored, groups, raw_errors), **extra})
                    log.info("%s | %s | %s | %s | %s | scale %g: %d queries in %.1f s", variant.name, metric, store, search, access,
                             scale, cost.queries, query_seconds)
        attribute(rows, {g["name"]: g["returned_bit_exact"] < g["records"] for g in group_facts})
    finally:
        try:
            engine.drop(collection)
        except Exception as e:  # noqa: BLE001 - cleaning up must not hide the result or the first error
            log.warning("could not drop %s: %s", collection, e)
    return {
        "collection": {"input": variant.name, "metric": metric, "store": store, "status": "ok", "options": options,
                       "score_kind": engine.score_kind(metric), "describe": described,
                       "records": int(len(ids) + len(variant.background_ids)), "stego_records": len(ids), "read_by_id": merged,
                       "what_happened": backends.describe_transform(merged), "groups": group_facts,
                       "setup_seconds": setup_seconds, "seconds": time.perf_counter() - t0},
        "rows": rows,
    }


# --- report ------------------------------------------------------------------------------


def display_path(path: Path | None) -> str | None:
    """A path as the outputs show it: relative to the repository when inside it, otherwise the file name only."""
    if path is None:
        return None
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return resolved.name


def scale_label(scale: float) -> str:
    exponent = math.log2(scale) if scale > 0 else 0.0
    return f"2^{int(exponent)}" if exponent >= 10 and exponent == int(exponent) else f"{scale:g}"


def decimals_label(decimals: int | None) -> str:
    return "float32" if decimals is None else f"{decimals} decimals"


def fmt_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, str | int):
        return str(value)
    return "0" if value == 0 else f"{value:.{digits}g}"


def ber_cell(errors: int, bits: int) -> str:
    """Bit errors with the rate or, when no error was seen, its 95% upper bound (the bits tested have their own column)."""
    if not bits:
        return "—"
    return f"0 (< {ek.zero_event_bound(bits):.1e})" if errors == 0 else f"{errors} ({errors / bits:.2g})"


def outcome_text(row: dict) -> str:
    """Whether the scores give the payload under this condition, in one phrase."""
    o = row["outcome"]
    readable = o["same"] + o["errors"] + o["lost"]
    if o["recovered"] == "n/a":
        return f"n/a: the stored vectors do not give any of the {o['store']} channels either"
    if o["recovered"] == "yes":
        text = f"**yes**: all {readable} channels as from the stored vectors"
    else:
        parts = [f"{o['same']} of {readable} channels as from the stored vectors"]
        if o["errors"]:
            parts.append(f"{o['errors']} with more bit errors")
        if o["lost"]:
            parts.append(f"{o['lost']} not recovered")
        text = f"**{o['recovered']}**: " + ", ".join(parts) + f" (worst BER {fmt_number(o['worst_ber'])})"
    return text + (f"; {o['store']} more are lost in the store itself" if o["store"] else "")


def stopped_text(row: dict) -> str:
    causes = row["outcome"]["stopped_by"]
    return "; ".join(f"{FACTORS[factor]} ({n})" for factor, n in causes.items()) if causes else "—"


def condition_cells(row: dict) -> list[str]:
    """The measurement columns shared by all condition tables."""
    rec, cost = row["reconstruction"], row["cost"]
    return [f"{cost['queries']} / {cost['targets']} = {fmt_number(cost['queries_per_vector'], 3)}",
            f"{fmt_number(rec['relative_error_median'])} / {fmt_number(rec['relative_error_max'])}",
            f"{rec['bit_exact_coordinates']} / {rec['coordinates']}", f"{rec['bit_exact_vectors']} / {rec['vectors']}",
            f"{rec['unread']} / {rec['coordinates']}", outcome_text(row), stopped_text(row)]


CONDITION_HEADER = ("queries / records = per vector | relative error, median / max | coordinates bit-exact | vectors bit-exact | "
                    "coordinates not read | do the scores give the payload? | what stops the reader (channels)")
CONDITION_RULE = "---:|---:|---:|---:|---:|---|---|"


def write_report(out_dir: Path, summary: dict) -> None:
    rows, inputs, collections = summary["rows"], summary["inputs"], summary["collections"]
    engine = summary["engine"]
    versions = engine.get("versions") or {}
    md = [f"# What a reader of similarity scores recovers: `{summary['label']}`\n"]
    if not summary["complete"]:
        md.append("**This run was not finished: the collections below are the ones that had been run when it stopped.**\n")
    md.append(f"- Embeddings: `{summary['embeddings']}` ({summary['n_vectors']} x {summary['dim']}); {summary['n_rows']} rows drawn with "
              f"seed {summary['seed']} (SHA-256 of their bytes `{summary['rows_sha256'][:16]}`)"
              + (f"; chunks file `{summary['chunks']}` ({summary['n_documents']} documents among the rows)" if summary["chunks"] else "")
              + ".")
    for name, v in inputs.items():
        what = "model output as stored in the file" if name == "raw" else "the same vectors L2-normalised, as float32"
        cast = " (**cast to float32 by this script**: the file holds wider values)" if v.get("input_cast") else ""
        md.append(f"- Input `{name}` (`--normalize {summary['normalize']}`): {what}{cast}; narrowest exact type "
                  f"{_WIDTH_NAMES[v['native_precision']]}, norms {v['norm'][0]:.6g} to {v['norm'][1]:.6g}. Every collection holds "
                  f"{v['stego_records']} stego records ({v['n_groups']} blind channel operating points x {v['n']} records, each record "
                  f"on its own cover vector, with its own random payload and its own record id) and {v['background_records']} clean "
                  "records of other chunks; no clean copy of a stego record's cover is in the collection.")
        if v.get("protect_note"):
            md.append(f"  - {v['protect_note']}; those rows are absent.")
    md.append(f"- Channels: the frozen operating points of `analysis/eval_config.py` (protocol v{cfg.PROTOCOL_VERSION}) for the blind "
              "channels, built by `channel_points` of `scripts/eval_detection.py`, for storage types "
              + ", ".join(f"`{p}`" for p in summary["point_precisions"]) + " (`native`: the input's own precision); encoders "
              + ", ".join(f"`{e}`" for e in summary["encoders"]) + ". Section 6 lists them with their payload and displacement.")
    if engine.get("status") == "ok":
        image = f", image `{versions['image']}` ({(versions.get('image_id') or '')[7:19]})" if versions.get("image") else ""
        md.append(f"- Engine: `{engine['name']}`, server {versions.get('server') or '—'}, client {versions.get('client') or '—'}{image}; "
                  + (f"one container named `{CONTAINER_PREFIX}*`, memory limit {engine['memory']}, loopback ports, started and removed "
                     "by this script. " if engine["kind"] == "docker" else "**no server**: the client library's own re-implementation, "
                     "which ignores quantisation and search parameters; these numbers say nothing about the server. ")
                  + f"Scores: {'; '.join(f'{METRIC_LABELS[m]}: {k}' for m, k in summary['score_kinds'].items())}.")
    else:
        md.append(f"- Engine `{engine['name']}`: **not run**: {engine.get('reason')}")
    md.append(f"- The reader never reads a vector. It sends query vectors of its choice, at most {summary['page_size']} records come "
              "back per query (ids and scores), and it computes coordinates from its queries and the scores "
              "(`reconstruct`; unread coordinates are set to zero). The existing channel decoders then run on that, with the record "
              "id as the only other input.")
    md.append("- Access. *id filter*: one multiple of a basis vector per coordinate (and the origin on a Euclidean collection), with "
              f"a result-set filter on the ids of a page of {summary['page_size']} records. *no filter*: the same queries without "
              "the filter; a coordinate of a record is read only when the record is among the "
              f"{summary['page_size']} best of the collection for that query. *no filter, vector near the record*: the reader holds "
              "the clean cover of the record (float32) and sends it and, per coordinate, a copy that differs in that coordinate by "
              "a step relative to its norm (steps " + ", ".join(f"{s:g}" for s in summary["constants"]["HOMING_STEPS"])
              + "; " + "; ".join(f"{METRIC_LABELS[m]}: {o}" for m, o in summary["constants"]["HOMING_ORDER"].items())
              + f"), for {summary['n_near']} record{'' if summary['n_near'] == 1 else 's'} per channel point; a coordinate whose "
              "answer does not hold the record is asked again with the next step. A blind decoder needs no cover: the cover is "
              "extra knowledge of this reader.")
    md.append("- *Query scale*: every query vector is multiplied by it. *Scores*: `float32` as the engine returned them; `4 decimals`: "
              "rounded by this script before the reader sees them (the engine does not round; this stands for an interface in front "
              "of it that does).")
    md.append("- *Raw read*: the same records read by id from the same collection and decoded: what a reader of stored vectors "
              "gets. *As from the stored vectors*: the scores give no more bit errors than the raw read. *With more bit errors*: "
              f"more, but below {NOT_RECOVERED_BER:g} of the bits. *Not recovered*: {NOT_RECOVERED_BER:g} of the bits or more are "
              f"wrong. *Lost in the store*: the raw read itself has {NOT_RECOVERED_BER:g} of the bits or more wrong. Bit errors are "
              "counted over all bits of all records of a channel point; with none seen, the 95% upper bound `1 - 0.05 ** (1 / bits)` "
              "is given.")
    md.append("- *What stops the reader*: a property of the interface is named for a channel when the condition without it, all "
              "else equal, reads that channel better (full-precision scores instead of rounded ones, rescoring instead of codes, the "
              "id filter instead of none), and the missing filter also whenever it left coordinates unread; the float32 arithmetic "
              "of the score is named when the condition without any of the three does not read the channel as stored either. The "
              "number in brackets is the number of channel points it applies to.")
    md.append("- **Every row is one fixed reader.** A row where the payload is not recovered shows that this reader fails, not "
              "that no reader of scores succeeds. Not run: averaging over more queries against rounding; the probes of *vector "
              "near the record* together with the id filter; a search for the scale of a vector under cosine; any decoder other "
              "than the existing ones.")
    host = summary["host"]
    md.append(f"- Configuration commit `{summary['git']['commit']}`"
              + (" (working tree had uncommitted changes)" if summary["git"]["dirty"] else "") + f"; host: {host['platform']}, "
              f"Python {host['python']}, numpy {host['numpy']}, Docker {host['docker'] or 'not used'}.")
    if summary["deviations"]:
        md.append(f"- **Deviations from the defaults of this script**: {summary['deviations']}.")

    def where(r: dict) -> str:
        return f"{r['input']} | {METRIC_LABELS[r['metric']]}"

    def pick(**fixed: Any) -> list[dict]:
        return [r for r in rows if all(r[k] == v for k, v in fixed.items())]

    reference = {"search": "exact", "access": "filter", "scale": 1.0, "decimals": None}
    md.append("\n## 1. One property at a time\n")
    md.append("Each table varies one group of conditions and holds the others at the reference: a collection without "
              "quantisation searched exactly, the id filter, unit query vectors, scores as returned. Section 4 has every "
              "combination.\n")
    head = "| input | metric | {} | " + CONDITION_HEADER + " |"
    rule = "|---|---|---|" + CONDITION_RULE

    md.append("**(i), (ii) Result-set filter, by metric**\n")
    shown = pick(search="exact", scale=1.0, decimals=None)
    if shown:
        md += [head.format("access"), rule]
        md += [f"| {where(r)} | {ACCESS_LABELS[r['access']]} | " + " | ".join(condition_cells(r)) + " |" for r in shown]
    else:
        md.append("Not run (the reference collection, scale or score precision was left out).")

    md.append("\n**(iii) Score precision and query scale** (id filter)\n")
    shown = pick(search="exact", access="filter")
    if shown:
        md += [head.format("query scale, scores"), rule]
        md += [f"| {where(r)} | {scale_label(r['scale'])}, {decimals_label(r['decimals'])} | " + " | ".join(condition_cells(r)) + " |"
               for r in shown]
        scaled = [r for r in shown if "scores_vs_unit_queries" in r and r["decimals"] is None]
        if scaled:
            md.append("\nScores of the scaled queries against the scores of the unit queries, for the same records and coordinates "
                      "(*identical*: the engine returned the same number, so the scale changed nothing; *scaled exactly*: the "
                      "number times the scale):\n")
            md += ["| input | metric | query scale | scores compared | identical | scaled exactly |", "|---|---|---|---:|---:|---:|"]
            for r in scaled:
                s = r["scores_vs_unit_queries"]
                md.append(f"| {where(r)} | {scale_label(r['scale'])} | {s['compared']} | {s['identical']} | {s['scaled_exactly']} |")
    else:
        md.append("Not run (the reference collection or the id filter was left out).")

    md.append("\n**(iv) Quantisation and rescoring** (id filter, unit query vectors, scores as returned)\n")
    shown = pick(access="filter", scale=1.0, decimals=None)
    if shown:
        md += [head.format("collection and search"), rule]
        md += [f"| {where(r)} | {SEARCH_LABELS[r['search']]} | " + " | ".join(condition_cells(r)) + " |" for r in shown]
        if any(r["search"] == "no rescore" for r in shown):
            md.append("\nWithout rescoring the engine scores a quantised query against the quantised vectors. A query outside the "
                      "value range of the stored vectors is clipped, so the relative error of those rows also contains the reader's "
                      "choice of query, not only the width of the code.")
    else:
        md.append("Not run (the id filter, the unit scale or the full-precision scores were left out).")
    for key, text in reference.items():
        if not any(r[key] == text for r in rows) and rows:
            md.append(f"\nThe reference level of `{key}` was not part of this run: tables of this section may be empty.")

    md.append("\n## 2. Collections, and what a read by id returns\n")
    md.append("*Returned bit-exact*: stego records whose read by id has the float32 bits that were written. *Raw read*: channel "
              f"points whose raw read has fewer than {NOT_RECOVERED_BER:g} of the bits wrong, of the points stored. The score rows "
              "of this report are compared with this read, not with what was written.\n")
    md += ["| input | metric | collection | records | indexed vectors | stego records returned bit-exact | normalised at the write | "
           "what happened | raw read: channel points decodable | setup (s) |", "|---|---|---|---:|---:|---:|---:|---|---:|---:|"]
    for c in collections:
        if c["status"] != "ok":
            continue
        s = c["read_by_id"]
        usable = sum(g["raw_errors"] < NOT_RECOVERED_BER * g["bits"] for g in c["groups"])
        md.append(f"| {c['input']} | {METRIC_LABELS[c['metric']]} | {STORES[c['store']]} | {c['records']} | "
                  f"{fmt_number(c['describe'].get('indexed_vectors_count'))} | {s['exact_as_float32']} / {s['n']} | "
                  f"{s['normalised']} / {s['off_unit']} off unit norm | {c['what_happened']} | {usable} / {len(c['groups'])} | "
                  f"{c['setup_seconds']:.1f} |")

    md.append("\n## 3. Query cost\n")
    md.append(f"T records to read, at most k = {summary['page_size']} records per answer, dimension d = {summary['dim']}. *Queries "
              "sent* and *per vector* are counted, for the reference collection and unit query vectors; the formula is the one "
              f"the count is checked against. A batch request carries up to {summary['batch']} queries here "
              f"({engine.get('requests_per_batch') or 'engine not run'}), so a limit on requests does not bound the queries.\n")
    md += ["| result set | input | metric | queries (formula) | T | queries sent | formula gives | requests | queries per vector | "
           "coordinates not read |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in pick(search="exact", scale=1.0, decimals=None):
        cost, rec = r["cost"], r["reconstruction"]
        control = {"filter": "controlled (id filter)", "basis": "not controlled",
                   "near": "not controlled, one vector near each record"}[r["access"]]
        md.append(f"| {control} | {where(r)} | {cost['formula']} | {cost['targets']} | {cost['queries']} | {cost['formula_queries']} | "
                  f"{cost['requests']} | {fmt_number(cost['queries_per_vector'], 4)} | {rec['unread']} / {rec['coordinates']} |")
    md.append(f"\nWithout a filter and without a vector near the record, a query reads a coordinate of the k best records only. In "
              "a collection of N records that is k / N of the coordinates on average if every record were equally often among "
              f"the best; here N = {max((c['records'] for c in collections if c['status'] == 'ok'), default=0)}, and a larger "
              "collection leaves this reader less.")
    near = [r for r in rows if r["access"] == "near" and r["decimals"] is None and r.get("coordinates_read_per_step")]
    if near:
        md.append("\nSteps of the probes near a record, and the coordinates each step read (reference collection, unit queries):\n")
        md += ["| input | metric | step (x norm): coordinates read |", "|---|---|---|"]
        for r in near:
            if r["search"] == "exact" and r["scale"] == 1.0:
                md.append(f"| {where(r)} | " + ", ".join(f"{step}: {n}" for step, n in r["coordinates_read_per_step"].items()) + " |")

    md.append("\n## 4. Every condition\n")
    md += ["| input | metric | collection and search | access | query scale | scores | " + CONDITION_HEADER + " |",
           "|---|---|---|---|---|---|" + CONDITION_RULE]
    for r in rows:
        md.append(f"| {where(r)} | {SEARCH_LABELS[r['search']]} | {ACCESS_LABELS[r['access']]} | {scale_label(r['scale'])} | "
                  f"{decimals_label(r['decimals'])} | " + " | ".join(condition_cells(r)) + " |")

    md.append("\n## 5. Bit errors per channel\n")
    md.append("One table per input, metric, collection and search, and access. *Raw read*: bit errors of the same records read by "
              "id. The other columns: bit errors of the channel decoded from the scores, per query scale and score precision. A "
              "cell is the number of wrong bits and, in brackets, the bit error rate or, with no wrong bit, its 95% upper bound. "
              "*not rec.*, *errors*, *store* mark a cell that is not *as from the stored vectors*.\n")
    marks = {"same": "", "errors": " errors", "lost": " **not rec.**", "store": " store"}
    tables: dict[tuple, list[dict]] = {}
    for r in rows:
        tables.setdefault((r["input"], r["metric"], r["search"], r["access"]), []).append(r)
    for (name, metric, search, access), members in tables.items():
        md.append(f"**{name} | {METRIC_LABELS[metric]} | {SEARCH_LABELS[search]} | {ACCESS_LABELS[access]}**\n")
        columns = [f"{scale_label(r['scale'])}, {decimals_label(r['decimals'])}" for r in members]
        md += ["| channel | records | bits tested | raw read | " + " | ".join(columns) + " |",
               "|---|---:|---:|---:|" + "---:|" * len(columns)]
        by_name = [{c["name"]: c for c in r["channels"]} for r in members]
        for first in members[0]["channels"]:
            cells = [ber_cell(c[first["name"]]["errors"], c[first["name"]]["bits"]) + marks[c[first["name"]]["status"]]
                     if first["name"] in c else "—" for c in by_name]
            md.append(f"| {first['name']} | {first['vectors']} | {first['bits']} | {ber_cell(first['raw_errors'], first['bits'])} | "
                      + " | ".join(cells) + " |")
        md.append("")

    md.append("## 6. Channel operating points\n")
    md.append("Payload in bits per vector, mean relative displacement `||v' - v|| / ||v||` of the stego vector against its cover, "
              "and the bit errors when the vectors are decoded as written, without a store.\n")
    for name, v in inputs.items():
        md.append(f"**Input `{name}`**\n")
        md += ["| channel | stored as | payload bits/vector | records | displacement | bit errors / bits, no store |",
               "|---|---|---:|---:|---:|---|"]
        for g in v["groups"]:
            md.append(f"| {g['name']} | {g['storage']} | {g['payload_bits']} | {g['records']} | {g['delta_mean']:.2g} | "
                      f"{backends.fmt_ber(g['reference'])} |")
        md.append("")

    md.append("## 7. Not run\n")
    failed = [c for c in collections if c["status"] != "ok"]
    if engine.get("status") != "ok":
        md.append(f"- The engine did not start: {engine.get('reason')}")
    elif not failed:
        md.append("Every collection of this run was created and read.")
    for c in failed:
        md.append(f"- {c['input']} | {METRIC_LABELS[c['metric']]} | {STORES[c['store']]}: {c['status']}: {c['reason']}")
    md.append(f"\nRun time: {sum(c.get('seconds', 0.0) for c in collections):.0f} s in the collections (create, write, read, queries), "
              f"{sum(v['encode_seconds'] for v in inputs.values()):.0f} s to encode the channels.")
    (out_dir / "report.md").write_text("\n".join(md) + "\n")


def write_outputs(out_dir: Path, summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_report(out_dir, summary)
    (out_dir / "summary.json").write_text(json.dumps(backends._json_safe(summary), indent=1, allow_nan=False))


# --- main --------------------------------------------------------------------------------


def constants() -> dict:
    """Every upper-case constant of this module as JSON values (paths are left out)."""
    return {name: backends._plain(value) for name, value in globals().items() if name.isupper() and not isinstance(value, Path)}


def estimated_memory(pool_rows: int, records: int, dim: int) -> float:
    """Rough peak of this process in bytes: float64 copies of the pool, of the records and of the scores of one pass."""
    return 8.0 * dim * (4.0 * pool_rows + 8.0 * records)


def _floats(value: str, what: str) -> tuple[float, ...]:
    try:
        items = tuple(float(part) for part in value.split(",") if part.strip())
    except ValueError:
        raise SystemExit(f"{what}: expected comma-separated numbers, got {value!r}") from None
    if not items or any(not math.isfinite(x) or x <= 0 for x in items):
        raise SystemExit(f"{what}: expected positive numbers, got {value!r}")
    return items


def _decimals(value: str) -> tuple[int | None, ...]:
    items = []
    for part in (p.strip() for p in value.split(",") if p.strip()):
        if part != "full" and not part.isdigit():
            raise SystemExit(f"--score-decimals: expected 'full' or a number of decimals, got {part!r}")
        items.append(None if part == "full" else int(part))
    if not items:
        raise SystemExit("--score-decimals: nothing given")
    return tuple(items)


def run(args: argparse.Namespace) -> int:
    """The whole experiment; a termination or hang-up signal ends it through the clean-up of the running engine."""
    previous = {signum: signal.signal(signum, backends._terminate) for signum in (signal.SIGTERM, signal.SIGHUP)}
    try:
        return _run(args)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _run(args: argparse.Namespace) -> int:
    emb_all = np.load(args.embeddings, mmap_mode="r")
    if emb_all.ndim != 2:
        raise SystemExit(f"{display_path(args.embeddings)}: expected a matrix (records, dimensions), got shape {emb_all.shape}")
    total, dim = emb_all.shape
    if args.n < 1 or args.n_near < 0 or args.n_background < 0 or args.page_size < 1 or args.batch < 1:
        raise SystemExit("--n, --page-size and --batch must be at least 1, --n-near and --n-background at least 0")
    args.n_near = min(args.n_near, args.n)

    # The number of channel points depends on the vectors (their precision, and whether there are enough of them for the
    # `protect` encoders), so it is found on the sender's pool first; the rows are drawn once it is known.
    _, provisional = backends.select_rows(total, 1, args.pool_size, args.seed)
    sample = np.asarray(emb_all[provisional], dtype=np.float64)
    need = max(len(blind_points(backends.input_vectors(sample, name)[0], args)[0]) for name in args.inputs) * args.n + args.n_background
    if need > total:
        raise SystemExit(f"{need} vectors are needed ({args.n} per channel point and {args.n_background} background records), the "
                         f"file has {total}: lower --n")
    rows, pool_rows = backends.select_rows(total, need, args.pool_size, args.seed)
    if estimated_memory(pool_rows.size, need, dim) > MEMORY_BUDGET:
        raise SystemExit(f"about {estimated_memory(pool_rows.size, need, dim) / 1e9:.1f} GB would be needed in this process (budget "
                         f"{MEMORY_BUDGET / 1e9:.1f} GB): lower --n or --pool-size")
    order = np.random.default_rng([args.seed, SEED_ASSIGN]).permutation(rows.size)
    n_documents = None
    if args.chunks:
        with Path(args.chunks).open(encoding="utf-8") as f:
            documents = [json.loads(line)["doc_id"] for line in f]
        if len(documents) != total:
            raise SystemExit(f"{len(documents)} chunks for {total} embeddings")
        n_documents = len({documents[i] for i in rows})
    pool = np.asarray(emb_all[pool_rows], dtype=np.float64)
    position = np.searchsorted(pool_rows, rows)[order]

    variants: list[Input] = []
    for name in args.inputs:
        pool_v, cast = backends.input_vectors(pool, name)
        try:
            variant = build_input(name, pool_v[position], pool_v, args)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        if not variant.groups:
            raise SystemExit("no blind channel operating point is selected by --families, --encoders and --point-precisions")
        variant.facts["input_cast"] = "float32" if cast else None
        variants.append(variant)
        log.info("input %s: %d channel points x %d records + %d background records, %d dimensions, native precision %s, encoded in "
                 "%.0f s", name, len(variant.groups), args.n, len(variant.background_ids), dim, variant.precision,
                 variant.facts["encode_seconds"])

    cls = eg.ENGINES[args.engine]
    defaults = {"n": N_RECORDS, "n_near": N_NEAR, "n_background": N_BACKGROUND, "pool_size": POOL_SIZE, "seed": SEED,
                "normalize": DEFAULT_NORMALIZE, "point_precisions": POINT_PRECISIONS, "encoders": ENCODERS, "families": FAMILIES,
                "metrics": METRICS, "stores": tuple(STORES), "access": ACCESS, "scales": QUERY_SCALES, "decimals": SCORE_DECIMALS,
                "page_size": PAGE_SIZE, "batch": BATCH, "engine": ENGINES[0]}
    deviations = ", ".join(f"{key} = {getattr(args, key)}" for key, value in defaults.items() if getattr(args, key) != value)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / args.label / timestamp
    summary: dict = {
        "experiment": EXPERIMENT, "timestamp": timestamp, "label": args.label, "protocol_version": cfg.PROTOCOL_VERSION,
        "complete": False, "embeddings": display_path(args.embeddings), "chunks": display_path(args.chunks),
        "n_vectors": int(total), "dim": int(dim), "n_rows": int(rows.size), "n_documents": n_documents, "seed": args.seed,
        "normalize": args.normalize, "rows_selected": [int(i) for i in rows[order]],
        "rows_sha256": hashlib.sha256(np.ascontiguousarray(pool[position]).tobytes()).hexdigest(), "pool_size": int(pool_rows.size),
        "n": args.n, "n_near": args.n_near, "n_background": args.n_background,
        "point_precisions": list(args.point_precisions), "encoders": list(args.encoders), "families": list(args.families),
        "metrics": list(args.metrics), "stores": list(args.stores), "access": list(args.access), "scales": list(args.scales),
        "decimals": list(args.decimals), "page_size": args.page_size, "batch": args.batch, "deviations": deviations,
        "constants": constants(),
        "container": {"prefix": CONTAINER_PREFIX, "cpus": args.container_cpus, "cpu_shares": CONTAINER_CPU_SHARES,
                      "memory": getattr(cls, "memory", None), "start_timeout": args.start_timeout},
        "config": cfg.as_dict(), "git": cfg.git_state(PROJECT_ROOT),
        "host": {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
                 "docker": backends.docker_version() if cls.kind == "docker" else None},
        "inputs": {v.name: {**v.facts, "groups": [{"name": g.name, **g.info} for g in v.groups]} for v in variants},
        "store_options": {store: store_options(store) for store in args.stores},
        "searches": {store: SEARCHES[store] for store in args.stores},
        "score_kinds": {},
        "engine": {"name": args.engine, "kind": cls.kind, "status": "not started", "reason": None, "versions": None,
                   "memory": getattr(cls, "memory", None), "requests_per_batch": None},
        "collections": [], "rows": [],
    }

    if args.remove_leftovers and cls.kind == "docker":
        removed = eg.remove_evaluation_containers(CONTAINER_PREFIX)
        if removed:
            log.info("removed leftover containers: %s", ", ".join(removed))
    kwargs = ({"container_prefix": CONTAINER_PREFIX, "cpus": args.container_cpus, "cpu_shares": CONTAINER_CPU_SHARES,
               "start_timeout": args.start_timeout} if cls.kind == "docker" else {})
    entry = summary["engine"]
    t0 = time.perf_counter()
    try:
        with eg.open_engine(args.engine, **kwargs) as engine:
            entry.update(status="ok", versions=engine.versions(), container=getattr(engine, "container", None),
                         requests_per_batch=engine.requests_per_batch, start_seconds=time.perf_counter() - t0)
            summary["score_kinds"] = {metric: engine.score_kind(metric) for metric in args.metrics}
            log.info("%s started in %.0f s: %s", args.engine, entry["start_seconds"], entry["versions"])
            counter = 0
            for variant in variants:
                for metric in args.metrics:
                    for store in args.stores:
                        counter += 1
                        collection = f"vsq{counter:03d}{variant.name[0]}"
                        base = {"input": variant.name, "metric": metric, "store": store}
                        try:
                            result = run_collection(engine, collection, variant, metric, store, args)
                        except eg.ConfigUnsupported as e:
                            result = {"collection": {**base, "status": "unsupported", "reason": str(e)}, "rows": []}
                        except Exception as e:  # noqa: BLE001 - one failing collection must not end the run
                            log.exception("%s / %s / %s failed", variant.name, metric, store)
                            result = {"collection": {**base, "status": "error", "reason": f"{type(e).__name__}: {str(e)[:400]}"},
                                      "rows": []}
                        summary["collections"].append(result["collection"])
                        summary["rows"] += result["rows"]
                        write_outputs(out_dir, summary)
    except eg.EngineUnavailable as e:
        entry.update(status="unavailable", reason=str(e))
        log.warning("%s is not available: %s", args.engine, e)
    entry["seconds"] = time.perf_counter() - t0
    ok = entry["status"] == "ok" and all(c["status"] == "ok" for c in summary["collections"])
    summary["complete"] = entry["status"] == "ok"
    write_outputs(out_dir, summary)
    log.info("wrote %s", out_dir)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--embeddings", type=Path, required=True, help="emb_<corpus>_<model>.npy (records x dimensions)")
    parser.add_argument("--chunks", type=Path, default=None,
                        help="chunks_<corpus>.jsonl of the embeddings (checked against their number; documents are counted)")
    parser.add_argument("--normalize", choices=sorted(NORMALIZE), default=DEFAULT_NORMALIZE,
                        help="l2 (default): input `unit`, L2-normalised and stored as float32; none: input `raw`, the vectors as "
                             "they are in the file; both: every collection is run once with either input.")
    parser.add_argument("--n", type=int, default=N_RECORDS, help="Stego records per channel operating point.")
    parser.add_argument("--n-near", type=int, default=N_NEAR, dest="n_near",
                        help="Of them, records per channel point read without a filter from a vector near the record.")
    parser.add_argument("--n-background", type=int, default=N_BACKGROUND, dest="n_background",
                        help="Clean records of other chunks in every collection.")
    parser.add_argument("--metrics", default=",".join(METRICS), help="Collection metrics to run.")
    parser.add_argument("--stores", default=",".join(STORES),
                        help="Collections to run: exact (no quantisation, exact search), sq (scalar int8 quantisation, with and "
                             "without rescoring).")
    parser.add_argument("--access", default=",".join(ACCESS),
                        help="How the reader asks: filter (id filter), basis (the same queries without a filter), near (no filter, "
                             "probes around a vector near the record).")
    parser.add_argument("--scales", default=",".join(repr(s) for s in QUERY_SCALES),
                        help="Factors every query vector is multiplied by.")
    parser.add_argument("--score-decimals", default="full,4", dest="decimals",
                        help="Score precisions the reader sees: full (as returned) and numbers of decimals.")
    parser.add_argument("--page-size", type=int, default=PAGE_SIZE, dest="page_size",
                        help="Records per answer: the limit of every query and the number of ids in a filter.")
    parser.add_argument("--batch", type=int, default=BATCH, help="Queries per batch request.")
    parser.add_argument("--point-precisions", default=",".join(POINT_PRECISIONS), dest="point_precisions",
                        help="Storage types whose frozen operating points are run (native = the input's precision).")
    parser.add_argument("--encoders", default=",".join(ENCODERS), help="Encoder rounds of the QIM points to run.")
    parser.add_argument("--families", default=",".join(FAMILIES), help="Blind channel families to run.")
    parser.add_argument("--pool-size", type=int, default=POOL_SIZE, dest="pool_size",
                        help="Cover vectors from which the sender estimates near-constant coordinates and minor directions.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--engine", choices=ENGINES, default=ENGINES[0],
                        help="qdrant (server, gRPC), qdrant-rest (server, JSON) or qdrant-local (no server; for tests only).")
    parser.add_argument("--container-cpus", type=float, default=CONTAINER_CPUS, dest="container_cpus")
    parser.add_argument("--start-timeout", type=float, default=None, dest="start_timeout",
                        help="Seconds to wait for the container to be ready (default: the engine's).")
    parser.add_argument("--remove-leftovers", action="store_true", dest="remove_leftovers",
                        help=f"Remove containers named {CONTAINER_PREFIX}* left over by a killed run before starting.")
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "results" / EXPERIMENT, dest="out_root")
    args = parser.parse_args(argv)
    args.inputs = NORMALIZE[args.normalize]
    args.point_precisions = backends._choices(args.point_precisions, POINT_PRECISIONS, "--point-precisions")
    args.encoders = backends._choices(args.encoders, ENCODERS, "--encoders")
    args.families = backends._choices(args.families, FAMILIES, "--families")
    args.metrics = backends._choices(args.metrics, METRICS, "--metrics")
    args.stores = backends._choices(args.stores, tuple(STORES), "--stores")
    args.access = backends._choices(args.access, ACCESS, "--access")
    args.scales = _floats(args.scales, "--scales")
    args.decimals = _decimals(args.decimals)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
