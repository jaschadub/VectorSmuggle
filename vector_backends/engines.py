# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Vector engines behind one small interface, for the revised evaluation.

The evaluation asks what an engine *returns* for a vector it was given
(``scripts/eval_backends.py``), what a reader learns from similarity scores
alone (``scripts/eval_query_reader.py``) and whether a commitment made over a
vector still verifies after the engine has stored it
(``scripts/eval_vectorpin.py``). All three need the same five operations on
many engines:

* start and stop the engine (a container, or an embedded library);
* create a collection with a metric and engine-specific options;
* write vectors with ids and one metadata field;
* read records back by id;
* run a similarity query and get ids with scores.

The classes of ``vector_backends/*_backend.py`` cannot be used for this: they
L2-normalise every vector before the insert, so they measure the harness, not
the engine. The rule of this module is the opposite:

    **Nothing here normalises a vector or changes its values.** ``write``
    hands the client library the array it was given (as ``float32`` values,
    in the form that client takes: a list of Python floats, a numpy array or
    a byte string). ``read`` returns what the native client returned, as
    ``float64`` (which holds every float16 / float32 / float64 value
    exactly), together with a description of the native type.

There is one exception, and it is reported, not hidden: a collection whose
storage type is narrower or wider than float32 and whose client accepts
only values of that type (a Redis ``FLOAT16`` blob, a Milvus
``FLOAT16_VECTOR``). There the engine class does the cast and
``describe(name)["harness_cast"]`` names it.

Engines and how they run:

=============  ========  ===============================================
key            runs as   notes
=============  ========  ===============================================
faiss          library   no ids, no metadata: both are kept by this class
chroma         library   ``PersistentClient`` in a temporary directory
lancedb        library   temporary directory
qdrant-local   library   qdrant-client's pure-Python local mode (it is
                         *not* the server: results differ on cosine)
qdrant         Docker    gRPC transport (exact float32 on the wire)
qdrant-rest    Docker    REST / JSON transport
pgvector       Docker    ``vector`` and ``halfvec`` columns
weaviate       Docker
redis          Docker    Redis Stack, vector field of a hash
chroma-http    Docker
milvus         Docker    standalone with embedded etcd
opensearch     Docker    k-NN plugin
=============  ========  ===============================================

Containers are started one at a time (``start`` refuses while another
container with the same name prefix exists; the prefix is ``vs-eval-``
unless the caller passes ``container_prefix``), bound to 127.0.0.1 on ports
Docker picks, with a memory limit, from images that are already present
(never pulled), and removed by ``stop``. Containers are addressed by the
name this module gave them, through the Docker CLI; a container named
anything else is never touched, and no process is ever signalled directly.

Scores are the engine's own numbers: ``Hit.score`` is what the client
returned, and ``Engine.score_kind(metric)`` says what it means (a similarity
or a distance, squared or not). No conversion is applied, because the
conversion is exactly what the query-reader experiment must not hide.

Record ids are canonical lower-case UUID strings (``make_ids``): the only
form every engine here accepts and returns unchanged.

Use::

    with open_engine("qdrant") as engine:
        engine.create("demo", dim=768, metric="cosine")
        engine.write("demo", ids, vectors, metadata)
        engine.finalize("demo")
        got = engine.read("demo", ids)      # got.vectors, got.native_type, got.metadata
        hits = engine.query("demo", vectors[0], k=5, ids=ids[:10])
"""

from __future__ import annotations

import atexit
import contextlib
import json
import math
import secrets
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from typing import Any, ClassVar

import numpy as np

METRICS = ("cosine", "dot", "l2")
CONTAINER_PREFIX = "vs-eval-"
META_FIELD = "meta"
ID_NAMESPACE = uuid.UUID("6f1d3c52-8a0e-4b57-9c41-2d7e5a9b0c11")


class EngineUnavailable(RuntimeError):  # noqa: N818 - the message is the recorded reason for a skipped engine
    """The engine cannot be started or reached here."""


class ConfigUnsupported(RuntimeError):  # noqa: N818 - the message is the recorded reason for a skipped configuration
    """This collection configuration cannot be built (engine refused it, too few vectors to train a quantiser, ...)."""


class MissingRecords(KeyError):  # noqa: N818
    """``read`` was asked for ids the engine did not return."""


@dataclass(frozen=True)
class Hit:
    """One result of a similarity query: the record id and the engine's own score."""

    id: str
    score: float


@dataclass
class ReadResult:
    """What the native client returned for a read by id, in the order the ids were asked for.

    ``vectors`` holds the returned values as float64 without any rounding
    (float64 represents every float16, float32 and float64 exactly).
    ``native_type`` describes the object the client handed back.
    """

    ids: list[str]
    vectors: np.ndarray
    native_type: str
    metadata: list[str | None]


@dataclass(frozen=True)
class EngineConfig:
    """One collection configuration of one engine, as a row of the evaluation.

    ``originals`` says what the engine is documented or designed to keep:
    ``"float32"`` (the vector as written), ``"codes"`` (only a quantised or
    narrower representation) or ``"float32+codes"`` (a quantised index next to
    retained originals).
    """

    engine: str
    label: str
    metric: str
    options: Mapping[str, Any] = field(default_factory=dict)
    originals: str = "float32"
    min_records: int = 1
    note: str = ""

    def as_dict(self) -> dict:
        return {"engine": self.engine, "label": self.label, "metric": self.metric, "options": dict(self.options),
                "originals": self.originals, "min_records": self.min_records, "note": self.note}


def make_ids(n: int, namespace: str = "record") -> list[str]:
    """``n`` deterministic record ids: canonical lower-case UUID strings (version 5)."""
    return [str(uuid.uuid5(ID_NAMESPACE, f"{namespace}/{i}")) for i in range(n)]


def package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _batches(n: int, size: int) -> Iterator[slice]:
    for start in range(0, n, size):
        yield slice(start, min(n, start + size))


def _as_float32(vectors: np.ndarray) -> np.ndarray:
    """The values to be written, as a C-contiguous float32 matrix; refuses anything float32 cannot hold exactly."""
    x = np.asarray(vectors)
    if x.ndim != 2:
        raise ValueError(f"vectors must be a matrix (n, dim), got shape {x.shape}")
    out = np.ascontiguousarray(x, dtype=np.float32)
    if x.dtype != np.float32 and not np.array_equal(out.astype(np.float64), np.asarray(x, dtype=np.float64)):
        raise ValueError("the values to write are not exactly representable in float32: cast them explicitly before the write, "
                         "so that the cast is part of the experiment and not of the engine wrapper")
    return out


def _order(ids: Sequence[str], found: Mapping[str, tuple[Any, str | None]], native_type: str, dim: int | None = None) -> ReadResult:
    missing = [i for i in ids if i not in found]
    if missing:
        raise MissingRecords(f"{len(missing)} of {len(ids)} ids were not returned, e.g. {missing[:3]}")
    rows = [np.asarray(found[i][0], dtype=np.float64).reshape(-1) for i in ids]
    vectors = np.stack(rows) if rows else np.zeros((0, dim or 0))
    return ReadResult(ids=list(ids), vectors=vectors, native_type=native_type, metadata=[found[i][1] for i in ids])


def _type_name(obj: Any) -> str:
    if isinstance(obj, np.ndarray):
        return f"numpy.ndarray[{obj.dtype}]"
    if isinstance(obj, (list, tuple)) and obj:
        return f"{type(obj).__name__}[{type(obj[0]).__name__}]"
    return type(obj).__name__


class Engine:
    """Base class: lifecycle, the five operations, and what a subclass has to provide.

    Subclasses set ``name``, ``kind`` (``"embedded"`` or ``"docker"``) and
    ``metrics`` and implement the underscore-free methods below. ``stop`` must
    be safe after a failed ``start``.
    """

    name: ClassVar[str] = ""
    kind: ClassVar[str] = "embedded"
    metrics: ClassVar[tuple[str, ...]] = METRICS
    write_batch: ClassVar[int] = 256

    def __init__(self) -> None:
        self._info: dict[str, dict] = {}

    # --- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Engine:
        try:
            self.start()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def versions(self) -> dict[str, str | None]:
        """Client and server versions (and the image for containers)."""
        raise NotImplementedError

    # --- collections ---------------------------------------------------------
    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        raise NotImplementedError

    def drop(self, name: str) -> None:
        raise NotImplementedError

    def describe(self, name: str) -> dict:
        """Facts about a collection the experiment has to report.

        Keys: ``dim``, ``metric``, ``options``, ``harness_cast`` (dtype this
        class had to cast to before the write, or ``None``), ``code_bits``
        (bits per vector of a code-only store, or ``None``),
        ``codebook_bits`` (bits of what such a store derives from the
        written vectors and shares between all records: trained centroids,
        value ranges; 0 when the code needs none), plus engine specific
        observations added by ``finalize``. Bookkeeping whose key starts
        with an underscore is left out.
        """
        return {key: value for key, value in self._info[name].items() if not key.startswith("_")}

    def _register(self, name: str, dim: int, metric: str, options: Mapping[str, Any], **extra: Any) -> None:
        if metric not in self.metrics:
            raise ConfigUnsupported(f"{self.name} has no {metric} metric (it has: {', '.join(self.metrics)})")
        info = {"dim": int(dim), "metric": metric, "options": dict(options), "harness_cast": None, "code_bits": None,
                "codebook_bits": None, **extra}
        if info["code_bits"] is not None and info["codebook_bits"] is None:
            info["codebook_bits"] = 0
        self._info[name] = info

    # --- records -------------------------------------------------------------
    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        """Insert or replace records. ``vectors`` is written as given (see the module docstring)."""
        raise NotImplementedError

    def finalize(self, name: str) -> None:
        """Make earlier writes durable and visible (flush, refresh, wait for the optimiser, build the index)."""

    def read(self, name: str, ids: Sequence[str]) -> ReadResult:
        raise NotImplementedError

    def set_metadata(self, name: str, ids: Sequence[str], metadata: Sequence[str]) -> None:
        """Replace the metadata field of existing records without sending their vectors again."""
        raise NotImplementedError

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[Hit]:
        """The ``k`` best records for ``vector``; ``ids`` restricts the result set to those records."""
        raise NotImplementedError

    def query_batch(self, name: str, vectors: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[list[Hit]]:
        """Several queries; engines with a batch endpoint send them as one request (``requests_per_batch`` says which)."""
        return [self.query(name, v, k, ids, **params) for v in np.asarray(vectors)]

    requests_per_batch: ClassVar[str] = "one request per query"

    def score_kind(self, metric: str) -> str:
        """What ``Hit.score`` is for a collection with this metric."""
        raise NotImplementedError

    def _meta(self, n: int, metadata: Sequence[str] | None) -> list[str]:
        if metadata is None:
            return [""] * n
        if len(metadata) != n:
            raise ValueError(f"{len(metadata)} metadata values for {n} records")
        return [str(m) for m in metadata]


# =============================================================================
# Embedded engines
# =============================================================================


class FaissEngine(Engine):
    """FAISS indexes. Metrics: inner product and (squared) L2; FAISS has no cosine metric.

    Options: ``index`` in ``flat`` (default), ``hnsw``, ``sq8``, ``sqfp16``,
    ``ivfpq``, ``ivfpq_refine``; ``m`` and ``nbits`` (product quantiser),
    ``nlist`` (inverted lists), ``hnsw_m``.

    FAISS stores neither ids nor metadata: this class keeps the id of each
    position and the metadata strings. It keeps **no copy of the vectors**;
    ``read`` is ``index.reconstruct``. Quantisers are trained on the vectors
    of the write that builds the index. FAISS has no in-place update for most
    index types, so a write to a non-empty collection rebuilds the index from
    what the old index reconstructs for the untouched records plus the new
    vectors, and retrains: that is what a migration of a FAISS index does.
    """

    name = "faiss"
    metrics = ("dot", "l2")

    def start(self) -> None:
        try:
            import faiss
        except ImportError as e:
            raise EngineUnavailable(f"faiss is not installed: {e}") from e
        faiss.omp_set_num_threads(1)
        self._faiss = faiss
        self._cols: dict[str, dict] = {}

    def stop(self) -> None:
        self._cols = {}

    def versions(self) -> dict[str, str | None]:
        return {"client": f"faiss-cpu {package_version('faiss-cpu') or self._faiss.__version__}", "server": "embedded library"}

    def score_kind(self, metric: str) -> str:
        return {"dot": "inner product (higher is closer)", "l2": "squared Euclidean distance (lower is closer)"}[metric]

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        kind = options.get("index", "flat")
        if kind not in ("flat", "hnsw", "sq8", "sqfp16", "ivfpq", "ivfpq_refine"):
            raise ConfigUnsupported(f"unknown faiss index kind: {kind}")
        m = int(options.get("m", max(1, dim // 8)))
        nbits, nlist = int(options.get("nbits", 8)), int(options.get("nlist", 16))
        if kind.startswith("ivfpq") and dim % m:
            raise ConfigUnsupported(f"the dimension {dim} is not a multiple of m = {m} sub-vectors")
        code_bits = {"sq8": 8 * dim, "sqfp16": 16 * dim, "ivfpq": m * nbits + math.ceil(math.log2(nlist))}.get(kind)
        # shared by all records and trained on them: the range of every dimension (two float32 numbers), or the
        # centroids of the sub-quantisers (2**nbits * dim numbers) and of the inverted lists (nlist * dim numbers)
        codebook_bits = {"sq8": 2 * dim * 32, "sqfp16": 0, "ivfpq": ((1 << nbits) + nlist) * dim * 32}.get(kind)
        self._register(name, dim, metric, options, code_bits=code_bits, codebook_bits=codebook_bits, index=kind, m=m, nbits=nbits,
                       nlist=nlist)
        self._cols[name] = {"index": None, "ids": [], "pos": {}, "meta": {}}

    def drop(self, name: str) -> None:
        self._cols.pop(name, None)
        self._info.pop(name, None)

    def _build(self, name: str, x: np.ndarray) -> Any:
        faiss, info = self._faiss, self._info[name]
        dim, kind = info["dim"], info["index"]
        metric = faiss.METRIC_INNER_PRODUCT if info["metric"] == "dot" else faiss.METRIC_L2
        if kind == "flat":
            index = faiss.IndexFlat(dim, metric)
        elif kind == "hnsw":
            index = faiss.IndexHNSWFlat(dim, int(info["options"].get("hnsw_m", 32)), metric)
        elif kind in ("sq8", "sqfp16"):
            qtype = faiss.ScalarQuantizer.QT_8bit if kind == "sq8" else faiss.ScalarQuantizer.QT_fp16
            index = faiss.IndexScalarQuantizer(dim, qtype, metric)
        else:
            need = max(1 << info["nbits"], info["nlist"])
            if x.shape[0] < need:
                raise ConfigUnsupported(f"IVF-PQ with {1 << info['nbits']} centroids per sub-vector and {info['nlist']} lists needs at "
                                        f"least {need} training vectors, got {x.shape[0]}")
            quantizer = faiss.IndexFlat(dim, metric)
            index = faiss.IndexIVFPQ(quantizer, dim, info["nlist"], info["m"], info["nbits"], metric)
            index.nprobe = info["nlist"]
            info["_keep"] = quantizer  # the Python wrapper does not own the coarse quantiser
            if kind == "ivfpq_refine":
                info["_base"] = index
                index = faiss.IndexRefineFlat(index)
        index.train(x)
        index.add(x)
        if kind == "ivfpq":
            index.make_direct_map()
        # A quantiser is trained on the vectors of this write. FAISS asks for 39 vectors per centroid; with fewer,
        # k-means puts some centroids on single vectors and the index hands those vectors back exactly.
        info["trained_on"] = int(x.shape[0])
        if kind.startswith("ivfpq"):
            info["training_recommended"] = 39 * max(1 << info["nbits"], info["nlist"])
        return index

    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        col, x = self._cols[name], _as_float32(vectors)
        meta = self._meta(len(ids), metadata)
        new = dict(zip(ids, x, strict=True))
        if col["index"] is not None:
            keep = [i for i in col["ids"] if i not in new]
            old = {i: col["index"].reconstruct(col["pos"][i]) for i in keep}
            all_ids = col["ids"] + [i for i in ids if i not in col["pos"]]
            x = np.ascontiguousarray(np.stack([new[i] if i in new else old[i] for i in all_ids]), dtype=np.float32)
        else:
            all_ids = list(ids)
        col["index"] = self._build(name, x)
        col["ids"], col["pos"] = all_ids, {i: p for p, i in enumerate(all_ids)}
        col["meta"].update(zip(ids, meta, strict=True))

    def read(self, name: str, ids: Sequence[str]) -> ReadResult:
        col = self._cols[name]
        found = {i: (col["index"].reconstruct(col["pos"][i]), col["meta"].get(i)) for i in ids if i in col["pos"]}
        return _order(ids, found, "numpy.ndarray[float32] (index.reconstruct)", self._info[name]["dim"])

    def set_metadata(self, name: str, ids: Sequence[str], metadata: Sequence[str]) -> None:
        self._cols[name]["meta"].update(zip(ids, self._meta(len(ids), metadata), strict=True))

    def query_batch(self, name: str, vectors: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[list[Hit]]:
        col, q = self._cols[name], np.ascontiguousarray(np.atleast_2d(vectors), dtype=np.float32)
        index, total = col["index"], len(col["ids"])
        # With an id restriction every record is scored and the others are dropped here (FAISS has selectors, but not
        # for every index type used in this evaluation).
        depth = total if ids is not None else min(k, total)
        if hasattr(index, "hnsw"):
            index.hnsw.efSearch = max(int(index.hnsw.efSearch), depth)
        if "_base" in self._info[name]:
            index.k_factor = max(1.0, total / max(1, depth))
        scores, pos = index.search(q, depth)
        allowed = None if ids is None else set(ids)
        out = []
        for srow, prow in zip(scores, pos, strict=True):
            hits = [Hit(col["ids"][p], float(s)) for s, p in zip(srow, prow, strict=True) if p >= 0]
            out.append([h for h in hits if allowed is None or h.id in allowed][:k])
        return out

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[Hit]:
        return self.query_batch(name, np.asarray(vector)[None, :], k, ids, **params)[0]

    requests_per_batch = "one library call per batch"


class _ChromaOps(Engine):
    """Chroma collection operations shared by the embedded and the HTTP engine.

    Options: none besides the metric (``hnsw:space`` = ``cosine``, ``ip`` or ``l2``).
    """

    write_batch = 1000
    _client: Any = None

    def score_kind(self, metric: str) -> str:
        return {"cosine": "cosine distance 1 - cos (lower is closer)", "dot": "1 - inner product (lower is closer)",
                "l2": "squared Euclidean distance (lower is closer)"}[metric]

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        self._register(name, dim, metric, options)
        space = {"cosine": "cosine", "dot": "ip", "l2": "l2"}[metric]
        self._client.create_collection(name=name, metadata={"hnsw:space": space})

    def drop(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._client.delete_collection(name)
        self._info.pop(name, None)

    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        col, x, meta = self._client.get_collection(name), _as_float32(vectors), self._meta(len(ids), metadata)
        for s in _batches(len(ids), self.write_batch):
            col.upsert(ids=list(ids[s]), embeddings=x[s], metadatas=[{META_FIELD: m} for m in meta[s]])

    def read(self, name: str, ids: Sequence[str]) -> ReadResult:
        col, found, native = self._client.get_collection(name), {}, "nothing returned"
        for s in _batches(len(ids), self.write_batch):
            got = col.get(ids=list(ids[s]), include=["embeddings", "metadatas"])
            emb = got["embeddings"]
            if emb is not None and len(emb):
                native = _type_name(emb) if isinstance(emb, np.ndarray) else f"list[{_type_name(emb[0])}]"
            for rid, vec, md in zip(got["ids"], emb if emb is not None else [], got["metadatas"], strict=True):
                found[rid] = (vec, (md or {}).get(META_FIELD))
        return _order(ids, found, native, self._info[name]["dim"])

    def set_metadata(self, name: str, ids: Sequence[str], metadata: Sequence[str]) -> None:
        col, meta = self._client.get_collection(name), self._meta(len(ids), metadata)
        for s in _batches(len(ids), self.write_batch):
            col.update(ids=list(ids[s]), metadatas=[{META_FIELD: m} for m in meta[s]])

    def query_batch(self, name: str, vectors: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[list[Hit]]:
        col = self._client.get_collection(name)
        got = col.query(query_embeddings=np.ascontiguousarray(np.atleast_2d(vectors), dtype=np.float32), n_results=k,
                        ids=None if ids is None else list(ids), include=["distances"])
        return [[Hit(i, float(s)) for i, s in zip(row_ids, row_scores, strict=True)]
                for row_ids, row_scores in zip(got["ids"], got["distances"], strict=True)]

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[Hit]:
        return self.query_batch(name, np.asarray(vector)[None, :], k, ids, **params)[0]

    requests_per_batch = "one request per batch"


class ChromaEngine(_ChromaOps):
    """Chroma as an embedded library (``PersistentClient`` in a temporary directory)."""

    name = "chroma"

    def start(self) -> None:
        try:
            import chromadb
        except ImportError as e:
            raise EngineUnavailable(f"chromadb is not installed: {e}") from e
        self._dir = tempfile.mkdtemp(prefix="vs-eval-chroma-")
        self._client = chromadb.PersistentClient(path=self._dir)

    def stop(self) -> None:
        self._client = None
        if getattr(self, "_dir", None):
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def versions(self) -> dict[str, str | None]:
        return {"client": f"chromadb {package_version('chromadb')}", "server": "embedded library"}


class LanceDBEngine(Engine):
    """LanceDB as an embedded library.

    Options: ``datatype`` of the vector column, ``float32`` (default),
    ``float16`` or ``float64``; ``index`` = ``ivf_pq`` builds an IVF-PQ index
    in ``finalize`` (the column keeps the vectors), with ``num_partitions``
    and ``num_sub_vectors``. A float32 array is handed to LanceDB whatever the
    column type; the cast to the column type is LanceDB's.
    """

    name = "lancedb"
    write_batch = 2000

    def start(self) -> None:
        try:
            import lancedb
            import pyarrow as pa
        except ImportError as e:
            raise EngineUnavailable(f"lancedb / pyarrow is not installed: {e}") from e
        self._pa = pa
        self._dir = tempfile.mkdtemp(prefix="vs-eval-lancedb-")
        self._db = lancedb.connect(self._dir)

    def stop(self) -> None:
        self._db = None
        if getattr(self, "_dir", None):
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def versions(self) -> dict[str, str | None]:
        return {"client": f"lancedb {package_version('lancedb')}, pyarrow {package_version('pyarrow')}", "server": "embedded library"}

    def score_kind(self, metric: str) -> str:
        return {"cosine": "cosine distance 1 - cos (lower is closer)", "dot": "1 - inner product (lower is closer)",
                "l2": "squared Euclidean distance (lower is closer)"}[metric]

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        pa = self._pa
        datatype = options.get("datatype", "float32")
        types = {"float32": pa.float32(), "float16": pa.float16(), "float64": pa.float64()}
        if datatype not in types:
            raise ConfigUnsupported(f"unknown LanceDB datatype: {datatype}")
        self._register(name, dim, metric, options, code_bits=16 * dim if datatype == "float16" else None)
        schema = pa.schema([pa.field("id", pa.string()), pa.field("vector", pa.list_(types[datatype], dim)),
                            pa.field(META_FIELD, pa.string())])
        self._db.create_table(name, schema=schema)

    def drop(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._db.drop_table(name)
        self._info.pop(name, None)

    def _table(self, ids: Sequence[str], x: np.ndarray, meta: Sequence[str], value_type: Any) -> Any:
        pa, dim = self._pa, x.shape[1]
        flat = pa.array(x.reshape(-1), type=value_type)
        return pa.table({"id": pa.array(list(ids), type=pa.string()), "vector": pa.FixedSizeListArray.from_arrays(flat, dim),
                         META_FIELD: pa.array(list(meta), type=pa.string())})

    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        pa, tbl, x, meta = self._pa, self._db.open_table(name), _as_float32(vectors), self._meta(len(ids), metadata)
        info = self._info[name]
        for s in _batches(len(ids), self.write_batch):
            data = self._table(ids[s], x[s], meta[s], pa.float32())
            try:
                tbl.merge_insert("id").when_matched_update_all().when_not_matched_insert_all().execute(data)
            except Exception as first:  # LanceDB did not cast float32 to the column type: cast here and say so
                column = tbl.schema.field("vector").type.value_type
                if column == pa.float32():
                    raise
                cast = x[s].astype(column.to_pandas_dtype())
                data = self._table(ids[s], cast, meta[s], column)
                tbl.merge_insert("id").when_matched_update_all().when_not_matched_insert_all().execute(data)
                info["harness_cast"] = str(column)
                info["cast_reason"] = f"{type(first).__name__}: {str(first)[:160]}"

    def finalize(self, name: str) -> None:
        info, tbl = self._info[name], self._db.open_table(name)
        if info["options"].get("index") == "ivf_pq" and not info.get("index_built"):
            rows = tbl.count_rows()
            if rows < 256:
                raise ConfigUnsupported(f"an IVF-PQ index needs at least 256 rows to train, the table has {rows}")
            sub = int(info["options"].get("num_sub_vectors", max(1, info["dim"] // 16)))
            partitions = int(info["options"].get("num_partitions", 4))
            try:
                from lancedb.index import IvfPq
            except ImportError:  # older releases take the settings as keyword arguments
                tbl.create_index(metric=info["metric"], num_partitions=partitions, num_sub_vectors=sub, index_type="IVF_PQ")
            else:
                tbl.create_index("vector", config=IvfPq(distance_type=info["metric"], num_partitions=partitions, num_sub_vectors=sub))
            info["index_built"] = True
            info["index_code_bits"] = sub * 8

    def read(self, name: str, ids: Sequence[str]) -> ReadResult:
        tbl, found, native = self._db.open_table(name), {}, "nothing returned"
        dim = self._info[name]["dim"]
        for s in _batches(len(ids), 500):
            chunk = list(ids[s])
            quoted = ", ".join("'" + i.replace("'", "''") + "'" for i in chunk)
            got = tbl.search().where(f"id IN ({quoted})").select(["id", "vector", META_FIELD]).limit(len(chunk)).to_arrow()
            column = got.column("vector").combine_chunks()
            native = f"pyarrow {column.type}"
            values = column.flatten().to_numpy(zero_copy_only=False).reshape(-1, dim)
            for rid, vec, md in zip(got.column("id").to_pylist(), values, got.column(META_FIELD).to_pylist(), strict=True):
                found[rid] = (vec, md)
        return _order(ids, found, native, dim)

    def set_metadata(self, name: str, ids: Sequence[str], metadata: Sequence[str]) -> None:
        tbl = self._db.open_table(name)
        for rid, md in zip(ids, self._meta(len(ids), metadata), strict=True):
            tbl.update(where="id = '" + rid.replace("'", "''") + "'", values={META_FIELD: md})

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[Hit]:
        tbl = self._db.open_table(name)
        search = tbl.search(np.asarray(vector, dtype=np.float32)).metric(self._info[name]["metric"]).limit(k)
        if ids is not None:
            quoted = ", ".join("'" + i.replace("'", "''") + "'" for i in ids)
            search = search.where(f"id IN ({quoted})", prefilter=True)
        return [Hit(row["id"], float(row["_distance"])) for row in search.select(["id", "_distance"]).to_list()]


# =============================================================================
# Containers
# =============================================================================


def docker(*args: str, timeout: float = 120.0, check: bool = True) -> str:
    """Run the Docker CLI and return its standard output; ``EngineUnavailable`` if it fails."""
    if shutil.which("docker") is None:
        raise EngineUnavailable("the docker command is not installed")
    try:
        done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        raise EngineUnavailable(f"docker {args[0]} failed: {type(e).__name__}: {e}") from e
    if check and done.returncode != 0:
        raise EngineUnavailable(f"docker {args[0]} exited with {done.returncode}: {done.stderr.strip()[-400:]}")
    return done.stdout


def evaluation_containers(prefix: str | None = None) -> list[str]:
    """Names of all containers (running or not) whose name starts with ``prefix`` (default: ``CONTAINER_PREFIX``)."""
    prefix = CONTAINER_PREFIX if prefix is None else prefix
    if not prefix:
        raise ValueError("an empty container prefix would match every container")
    out = docker("ps", "-a", "--filter", f"name=^{prefix}", "--format", "{{.Names}}", check=False)
    return [line.strip() for line in out.splitlines() if line.strip().startswith(prefix)]


def remove_evaluation_containers(prefix: str | None = None) -> list[str]:
    """Stop and remove every container whose name starts with ``prefix`` (left over by a killed run).

    Containers are addressed by name through the Docker CLI only; nothing with another name is touched.
    """
    names = evaluation_containers(prefix)
    for name in names:
        docker("rm", "-f", "-v", name, check=False)
    return names


def http_json(url: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 - loopback URL built by this module
        return json.loads(response.read().decode("utf-8") or "null")


class DockerEngine(Engine):
    """An engine that runs in a container started and removed by this class.

    Subclasses give ``image``, ``container_ports``, optionally ``env``,
    ``command``, ``memory`` and ``run_args``, and implement ``_connect``
    (which must raise while the server is not ready), ``_disconnect`` and
    ``_server_version``.
    """

    kind = "docker"
    image: ClassVar[str] = ""
    container_ports: ClassVar[tuple[int, ...]] = ()
    env: ClassVar[Mapping[str, str]] = {}
    command: ClassVar[tuple[str, ...]] = ()
    memory: ClassVar[str] = "3g"
    run_args: ClassVar[tuple[str, ...]] = ()
    start_timeout: ClassVar[float] = 150.0

    def __init__(self, cpus: float = 2.0, start_timeout: float | None = None, container_prefix: str | None = None,
                 cpu_shares: int | None = None) -> None:
        super().__init__()
        self.cpus = cpus
        self.cpu_shares = cpu_shares
        self.container_prefix = CONTAINER_PREFIX if container_prefix is None else container_prefix
        if not self.container_prefix:
            raise ValueError("the container prefix must not be empty")
        self.container: str | None = None
        self.ports: dict[int, int] = {}
        self.image_id: str | None = None
        if start_timeout is not None:
            self.start_timeout = start_timeout

    def _prepare(self) -> None:
        """Hook between ``docker create`` and ``docker start`` (copy configuration files in)."""

    def _connect(self) -> None:
        raise NotImplementedError

    def _disconnect(self) -> None:
        pass

    def _server_version(self) -> str | None:
        return None

    def _client_version(self) -> str | None:
        return None

    def start(self) -> None:
        if docker("image", "inspect", self.image, "--format", "{{.Id}}", check=False).strip() == "":
            raise EngineUnavailable(f"image {self.image} is not present locally (images are never pulled by this harness)")
        self.image_id = docker("image", "inspect", self.image, "--format", "{{.Id}}").strip()
        others = evaluation_containers(self.container_prefix)
        if others:
            raise EngineUnavailable(f"another evaluation container exists ({', '.join(others)}): engines are started one at a time; "
                                    "remove a leftover with remove_evaluation_containers()")
        self.container = f"{self.container_prefix}{self.name}-{secrets.token_hex(3)}"
        args = ["create", "--pull", "never", "--name", self.container, "--memory", self.memory, "--cpus", str(self.cpus)]
        if self.cpu_shares is not None:
            args += ["--cpu-shares", str(int(self.cpu_shares))]
        for port in self.container_ports:
            args += ["-p", f"127.0.0.1::{port}"]
        for key, value in self.env.items():
            args += ["-e", f"{key}={value}"]
        docker(*args, *self.run_args, self.image, *self.command)
        atexit.register(self._remove_container, self.container)
        self._prepare()
        docker("start", self.container)
        for port in self.container_ports:
            mapped = docker("port", self.container, f"{port}/tcp").strip().splitlines()[0]
            self.ports[port] = int(mapped.rsplit(":", 1)[1])
        deadline, last = time.monotonic() + self.start_timeout, "no attempt made"
        while True:
            try:
                self._connect()
                return
            except Exception as e:  # noqa: BLE001 - any client error means "not ready yet"
                last = f"{type(e).__name__}: {str(e)[:200]}"
                with contextlib.suppress(Exception):
                    self._disconnect()
            state = docker("inspect", self.container, "--format", "{{.State.Status}}", check=False).strip()
            if state not in ("running", "created") or time.monotonic() > deadline:
                logs = docker("logs", "--tail", "15", self.container, check=False)[-600:]
                why = "exited" if state not in ("running", "created") else f"was not ready after {self.start_timeout:.0f} s"
                raise EngineUnavailable(f"container of {self.image} {why} (state {state}; last client error: {last}; "
                                        f"last log lines: {logs.strip()!r})")
            time.sleep(1.0)

    @staticmethod
    def _remove_container(name: str) -> None:
        with contextlib.suppress(Exception):
            docker("rm", "-f", "-v", name, check=False, timeout=60)

    def stop(self) -> None:
        with contextlib.suppress(Exception):
            self._disconnect()
        if self.container:
            self._remove_container(self.container)
            self.container = None

    def versions(self) -> dict[str, str | None]:
        digests = docker("image", "inspect", self.image, "--format", "{{join .RepoDigests \",\"}}", check=False).strip()
        return {"client": self._client_version(), "server": self._server_version(), "image": self.image,
                "image_id": self.image_id, "image_digest": digests or None}


class QdrantEngine(DockerEngine):
    """Qdrant server, gRPC transport.

    Options: ``datatype`` (``float32`` default, ``float16``, ``uint8``,
    ``turbo4`` / ``turbo8`` / ``turbo16``), ``quantization`` (``scalar``,
    ``product``, ``binary``; originals are kept next to the codes),
    ``on_disk``, ``indexing_threshold`` (kilobytes; a small value makes the
    optimiser build the index and the quantised vectors on small
    collections), ``hnsw`` (dict passed to ``HnswConfigDiff``).

    Query parameters: ``exact``, ``hnsw_ef``, and ``quantization`` =
    ``{"ignore": ..., "rescore": ..., "oversampling": ...}``.
    """

    name = "qdrant"
    image = "qdrant/qdrant:latest"
    container_ports = (6333, 6334)
    env = {"QDRANT__TELEMETRY_DISABLED": "true"}
    transport: ClassVar[str] = "grpc"
    write_batch = 128
    requests_per_batch = "one request per batch"

    def _models(self) -> Any:
        from qdrant_client import models

        return models

    def _connect(self) -> None:
        try:
            from qdrant_client import QdrantClient
        except ImportError as e:
            raise EngineUnavailable(f"qdrant-client is not installed: {e}") from e
        urllib.request.urlopen(f"http://127.0.0.1:{self.ports[6333]}/readyz", timeout=3).read()  # noqa: S310
        self._client = QdrantClient(host="127.0.0.1", port=self.ports[6333], grpc_port=self.ports[6334],
                                    prefer_grpc=self.transport == "grpc", timeout=120, check_compatibility=False)
        self._client.get_collections()

    def _disconnect(self) -> None:
        client, self._client = getattr(self, "_client", None), None
        if client is not None:
            client.close()

    def _server_version(self) -> str | None:
        return str(http_json(f"http://127.0.0.1:{self.ports[6333]}/").get("version"))

    def _client_version(self) -> str | None:
        return f"qdrant-client {package_version('qdrant-client')} ({self.transport})"

    def score_kind(self, metric: str) -> str:
        return {"cosine": "cosine similarity (higher is closer)", "dot": "inner product (higher is closer)",
                "l2": "Euclidean distance, not squared (lower is closer)"}[metric]

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        qm = self._models()
        datatype = options.get("datatype", "float32")
        self._register(name, dim, metric, options, code_bits={"float16": 16 * dim, "uint8": 8 * dim}.get(datatype))
        distance = {"cosine": qm.Distance.COSINE, "dot": qm.Distance.DOT, "l2": qm.Distance.EUCLID}[metric]
        params: dict[str, Any] = {"size": dim, "distance": distance}
        if datatype != "float32":
            try:
                params["datatype"] = qm.Datatype(datatype)
            except ValueError as e:
                self._info.pop(name, None)
                known = ", ".join(str(member.value) for member in qm.Datatype)
                raise ConfigUnsupported(f"this qdrant-client has no datatype {datatype!r} (it has: {known})") from e
        if "on_disk" in options:
            params["on_disk"] = bool(options["on_disk"])
        kwargs: dict[str, Any] = {}
        quant = options.get("quantization")
        if quant == "scalar":
            kwargs["quantization_config"] = qm.ScalarQuantization(
                scalar=qm.ScalarQuantizationConfig(type=qm.ScalarType.INT8, quantile=options.get("quantile"), always_ram=True))
        elif quant == "product":
            kwargs["quantization_config"] = qm.ProductQuantization(
                product=qm.ProductQuantizationConfig(compression=qm.CompressionRatio.X16, always_ram=True))
        elif quant == "binary":
            kwargs["quantization_config"] = qm.BinaryQuantization(binary=qm.BinaryQuantizationConfig(always_ram=True))
        elif quant is not None:
            raise ConfigUnsupported(f"unknown Qdrant quantization: {quant}")
        if "indexing_threshold" in options:
            kwargs["optimizers_config"] = qm.OptimizersConfigDiff(indexing_threshold=int(options["indexing_threshold"]))
        if "hnsw" in options:
            kwargs["hnsw_config"] = qm.HnswConfigDiff(**options["hnsw"])
        try:
            self._client.create_collection(name, vectors_config=qm.VectorParams(**params), **kwargs)
        except Exception as e:  # noqa: BLE001 - the server's refusal is the recorded reason
            self._info.pop(name, None)
            raise ConfigUnsupported(f"Qdrant refused the collection: {type(e).__name__}: {str(e)[:300]}") from e

    def drop(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._client.delete_collection(name)
        self._info.pop(name, None)

    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        qm, x, meta = self._models(), _as_float32(vectors), self._meta(len(ids), metadata)
        for s in _batches(len(ids), self.write_batch):
            batch = qm.Batch(ids=list(ids[s]), vectors=x[s].tolist(), payloads=[{META_FIELD: m} for m in meta[s]])
            self._client.upsert(name, points=batch, wait=True)

    def finalize(self, name: str, timeout: float = 120.0) -> None:
        """Wait until the optimiser is idle; record how many vectors the index (and the quantiser) cover."""
        info = self._info[name]
        wants_index = "indexing_threshold" in info["options"]
        deadline, greens = time.monotonic() + timeout, 0
        while time.monotonic() < deadline:
            state = self._client.get_collection(name)
            green = str(getattr(state.status, "value", state.status)).lower() == "green"
            indexed = int(state.indexed_vectors_count or 0)
            greens = greens + 1 if green and (indexed > 0 or not wants_index) else 0
            if greens >= 2:
                break
            time.sleep(0.25)
        state = self._client.get_collection(name)
        info["indexed_vectors_count"] = int(state.indexed_vectors_count or 0)
        info["points_count"] = int(state.points_count or 0)
        info["status"] = str(getattr(state.status, "value", state.status))

    def read(self, name: str, ids: Sequence[str]) -> ReadResult:
        found, native = {}, "nothing returned"
        for s in _batches(len(ids), self.write_batch):
            for rec in self._client.retrieve(name, ids=list(ids[s]), with_vectors=True, with_payload=True):
                native = f"{_type_name(rec.vector)} ({self.transport})"
                found[str(rec.id)] = (rec.vector, (rec.payload or {}).get(META_FIELD))
        return _order(ids, found, native, self._info[name]["dim"])

    def set_metadata(self, name: str, ids: Sequence[str], metadata: Sequence[str]) -> None:
        for rid, md in zip(ids, self._meta(len(ids), metadata), strict=True):
            self._client.set_payload(name, payload={META_FIELD: md}, points=[rid], wait=True)

    def _search_params(self, params: Mapping[str, Any]) -> Any:
        qm = self._models()
        if not params:
            return None
        unknown = set(params) - {"exact", "hnsw_ef", "quantization"}
        if unknown:
            raise ValueError(f"unknown Qdrant query parameters: {sorted(unknown)}")
        quant = params.get("quantization")
        return qm.SearchParams(exact=params.get("exact"), hnsw_ef=params.get("hnsw_ef"),
                               quantization=None if quant is None else qm.QuantizationSearchParams(**quant))

    def query_batch(self, name: str, vectors: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[list[Hit]]:
        qm = self._models()
        flt = None if ids is None else qm.Filter(must=[qm.HasIdCondition(has_id=list(ids))])
        search = self._search_params(params)
        requests = [qm.QueryRequest(query=v.tolist(), filter=flt, params=search, limit=k, with_payload=False, with_vector=False)
                    for v in np.atleast_2d(np.asarray(vectors, dtype=np.float32))]
        return [[Hit(str(p.id), float(p.score)) for p in response.points]
                for response in self._client.query_batch_points(name, requests=requests)]

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[Hit]:
        return self.query_batch(name, np.asarray(vector)[None, :], k, ids, **params)[0]


class QdrantRestEngine(QdrantEngine):
    """Qdrant server, REST transport (vectors and scores travel as JSON numbers)."""

    name = "qdrant-rest"
    transport = "rest"


class QdrantLocalEngine(QdrantEngine):
    """qdrant-client's local mode: a pure-Python re-implementation inside the client library, no server.

    It exists for tests and because applications do use it; it does not
    behave like the server on cosine collections.
    """

    name = "qdrant-local"
    kind = "embedded"
    transport = "local"

    def start(self) -> None:
        try:
            from qdrant_client import QdrantClient
        except ImportError as e:
            raise EngineUnavailable(f"qdrant-client is not installed: {e}") from e
        self._client = QdrantClient(location=":memory:")

    def stop(self) -> None:
        self._disconnect()

    def versions(self) -> dict[str, str | None]:
        return {"client": f"qdrant-client {package_version('qdrant-client')} (local mode)", "server": "embedded library"}

    def finalize(self, name: str, timeout: float = 120.0) -> None:
        self._info[name]["indexed_vectors_count"] = 0


class PgVectorEngine(DockerEngine):
    """PostgreSQL with the pgvector extension.

    Options: ``column`` = ``vector`` (float32, default) or ``halfvec``
    (float16; the client library converts to half precision before sending);
    ``index`` = ``hnsw`` (on the column) or ``hnsw_halfvec`` (a half-precision
    expression index on a ``vector`` column, which keeps the float32 values).
    Queries are exact unless the planner chooses the index.
    """

    name = "pgvector"
    image = "pgvector/pgvector:pg17"
    container_ports = (5432,)
    env = {"POSTGRES_PASSWORD": "vs-eval", "POSTGRES_DB": "vectordb"}
    write_batch = 500
    _ops: ClassVar[Mapping[str, tuple[str, str]]] = {"cosine": ("<=>", "cosine_ops"), "dot": ("<#>", "ip_ops"), "l2": ("<->", "l2_ops")}

    def _connect(self) -> None:
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as e:
            raise EngineUnavailable(f"psycopg / pgvector is not installed: {e}") from e
        self._conn = psycopg.connect(host="127.0.0.1", port=self.ports[5432], user="postgres", password="vs-eval",  # noqa: S106
                                     dbname="vectordb", autocommit=True, connect_timeout=5)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)

    def _disconnect(self) -> None:
        conn, self._conn = getattr(self, "_conn", None), None
        if conn is not None:
            conn.close()

    def _server_version(self) -> str | None:
        server = self._conn.execute("SHOW server_version").fetchone()[0]
        ext = self._conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        return f"PostgreSQL {server}, extension vector {ext}"

    def _client_version(self) -> str | None:
        return f"psycopg {package_version('psycopg')}, pgvector {package_version('pgvector')}"

    def score_kind(self, metric: str) -> str:
        return {"cosine": "cosine distance 1 - cos (lower is closer)", "dot": "negative inner product (lower is closer)",
                "l2": "Euclidean distance, not squared (lower is closer)"}[metric]

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        column, index = options.get("column", "vector"), options.get("index")
        if column not in ("vector", "halfvec"):
            raise ConfigUnsupported(f"unknown pgvector column type: {column}")
        self._register(name, dim, metric, options, code_bits=16 * dim if column == "halfvec" else None, column=column)
        ops = self._ops[metric][1]
        try:
            self._conn.execute(f'CREATE TABLE "{name}" (id text PRIMARY KEY, embedding {column}({dim}), {META_FIELD} text)')
            if index == "hnsw":
                self._conn.execute(f'CREATE INDEX ON "{name}" USING hnsw (embedding {column}_{ops})')
            elif index == "hnsw_halfvec":
                self._conn.execute(f'CREATE INDEX ON "{name}" USING hnsw ((embedding::halfvec({dim})) halfvec_{ops})')
            elif index is not None:
                raise ConfigUnsupported(f"unknown pgvector index: {index}")
        except ConfigUnsupported:
            raise
        except Exception as e:  # noqa: BLE001
            self.drop(name)
            raise ConfigUnsupported(f"PostgreSQL refused the table or index: {type(e).__name__}: {str(e)[:300]}") from e

    def drop(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._conn.execute(f'DROP TABLE IF EXISTS "{name}"')
        self._info.pop(name, None)

    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        from pgvector import HalfVector

        x, meta = _as_float32(vectors), self._meta(len(ids), metadata)
        half = self._info[name]["column"] == "halfvec"
        sql = (f'INSERT INTO "{name}" (id, embedding, {META_FIELD}) VALUES (%s, %s, %s) '
               f"ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding, {META_FIELD} = EXCLUDED.{META_FIELD}")
        with self._conn.cursor() as cur:
            for s in _batches(len(ids), self.write_batch):
                cur.executemany(sql, [(i, HalfVector(v) if half else v, m) for i, v, m in zip(ids[s], x[s], meta[s], strict=True)])
        if half:
            self._info[name]["harness_cast"] = "float16 (by the client library, pgvector.HalfVector)"

    def read(self, name: str, ids: Sequence[str]) -> ReadResult:
        found, native = {}, "nothing returned"
        for s in _batches(len(ids), self.write_batch):
            rows = self._conn.execute(f'SELECT id, embedding, {META_FIELD} FROM "{name}" WHERE id = ANY(%s)', (list(ids[s]),)).fetchall()
            for rid, value, md in rows:
                array = value.to_numpy() if hasattr(value, "to_numpy") else np.asarray(value)
                native = f"{type(value).__module__}.{type(value).__name__} -> {_type_name(array)}"
                found[rid] = (array, md)
        return _order(ids, found, native, self._info[name]["dim"])

    def set_metadata(self, name: str, ids: Sequence[str], metadata: Sequence[str]) -> None:
        with self._conn.cursor() as cur:
            cur.executemany(f'UPDATE "{name}" SET {META_FIELD} = %s WHERE id = %s',
                            list(zip(self._meta(len(ids), metadata), ids, strict=True)))

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[Hit]:
        from pgvector import HalfVector

        info = self._info[name]
        op = self._ops[info["metric"]][0]
        q = np.asarray(vector, dtype=np.float32)
        arg = HalfVector(q) if info["column"] == "halfvec" else q
        where, args = ("WHERE id = ANY(%s)", [arg, list(ids), k]) if ids is not None else ("", [arg, k])
        rows = self._conn.execute(f'SELECT id, embedding {op} %s AS score FROM "{name}" {where} ORDER BY score LIMIT %s', args).fetchall()
        return [Hit(rid, float(score)) for rid, score in rows]


class WeaviateEngine(DockerEngine):
    """Weaviate, vectors supplied by the client (no vectoriser module).

    Options: ``index`` = ``hnsw`` (default) or ``flat``; ``quantizer`` =
    ``bq``, ``sq``, ``pq`` or ``rq`` (compressed index; Weaviate keeps the
    uncompressed vectors on disk).
    """

    name = "weaviate"
    image = "semitechnologies/weaviate:latest"
    container_ports = (8080, 50051)
    env = {"AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED": "true", "PERSISTENCE_DATA_PATH": "/var/lib/weaviate",
           "DEFAULT_VECTORIZER_MODULE": "none", "ENABLE_MODULES": "", "CLUSTER_HOSTNAME": "node1", "DISABLE_TELEMETRY": "true",
           "QUERY_DEFAULTS_LIMIT": "25", "ASYNC_INDEXING": "false"}
    write_batch = 200

    def _connect(self) -> None:
        try:
            import weaviate
        except ImportError as e:
            raise EngineUnavailable(f"weaviate-client is not installed: {e}") from e
        urllib.request.urlopen(f"http://127.0.0.1:{self.ports[8080]}/v1/.well-known/ready", timeout=3).read()  # noqa: S310
        self._client = weaviate.connect_to_local(host="127.0.0.1", port=self.ports[8080], grpc_port=self.ports[50051])

    def _disconnect(self) -> None:
        client, self._client = getattr(self, "_client", None), None
        if client is not None:
            client.close()

    def _server_version(self) -> str | None:
        return str(self._client.get_meta().get("version"))

    def _client_version(self) -> str | None:
        return f"weaviate-client {package_version('weaviate-client')} (gRPC)"

    def score_kind(self, metric: str) -> str:
        return {"cosine": "cosine distance 1 - cos (lower is closer)", "dot": "negative inner product (lower is closer)",
                "l2": "squared Euclidean distance (lower is closer)"}[metric]

    @staticmethod
    def _class(name: str) -> str:
        return "C" + "".join(ch if ch.isalnum() else "_" for ch in name)

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        from weaviate.classes.config import Configure, DataType, Property, VectorDistances

        self._register(name, dim, metric, options)
        distance = {"cosine": VectorDistances.COSINE, "dot": VectorDistances.DOT, "l2": VectorDistances.L2_SQUARED}[metric]
        quantizers = Configure.VectorIndex.Quantizer
        quantizer = options.get("quantizer")
        if quantizer is not None and not hasattr(quantizers, quantizer):
            raise ConfigUnsupported(f"unknown Weaviate quantizer: {quantizer}")
        built = None if quantizer is None else getattr(quantizers, quantizer)(**options.get("quantizer_args", {}))
        make = Configure.VectorIndex.flat if options.get("index") == "flat" else Configure.VectorIndex.hnsw
        try:
            self._client.collections.create(
                name=self._class(name),
                properties=[Property(name=META_FIELD, data_type=DataType.TEXT, index_filterable=False, index_searchable=False)],
                vector_config=Configure.Vectors.self_provided(vector_index_config=make(distance_metric=distance, quantizer=built)),
            )
        except Exception as e:  # noqa: BLE001
            self._info.pop(name, None)
            raise ConfigUnsupported(f"Weaviate refused the collection: {type(e).__name__}: {str(e)[:300]}") from e

    def drop(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._client.collections.delete(self._class(name))
        self._info.pop(name, None)

    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        from weaviate.classes.data import DataObject

        col, x, meta = self._client.collections.get(self._class(name)), _as_float32(vectors), self._meta(len(ids), metadata)
        for s in _batches(len(ids), self.write_batch):
            result = col.data.insert_many([DataObject(properties={META_FIELD: m}, uuid=i, vector=v.tolist())
                                           for i, v, m in zip(ids[s], x[s], meta[s], strict=True)])
            if result.has_errors:
                raise RuntimeError(f"Weaviate rejected {len(result.errors)} objects, e.g. {next(iter(result.errors.values())).message}")

    def read(self, name: str, ids: Sequence[str]) -> ReadResult:
        from weaviate.classes.query import Filter

        col, found, native = self._client.collections.get(self._class(name)), {}, "nothing returned"
        for s in _batches(len(ids), self.write_batch):
            chunk = list(ids[s])
            got = col.query.fetch_objects(filters=Filter.by_id().contains_any(chunk), include_vector=True, limit=len(chunk))
            for obj in got.objects:
                vec = obj.vector["default"] if isinstance(obj.vector, dict) else obj.vector
                native = f"{_type_name(vec)} (gRPC)"
                found[str(obj.uuid)] = (vec, (obj.properties or {}).get(META_FIELD))
        return _order(ids, found, native, self._info[name]["dim"])

    def set_metadata(self, name: str, ids: Sequence[str], metadata: Sequence[str]) -> None:
        col = self._client.collections.get(self._class(name))
        for rid, md in zip(ids, self._meta(len(ids), metadata), strict=True):
            col.data.update(uuid=rid, properties={META_FIELD: md})

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[Hit]:
        from weaviate.classes.query import Filter, MetadataQuery

        col = self._client.collections.get(self._class(name))
        flt = None if ids is None else Filter.by_id().contains_any(list(ids))
        got = col.query.near_vector(near_vector=np.asarray(vector, dtype=np.float32).tolist(), limit=k, filters=flt,
                                    return_metadata=MetadataQuery(distance=True))
        return [Hit(str(obj.uuid), float(obj.metadata.distance)) for obj in got.objects]


class RedisEngine(DockerEngine):
    """Redis Stack: a vector field of a hash, indexed by the query engine.

    Options: ``type`` = ``FLOAT32`` (default), ``FLOAT16``, ``BFLOAT16`` or
    ``FLOAT64``; ``algorithm`` = ``FLAT`` (default) or ``HNSW``. The hash
    field holds the byte string the client sends, and it must have the
    declared element type, so for any type but FLOAT32 this class casts
    (reported as ``harness_cast``).
    """

    name = "redis"
    image = "redis/redis-stack-server:latest"
    container_ports = (6379,)
    write_batch = 500
    # the blob of a vector field is little-endian whatever the byte order of this machine
    _dtypes: ClassVar[Mapping[str, Any]] = {"FLOAT32": np.dtype("<f4"), "FLOAT16": np.dtype("<f2"), "FLOAT64": np.dtype("<f8")}

    def _connect(self) -> None:
        try:
            import redis
        except ImportError as e:
            raise EngineUnavailable(f"redis is not installed: {e}") from e
        self._r = redis.Redis(host="127.0.0.1", port=self.ports[6379], socket_timeout=60)
        self._r.ping()
        if "search" not in self._modules():
            raise RuntimeError(f"no search module among {sorted(self._modules())}")

    def _disconnect(self) -> None:
        r, self._r = getattr(self, "_r", None), None
        if r is not None:
            r.close()

    def _modules(self) -> dict[str, Any]:
        """Loaded modules and their version numbers (the reply is a flat list or a mapping, depending on the protocol)."""

        def text(value: Any) -> Any:
            return value.decode("utf-8") if isinstance(value, bytes) else value

        out = {}
        for entry in self._r.execute_command("MODULE", "LIST"):
            pairs = entry if isinstance(entry, Mapping) else dict(zip(entry[0::2], entry[1::2], strict=False))
            fields = {text(k): text(v) for k, v in pairs.items()}
            out[str(fields.get("name"))] = fields.get("ver")
        return out

    def _server_version(self) -> str | None:
        return f"Redis {self._r.info('server').get('redis_version')}, search module {self._modules().get('search')}"

    def _client_version(self) -> str | None:
        return f"redis-py {package_version('redis')}"

    def score_kind(self, metric: str) -> str:
        return {"cosine": "cosine distance 1 - cos (lower is closer)", "dot": "1 - inner product (lower is closer)",
                "l2": "squared Euclidean distance (lower is closer)"}[metric]

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        vtype, algorithm = options.get("type", "FLOAT32"), options.get("algorithm", "FLAT")
        if vtype not in ("FLOAT32", "FLOAT16", "BFLOAT16", "FLOAT64") or algorithm not in ("FLAT", "HNSW"):
            raise ConfigUnsupported(f"unknown Redis vector type / algorithm: {vtype} / {algorithm}")
        if vtype == "BFLOAT16":
            raise ConfigUnsupported("numpy has no bfloat16 type to build the blob from")
        self._register(name, dim, metric, options, code_bits=16 * dim if vtype == "FLOAT16" else None, type=vtype)
        distance = {"cosine": "COSINE", "dot": "IP", "l2": "L2"}[metric]
        try:
            self._r.execute_command("FT.CREATE", f"idx:{name}", "ON", "HASH", "PREFIX", 1, f"{name}:", "SCHEMA", "rid", "TAG",
                                    "vec", "VECTOR", algorithm, 6, "TYPE", vtype, "DIM", dim, "DISTANCE_METRIC", distance)
        except Exception as e:  # noqa: BLE001
            self._info.pop(name, None)
            raise ConfigUnsupported(f"Redis refused the index: {type(e).__name__}: {str(e)[:300]}") from e

    def drop(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._r.execute_command("FT.DROPINDEX", f"idx:{name}", "DD")
        self._info.pop(name, None)

    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        info, x, meta = self._info[name], _as_float32(vectors), self._meta(len(ids), metadata)
        dtype = self._dtypes[info["type"]]
        if info["type"] != "FLOAT32":
            info["harness_cast"] = dtype.name
        for s in _batches(len(ids), self.write_batch):
            pipe = self._r.pipeline(transaction=False)
            for rid, vec, md in zip(ids[s], x[s], meta[s], strict=True):
                pipe.hset(f"{name}:{rid}", mapping={"vec": vec.astype(dtype).tobytes(), META_FIELD: md, "rid": rid})
            pipe.execute()

    def read(self, name: str, ids: Sequence[str]) -> ReadResult:
        info, found = self._info[name], {}
        dtype = self._dtypes[info["type"]]
        for s in _batches(len(ids), self.write_batch):
            pipe = self._r.pipeline(transaction=False)
            for rid in ids[s]:
                pipe.hmget(f"{name}:{rid}", "vec", META_FIELD)
            for rid, (blob, md) in zip(ids[s], pipe.execute(), strict=True):
                if blob is not None:
                    found[rid] = (np.frombuffer(blob, dtype=dtype), None if md is None else md.decode("utf-8"))
        return _order(ids, found, f"bytes ({info['type']} blob of a hash field)", info["dim"])

    def set_metadata(self, name: str, ids: Sequence[str], metadata: Sequence[str]) -> None:
        pipe = self._r.pipeline(transaction=False)
        for rid, md in zip(ids, self._meta(len(ids), metadata), strict=True):
            pipe.hset(f"{name}:{rid}", META_FIELD, md)
        pipe.execute()

    @staticmethod
    def _tag(value: str) -> str:
        return "".join(ch if ch.isalnum() else "\\" + ch for ch in value)

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[Hit]:
        info = self._info[name]
        blob = np.asarray(vector, dtype=np.float32).astype(self._dtypes[info["type"]]).tobytes()
        scope = "*" if ids is None else "(@rid:{" + "|".join(self._tag(i) for i in ids) + "})"
        reply = self._r.execute_command("FT.SEARCH", f"idx:{name}", f"{scope}=>[KNN {k} @vec $q AS score]", "PARAMS", 2, "q", blob,
                                        "SORTBY", "score", "ASC", "RETURN", 1, "score", "LIMIT", 0, k, "DIALECT", 2)
        hits = []
        for key, fields in zip(reply[1::2], reply[2::2], strict=True):
            pairs = dict(zip(fields[0::2], fields[1::2], strict=True))
            hits.append(Hit(key.decode("utf-8").split(":", 1)[1], float(pairs[b"score"])))
        return hits


class ChromaHttpEngine(DockerEngine, _ChromaOps):
    """Chroma server over HTTP."""

    name = "chroma-http"
    image = "chromadb/chroma:latest"
    container_ports = (8000,)
    env = {"ANONYMIZED_TELEMETRY": "False"}
    write_batch = 500

    def _connect(self) -> None:
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as e:
            raise EngineUnavailable(f"chromadb is not installed: {e}") from e
        self._client = chromadb.HttpClient(host="127.0.0.1", port=self.ports[8000], settings=Settings(anonymized_telemetry=False))
        self._client.heartbeat()

    def _disconnect(self) -> None:
        self._client = None

    def _server_version(self) -> str | None:
        return str(self._client.get_version())

    def _client_version(self) -> str | None:
        return f"chromadb {package_version('chromadb')} (HttpClient)"


class MilvusEngine(DockerEngine):
    """Milvus standalone with embedded etcd and local storage.

    Options: ``field`` = ``FLOAT_VECTOR`` (default) or ``FLOAT16_VECTOR``
    (the client takes float16 arrays only, so this class casts; reported as
    ``harness_cast``); ``index`` = ``FLAT`` (default), ``HNSW``, ``IVF_SQ8``,
    ``IVF_PQ`` (indexes over a float field keep the float values) with
    ``index_params``.
    """

    name = "milvus"
    image = "milvusdb/milvus:latest"
    container_ports = (19530, 9091)
    memory = "4g"
    env = {"ETCD_USE_EMBED": "true", "ETCD_DATA_DIR": "/var/lib/milvus/etcd", "ETCD_CONFIG_PATH": "/milvus/configs/embedEtcd.yaml",
           "COMMON_STORAGETYPE": "local", "DEPLOY_MODE": "STANDALONE"}
    command = ("milvus", "run", "standalone")
    run_args = ("--security-opt", "seccomp=unconfined", "--user", "root")
    start_timeout = 240.0
    write_batch = 500
    _etcd_yaml = ("listen-client-urls: http://0.0.0.0:2379\nadvertise-client-urls: http://0.0.0.0:2379\n"
                  "quota-backend-bytes: 4294967296\nauto-compaction-mode: revision\nauto-compaction-retention: '1000'\n")

    def _prepare(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vs-eval-milvus-") as tmp:
            for filename, text in (("embedEtcd.yaml", self._etcd_yaml), ("user.yaml", "# no overrides\n")):
                path = f"{tmp}/{filename}"
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
                docker("cp", path, f"{self.container}:/milvus/configs/{filename}")

    def _connect(self) -> None:
        try:
            from pymilvus import MilvusClient
        except ImportError as e:
            raise EngineUnavailable(f"pymilvus is not installed: {e}") from e
        with urllib.request.urlopen(f"http://127.0.0.1:{self.ports[9091]}/healthz", timeout=3) as response:  # noqa: S310
            if response.status != 200:
                raise RuntimeError(f"healthz returned {response.status}")
        self._client = MilvusClient(uri=f"http://127.0.0.1:{self.ports[19530]}", timeout=30)
        self._client.list_collections()

    def _disconnect(self) -> None:
        client, self._client = getattr(self, "_client", None), None
        if client is not None:
            client.close()

    def _server_version(self) -> str | None:
        return str(self._client.get_server_version())

    def _client_version(self) -> str | None:
        return f"pymilvus {package_version('pymilvus')} (gRPC)"

    def score_kind(self, metric: str) -> str:
        return {"cosine": "cosine similarity (higher is closer)", "dot": "inner product (higher is closer)",
                "l2": "squared Euclidean distance (lower is closer)"}[metric]

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        from pymilvus import DataType

        field_type, index = options.get("field", "FLOAT_VECTOR"), options.get("index", "FLAT")
        if field_type not in ("FLOAT_VECTOR", "FLOAT16_VECTOR"):
            raise ConfigUnsupported(f"unknown Milvus vector field type: {field_type}")
        self._register(name, dim, metric, options, code_bits=16 * dim if field_type == "FLOAT16_VECTOR" else None, field=field_type)
        metric_type = {"cosine": "COSINE", "dot": "IP", "l2": "L2"}[metric]
        try:
            schema = self._client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
            schema.add_field("vec", getattr(DataType, field_type), dim=dim)
            schema.add_field(META_FIELD, DataType.VARCHAR, max_length=65535)
            index_params = self._client.prepare_index_params()
            index_params.add_index(
                field_name="vec", index_type=index, metric_type=metric_type, params=dict(options.get("index_params", {}))
            )
            self._client.create_collection(name, schema=schema, index_params=index_params, consistency_level="Strong")
        except Exception as e:  # noqa: BLE001
            self._info.pop(name, None)
            raise ConfigUnsupported(f"Milvus refused the collection: {type(e).__name__}: {str(e)[:300]}") from e
        self._info[name]["metric_type"] = metric_type

    def drop(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._client.drop_collection(name)
        self._info.pop(name, None)

    def _row_vector(self, name: str, vec: np.ndarray) -> Any:
        if self._info[name]["field"] == "FLOAT16_VECTOR":
            self._info[name]["harness_cast"] = "float16"
            return vec.astype(np.float16)
        return vec

    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        x, meta = _as_float32(vectors), self._meta(len(ids), metadata)
        for s in _batches(len(ids), self.write_batch):
            self._client.upsert(name, data=[{"id": i, "vec": self._row_vector(name, v), META_FIELD: m}
                                            for i, v, m in zip(ids[s], x[s], meta[s], strict=True)])

    def finalize(self, name: str) -> None:
        self._client.flush(name)
        self._client.load_collection(name)

    def read(self, name: str, ids: Sequence[str]) -> ReadResult:
        info, found, native = self._info[name], {}, "nothing returned"
        for s in _batches(len(ids), self.write_batch):
            for row in self._client.get(name, ids=list(ids[s]), output_fields=["vec", META_FIELD]):
                vec = row["vec"]
                native = f"{_type_name(vec)} (gRPC)"
                # a half-precision field comes back as the raw little-endian bytes, wrapped in a one-element list
                if isinstance(vec, (list, tuple)) and len(vec) == 1 and isinstance(vec[0], (bytes, bytearray)):
                    vec = vec[0]
                if isinstance(vec, (bytes, bytearray)):
                    vec = np.frombuffer(vec, dtype="<f2" if info["field"] == "FLOAT16_VECTOR" else "<f4")
                found[row["id"]] = (vec, row.get(META_FIELD))
        return _order(ids, found, native, info["dim"])

    def set_metadata(self, name: str, ids: Sequence[str], metadata: Sequence[str]) -> None:
        """Milvus upserts whole rows: the stored vector is read and sent back with the new metadata."""
        current = self.read(name, ids)
        self.write(name, ids, current.vectors.astype(np.float32), metadata)
        self._info[name]["set_metadata"] = "row upsert: the vector is read and written back"

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[Hit]:
        info = self._info[name]
        q = self._row_vector(name, np.asarray(vector, dtype=np.float32))
        flt = "" if ids is None else "id in [" + ", ".join(json.dumps(i) for i in ids) + "]"
        got = self._client.search(name, data=[q], limit=k, filter=flt, output_fields=["id"], anns_field="vec",
                                  search_params={"metric_type": info["metric_type"], "params": dict(params)})
        return [Hit(str(hit["id"]), float(hit["distance"])) for hit in got[0]]


class OpenSearchEngine(DockerEngine):
    """OpenSearch with the k-NN plugin (single node, security plugin off).

    Options: ``knn_engine`` = ``faiss`` (default) or ``lucene``; ``mode`` =
    ``on_disk`` with ``compression_level`` (quantised index, full-precision
    vectors kept for rescoring); ``encoder`` (dict, e.g. the Faiss ``sq``
    encoder with 16 bits); ``data_type`` (``half_float`` stores half
    precision); ``derived_source`` = ``True`` / ``False`` sets
    ``index.knn.derived_source.enabled`` (when on, the vector is not kept in
    ``_source`` but rebuilt from the index on read).
    """

    name = "opensearch"
    image = "opensearchproject/opensearch:latest"
    container_ports = (9200,)
    memory = "4g"
    env = {"discovery.type": "single-node", "DISABLE_SECURITY_PLUGIN": "true", "DISABLE_INSTALL_DEMO_CONFIG": "true",
           "OPENSEARCH_JAVA_OPTS": "-Xms1g -Xmx1g", "bootstrap.memory_lock": "false"}
    start_timeout = 300.0
    write_batch = 200

    def _connect(self) -> None:
        try:
            from opensearchpy import OpenSearch
        except ImportError as e:
            raise EngineUnavailable(f"opensearch-py is not installed: {e}") from e
        self._client = OpenSearch(hosts=[{"host": "127.0.0.1", "port": self.ports[9200]}], use_ssl=False, timeout=120)
        # ``timeout`` as a keyword is the client's request timeout (a number); the server-side wait goes in ``params``
        self._client.cluster.health(params={"wait_for_status": "yellow", "timeout": "2s", "request_timeout": 10})
        self._server = self._client.info()["version"]

    def _disconnect(self) -> None:
        client, self._client = getattr(self, "_client", None), None
        if client is not None:
            client.close()

    def _server_version(self) -> str | None:
        return f"{self._server.get('distribution', 'opensearch')} {self._server.get('number')}"

    def _client_version(self) -> str | None:
        return f"opensearch-py {package_version('opensearch-py')} (REST)"

    def score_kind(self, metric: str) -> str:
        return {"cosine": "_score = (1 + cos) / 2 (higher is closer)",
                "dot": "_score = 1 + ip if ip >= 0 else 1 / (1 - ip) (higher is closer)",
                "l2": "_score = 1 / (1 + squared Euclidean distance) (higher is closer)"}[metric]

    def create(self, name: str, dim: int, metric: str, **options: Any) -> None:
        # a half-precision field is all the index holds; with the source kept, the document still has the numbers sent
        half_only = options.get("data_type") == "half_float" and options.get("derived_source") is not False
        self._register(name, dim, metric, options, code_bits=16 * dim if half_only else None)
        space = {"cosine": "cosinesimil", "dot": "innerproduct", "l2": "l2"}[metric]
        vec: dict[str, Any] = {"type": "knn_vector", "dimension": dim, "space_type": space}
        if "mode" in options:
            vec["mode"] = options["mode"]
            if "compression_level" in options:
                vec["compression_level"] = options["compression_level"]
        else:
            method: dict[str, Any] = {"name": "hnsw", "engine": options.get("knn_engine", "faiss"), "space_type": space}
            if "encoder" in options:
                method["parameters"] = {"encoder": options["encoder"]}
            vec["method"] = method
            vec.pop("space_type")
        if "data_type" in options:
            vec["data_type"] = options["data_type"]
        index_settings: dict[str, Any] = {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}
        if "derived_source" in options:
            index_settings["knn.derived_source.enabled"] = bool(options["derived_source"])
        body = {"settings": {"index": index_settings},
                "mappings": {"properties": {"vec": vec, META_FIELD: {"type": "keyword", "index": False, "doc_values": False}}}}
        try:
            self._client.indices.create(index=name, body=body)
        except Exception as e:  # noqa: BLE001
            self._info.pop(name, None)
            raise ConfigUnsupported(f"OpenSearch refused the index: {type(e).__name__}: {str(e)[:300]}") from e
        settings = self._client.indices.get_settings(index=name, include_defaults=True, flat_settings=True)[name]
        merged = {**settings.get("defaults", {}), **settings.get("settings", {})}
        self._info[name]["derived_source_enabled"] = merged.get("index.knn.derived_source.enabled")

    def drop(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._client.indices.delete(index=name)
        self._info.pop(name, None)

    def write(self, name: str, ids: Sequence[str], vectors: np.ndarray, metadata: Sequence[str] | None = None) -> None:
        from opensearchpy import helpers

        x, meta = _as_float32(vectors), self._meta(len(ids), metadata)
        actions = ({"_op_type": "index", "_index": name, "_id": i, "vec": v.tolist(), META_FIELD: m}
                   for i, v, m in zip(ids, x, meta, strict=True))
        helpers.bulk(self._client, actions, chunk_size=self.write_batch, request_timeout=120)

    def finalize(self, name: str) -> None:
        """Refresh and flush, so that a read by id is served from the segment and not from the transaction log."""
        self._client.indices.refresh(index=name)
        self._client.indices.flush(index=name, wait_if_ongoing=True)

    def read(self, name: str, ids: Sequence[str]) -> ReadResult:
        found, native = {}, "nothing returned"
        for s in _batches(len(ids), self.write_batch):
            got = self._client.mget(index=name, body={"ids": list(ids[s])}, _source=["vec", META_FIELD], realtime=False)
            for doc in got["docs"]:
                if doc.get("found"):
                    vec = doc["_source"]["vec"]
                    native = f"{_type_name(vec)} (JSON numbers of _source)"
                    found[doc["_id"]] = (vec, doc["_source"].get(META_FIELD))
        return _order(ids, found, native, self._info[name]["dim"])

    def set_metadata(self, name: str, ids: Sequence[str], metadata: Sequence[str]) -> None:
        for rid, md in zip(ids, self._meta(len(ids), metadata), strict=True):
            self._client.update(index=name, id=rid, body={"doc": {META_FIELD: md}})
        self._client.indices.refresh(index=name)
        self._info[name]["set_metadata"] = "partial document update: OpenSearch re-indexes the document from its source"

    def query(self, name: str, vector: np.ndarray, k: int, ids: Sequence[str] | None = None, **params: Any) -> list[Hit]:
        knn: dict[str, Any] = {"vector": np.asarray(vector, dtype=np.float32).tolist(), "k": k}
        if ids is not None:
            knn["filter"] = {"ids": {"values": list(ids)}}
        got = self._client.search(index=name, body={"size": k, "_source": False, "query": {"knn": {"vec": knn}}})
        return [Hit(hit["_id"], float(hit["_score"])) for hit in got["hits"]["hits"]]


# =============================================================================
# Registry and the standard configuration matrix
# =============================================================================

ENGINES: dict[str, type[Engine]] = {
    cls.name: cls
    for cls in (FaissEngine, ChromaEngine, LanceDBEngine, QdrantLocalEngine, QdrantEngine, QdrantRestEngine, PgVectorEngine,
                WeaviateEngine, RedisEngine, ChromaHttpEngine, MilvusEngine, OpenSearchEngine)
}
EMBEDDED_ENGINES = tuple(name for name, cls in ENGINES.items() if cls.kind == "embedded")
DOCKER_ENGINES = tuple(name for name, cls in ENGINES.items() if cls.kind == "docker")


def open_engine(name: str, **kwargs: Any) -> Engine:
    """An engine object by registry key; use it as a context manager (``start`` / ``stop``)."""
    if name not in ENGINES:
        raise KeyError(f"unknown engine {name!r}; known: {', '.join(ENGINES)}")
    return ENGINES[name](**kwargs)


def _cfg(engine: str, label: str, metric: str, originals: str = "float32", min_records: int = 1, note: str = "",
         **options: Any) -> EngineConfig:
    return EngineConfig(engine=engine, label=label, metric=metric, options=options, originals=originals, min_records=min_records,
                        note=note)


# The collection configurations the evaluation runs per engine: a cosine and a dot-product (or L2) collection where the
# engine has them, and quantised configurations with and without retained originals. PQ parameters are relative to the
# dimension (dim // 8 sub-vectors of 8 bits for FAISS) and are resolved by the engine class.
STANDARD_CONFIGS: tuple[EngineConfig, ...] = (
    _cfg("faiss", "IndexFlat", "dot", index="flat"),
    _cfg("faiss", "IndexFlat", "l2", index="flat"),
    _cfg("faiss", "IndexHNSWFlat", "dot", index="hnsw"),
    _cfg("faiss", "IndexScalarQuantizer QT_fp16", "l2", originals="codes", index="sqfp16"),
    _cfg("faiss", "IndexScalarQuantizer QT_8bit", "l2", originals="codes", index="sq8"),
    _cfg("faiss", "IndexIVFPQ (dim/8 x 8 bit)", "l2", originals="codes", min_records=256, index="ivfpq"),
    _cfg("faiss", "IndexRefineFlat(IndexIVFPQ)", "l2", originals="float32+codes", min_records=256, index="ivfpq_refine"),
    _cfg("chroma", "embedded", "cosine"),
    _cfg("chroma", "embedded", "dot"),
    _cfg("chroma", "embedded", "l2"),
    _cfg("lancedb", "float32 column", "cosine"),
    _cfg("lancedb", "float32 column", "dot"),
    _cfg("lancedb", "float32 column + IVF_PQ index", "cosine", originals="float32+codes", min_records=256, index="ivf_pq"),
    _cfg("lancedb", "float16 column", "cosine", originals="codes", datatype="float16"),
    _cfg("qdrant-local", "local mode", "cosine"),
    _cfg("qdrant-local", "local mode", "dot"),
    _cfg("qdrant", "default (float32)", "cosine"),
    _cfg("qdrant", "default (float32)", "dot"),
    _cfg("qdrant", "default (float32)", "l2"),
    _cfg("qdrant", "scalar int8 quantization", "cosine", originals="float32+codes", quantization="scalar", indexing_threshold=1),
    _cfg("qdrant", "scalar int8 quantization", "dot", originals="float32+codes", quantization="scalar", indexing_threshold=1),
    _cfg("qdrant", "product quantization x16", "dot", originals="float32+codes", quantization="product", indexing_threshold=1),
    _cfg("qdrant", "binary quantization", "dot", originals="float32+codes", quantization="binary", indexing_threshold=1),
    _cfg("qdrant", "datatype float16", "dot", originals="codes", datatype="float16"),
    _cfg("qdrant", "datatype float16", "cosine", originals="codes", datatype="float16"),
    _cfg("qdrant", "datatype turbo8", "dot", originals="codes", datatype="turbo8", indexing_threshold=1),
    _cfg("qdrant-rest", "default (float32)", "cosine"),
    _cfg("qdrant-rest", "default (float32)", "dot"),
    _cfg("pgvector", "vector column, no index", "cosine"),
    _cfg("pgvector", "vector column + HNSW", "dot", index="hnsw"),
    _cfg("pgvector", "vector column + half-precision HNSW", "l2", originals="float32+codes", index="hnsw_halfvec"),
    _cfg("pgvector", "halfvec column", "cosine", originals="codes", column="halfvec"),
    _cfg("weaviate", "HNSW", "cosine"),
    _cfg("weaviate", "HNSW", "dot"),
    _cfg("weaviate", "HNSW", "l2"),
    _cfg("weaviate", "HNSW + binary quantization", "cosine", originals="float32+codes", quantizer="bq"),
    _cfg("weaviate", "HNSW + rotational quantization", "dot", originals="float32+codes", quantizer="rq"),
    _cfg("redis", "hash, FLAT FLOAT32", "cosine"),
    _cfg("redis", "hash, HNSW FLOAT32", "dot", algorithm="HNSW"),
    _cfg("redis", "hash, FLAT FLOAT32", "l2"),
    _cfg("redis", "hash, FLAT FLOAT16", "cosine", originals="codes", type="FLOAT16"),
    _cfg("chroma-http", "server", "cosine"),
    _cfg("chroma-http", "server", "dot"),
    _cfg("chroma-http", "server", "l2"),
    _cfg("milvus", "FLOAT_VECTOR, FLAT", "cosine"),
    _cfg("milvus", "FLOAT_VECTOR, HNSW", "dot", index="HNSW", index_params={"M": 16, "efConstruction": 100}),
    _cfg("milvus", "FLOAT_VECTOR, IVF_SQ8", "l2", originals="float32+codes", index="IVF_SQ8", index_params={"nlist": 16}),
    _cfg("milvus", "FLOAT16_VECTOR, FLAT", "cosine", originals="codes", field="FLOAT16_VECTOR"),
    _cfg("opensearch", "faiss HNSW", "cosine"),
    _cfg("opensearch", "faiss HNSW", "dot"),
    _cfg("opensearch", "faiss HNSW", "l2"),
    _cfg("opensearch", "lucene HNSW", "cosine", knn_engine="lucene"),
    _cfg("opensearch", "faiss HNSW, derived source off", "cosine", derived_source=False),
    _cfg("opensearch", "on_disk mode (32x)", "l2", originals="float32+codes", mode="on_disk", compression_level="32x"),
    _cfg("opensearch", "on_disk mode (32x)", "cosine", originals="float32+codes", mode="on_disk", compression_level="32x"),
    _cfg("opensearch", "faiss HNSW + 16-bit sq encoder", "l2", originals="float32+codes",
         encoder={"name": "sq", "parameters": {"bits": 16}}),
    _cfg("opensearch", "faiss HNSW, half_float data type", "l2", originals="codes", data_type="half_float"),
)


def standard_configs(engine: str | None = None) -> list[EngineConfig]:
    """The standard configurations, optionally of one engine."""
    return [c for c in STANDARD_CONFIGS if engine is None or c.engine == engine]
