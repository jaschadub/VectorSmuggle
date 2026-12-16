#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""What a commitment made when a vector is produced covers, and what it costs: VectorPin end to end.

Question. VectorPin signs a commitment (a "pin") to a vector when it is
produced and verifies it later. A commitment gives detection at the next
verification of the copy that is read; it does not prevent a write or a
read. This driver measures what the commitment covers, where it fails on
honest data, and what it costs. Results that go against the tool are reported
like the others. Five sections, each runnable on its own (``--only v1,v4``):

V1, round trip. Per engine, collection configuration and metric, on real
    engines through ``vector_backends/engines.py``: outcome counts of honest
    records (``ok`` / ``vector_tampered`` / ``shape_mismatch`` / other verifier
    codes / an exception of the reader as its own outcome) for (a) a pin made
    at ingestion over the model's output, (b) a pin over the values the
    harness expects the store to persist (normalised and cast by the harness,
    which then writes those values), (c) a pin of what the store returns
    (backfill, the documented loop). Then the stored vectors are read and
    written back unchanged, as a migration would, and verified again. Then
    the stored vectors are modified after pinning by every channel of
    ``steganography/channels.py`` at the frozen operating points
    (``analysis/eval_config.py``), and the share of records the audit flags is
    reported next to the bit error rate of the payload as read from the store.
V2, signer placement. The same low-bit modification (1) written after
    signing, (2) made by the caller before a signer that signs the vector it
    is given (``Signer.pin``), (3) under the embed-and-sign prototype of
    ``vector_backends/embed_and_sign.py``, which is given text and an id,
    calls the model itself, applies the persisted-form transform, signs, and
    refuses vectors. The prototype's honest-record failure rate is reported
    per engine, metric and persisted form. The model is called through Ollama
    when it answers, otherwise a hash stand-in is used and the report says so.
V3, set integrity and timing, with and without record binding and the signed
    manifest (in-memory adapter, the audit loop of the VectorPin CLI): replay
    across ids, rollback to an older valid (vector, pin), pin stripping,
    deletion, insertion; a transient write (write, copy the store, restore,
    audit) and a copy taken before an audit; re-commit after a write. Cells
    that ``scripts/eval_containers.py`` already measures are computed by
    calling it.
V4, cost on this machine: latency of signing and verification for several
    dimensions (median and p95, one thread), pin size relative to the vector,
    and the throughput of an audit of one collection in an embedded store.
V5, versions: for a float64 store under a float32 pin, whether a change
    confined to the bits below float32 verifies, for released versions
    installed from PyPI into throwaway virtualenvs and for the cloned commit.

How verification is done in V1 and V2. Where VectorPin has an adapter for the
engine and the adapter can read the collection, records are read with the
adapter and judged by the audit loop of the VectorPin CLI. Otherwise they are
read with the engine's native client, turned into the verifier's input with
VectorPin's own ``vector_from_store`` (which refuses an inexact narrowing),
and judged by the same audit loop. Every row says which path was used. The
engine harness keeps one metadata field per record; it carries the pin, and
the source text is joined in from the corpus at verification.

VectorPin is imported from a read-only checkout (``--vectorpin-src``,
``$VECTORPIN_SRC``, or a ``thirdkeyai/vectorpin`` clone next to the
repository) without writing bytecode into it.

Output: ``results/vectorpin/<label>/<timestamp>/{summary.json, report.md}``.

Examples::

    python scripts/eval_vectorpin.py --label smoke --smoke

    python scripts/eval_vectorpin.py --label embedded --only v1,v2,v3,v5

    python scripts/eval_vectorpin.py --label cost_idle_machine --only v4
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import importlib
import importlib.util
import itertools
import json
import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis import eval_config as cfg  # noqa: E402
from steganography import channels as ch  # noqa: E402
from vector_backends import embed_and_sign as eas  # noqa: E402
from vector_backends import engines as eng  # noqa: E402


def _load_sibling(name: str) -> Any:
    """``scripts/<name>.py`` as a module (``scripts`` is not a package)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# Its in-memory adapter, audit wrapper, container scenarios, re-commit events and embedding callables are used unchanged.
ec = _load_sibling("eval_containers")

log = logging.getLogger("eval_vectorpin")

# --- frozen settings (all written to summary.json) ---------------------------

EXPERIMENT = "vectorpin"
SECTIONS = ("v1", "v2", "v3", "v4", "v5")
SEED = 20261216
STEGO_KEY = cfg.KEY  # key of the channels, from the frozen configuration
TEXT_KEY = ec.TEXT_KEY
MODEL_OPENAI = "text-embedding-3-large"
MODEL_NOMIC = "nomic-embed-text:latest"
PIPELINE_KEY_ID = ec.KEY_ID  # key of a pipeline that calls Signer.pin
COMPONENT_KEY_ID = "embed-and-sign-2026-05"  # key held by the embed-and-sign prototype
PIN_TIME = ec.BASE_TIME  # every pin of V1, V2 and V4 carries this timestamp, so pins are reproducible
PATH_ADAPTER = "VectorPin adapter"
PATH_NATIVE = "native client + Verifier.verify"

# V1
V1_INPUTS = ("openai:none", "nomic:none", "nomic:l2")  # <corpus>:<normalisation of the model output before the pipeline holds it>
NOMIC_RECORDS = 500
INPUT_L2_FORM = "l2_f32"  # the "l2" input variant: normalised in float64, then cast to float32
# persisted form the harness expects of a collection, by metric (see embed_and_sign.PERSISTED_FORMS); a collection that
# declares half precision is expected to round to float16 on top of it
EXPECTED_FORM = {"cosine": "l2_f32", "dot": "f32", "l2": "f32"}
CHANNEL_ENCODERS = ("original", "naive", "skip")  # the `protect` encoders need more covers than dimensions and are not run
# collection options that declare half-precision storage, over all engines of vector_backends/engines.py
HALF_PRECISION_OPTIONS = (("datatype", "float16"), ("index", "sqfp16"), ("column", "halfvec"), ("type", "FLOAT16"),
                          ("field", "FLOAT16_VECTOR"))

# V2
V2_RECORDS = 256  # the largest minimum any embedded standard configuration needs to train its quantiser
V2_FORMS = ("f32", "l2_f32", "l2_f32_native")
V2_LOW_BITS = ec.VECTOR_LOW_BITS  # the low-bit point of the containers table: k low mantissa bits at the native precision
OLLAMA_PROBE_TIMEOUT = 120.0  # the first request may have to load the model
HASH_DIM = 768

# V3
V3_CONDITIONS = ("vp_defaults", "vp_all_checks")  # without / with record binding, collection binding and signed manifest
AUDIT_PERIOD_MINUTES = 15  # the cron example of the VectorPin deployment guide, used only to turn a window into a rate
WINDOW_REFERENCE = {"records": 16763, "dim": 768, "low_bits": 8}  # NFCorpus under nomic-embed-text, low-bit k=8 at float32

# V4
V4_DIMS = (384, 768, 1024, 3072)
V4_ITERATIONS = 2000
V4_WARMUP = 200
V4_SOURCE_CHARS = 1024  # as in the benchmark script of the VectorPin repository
V4_AUDIT_RECORDS = 16763
V4_ENGINE = "lancedb"
V4_METRIC = "cosine"

# V5
V5_VERSIONS = ("0.2.0", "0.1.1")
V5_RECORDS = 32
V5_DIM = 768
V5_LOW_BITS = cfg.LOW_BIT_K["f64"]  # frozen low-bit points at float64; the ones below 29 bits leave the float32 cast unchanged
INSTALL_TIMEOUT = 600.0

SMOKE = {"max_records": 12, "max_points_per_family": 1, "v2_records": 8, "v4_iterations": 200, "v4_audit_records": 1000,
         "v5_records": 8}


def settings() -> dict:
    names = ("EXPERIMENT", "SECTIONS", "SEED", "STEGO_KEY", "TEXT_KEY", "MODEL_OPENAI", "MODEL_NOMIC", "PIPELINE_KEY_ID",
             "COMPONENT_KEY_ID", "PATH_ADAPTER", "PATH_NATIVE", "V1_INPUTS", "NOMIC_RECORDS", "INPUT_L2_FORM", "EXPECTED_FORM",
             "CHANNEL_ENCODERS", "HALF_PRECISION_OPTIONS", "V2_RECORDS", "V2_FORMS", "V2_LOW_BITS", "OLLAMA_PROBE_TIMEOUT",
             "HASH_DIM", "V3_CONDITIONS", "AUDIT_PERIOD_MINUTES", "WINDOW_REFERENCE", "V4_DIMS", "V4_ITERATIONS", "V4_WARMUP",
             "V4_SOURCE_CHARS", "V4_AUDIT_RECORDS", "V4_ENGINE", "V4_METRIC", "V5_VERSIONS", "V5_RECORDS", "V5_DIM", "V5_LOW_BITS",
             "INSTALL_TIMEOUT", "SMOKE")
    out = {name: globals()[name] for name in names}
    out.update(PIN_TIME=ec.ts_string(PIN_TIME), COLLECTION_ID=ec.COLLECTION_ID, ADAPTERS={k: v[0] for k, v in ADAPTERS.items()})
    return out


# --- small helpers -------------------------------------------------------------


def parse_sections(text: str | None) -> tuple[str, ...]:
    """``"v1,v4"`` -> ``("v1", "v4")`` in the order of ``SECTIONS``; ``None`` or ``"all"`` selects every section."""
    if text is None or text.strip().lower() in ("", "all"):
        return SECTIONS
    wanted = {part.strip().lower() for part in text.split(",") if part.strip()}
    unknown = sorted(wanted - set(SECTIONS))
    if unknown:
        raise ValueError(f"unknown section(s) {unknown}; choose from {', '.join(SECTIONS)}")
    return tuple(name for name in SECTIONS if name in wanted)


def rows_changed(a: np.ndarray, b: np.ndarray) -> int:
    """Number of rows in which ``a`` and ``b`` differ in any value (a signed zero counts: it changes the hash)."""
    a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    differ = (a64 != b64) | (np.signbit(a64) != np.signbit(b64))
    return int(differ.any(axis=1).sum())


def rate(k: int, n: int) -> dict:
    """A rate with its counts and an exact 95% interval."""
    low, high = ec.clopper_pearson(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else None, "interval95": [low, high]}


def scrub_paths(value: Any, replacements: Sequence[tuple[str, str]]) -> Any:
    """Replace local path prefixes in every string of a nested structure, so results do not carry machine paths."""
    if isinstance(value, dict):
        return {str(k): scrub_paths(v, replacements) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [scrub_paths(v, replacements) for v in value]
    if isinstance(value, str):
        for prefix, token in replacements:
            if prefix:
                value = value.replace(prefix, token)
        return value
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, np.generic):
        return value.item()
    return value


def hardware() -> dict:
    """The machine a cost figure was taken on, with its load at that moment."""
    cpu = memory = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                memory = round(int(line.split()[1]) / 2**20, 1)
                break
    except (OSError, ValueError, IndexError):
        pass
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        load = None
    return {"cpu": cpu or platform.processor() or None, "logical_cpus": os.cpu_count(), "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}", "memory_total_gib": memory, "load_average": load,
            "niceness": os.nice(0) if hasattr(os, "nice") else None,
            "thread_environment": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                                           "MKL_NUM_THREADS")}}


def find_vectorpin_src(explicit: str | os.PathLike | None) -> str | None:
    """The ``src`` directory to import VectorPin from, or ``None`` to leave the choice to ``load_vectorpin``.

    Order: the argument; ``$VECTORPIN_SRC`` (read by ``load_vectorpin``); a ``thirdkeyai/vectorpin`` clone next to this
    repository, also when the repository is a working tree nested inside the main checkout.
    """
    if explicit:
        return str(explicit)
    if os.environ.get(eas.VECTORPIN_SRC_ENV):
        return None
    for parent in PROJECT_ROOT.parents:
        candidate = parent / "thirdkeyai" / "vectorpin" / "src"
        if (candidate / "vectorpin" / "__init__.py").is_file():
            return str(candidate)
    return None


def make_signer(api: Any, purpose: str, key_id: str) -> Any:
    """A VectorPin signer with a key derived from the seed of this experiment."""
    return api.module.Signer.from_private_bytes(hashlib.sha256(f"{SEED}|{purpose}".encode()).digest(), key_id=key_id)


def bindings(record_id: str) -> dict[str, str]:
    return {eas.RECORD_ID_KEY: record_id, eas.COLLECTION_ID_KEY: ec.COLLECTION_ID}


def sign_all(signer: Any, ids: Sequence[str], texts: Sequence[str], vectors: np.ndarray, model_label: str) -> list:
    """``Signer.pin`` over each row as given (the signer commits to the vector its caller supplies)."""
    return [signer.pin(source=text, model=model_label, vector=vector, timestamp=PIN_TIME, extra=bindings(rid))
            for rid, text, vector in zip(ids, texts, vectors, strict=True)]


# --- inputs ----------------------------------------------------------------------


@dataclass
class InputSet:
    """Honest records of one corpus as a float32 pipeline holds them: texts and the model output cast to float32."""

    name: str
    corpus: str
    normalize: str
    source: str
    model_label: str
    texts: list[str]
    vectors: np.ndarray
    info: dict

    @property
    def n(self) -> int:
        return len(self.texts)

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def describe(self) -> dict:
        return {"name": self.name, "corpus": self.corpus, "normalize": self.normalize, "source": self.source,
                "model_label": self.model_label, "n": self.n, "dim": self.dim, **self.info}


def make_input(corpus: str, normalize: str, texts: list[str], raw: np.ndarray, model_label: str, source: str) -> InputSet:
    """Cast (``none``) or L2-normalise and cast (``l2``) the cached model output to float32, and describe the result."""
    if normalize not in ("none", "l2"):
        raise ValueError(f"normalisation must be none or l2, got {normalize!r}")
    raw = np.asarray(raw, dtype=np.float64)
    form = INPUT_L2_FORM if normalize == "l2" else "f32"
    vectors = np.ascontiguousarray(np.stack([eas.PERSISTED_FORMS[form](v) for v in raw]), dtype=np.float32)
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    info = {
        "form": form, "cached_output_precision": ch.native_precision(raw),
        "float32_cast_of_cached_output_exact": bool(np.array_equal(raw.astype(np.float32).astype(np.float64), raw)),
        "precision_as_written": ch.native_precision(vectors), "norm_min": float(norms.min()), "norm_max": float(norms.max()),
        "norm_max_deviation_from_1": float(np.abs(norms - 1.0).max()),
    }
    name = f"{corpus}{len(texts)} " + ("L2-normalised" if normalize == "l2" else ("as committed" if corpus == "openai" else "raw"))
    return InputSet(name, corpus, normalize, source, model_label, list(texts), vectors, info)


def resolve(path: str | os.PathLike) -> Path:
    """A path as given on the command line; relative paths are relative to the repository."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_corpus(corpus: str, args: argparse.Namespace, limit: int | None = None) -> tuple[list[str], np.ndarray, str, str]:
    """(texts, cached model output as float64, model label, path as given) of a corpus, cut to its first rows."""
    if corpus == "openai":
        texts = [c["text"] for c in json.loads(resolve(args.openai_chunks).read_text())["chunks"]]
        raw, label, source = np.load(resolve(args.openai_embeddings)), MODEL_OPENAI, str(args.openai_embeddings)
        limit = limit or args.max_records or len(texts)
    elif corpus == "nomic":
        limit = limit or min(args.nomic_records, args.max_records or args.nomic_records)
        with resolve(args.nomic_chunks).open(encoding="utf-8") as f:
            texts = [json.loads(line)["text"] for line in itertools.islice(f, limit)]
        raw, label, source = np.load(resolve(args.nomic_embeddings), mmap_mode="r"), MODEL_NOMIC, str(args.nomic_embeddings)
    else:
        raise ValueError(f"unknown corpus {corpus!r} (openai or nomic)")
    limit = min(limit, len(texts), raw.shape[0])
    return texts[:limit], np.array(raw[:limit], dtype=np.float64), label, source


def load_inputs(specs: Sequence[str], args: argparse.Namespace) -> list[InputSet]:
    out = []
    for spec in specs:
        corpus, _, normalize = spec.partition(":")
        texts, raw, label, source = load_corpus(corpus, args)
        out.append(make_input(corpus, normalize or "none", texts, raw, label, source))
    return out


# --- a collection of pinned records in a real engine -------------------------------


def storage_facts(config: eng.EngineConfig) -> tuple[np.dtype, str | None]:
    """(element type a reader of the collection is told to expect, rounding the harness expects the store to apply)."""
    half = any(str(config.options.get(key)) == value for key, value in HALF_PRECISION_OPTIONS)
    if not half:
        return np.dtype(np.float32), None
    # FAISS decodes its half-precision codes into a float32 array; the other engines declare a float16 element type
    return np.dtype(np.float32 if config.engine == "faiss" else np.float16), "f16"


def expected_persisted(vectors: np.ndarray, config: eng.EngineConfig) -> tuple[np.ndarray, str]:
    """The values the harness expects a collection to persist for ``vectors``, and the name of that form."""
    form = EXPECTED_FORM[config.metric]
    out = vectors if form == "f32" else np.stack([eas.PERSISTED_FORMS[form](v) for v in vectors])
    rounding = storage_facts(config)[1]
    if rounding:
        out, form = ch.to_precision(out, rounding), f"{form}, rounded to {rounding}"
    return np.ascontiguousarray(out, dtype=np.float32), form


def _handle(engine: eng.Engine, attribute: str) -> Any:
    value = getattr(engine, attribute, None)
    if value is None:
        raise RuntimeError(f"the {engine.name} engine object has no `{attribute}` client handle")
    return value


def _adapters() -> Any:
    """``vectorpin.adapters`` (importable once ``load_api`` has put the checkout on the path)."""
    return importlib.import_module("vectorpin.adapters")


def _chroma_adapter(api: Any, engine: eng.Engine, name: str, dtype: np.dtype) -> Any:
    return _adapters().ChromaAdapter(_handle(engine, "_client").get_collection(name))


def _lancedb_adapter(api: Any, engine: eng.Engine, name: str, dtype: np.dtype) -> Any:
    # the adapter reads the pin from the string column the engine harness writes
    return _adapters().LanceDBAdapter(_handle(engine, "_db").open_table(name), pin_column=eng.META_FIELD)


def _qdrant_adapter(api: Any, engine: eng.Engine, name: str, dtype: np.dtype) -> Any:
    return _adapters().QdrantAdapter(_handle(engine, "_client"), name, vector_dtype=dtype)


# Engine key -> (adapter family, builder). An engine without an entry is audited through its native client. The server
# engines share the client attribute of their embedded siblings; they have not been run by this driver yet.
ADAPTERS: dict[str, tuple[str, Callable[..., Any]]] = {
    "chroma": ("chroma", _chroma_adapter), "chroma-http": ("chroma", _chroma_adapter),
    "lancedb": ("lancedb", _lancedb_adapter),
    "qdrant-local": ("qdrant", _qdrant_adapter), "qdrant": ("qdrant", _qdrant_adapter), "qdrant-rest": ("qdrant", _qdrant_adapter),
}


def _place_chroma(col: PinnedCollection, pins: Sequence[Any]) -> None:
    """Write the pins under the metadata key the Chroma adapter reads (what ``attach_pin`` does, in batches)."""
    collection, key = _handle(col.engine, "_client").get_collection(col.name), col.api.base.PIN_METADATA_KEY
    for start in range(0, col.n, 256):
        batch = slice(start, start + 256)
        collection.update(ids=col.ids[batch], metadatas=[{key: pin.to_json()} for pin in pins[batch]])


def _place_qdrant(col: PinnedCollection, pins: Sequence[Any]) -> None:
    """Write the pins under the payload key the Qdrant adapter reads, with the adapter's own ``attach_pin``."""
    adapter = col.adapter()
    for rid, pin in zip(col.ids, pins, strict=True):
        adapter.attach_pin(rid, pin)


# Where the adapter reads the pin from a field other than the harness's metadata field, the pin is also written there.
PLACERS: dict[str, Callable[..., None]] = {"chroma": _place_chroma, "qdrant": _place_qdrant}


def outcome_counts(audit: dict, n_expected: int, exception: str | None, undelivered: str = "adapter_exception") -> dict[str, int]:
    """Per-record outcomes of one audit walk: ``ok``, the verifier's failure codes, and records the walk did not deliver.

    A walk that stops on an exception of the reader leaves the remaining records unjudged; they are counted under
    ``undelivered`` (an outcome of its own, not a verdict). Records missing without an exception are ``not_returned``.
    """
    counts = {"ok": int(audit["verified_ok"])}
    for code, count in audit["errors"].items():
        if code != "adapter_error":
            counts[code] = int(count)
    missing = n_expected - int(audit["total"])
    if missing > 0:
        counts[undelivered if exception else "not_returned"] = missing
    return counts


class _AuditSource:
    """What the audit loop walks: the records of one collection with the source text joined in from the corpus.

    An exception of the underlying reader is remembered and passed on; the audit loop then stops, as it does for any
    adapter failure.
    """

    def __init__(self, records: Callable[[], Iterator[Any]], texts: dict[str, str]) -> None:
        self._records, self._texts, self.exception = records, texts, None

    def iter_records(self, *, batch_size: int = 256) -> Iterator[Any]:
        try:
            for record in self._records():
                yield dataclasses.replace(record, metadata={**record.metadata, TEXT_KEY: self._texts.get(record.id)})
        except Exception as exc:
            self.exception = f"{type(exc).__name__}: {exc}"
            raise


class PinnedCollection:
    """One collection of one engine that holds (vector, pin) records, and the audit this driver runs on it.

    Vectors go through the engine harness unchanged. A pin is written with its vector into the harness's metadata
    field and, where the adapter of that engine reads another field, into that field as well. ``path`` says how the
    collection is verified; it starts as the adapter path where an adapter exists and falls back to the native path,
    with the failure recorded, when the adapter raises.
    """

    def __init__(self, api: Any, engine: eng.Engine, config: eng.EngineConfig, name: str, dim: int, ids: Sequence[str],
                 texts: Sequence[str], model_label: str, verifier: Any) -> None:
        self.api, self.engine, self.config, self.name = api, engine, config, name
        self.ids, self.model_label, self.verifier = list(ids), model_label, verifier
        self.texts = dict(zip(self.ids, texts, strict=True))
        self.dtype, self.rounding = storage_facts(config)
        self.family, self._build = ADAPTERS.get(engine.name, (None, None))
        self.path = PATH_ADAPTER if self.family else PATH_NATIVE
        self.adapter_failure: dict | None = None
        engine.create(name, dim=dim, metric=config.metric, **dict(config.options))

    def __enter__(self) -> PinnedCollection:
        return self

    def __exit__(self, *exc: object) -> None:
        self.engine.drop(self.name)

    @property
    def n(self) -> int:
        return len(self.ids)

    def adapter(self) -> Any:
        """A new VectorPin adapter on the collection (a table handle opened earlier may not see later writes)."""
        return self._build(self.api, self.engine, self.name, self.dtype)

    def _adapter_failed(self, exc: BaseException | str, delivered: int) -> None:
        text = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
        self.adapter_failure = {"exception": text, "records_before_exception": int(delivered)}
        self.path = PATH_NATIVE

    # --- writes ---

    def write(self, vectors: np.ndarray, pins: Sequence[Any] | None = None) -> None:
        """Insert or replace every record: the vectors as given, each with its pin (or without one)."""
        metadata = None if pins is None else [pin.to_json() for pin in pins]
        self.engine.write(self.name, self.ids, vectors, metadata)
        self.engine.finalize(self.name)
        if pins is not None and self.path == PATH_ADAPTER and self.family in PLACERS:
            try:
                PLACERS[self.family](self, pins)
            except Exception as exc:  # noqa: BLE001 - whatever the adapter or its client raises is the recorded outcome
                self._adapter_failed(exc, 0)

    def read(self) -> np.ndarray:
        """What the engine's native client returns for the records, as float64 (exact for every float type)."""
        return self.engine.read(self.name, self.ids).vectors

    def _pin(self, signer: Any, record_id: str, vector: np.ndarray) -> Any:
        return signer.pin(source=self.texts[record_id], model=self.model_label, vector=vector, timestamp=PIN_TIME,
                          extra=bindings(record_id))

    def backfill(self, signer: Any) -> list:
        """The documented corpus loop: pin the vector the store returns for each record and attach the pin."""
        pins: dict[str, Any] = {}
        if self.path == PATH_ADAPTER:
            records: list = []
            try:
                adapter = self.adapter()
                for record in adapter.iter_records():
                    records.append(record)
                for record in records:
                    pin = self._pin(signer, record.id, record.vector)
                    adapter.attach_pin(record.id, pin)
                    pins[record.id] = pin
            except Exception as exc:  # noqa: BLE001 - recorded, then the native path is used
                self._adapter_failed(exc, len(records))
                pins = {}
        if self.path == PATH_NATIVE:
            for record in self._native_records():
                pins[record.id] = self._pin(signer, record.id, record.vector)
            self.engine.set_metadata(self.name, self.ids, [pins[rid].to_json() for rid in self.ids])
        missing = [rid for rid in self.ids if rid not in pins]
        if missing:
            raise eng.MissingRecords(f"backfill saw {len(pins)} of {self.n} records")
        return [pins[rid] for rid in self.ids]

    # --- reads for verification ---

    def _adapter_records(self) -> Iterator[Any]:
        yield from self.adapter().iter_records()

    def _native_records(self) -> Iterator[Any]:
        base = self.api.base
        got = self.engine.read(self.name, self.ids)
        for rid, row, meta in zip(got.ids, got.vectors, got.metadata, strict=True):
            pin, error = base.parse_pin_field(meta)
            # VectorPin's own rule for a stored vector: narrow to the declared element type only if that is exact
            vector = base.vector_from_store(row, native_dtype=self.dtype)
            yield base.PinnedRecord(id=rid, vector=vector, pin=pin, metadata={}, parse_error=error)

    def walk(self) -> int:
        """Read every record on the current path without verifying it (the store's share of an audit)."""
        records = self._adapter_records if self.path == PATH_ADAPTER else self._native_records
        return sum(1 for _ in records())

    def _audit(self, records: Callable[[], Iterator[Any]], undelivered: str) -> dict:
        source = _AuditSource(records, self.texts)
        audit = ec.run_audit(self.api, source, self.verifier, source_column=TEXT_KEY, collection_id=ec.COLLECTION_ID,
                             expected_model=self.model_label)
        return {"n": self.n, "walked": int(audit["total"]), "outcomes": outcome_counts(audit, self.n, source.exception, undelivered),
                "exception": source.exception, "exit_code": int(audit["exit_code"])}

    def audit(self) -> dict:
        """Audit every record (source text, vector, record and collection binding, model label) on the current path."""
        attempt = None
        if self.path == PATH_ADAPTER:
            result = self._audit(self._adapter_records, "adapter_exception")
            if result["exception"] is None:
                return {**result, "path": PATH_ADAPTER}
            attempt = result
            self._adapter_failed(result["exception"], result["walked"])
        result = {**self._audit(self._native_records, "read_exception"), "path": PATH_NATIVE}
        if attempt is not None:
            result["adapter_attempt"] = attempt
        elif self.adapter_failure is not None:
            result["adapter_failure"] = self.adapter_failure
        return result


def honest_cycle(col: PinnedCollection, vectors: np.ndarray, *, pins: Sequence[Any] | None = None,
                 signer: Any = None) -> tuple[dict, list]:
    """Write honest records and audit them; then read the stored vectors, write them back unchanged, and audit again.

    With ``pins`` the records are pinned before the write (pin at ingestion); without, the stored vectors are pinned
    by the backfill loop. The second write carries the same pins, as a migration that copies records would.
    """
    col.write(vectors, pins)
    if pins is None:
        pins = col.backfill(signer)
    stored = col.read()
    out: dict[str, Any] = {"first": col.audit(), "changed_by_write": rows_changed(vectors, stored), "n": col.n,
                           "max_abs_change_by_write": float(np.abs(stored - np.asarray(vectors, dtype=np.float64)).max())}
    back = stored.astype(np.float32)
    if not np.array_equal(back.astype(np.float64), stored):
        out.update(after_rewrite=None, rewrite_not_run="the stored values are not float32 values; the harness writes float32")
        return out, list(pins)
    col.write(back, pins)
    out.update(after_rewrite=col.audit(), changed_by_rewrite=rows_changed(stored, col.read()))
    return out, list(pins)


def modification_result(col: PinnedCollection, channel: Any, payload: np.ndarray, written: np.ndarray, pinned: np.ndarray,
                        clean: np.ndarray, covers: np.ndarray | None = None) -> dict:
    """Audit a collection whose vectors were replaced by ``written``, and decode the payload from what the store returns.

    ``pinned`` are the values the pins commit to and ``clean`` the unmodified vectors. A record that still verifies
    is counted in ``verifying``; ``stored_identical_to_pinned`` says for how many records the store holds exactly the
    pinned values again (the store undid the write).
    """
    audit = col.audit()
    stored = col.read()
    decoded = ch.decode_batch(channel, stored, STEGO_KEY, record_ids=col.ids, covers=covers)
    bits, errors = int(payload.size), int(np.count_nonzero(decoded != payload))
    ok = int(audit["outcomes"].get("ok", 0))
    return {
        "n": col.n, "flagged": col.n - ok, "verifying": ok, "audit": audit,
        "stored_identical_to_pinned": col.n - rows_changed(pinned, stored), "stored_as_written": col.n - rows_changed(written, stored),
        "payload_bits_per_vector": int(payload.shape[1]), "bits_tested": bits, "bit_errors": errors, "ber": errors / bits,
        "ber_upper95": ec.ber_upper_bound(bits) if errors == 0 else None,
        "relative_displacement_mean": float(ch.relative_displacement(clean, written).mean()),
    }


def low_bit_modification(vectors: np.ndarray, ids: Sequence[str], seed: Sequence[int]) -> tuple[Any, np.ndarray, np.ndarray]:
    """The low-bit point of the containers table on ``vectors``: (channel, payload, modified float32 vectors)."""
    precision = ch.native_precision(vectors)
    channel = ch.LowBitChannel(k=V2_LOW_BITS[precision], precision=precision)
    payload = ch.random_payload(np.random.default_rng(list(seed)), len(ids), channel.capacity_bits(vectors.shape[1]))
    stego = ch.encode_batch(channel, np.asarray(vectors, dtype=np.float64), payload, STEGO_KEY, record_ids=list(ids))
    return channel, payload, stego.astype(np.float32)


# --- V1: round trip ------------------------------------------------------------------


def select_points(points: list, per_family: int) -> list:
    """The frozen points of the encoders run here; with ``per_family`` > 0 at most that many per family, spread over it."""
    points = [p for p in points if p[1].get("encoder") in CHANNEL_ENCODERS]
    if per_family <= 0:
        return points
    keep = []
    for family in dict.fromkeys(p[1]["family"] for p in points):
        members = [p for p in points if p[1]["family"] == family]
        picks = sorted({int(round(float(i))) for i in np.linspace(0, len(members) - 1, min(per_family, len(members)))})
        keep += [members[i] for i in picks]
    return keep


def channel_cycle(col: PinnedCollection, vectors: np.ndarray, pins: Sequence[Any], signer: Any, channel_points: Callable[..., list],
                  per_family: int) -> dict:
    """Write honest records with pins that verify, then replace the vectors by each channel's output and audit.

    ``pins`` are the backfill pins of an identical collection; if this collection does not return the same values
    (the baseline audit fails), it is pinned by its own backfill.
    """
    col.write(vectors, pins)
    baseline, repinned = col.audit(), False
    if baseline["outcomes"].get("ok", 0) < col.n:
        pins, repinned = col.backfill(signer), True
        baseline = col.audit()
    pinned = col.read()
    precision = ch.native_precision(pinned)
    skip = ch.low_variance_coordinates(pinned, cfg.SKIP_COORDS)
    points = select_points(channel_points(pinned.shape[1], precision, skip), per_family)
    rows = []
    for index, (name, info, channel, storage) in enumerate(points):
        row = {"point": name, "family": info["family"], "encoder": info.get("encoder"), "storage": storage, "blind": bool(channel.blind)}
        try:
            payload = ch.random_payload(np.random.default_rng([SEED, 1, index]), col.n, channel.capacity_bits(pinned.shape[1]))
            stego = ch.to_precision(ch.encode_batch(channel, pinned, payload, STEGO_KEY, record_ids=col.ids), storage)
            written = stego.astype(np.float32)
            col.write(written, pins)
            row.update(modification_result(col, channel, payload, written, pinned, pinned, covers=None if channel.blind else pinned))
        except (ValueError, eng.ConfigUnsupported) as exc:
            row["not_run"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return {"baseline": baseline, "baseline_repinned": repinned, "precision_of_pinned_values": precision,
            "skipped_coordinates": len(skip), "points": rows}


def v1_cell(api: Any, engine: eng.Engine, config: eng.EngineConfig, inp: InputSet, signer: Any, verifier: Any,
            names: Iterator[str], channel_points: Callable[..., list], per_family: int) -> dict:
    """All of V1 for one collection configuration and one input set."""
    ids = eng.make_ids(inp.n, namespace=f"v1/{inp.corpus}")

    def collection() -> PinnedCollection:
        return PinnedCollection(api, engine, config, next(names), inp.dim, ids, inp.texts, inp.model_label, verifier)

    dtype, rounding = storage_facts(config)
    out: dict[str, Any] = {"engine": config.engine, "label": config.label, "metric": config.metric, "config": config.as_dict(),
                           "input": inp.name, "n": inp.n, "dim": inp.dim, "reader_dtype": str(dtype), "expected_rounding": rounding}
    with collection() as col:  # (a) pin at ingestion over the model's output
        out["a"], _ = honest_cycle(col, inp.vectors, pins=sign_all(signer, ids, inp.texts, inp.vectors, inp.model_label))
        out["describe"] = {k: v for k, v in engine.describe(col.name).items() if not k.startswith("_")}
    expected, form = expected_persisted(inp.vectors, config)
    differs = rows_changed(expected, inp.vectors)
    if differs == 0:  # the harness expects the store to keep the float32 values it is given: the same experiment as (a)
        out["b"] = {"same_as": "a", "expected_form": form, "differs_from_model_output": 0, "n": inp.n}
    else:  # (b) the harness transforms the model output itself, pins the result and writes it
        with collection() as col:
            result, _ = honest_cycle(col, expected, pins=sign_all(signer, ids, inp.texts, expected, inp.model_label))
        out["b"] = {**result, "expected_form": form, "differs_from_model_output": differs}
    with collection() as col:  # (c) backfill: pin what the store returns
        out["c"], backfill_pins = honest_cycle(col, inp.vectors, signer=signer)
        out["path"], out["adapter_failure"] = col.path, col.adapter_failure
    with collection() as col:  # vectors modified after pinning
        out["channels"] = channel_cycle(col, inp.vectors, backfill_pins, signer, channel_points, per_family)
    return out


def _problem(config: eng.EngineConfig, exc: BaseException, **where: Any) -> dict:
    """A configuration that was not run: refused by the engine (``reason``) or broken (``failed``, with a traceback)."""
    entry = {"engine": config.engine, "label": config.label, "metric": config.metric, **where}
    if isinstance(exc, eng.ConfigUnsupported | eng.EngineUnavailable):
        return {**entry, "reason": str(exc)}
    return {**entry, "failed": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=4)}


def run_engines(engine_names: Sequence[str], cell: Callable[[eng.Engine, eng.EngineConfig], list[dict]], *,
                open_engine: Callable[[str], Any] = eng.open_engine,
                configs_for: Callable[[str], list] = eng.standard_configs) -> tuple[list[dict], list[dict], dict]:
    """Run ``cell`` for every standard configuration of every engine; returns (rows, skipped, client versions).

    An engine that cannot start and a configuration the engine refuses are skipped with the reason; any other
    exception in a cell is recorded as a failure and the run continues.
    """
    rows, skipped, versions = [], [], {}
    for engine_name in engine_names:
        try:
            with open_engine(engine_name) as engine:
                versions[engine_name] = engine.versions()
                for config in configs_for(engine_name):
                    t0 = time.perf_counter()
                    try:
                        rows += cell(engine, config)
                    except Exception as exc:  # noqa: BLE001 - one broken configuration must not lose the others
                        if not isinstance(exc, eng.ConfigUnsupported | eng.EngineUnavailable):
                            log.exception("%s / %s / %s failed", engine_name, config.label, config.metric)
                        skipped.append(_problem(config, exc))
                    log.info("%-12s %-36s %-6s %.1fs", engine_name, config.label, config.metric, time.perf_counter() - t0)
        except eng.EngineUnavailable as exc:
            skipped.append({"engine": engine_name, "reason": f"engine unavailable: {exc}"})
    return rows, skipped, versions


def honest_failures(rows: list[dict]) -> list[dict]:
    """Every (configuration, input, pin mode, stage) of V1 in which an honest record does not verify."""
    out = []
    for row in rows:
        for mode in ("a", "b", "c"):
            result = row[mode]
            if result.get("same_as"):
                continue
            for stage in ("first", "after_rewrite"):
                audit = result.get(stage)
                if audit and audit["outcomes"].get("ok", 0) < audit["n"]:
                    out.append({"engine": row["engine"], "label": row["label"], "metric": row["metric"], "input": row["input"],
                                "mode": mode, "stage": stage, "n": audit["n"], "path": audit["path"],
                                "outcomes": audit["outcomes"], "failing": audit["n"] - audit["outcomes"].get("ok", 0)})
    return out


def verifying_modifications(rows: list[dict]) -> list[dict]:
    """Every channel point of V1 after which at least one modified record still verifies."""
    out = []
    for row in rows:
        for point in row["channels"]["points"]:
            if point.get("verifying"):
                out.append({"engine": row["engine"], "label": row["label"], "metric": row["metric"], "input": row["input"],
                            **{k: point[k] for k in ("point", "n", "verifying", "flagged", "stored_identical_to_pinned", "ber",
                                                     "bits_tested", "bit_errors")}})
    return out


def run_v1(api: Any, inputs: list[InputSet], engine_names: Sequence[str], per_family: int, **engine_kwargs: Any) -> dict:
    """V1 on every standard configuration of the named engines and every input set."""
    detection = _load_sibling("eval_detection")  # its ``channel_points`` builds the frozen operating points
    signer = make_signer(api, "pipeline pin key", PIPELINE_KEY_ID)
    verifier = api.module.Verifier({PIPELINE_KEY_ID: signer.public_key_bytes()})
    names = (f"vp-v1-{i:05d}" for i in itertools.count(1))
    problems = []

    def cell(engine: eng.Engine, config: eng.EngineConfig) -> list[dict]:
        out = []
        for inp in inputs:
            if inp.n < config.min_records:
                problems.append({"engine": config.engine, "label": config.label, "metric": config.metric, "input": inp.name,
                                 "reason": f"needs at least {config.min_records} records, the input has {inp.n}"})
                continue
            try:
                out.append(v1_cell(api, engine, config, inp, signer, verifier, names, detection.channel_points, per_family))
            except Exception as exc:  # noqa: BLE001 - one broken input must not lose the others
                if not isinstance(exc, eng.ConfigUnsupported | eng.EngineUnavailable):
                    log.exception("%s / %s / %s / %s failed", config.engine, config.label, config.metric, inp.name)
                problems.append(_problem(config, exc, input=inp.name))
        return out

    rows, skipped, versions = run_engines(engine_names, cell, **engine_kwargs)
    return {"inputs": [inp.describe() for inp in inputs], "engines": versions, "rows": rows, "skipped": skipped + problems,
            "points_per_family": per_family, "honest_failures": honest_failures(rows),
            "verifying_modifications": verifying_modifications(rows)}


# --- V2: signer placement ---------------------------------------------------------------


class EmbeddingFailedError(RuntimeError):
    """The model call of V2 failed part-way (the server stopped answering)."""


class MemoEmbedder:
    """Calls the model once per distinct text and returns that output afterwards (every engine is fed the same output)."""

    def __init__(self, embed: Callable[[str], np.ndarray]) -> None:
        self._embed, self._cache, self.calls = embed, {}, 0

    def __call__(self, text: str) -> np.ndarray:
        if text not in self._cache:
            self.calls += 1
            self._cache[text] = np.array(self._embed(text), dtype=np.float64)
        return self._cache[text].copy()


def choose_embedder(mode: str, host: str, model: str, *, num_thread: int | None = None, timeout: float = OLLAMA_PROBE_TIMEOUT,
                    hash_dim: int = HASH_DIM) -> tuple[Callable[[str], np.ndarray], dict]:
    """The model call of V2: Ollama when it answers one request (``auto``, ``ollama``), else the hash stand-in."""
    info: dict[str, Any] = {"requested": mode, "host": host, "model": model}
    if mode in ("auto", "ollama"):
        embedder = ec.OllamaEmbedder(host, model, num_thread=num_thread, timeout=timeout)
        try:
            probe = embedder("a short request to see whether the model answers")
        except (OSError, ValueError, KeyError) as exc:
            info["ollama_error"] = f"{type(exc).__name__}: {exc}"
            if mode == "ollama":
                raise RuntimeError(f"Ollama did not answer at {host} for {model}: {info['ollama_error']}") from exc
        else:
            info.update(used="ollama", model_label=model, dim=int(probe.size), server=ec.ollama_info(host, model))
            return embedder, info
    info.update(used="hash stand-in", model_label=ec.HashEmbedder.model, dim=int(hash_dim))
    return ec.HashEmbedder(dim=hash_dim), info


def refusal_check(component: eas.EmbedAndSign, vector: np.ndarray, record_id: str) -> dict:
    """What the prototype does when it is offered a vector, a list or bytes where it takes text."""
    out = {}
    for kind, candidate in (("numpy array", vector), ("list of floats", vector.tolist()), ("bytes", vector.tobytes())):
        try:
            component.embed_and_pin(candidate, record_id)
        except TypeError as exc:
            out[kind] = f"refused ({type(exc).__name__})"
        else:
            out[kind] = "ACCEPTED"
    return out


def v2_cell(api: Any, engine: eng.Engine, config: eng.EngineConfig, ids: list[str], texts: list[str], signed: dict[str, list],
            pipeline_signer: Any, verifier: Any, model_label: str, names: Iterator[str]) -> dict:
    """V2 for one collection configuration: the prototype's honest records in each persisted form, and the placements."""
    n, dim = len(ids), int(signed[V2_FORMS[0]][0].vector.size)

    def collection() -> PinnedCollection:
        return PinnedCollection(api, engine, config, next(names), dim, ids, texts, model_label, verifier)

    expected_form = EXPECTED_FORM[config.metric]
    out: dict[str, Any] = {"engine": config.engine, "label": config.label, "metric": config.metric, "config": config.as_dict(),
                           "n": n, "dim": dim, "expected_form": expected_form, "honest": {}, "placements": {}}
    for form in V2_FORMS:
        vectors, pins = np.stack([r.vector for r in signed[form]]), [r.pin for r in signed[form]]
        with collection() as col:
            col.write(vectors, pins)
            audit = col.audit()
            failures = n - audit["outcomes"].get("ok", 0)
            out["honest"][form] = {**rate(failures, n), "audit": audit, "changed_by_write": rows_changed(vectors, col.read())}
            out["path"] = col.path
            if form == expected_form:  # (1) the store is written after the prototype signed
                channel, payload, stego = low_bit_modification(vectors, ids, (SEED, 2, 1))
                col.write(stego, pins)
                out["placements"]["after_signing"] = {
                    "low_bits": channel.k, "precision": channel.precision,
                    **modification_result(col, channel, payload, stego, vectors, vectors)}
    # (2) the caller modifies the vector and hands it to a signer that signs what it is given
    clean = np.stack([r.vector for r in signed[expected_form]])
    channel, payload, stego = low_bit_modification(clean, ids, (SEED, 2, 2))
    pins = sign_all(pipeline_signer, ids, texts, stego, model_label)
    with collection() as col:
        col.write(stego, pins)
        out["placements"]["before_signing"] = {"low_bits": channel.k, "precision": channel.precision,
                                               **modification_result(col, channel, payload, stego, stego, clean)}
    return out


def run_v2(api: Any, texts: list[str], embed: Callable[[str], np.ndarray], embed_info: dict, engine_names: Sequence[str],
           reference: Any = None, **engine_kwargs: Any) -> dict:
    """V2: the prototype's honest records and the three placements of one low-bit modification, per engine."""
    n = len(texts)
    ids = eng.make_ids(n, namespace="v2")
    model_label = embed_info["model_label"]
    memo = MemoEmbedder(embed)
    pipeline_signer = make_signer(api, "pipeline pin key", PIPELINE_KEY_ID)
    component_signer = make_signer(api, "component pin key", COMPONENT_KEY_ID)
    verifier = api.module.Verifier({PIPELINE_KEY_ID: pipeline_signer.public_key_bytes(),
                                    COMPONENT_KEY_ID: component_signer.public_key_bytes()})
    t0 = time.perf_counter()
    components = {form: eas.EmbedAndSign(memo, component_signer, model=model_label, collection_id=ec.COLLECTION_ID,
                                         persisted_form=eas.PERSISTED_FORMS[form], clock=lambda: PIN_TIME)
                  for form in V2_FORMS}
    try:  # the model is called here and nowhere else: the component embeds every text itself
        signed = {form: [components[form].embed_and_pin(text, rid) for text, rid in zip(texts, ids, strict=True)]
                  for form in V2_FORMS}
    except (OSError, KeyError) as exc:
        raise EmbeddingFailedError(f"{type(exc).__name__}: {exc} (after {memo.calls} model calls)") from exc
    embed_seconds = time.perf_counter() - t0
    raw = np.stack([memo(text) for text in texts])
    norms = np.linalg.norm(raw, axis=1)
    refusals = refusal_check(components[V2_FORMS[0]], np.array(signed[V2_FORMS[0]][0].vector), ids[0])
    names = (f"vp-v2-{i:05d}" for i in itertools.count(1))
    too_small = []

    def cell(engine: eng.Engine, config: eng.EngineConfig) -> list[dict]:
        if n < config.min_records:
            too_small.append({"engine": config.engine, "label": config.label, "metric": config.metric,
                              "reason": f"needs at least {config.min_records} records, V2 has {n}"})
            return []
        return [v2_cell(api, engine, config, ids, texts, signed, pipeline_signer, verifier, model_label, names)]

    rows, skipped, versions = run_engines(engine_names, cell, **engine_kwargs)
    out = {
        "embedder": {**embed_info, "model_calls": memo.calls, "distinct_texts": len(set(texts)), "seconds_embedding": embed_seconds,
                     "output_precision": ch.native_precision(raw), "norm_min": float(norms.min()), "norm_max": float(norms.max())},
        "n": n, "dim": int(raw.shape[1]), "forms": list(V2_FORMS), "refusals": refusals, "engines": versions, "rows": rows,
        "skipped": skipped + too_small,
        "honest_failures": [{"engine": r["engine"], "label": r["label"], "metric": r["metric"], "form": form,
                             "expected_form": r["expected_form"], "k": h["k"], "n": h["n"], "outcomes": h["audit"]["outcomes"]}
                            for r in rows for form, h in r["honest"].items() if h["k"]],
        "verifying_modifications": [{"engine": r["engine"], "label": r["label"], "metric": r["metric"], "placement": place,
                                     **{k: p[k] for k in ("n", "verifying", "flagged", "stored_identical_to_pinned", "ber",
                                                          "bits_tested", "bit_errors")}}
                                    for r in rows for place, p in r["placements"].items() if p["verifying"]],
    }
    if reference is not None:  # the same three placements over the in-memory adapter, as eval_containers computes them
        box = ec.Containers(api, reference)
        out["in_memory_reference"] = {
            "n": reference.n, "dim": int(reference.raw.shape[1]), "model_label": reference.model_label,
            "rows": [row for condition in ("vp_defaults", "vp_all_checks", "embed_and_sign") for row in box.vector(condition)]}
    return out


# --- V3: set integrity and timing ---------------------------------------------------------


def _tolerant_audit(dep: Any, store: Any, manifest: Any) -> dict:
    """The condition's audit with unpinned records tolerated (the documented flag for a collection being backfilled)."""
    return ec.run_audit(dep.api, store, dep.verifier, **{**dep.audit_policy(manifest), "allow_unpinned": True})


def _read_policy(policy: dict) -> dict:
    """The audit policy of a condition as arguments of the verifying read wrapper ``get_verified``."""
    names = {"source_column": "source_key", "collection_id": "expected_collection_id", "tenant_id": "expected_tenant_id",
             "expected_model": "expected_model"}
    return {names[key]: value for key, value in policy.items() if key in names}


def _case(case: str, source: str, rows: list[dict]) -> list[dict]:
    return [{"case": case, "computed_by": source, **row} for row in rows]


def strip_rows(box: Any, condition: str) -> list[dict]:
    """Pin stripping: a writer removes or blanks the pin of some records (which ones is the payload)."""
    n, ids, out = box.data.n, box.data.ids, []
    for mechanism, blank in (("pin field removed", False), ("pin field blanked (empty string)", True)):
        dep = box.dep(condition)
        store, manifest = dep.honest_store()
        payload = box.rng().integers(0, 2, size=n, dtype=np.uint8)  # 1: the record keeps its pin
        for rid, bit in zip(ids, payload, strict=True):
            if not bit and blank:
                store.rows[rid][1][box.pin_key] = ""
            elif not bit:
                del store.rows[rid][1][box.pin_key]
        received = np.array([bool(store.rows[rid][1].get(box.pin_key)) for rid in ids], dtype=np.uint8)
        tolerant = _tolerant_audit(dep, store, manifest)
        out.append(ec.measurement(
            "presence of the pin", mechanism, ec.WRITER, dep, n_records=n, bits_per_record=1.0, sent=payload, received=received,
            audit=dep.audit(store, manifest), note="which records keep their pin is the payload",
            extra={"set_level": True, "records_changed": int(n - payload.sum()), "audit_unpinned_tolerated": tolerant,
                   "outcome_unpinned_tolerated": ec.audit_text(tolerant)}))
    return out


def insertion_rows(box: Any, condition: str) -> list[dict]:
    """Insertion: a writer adds records, either copies of stored (vector, text, pin) triples or records without a pin."""
    n, ids, out = box.data.n, box.data.ids, []
    for mechanism, prefix, copy in (("copies of stored (vector, text, pin) triples under new ids", "copy", True),
                                    ("new records without a pin", "new", False)):
        dep = box.dep(condition)
        store, manifest = dep.honest_store()
        payload = box.rng().integers(0, 2, size=n, dtype=np.uint8)  # 1: a record is inserted for this candidate
        for i, (rid, bit) in enumerate(zip(ids, payload, strict=True)):
            if not bit:
                continue
            vector, metadata = store.rows[rid]
            if copy:
                store.rows[f"{prefix}-{i:05d}"] = (vector.copy(), dict(metadata))
            else:
                store.put(f"{prefix}-{i:05d}", vector, {TEXT_KEY: f"inserted record {i}"})
        received = np.array([f"{prefix}-{i:05d}" in store.rows for i in range(n)], dtype=np.uint8)
        tolerant = _tolerant_audit(dep, store, manifest)
        out.append(ec.measurement(
            "inserted records", mechanism, ec.WRITER, dep, n_records=n, bits_per_record=1.0, sent=payload, received=received,
            audit=dep.audit(store, manifest), note="which candidates get an inserted record is the payload",
            extra={"set_level": True, "records_changed": int(payload.sum()), "audit_unpinned_tolerated": tolerant,
                   "outcome_unpinned_tolerated": ec.audit_text(tolerant)}))
    return out


def timing_rows(box: Any, condition: str) -> list[dict]:
    """A write that is reverted before the next audit, and a copy taken before an audit that sees the write.

    One sequence gives both rows: audit; every vector is replaced by its low-bit version; the store is copied (what a
    backup, replica or export taken now holds); every record is read through the verifying wrapper; the store is
    audited (the copy-before-audit case); the clean vectors are restored; the store is audited again (the transient
    case). The payload is decoded from the copy.
    """
    dep = box.dep(condition)
    store, manifest = dep.honest_store()
    ids, n = box.data.ids, box.data.n
    before = dep.audit(store, manifest)
    payload, stego = box.stego_vectors(box.rng(), ids)
    clean = {rid: store.rows[rid][0].copy() for rid in ids}
    for rid, vector in zip(ids, stego, strict=True):
        store.rows[rid] = (vector.copy(), store.rows[rid][1])
    copy = np.stack([store.rows[rid][0] for rid in ids]).astype(np.float64)
    read_kwargs = _read_policy(dep.audit_policy(manifest))
    read_flags = sum(not store.get_verified(rid, dep.verifier, **read_kwargs).ok for rid in ids)
    during = dep.audit(store, manifest)
    for rid in ids:
        store.rows[rid] = (clean[rid], store.rows[rid][1])
    after = dep.audit(store, manifest)
    received = ch.decode_batch(box.channel, copy, ec.KEY, record_ids=ids)
    bits = box.channel.capacity_bits(box.data.stored.shape[1])
    name = f"low-bit k={box.channel.k} at {box.precision}"
    shared = {"window_payload_bits": int(payload.size), "audit_before": before, "outcome_before": ec.audit_text(before),
              "verified_reads_flagged_during_window": int(read_flags)}
    return [
        {"case": "transient write (write, copy the store, restore, audit)",
         **ec.measurement("vector", name, ec.WRITER, dep, n_records=n, bits_per_record=bits, sent=payload, received=received,
                          audit=after, note="payload decoded from the copy; the audit runs after the clean vectors are back",
                          extra={**shared, "reported_by_the_audit_of_the_window": after["exit_code"] != 0})},
        {"case": "copy taken before an audit (write, copy the store, audit)",
         **ec.measurement("vector", name, ec.WRITER, dep, n_records=n, bits_per_record=bits, sent=payload, received=received,
                          audit=during, note="payload decoded from the copy; the audit runs on the live store afterwards",
                          extra={**shared, "reported_by_the_audit_of_the_window": during["exit_code"] != 0})},
    ]


def run_v3(api: Any, data: Any, conditions: Sequence[str] = V3_CONDITIONS) -> dict:
    """V3 over the in-memory adapter: what each audit reports for changes to the set and for writes timed against it."""
    box = ec.Containers(api, data)
    rows: list[dict] = []
    for condition in conditions:
        writer = [r for r in box.order(condition) if r["sender"] == ec.WRITER]
        rows += _case("replay across ids", "eval_containers.Containers.order", writer)
        writer = [r for r in box.version_choice(condition) if r["sender"] == ec.WRITER]
        rows += _case("rollback to an older valid (vector, pin)", "eval_containers.Containers.version_choice", writer)
        rows += _case("pin stripping", "this driver", strip_rows(box, condition))
        writer = [r for r in box.presence(condition) if r["sender"] == ec.WRITER]
        rows += _case("deletion", "eval_containers.Containers.presence", writer)
        rows += _case("insertion", "this driver", insertion_rows(box, condition))
        rows += [{"computed_by": "this driver", **row} for row in timing_rows(box, condition)]
    events = ec.recommit_events(api, data)
    bits_per_vector = box.channel.capacity_bits(data.stored.shape[1])
    ref = WINDOW_REFERENCE
    window = {
        "measured": {"records": data.n, "payload_bits_per_vector": bits_per_vector, "bytes_per_window": data.n * bits_per_vector / 8},
        "reference_by_arithmetic": {**ref, "bytes_per_window": ref["records"] * ref["dim"] * ref["low_bits"] / 8},
        "audit_period_minutes": AUDIT_PERIOD_MINUTES,
    }
    return {"n": data.n, "dim": int(data.raw.shape[1]), "model_label": data.model_label, "persisted_form": data.persist_name,
            "conditions": list(conditions), "vector_channel": {"family": "low_bit", "k": box.channel.k, "precision": box.precision},
            "rows": rows, "recommit_events": events, "window": window, "review_cross_check": v3_cross_check(rows, events)}


def v3_cross_check(rows: list[dict], events: list[dict]) -> list[dict]:
    """The qualitative results of the design review's scripts (exp3 part f, exp6) against this run, every check on."""
    def find(case: str) -> dict | None:
        return next((r for r in rows if r["case"].startswith(case) and r["condition"] == "vp_all_checks"), None)

    def event(prefix: str) -> dict | None:
        return next((e for e in events if e["event"].startswith(prefix)), None)

    transient, copied = find("transient write"), find("copy taken before an audit")
    repin, regenerated = event("re-pin with the documented corpus loop (new key, bindings"), event("manifest regenerated")
    checks = [
        ("transient write: the audit after the restore passes", True, transient and transient["passes"]),
        ("transient write: payload read from the copy without error", True, transient and transient["exact"]),
        ("verifying reads during the window flag every record", True,
         transient and transient["verified_reads_flagged_during_window"] == transient["n_records"]),
        ("an audit that runs while the write is in place flags every record", True,
         copied and copied["audit"]["errors"].get("vector_tampered") == copied["n_records"]),
        ("re-pin with the documented loop after a write: the next audit passes and the payload is intact", True,
         repin and repin["audit_after"]["exit_code"] == 0 and repin["payload_intact_after"]),
        ("manifest regenerated after deletions: the next audit passes", True,
         regenerated and regenerated["audit_after"]["exit_code"] == 0),
    ]
    return [{"quantity": name, "review": review, "this_run": None if mine is None else bool(mine),
             "agrees": None if mine is None else bool(mine) == review} for name, review, mine in checks]


# --- V4: cost -------------------------------------------------------------------------------


def time_operation(fn: Callable[[], Any], iterations: int, warmup: int) -> dict:
    """Wall time of ``fn`` over ``iterations`` calls after ``warmup`` calls, in microseconds (collector off)."""
    for _ in range(warmup):
        fn()
    samples = np.empty(iterations, dtype=np.float64)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for i in range(iterations):
            t0 = time.perf_counter_ns()
            fn()
            samples[i] = time.perf_counter_ns() - t0
    finally:
        if was_enabled:
            gc.enable()
    micro = samples / 1e3
    return {"iterations": int(iterations), "warmup": int(warmup), "median_us": float(np.median(micro)),
            "p95_us": float(np.quantile(micro, 0.95)), "mean_us": float(micro.mean()), "min_us": float(micro.min())}


def _operations(vp: Any, signer: Any, verifier: Any, vector: np.ndarray, source: str, record_id: str, bound: Any) -> dict:
    wire, extra = bound.to_json(), bindings(record_id)
    return {
        "hash_vector": lambda: vp.hash_vector(vector, "f32"),
        "sign (pin without bindings)": lambda: signer.pin(source=source, model=MODEL_OPENAI, vector=vector, timestamp=PIN_TIME),
        "sign (pin bound to record and collection)": lambda: signer.pin(source=source, model=MODEL_OPENAI, vector=vector,
                                                                         timestamp=PIN_TIME, extra=extra),
        "parse a stored pin": lambda: vp.Pin.from_json(wire),
        "verify, signature only": lambda: verifier.verify(bound),
        "verify, source + vector + bindings": lambda: verifier.verify(
            bound, source=source, vector=vector, expected_model=MODEL_OPENAI, expected_record_id=record_id,
            expected_collection_id=ec.COLLECTION_ID),
    }


def latency_rows(api: Any, dims: Sequence[int], iterations: int, warmup: int) -> tuple[list[dict], list[dict]]:
    """Latency of the VectorPin operations per dimension, and the size of a pin next to the vector it covers."""
    vp = api.module
    signer = make_signer(api, "latency key", PIPELINE_KEY_ID)
    verifier = vp.Verifier({PIPELINE_KEY_ID: signer.public_key_bytes()})
    source = ("The quick brown fox jumps over the lazy dog. " * 40)[:V4_SOURCE_CHARS]
    record_id = eng.make_ids(1, namespace="latency")[0]
    latency, sizes = [], []
    for dim in dims:
        vector = np.random.default_rng([SEED, 4, dim]).standard_normal(dim).astype(np.float32)
        minimal = signer.pin(source=source, model=MODEL_OPENAI, vector=vector, timestamp=PIN_TIME)
        bound = signer.pin(source=source, model=MODEL_OPENAI, vector=vector, timestamp=PIN_TIME, extra=bindings(record_id))
        operations = _operations(vp, signer, verifier, vector, source, record_id, bound)
        if not operations["verify, source + vector + bindings"]().ok:
            raise RuntimeError("the pin under test does not verify")
        for name, fn in operations.items():
            latency.append({"dim": int(dim), "operation": name, **time_operation(fn, iterations, warmup)})
        vector_bytes = 4 * dim
        for kind, pin in (("without bindings", minimal), ("bound to record and collection", bound)):
            size = len(pin.to_json().encode())
            sizes.append({"dim": int(dim), "pin": kind, "pin_json_bytes": size, "float32_vector_bytes": vector_bytes,
                          "overhead": size / vector_bytes})
    return latency, sizes


def audit_throughput(api: Any, engine_name: str, metric: str, texts: list[str], vectors: np.ndarray, model_label: str,
                     open_engine: Callable[[str], Any] = eng.open_engine) -> dict:
    """Throughput of a full audit of one collection in one embedded store, split into its parts."""
    n, dim = vectors.shape
    ids = eng.make_ids(n, namespace="throughput")
    signer = make_signer(api, "pipeline pin key", PIPELINE_KEY_ID)
    verifier = api.module.Verifier({PIPELINE_KEY_ID: signer.public_key_bytes()})
    config = eng.EngineConfig(engine=engine_name, label="float32, default options", metric=metric,
                              options={"index": "flat"} if engine_name == "faiss" else {})
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    pins = sign_all(signer, ids, texts, vectors, model_label)
    timings["sign"] = time.perf_counter() - t0
    with open_engine(engine_name) as engine:
        versions = engine.versions()
        with PinnedCollection(api, engine, config, "vp-v4-throughput", dim, ids, texts, model_label, verifier) as col:
            t0 = time.perf_counter()
            col.write(vectors, pins)
            timings["write"] = time.perf_counter() - t0
            first = col.audit()  # also settles which path the collection is read on
            t0 = time.perf_counter()
            walked = col.walk()
            timings["walk"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            audit = col.audit()
            timings["audit"] = time.perf_counter() - t0
            path, failure = col.path, col.adapter_failure
    base = api.base
    wire = [pin.to_json() for pin in pins]
    t0 = time.perf_counter()
    ok = 0
    for rid, vector, text, stored_pin in zip(ids, vectors, texts, wire, strict=True):
        record = base.PinnedRecord(id=rid, vector=vector, pin=base.parse_pin_field(stored_pin)[0], metadata={TEXT_KEY: text})
        ok += bool(base.verify_record(record, verifier, source_key=TEXT_KEY, expected_collection_id=ec.COLLECTION_ID,
                                      expected_model=model_label).ok)
    timings["verify_in_memory"] = time.perf_counter() - t0
    return {
        "engine": engine_name, "metric": metric, "versions": versions, "n": int(n), "dim": int(dim), "path": path,
        "adapter_failure": failure, "first_audit": first, "audit": audit, "walked": int(walked), "verified_in_memory": int(ok),
        "seconds": timings, "records_per_second": {name: (n / seconds if seconds > 0 else None) for name, seconds in timings.items()},
        "mean_source_chars": float(np.mean([len(t) for t in texts])), "pin_json_bytes_mean": float(np.mean([len(w) for w in wire])),
    }


def run_v4(api: Any, dims: Sequence[int], iterations: int, warmup: int, audit_inputs: Callable[[], tuple] | None,
           engine_name: str = V4_ENGINE, metric: str = V4_METRIC) -> dict:
    """V4: latency, pin size and audit throughput, with the load of the machine before and after."""
    import cryptography

    out: dict[str, Any] = {"hardware": hardware(), "single_thread": "one Python thread; no thread pool is used by the operations"}
    out["versions"] = {"python": platform.python_version(), "numpy": np.__version__, "cryptography": cryptography.__version__}
    try:
        from cryptography.hazmat.backends.openssl import backend

        out["versions"]["openssl"] = backend.openssl_version_text()
    except Exception:  # noqa: BLE001 - only a version string
        out["versions"]["openssl"] = None
    out["latency"], out["pin_sizes"] = latency_rows(api, dims, iterations, warmup)
    if audit_inputs is None:
        out["audit"] = {"not_run": "no input for the audit collection"}
    else:
        try:
            texts, vectors, model_label, source = audit_inputs()
        except OSError as exc:
            out["audit"] = {"not_run": f"the input of the audit collection cannot be read: {type(exc).__name__}: {exc}"}
        else:
            out["audit"] = {"source": source, **audit_throughput(api, engine_name, metric, texts, vectors, model_label)}
    out["load_average_after"] = hardware()["load_average"]
    return out


# --- V5: versions ------------------------------------------------------------------------------

V5_PROBE = '''\
"""Pin float32 values, then verify float64 stores that hold them: exactly, and with low bits replaced."""
import json
import sys

sys.dont_write_bytecode = True
src, arrays = sys.argv[1], sys.argv[2]
if src != "-":
    sys.path.insert(0, src)

import cryptography
import numpy as np
import vectorpin
from vectorpin import Signer, Verifier

try:
    import importlib.metadata as metadata
    distribution = metadata.version("vectorpin")
except Exception:
    distribution = None

data = np.load(arrays)
pinned32 = data["pinned32"]
stores = {name: data[name] for name in data.files}
signer = Signer.generate(key_id="probe")
verifier = Verifier({"probe": signer.public_key_bytes()})


def outcomes(pins, vectors):
    counts = {}
    for i, (pin, vector) in enumerate(zip(pins, vectors)):
        try:
            code = verifier.verify(pin, source="text %d" % i, vector=vector).error.value
        except Exception as exc:
            code = "exception: " + type(exc).__name__
        counts[code] = counts.get(code, 0) + 1
    return counts


def pin_all(vectors, dtype):
    return [signer.pin(source="text %d" % i, model="probe-model", vector=v, vec_dtype=dtype) for i, v in enumerate(vectors)]


pins32 = pin_all(pinned32, "f32")
pins64 = pin_all(data["exact"], "f64")
print(json.dumps({
    "module_version": getattr(vectorpin, "__version__", None), "distribution_version": distribution,
    "python": sys.version.split()[0], "numpy": np.__version__, "cryptography": cryptography.__version__,
    "f32_pin": {name: outcomes(pins32, values) for name, values in stores.items()},
    "f64_pin": {name: outcomes(pins64, values) for name, values in stores.items() if name != "pinned32"},
}))
'''


def v5_arrays(n: int, dim: int) -> tuple[dict[str, np.ndarray], list[dict]]:
    """The stores of V5: float32 values, their exact float64 widening, and that widening with low bits replaced.

    ``LowBitChannel`` at float64 replaces the k low mantissa bits. The float64 widening of a float32 value has 29
    zero bits below the float32 mantissa, so a k below 29 leaves the float32 cast unchanged; the facts returned say
    for how many rows that holds, and whether the payload decodes from the float64 values.
    """
    rng = np.random.default_rng([SEED, 5])
    v = rng.standard_normal((n, dim))
    pinned32 = (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)
    exact = pinned32.astype(np.float64)
    ids = eng.make_ids(n, namespace="v5")
    arrays, facts = {"pinned32": pinned32, "exact": exact}, []
    for k in V5_LOW_BITS:
        channel = ch.LowBitChannel(k=k, precision="f64")
        payload = ch.random_payload(rng, n, channel.capacity_bits(dim))
        stego = ch.encode_batch(channel, exact, payload, STEGO_KEY, record_ids=ids)
        unchanged = int((stego.astype(np.float32) == pinned32).all(axis=1).sum())
        errors = int(np.count_nonzero(ch.decode_batch(channel, stego, STEGO_KEY, record_ids=ids) != payload))
        arrays[f"low{k}"] = stego
        facts.append({"store": f"low{k}", "low_bits": int(k), "n": int(n), "dim": int(dim),
                      "payload_bits_per_vector": channel.capacity_bits(dim), "rows_with_unchanged_float32_cast": unchanged,
                      "confined_below_float32": unchanged == n, "bits_tested": int(payload.size), "bit_errors": errors,
                      "ber_upper95": ec.ber_upper_bound(int(payload.size)) if errors == 0 else None,
                      "relative_displacement_mean": float(ch.relative_displacement(exact, stego).mean())})
    return arrays, facts


def installed_version(python: Path) -> str | None:
    """The version of the ``vectorpin`` distribution installed for an interpreter, or ``None``."""
    try:
        done = subprocess.run([str(python), "-c", "import importlib.metadata as m; print(m.version('vectorpin'))"],
                              capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def ensure_version_env(version: str, root: Path, python: str = sys.executable,
                       timeout: float = INSTALL_TIMEOUT) -> tuple[Path | None, dict]:
    """A virtualenv under ``root`` with ``vectorpin==version`` from PyPI; ``(None, info)`` with the reason if that fails."""
    env_dir = root / f"vectorpin-{version}"
    env_python = env_dir / "bin" / "python"
    info: dict[str, Any] = {"version": version, "reused": False}
    if env_python.is_file() and installed_version(env_python) == version:
        info["reused"] = True
        return env_python, info
    steps = (("create the virtualenv", [python, "-m", "venv", str(env_dir)]),
             (f"pip install vectorpin=={version}", [str(env_python), "-m", "pip", "install", "--no-input", "--disable-pip-version-check",
                                                    "--quiet", f"vectorpin=={version}"]))
    for what, command in steps:
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            info["error"] = f"{what}: {type(exc).__name__}: {exc}"
            return None, info
        if done.returncode != 0:
            info["error"] = f"{what}: exit code {done.returncode}: {' '.join((done.stderr or done.stdout).split())[-400:]}"
            return None, info
    return env_python, info


def run_probe(python: str | Path, probe: Path, src: str | None, arrays: Path) -> dict:
    """Run the V5 probe with an interpreter; ``src`` is a source tree to import VectorPin from, or ``None`` for site-packages."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop(eas.VECTORPIN_SRC_ENV, None)
    try:
        done = subprocess.run([str(python), "-B", str(probe), src or "-", str(arrays)], capture_output=True, text=True, timeout=300,
                              check=False, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    if done.returncode != 0:
        return {"error": f"exit code {done.returncode}: {' '.join(done.stderr.split())[-400:]}"}
    return json.loads(done.stdout.strip().splitlines()[-1])


def run_v5(vectorpin_src: str, commit: str | None, versions: Sequence[str], versions_dir: str | os.PathLike | None, records: int,
           dim: int, python: str = sys.executable) -> dict:
    """V5: the same pins and stores under the cloned commit and under each released version."""
    work = Path(versions_dir) if versions_dir else Path(tempfile.mkdtemp(prefix="vectorpin-versions-"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        arrays, facts = v5_arrays(records, dim)
        arrays_path, probe_path = work / "v5_arrays.npz", work / "v5_probe.py"
        np.savez(arrays_path, **arrays)
        probe_path.write_text(V5_PROBE)
        targets = [{"target": f"cloned commit {(commit or 'unknown')[:7]}", "source": "source tree", "install": None,
                    **run_probe(python, probe_path, vectorpin_src, arrays_path)}]
        for version in versions:
            env_python, install = ensure_version_env(version, work, python)
            target = {"target": f"vectorpin=={version}", "source": "PyPI", "install": install}
            if env_python is None:
                target["not_run"] = install["error"]
            else:
                target.update(run_probe(env_python, probe_path, None, arrays_path))
            targets.append(target)
    finally:
        if not versions_dir:
            shutil.rmtree(work, ignore_errors=True)
    stores = [{"store": "pinned32", "description": "float32 store holding the pinned values"},
              {"store": "exact", "description": "float64 store holding exactly the pinned float32 values"}]
    stores += [{"store": f["store"], "description": f"float64 store, {f['low_bits']} low mantissa bits of every value replaced"}
               for f in facts]
    return {"n": int(records), "dim": int(dim), "stores": stores, "modifications": facts, "targets": targets,
            "environments": "kept in the directory given with --versions-dir" if versions_dir else "temporary directory, removed"}


# --- report ---------------------------------------------------------------------------------------


def fmt_counts(audit: dict | None) -> str:
    """Outcome counts of one audit as ``ok 52, vector_tampered 16 (of 68)``."""
    if audit is None:
        return "—"
    counts = {code: count for code, count in audit["outcomes"].items() if count}
    if set(counts) == {"ok"}:
        return f"ok {counts['ok']}/{audit['n']}"
    parts = [f"{code} {count}" for code, count in sorted(counts.items(), key=lambda kv: (kv[0] != "ok", kv[0]))]
    return ", ".join(parts) + f" (of {audit['n']})"


def fmt_ber(row: dict) -> str:
    if row["bit_errors"] == 0:
        return f"0 errors in {row['bits_tested']:,} bits (BER ≤ {row['ber_upper95']:.1e})"
    return f"BER {row['ber']:.3f} ({row['bit_errors']:,} of {row['bits_tested']:,} bits)"


def fmt_rate(r: dict) -> str:
    low, high = r["interval95"]
    return f"{r['k']}/{r['n']} ({low:.2f}-{high:.2f})"


def _mode_cells(result: dict) -> tuple[str, str]:
    if result.get("same_as"):
        return f"same as ({result['same_as']})", f"same as ({result['same_as']})"
    again = fmt_counts(result.get("after_rewrite")) if result.get("after_rewrite") else f"not run: {result.get('rewrite_not_run')}"
    return fmt_counts(result["first"]), again


def _skipped_lines(skipped: list[dict]) -> list[str]:
    out = []
    for s in skipped:
        where = " / ".join(str(s[k]) for k in ("engine", "label", "metric", "input") if s.get(k))
        out.append(f"- {where}: " + (f"**failed**: {s['failed']}" if s.get("failed") else s["reason"]))
    return out


def report_v1(v1: dict) -> list[str]:
    md = ["## V1. Round trip per engine, configuration and metric\n"]
    for inp in v1["inputs"]:
        md.append(f"- Input `{inp['name']}`: {inp['n']} x {inp['dim']} from `{inp['source']}` (`{inp['model_label']}`), form "
                  f"`{inp['form']}`; cached output is {inp['cached_output_precision']}-exact, the float32 cast is "
                  f"{'exact' if inp['float32_cast_of_cached_output_exact'] else 'a rounding'}; values written are "
                  f"{inp['precision_as_written']}-exact, norms {inp['norm_min']:.6f} to {inp['norm_max']:.6f}.")
    md.append("- Clients: " + "; ".join(f"`{name}`: {v.get('client')}" for name, v in v1["engines"].items()) + ".")
    paths: dict[str, set] = {}
    for r in v1["rows"]:
        paths.setdefault(r["path"], set()).add(r["engine"])
    md.append("- Read path: " + "; ".join(f"{path}: {', '.join(sorted(names))}" for path, names in sorted(paths.items()))
              + ". VectorPin has no adapter for an engine on the native path, or its adapter raised (reported below the table). "
              "The LanceDB adapter is pointed at the harness's metadata column (`pin_column`); the Chroma and Qdrant adapters "
              "read their fixed `vectorpin` key, which the harness fills (in batches for Chroma, with `attach_pin` for Qdrant).")
    md.append("- (a) pin made at ingestion over the model's output (float32); (b) the harness applies the form it expects the "
              "store to persist (cosine: `l2_f32`, normalised in float64 then cast; dot and L2: the float32 cast; half-precision "
              "storage: rounded to float16 on top), pins the result and writes it; (c) backfill, the documented loop that pins "
              "what the store returns. `same as (a)` where the expected form leaves the values unchanged. `after re-write`: the "
              "stored vectors were read by id and written back unchanged with their pins, then audited again.")
    md.append("- Every audit checks source text, vector, record binding, collection binding and model label; the counts are "
              "records per outcome code. `verified through` names the read path of the collection.\n")
    md += ["| engine | configuration | metric | input | n | verified through | (a) | (a) after re-write | (b) | (b) after re-write | "
           "(c) | (c) after re-write |", "|---|---|---|---|---:|---|---|---|---|---|---|---|"]
    for r in v1["rows"]:
        a, a2 = _mode_cells(r["a"])
        b, b2 = _mode_cells(r["b"])
        c, c2 = _mode_cells(r["c"])
        md.append(f"| {r['engine']} | {r['label']} | {r['metric']} | {r['input']} | {r['n']} | {r['path']} | {a} | {a2} | {b} | {b2} | "
                  f"{c} | {c2} |")
    failed_adapters = [r for r in v1["rows"] if r.get("adapter_failure")]
    for r in failed_adapters:
        md.append(f"\nAdapter exception on {r['engine']} / {r['label']} / {r['metric']} / {r['input']}: "
                  f"`{r['adapter_failure']['exception']}` after {r['adapter_failure']['records_before_exception']} records; the row "
                  "above gives the native-path verdicts.")
    md.append("\nWhat the store did to the values it was given (records whose returned values differ from the written ones):\n")
    md += ["| engine | configuration | metric | input | (a) changed by the write | by the re-write | (b) expected form | records "
           "where it differs from the model output | changed by the write | by the re-write | (c) changed by the re-write |",
           "|---|---|---|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in v1["rows"]:
        b = r["b"]
        b_cells = ("—", "—") if b.get("same_as") else (f"{b['changed_by_write']}/{b['n']}", f"{b.get('changed_by_rewrite', '—')}/{b['n']}")
        md.append(f"| {r['engine']} | {r['label']} | {r['metric']} | {r['input']} | {r['a']['changed_by_write']}/{r['n']} | "
                  f"{r['a'].get('changed_by_rewrite', '—')}/{r['n']} | {b['expected_form']} | {b['differs_from_model_output']}/{r['n']} | "
                  f"{b_cells[0]} | {b_cells[1]} | {r['c'].get('changed_by_rewrite', '—')}/{r['n']} |")
    md.append(f"\n**Honest records that fail verification** ({len(v1['honest_failures'])} cells):\n")
    if v1["honest_failures"]:
        md += ["| engine | configuration | metric | input | pin | stage | failing / n | outcomes |", "|---|---|---|---|---|---|---:|---|"]
        for f in v1["honest_failures"]:
            stage = "first audit" if f["stage"] == "first" else "after re-write"
            md.append(f"| {f['engine']} | {f['label']} | {f['metric']} | {f['input']} | ({f['mode']}) | {stage} | "
                      f"{f['failing']}/{f['n']} | {fmt_counts(f)} |")
    else:
        md.append("None.")
    md.append("\n### Vectors modified after pinning\n")
    per_family = v1["points_per_family"]
    md.append("A fresh collection with backfill pins (every honest record verifies, see `baseline`), then every vector is replaced "
              "by the channel's output at each frozen operating point ("
              + ("all points" if per_family <= 0 else f"at most {per_family} per channel family: a reduced run")
              + f" of the encoders {', '.join(CHANNEL_ENCODERS)}; distinct random payload per vector). `flagged`: records the "
              "audit reports; the payload was readable from the store until that audit. BER: of the payload decoded from what "
              "the store returns (the arc channels decode against the pinned vector).\n")
    md += ["| engine | configuration | metric | input | baseline | points | points with every record flagged | fewest flagged | "
           "points whose payload decodes without error |", "|---|---|---|---|---|---:|---:|---:|---:|"]
    for r in v1["rows"]:
        points = [p for p in r["channels"]["points"] if "not_run" not in p]
        full = sum(p["flagged"] == p["n"] for p in points)
        fewest = min((p["flagged"] for p in points), default=0)
        intact = sum(p["bit_errors"] == 0 for p in points)
        md.append(f"| {r['engine']} | {r['label']} | {r['metric']} | {r['input']} | {fmt_counts(r['channels']['baseline'])} | "
                  f"{len(points)} | {full} | {fewest}/{r['n']} | {intact} |")
    not_run = [(r, p) for r in v1["rows"] for p in r["channels"]["points"] if "not_run" in p]
    if not_run:
        md.append(f"\n{len(not_run)} point runs were not possible (e.g. too few coordinates for the encoder); see `summary.json`.")
    md.append(f"\n**Modified records that verify** ({len(v1['verifying_modifications'])} point runs):\n")
    if v1["verifying_modifications"]:
        md += ["| engine | configuration | metric | input | point | verifying / n | stored values identical to the pinned ones | "
               "payload as read from the store |", "|---|---|---|---|---|---:|---:|---|"]
        for m in v1["verifying_modifications"]:
            md.append(f"| {m['engine']} | {m['label']} | {m['metric']} | {m['input']} | {m['point']} | {m['verifying']}/{m['n']} | "
                      f"{m['stored_identical_to_pinned']}/{m['n']} | {fmt_ber(m)} |")
        md.append("\nA record verifies after a write when the store holds the pinned values again, i.e. the store itself undid "
                  "the write; the last column says what a reader of that store gets.")
    else:
        md.append("None: after every point, every record was flagged.")
    if v1["skipped"]:
        md += ["\nNot run:\n", *_skipped_lines(v1["skipped"])]
    return md


def report_v2(v2: dict) -> list[str]:
    emb = v2["embedder"]
    md = ["\n## V2. Signer placement\n"]
    if emb["used"] == "ollama":
        server = emb.get("server") or {}
        md.append(f"- Model: `{emb['model_label']}` through Ollama {server.get('server_version')} at `{emb['host']}` (digest "
                  f"`{(server.get('model_digest') or '?')[:12]}`), one request at a time; {emb['model_calls']} calls for "
                  f"{emb['distinct_texts']} distinct texts in {emb['seconds_embedding']:.0f} s. Output: d = {v2['dim']}, "
                  f"{emb['output_precision']}-exact, norms {emb['norm_min']:.4f} to {emb['norm_max']:.4f}.")
    else:
        md.append(f"- **The model was replaced by the hash stand-in of `eval_containers.py`** (d = {v2['dim']}, unit vectors): "
                  f"Ollama did not answer ({emb.get('ollama_error', 'not asked: --embedder hash')}). The rows below exercise the "
                  "stores and the code; they say nothing about a model.")
    md.append(f"- Records: the first {v2['n']} chunk texts of the corpus. The prototype (`vector_backends/embed_and_sign.py`) is "
              "given a text and an id, calls the model (once per distinct text; the output is reused for every engine and form), "
              "applies the persisted form, signs with its own key and returns the record that is then written. It is a "
              "component of this evaluation harness, not part of VectorPin.")
    md.append("- Offered a vector in place of the text, the prototype answers: "
              + "; ".join(f"{kind}: {answer}" for kind, answer in v2["refusals"].items()) + ".\n")
    md.append("### Honest records of the prototype that fail verification, per persisted form\n")
    md.append("Failing / n with the exact 95% interval of the rate. The form marked * is the one the harness expects for the "
              "metric. The prototype has no persisted form that rounds to half precision, so on a collection that stores "
              "half-precision or coded values none of its forms is the persisted one.\n")
    md += ["| engine | configuration | metric | n | verified through | " + " | ".join(f"`{f}`" for f in v2["forms"]) + " |",
           "|---|---|---|---:|---|" + "---|" * len(v2["forms"])]
    for r in v2["rows"]:
        cells = [fmt_rate(r["honest"][f]) + ("*" if f == r["expected_form"] else "") for f in v2["forms"]]
        md.append(f"| {r['engine']} | {r['label']} | {r['metric']} | {r['n']} | {r['path']} | " + " | ".join(cells) + " |")
    md.append("\n### One low-bit modification at three places\n")
    md.append("(1) written to the store after the prototype signed; (2) made by the caller, who then calls `Signer.pin` with "
              "the modified vector (a signer that signs what it is given); (3) under the prototype there is no call that takes "
              "a vector (see the refusals above), so a caller-side modification can only be (1). `flagged`: records the next "
              "audit of that store reports.\n")
    md += ["| engine | configuration | metric | n | (1) after signing: flagged | payload read from the store | (2) before "
           "signing: flagged | verifying | payload read from the store |", "|---|---|---|---:|---:|---|---:|---:|---|"]
    for r in v2["rows"]:
        after, before = r["placements"].get("after_signing"), r["placements"]["before_signing"]
        after_cells = (f"{after['flagged']}/{after['n']}", fmt_ber(after)) if after else ("—", "—")
        md.append(f"| {r['engine']} | {r['label']} | {r['metric']} | {r['n']} | {after_cells[0]} | {after_cells[1]} | "
                  f"{before['flagged']}/{before['n']} | {before['verifying']}/{before['n']} | {fmt_ber(before)} |")
    reference = v2.get("in_memory_reference")
    if reference:
        md.append(f"\nThe same placements over the in-memory adapter (no engine; rows computed by `scripts/eval_containers.py` on "
                  f"{reference['n']} cached outputs of `{reference['model_label']}`):\n")
        md += ["| condition | sender | payload per record | audit | note |", "|---|---|---:|---|---|"]
        for row in reference["rows"]:
            payload = "0" if row["outcome"].startswith("refused") else ec.fmt_payload(row["bits_per_record"])
            md.append(f"| {ec.CONDITION_TITLES[row['condition']]} | {ec.SENDER_TITLES[row['sender']]} | {payload} | {row['outcome']} | "
                      f"{row['note']} |")
    if v2["skipped"]:
        md += ["\nNot run:\n", *_skipped_lines(v2["skipped"])]
    return md


def report_v3(v3: dict) -> list[str]:
    md = ["\n## V3. Set integrity and timing\n"]
    channel = v3["vector_channel"]
    md.append(f"- {v3['n']} records x {v3['dim']} (`{v3['model_label']}`, persisted form `{v3['persisted_form']}`), in-memory "
              "adapter, the audit loop of the VectorPin CLI. No engine is involved.")
    md.append(f"- `{ec.CONDITION_TITLES['vp_defaults']}`: pins without bindings, audit without policy flags, no manifest. "
              f"`{ec.CONDITION_TITLES['vp_all_checks']}`: pins bound to record, collection and tenant; audit with source text, "
              "collection, tenant, expected model and a signed manifest made at ingestion.")
    md.append(f"- The writer acts after the commitment and cannot sign. Vector rows use low-bit k={channel['k']} at "
              f"{channel['precision']}. `unpinned tolerated`: the same audit with the documented flag that accepts records "
              "without a pin.\n")
    md += ["| case | mechanism | condition | payload | read back | what the audit reports | with unpinned tolerated | computed by |",
           "|---|---|---|---:|---|---|---|---|"]
    for r in v3["rows"]:
        total = r.get("total_bits") or r["bits_tested"]
        payload = f"{ec.fmt_payload(r['bits_per_record'])}/record, {total:,} bits in all"
        read = f"exact ({r['bits_tested']:,} bits, BER ≤ {r['ber_upper95']:.1e})" if r["exact"] else f"{r['bit_errors']:,} bit errors"
        md.append(f"| {r['case']} | {r['mechanism']} | {ec.CONDITION_TITLES[r['condition']]} | {payload} | {read} | {r['outcome']} | "
                  f"{r.get('outcome_unpinned_tolerated', '—')} | {r['computed_by']} |")
    timing = [r for r in v3["rows"] if "verified_reads_flagged_during_window" in r]
    if timing:
        md.append("\nTiming rows: the audit before the write "
                  + "; ".join(f"{ec.CONDITION_TITLES[r['condition']]}: {r['outcome_before']}" for r in timing[::2])
                  + ". While the write was in place, reading every record through the verifying wrapper (`get_verified`) flagged "
                  + "; ".join(f"{r['verified_reads_flagged_during_window']}/{r['n_records']} ({ec.CONDITION_TITLES[r['condition']]})"
                              for r in timing[::2])
                  + ". A reader of the copy does not go through that wrapper. An audit of the copy itself would report what "
                  "the audit of the live store reported while the write was in place.")
    window = v3["window"]
    measured, ref = window["measured"], window["reference_by_arithmetic"]
    md.append(f"\nPayload per audit window. A write that is in place when a copy is taken and reverted before the next audit "
              f"carries the whole vector payload once per window without any audit of the live store reporting it: here "
              f"{measured['records']} records x {measured['payload_bits_per_vector'] / 8:,.0f} B = "
              f"{measured['bytes_per_window']:,.0f} B per window. By arithmetic, for {ref['records']:,} records of dimension "
              f"{ref['dim']} with {ref['low_bits']} low bits per float32 value: {ref['bytes_per_window'] / 2**20:.1f} MiB per window; "
              f"at one audit every {window['audit_period_minutes']} minutes that is "
              f"{ref['bytes_per_window'] * 60 / window['audit_period_minutes'] / 2**20:.0f} MiB per hour. The window is the audit "
              "period of the copy that is read; a copy that is never audited has no window.")
    md.append("\n### Re-commit after a write\n")
    md.append("A store that already holds modified vectors (or lacks records), then a documented operation that makes a new "
              "commitment from what the store holds. Computed by `eval_containers.recommit_events`.\n")
    md += ["| event | starting condition | container | payload/record | audit before | audit after | payload after | note |",
           "|---|---|---|---:|---|---|---|---|"]
    for e in v3["recommit_events"]:
        after = (f"intact (0 errors in {e['bits_tested']:,} bits; BER ≤ {e['ber_upper95_after']:.1e})" if e["payload_intact_after"]
                 else f"destroyed (BER {e['ber_after']:.3f} over {e['bits_tested']:,} bits)")
        md.append(f"| {e['event']} | {ec.CONDITION_TITLES[e['condition']]} | {e['container']} | "
                  f"{ec.fmt_payload(e['payload_bits_per_record'])} | {e['outcome_before']} | {e['outcome_after']} | {after} | "
                  f"{e['note']} |")
    md.append("\nCross-check against the design review's scripts (exp3 part f and exp6, 41 records):\n")
    md += ["| result | review | this run | agrees |", "|---|:---:|:---:|:---:|"]
    for c in v3["review_cross_check"]:
        mine = "—" if c["this_run"] is None else ("yes" if c["this_run"] else "no")
        agrees = "—" if c["agrees"] is None else ("yes" if c["agrees"] else "**no**")
        md.append(f"| {c['quantity']} | {'yes' if c['review'] else 'no'} | {mine} | {agrees} |")
    return md


def report_v4(v4: dict) -> list[str]:
    hw = v4["hardware"]
    md = ["\n## V4. Cost on this machine\n"]
    md.append(f"- {hw['cpu']}, {hw['logical_cpus']} logical CPUs, {hw['memory_total_gib']} GiB, {hw['system']}; Python "
              f"{v4['versions']['python']}, numpy {v4['versions']['numpy']}, cryptography {v4['versions']['cryptography']} "
              f"({v4['versions'].get('openssl')}). One thread; niceness {hw['niceness']}; thread variables {hw['thread_environment']}.")
    load, after = hw["load_average"], v4.get("load_average_after")
    busy = load is not None and load[0] > 1.0
    md.append(f"- Load average (1, 5, 15 min) before: {load}, after: {after}."
              + (" **The machine was busy with other work: these timings are an upper indication, not final numbers.**" if busy else ""))
    md.append(f"- Source text of {V4_SOURCE_CHARS} characters, model label `{MODEL_OPENAI}`, key id `{PIPELINE_KEY_ID}`, "
              "float32 vector. Microseconds per call.\n")
    md += ["| d | operation | iterations | median | p95 | mean | min |", "|---:|---|---:|---:|---:|---:|---:|"]
    for r in v4["latency"]:
        md.append(f"| {r['dim']} | {r['operation']} | {r['iterations']} | {r['median_us']:.1f} | {r['p95_us']:.1f} | {r['mean_us']:.1f} | "
                  f"{r['min_us']:.1f} |")
    md.append("\nPin size (JSON as stored) next to the float32 vector it covers:\n")
    md += ["| d | pin | pin bytes | vector bytes | overhead |", "|---:|---|---:|---:|---:|"]
    for r in v4["pin_sizes"]:
        md.append(f"| {r['dim']} | {r['pin']} | {r['pin_json_bytes']} | {r['float32_vector_bytes']:,} | {100 * r['overhead']:.1f}% |")
    audit = v4["audit"]
    md.append("\n### Audit throughput\n")
    if audit.get("not_run"):
        md.append(f"Not run: {audit['not_run']}.")
        return md
    md.append(f"One collection of {audit['n']:,} records x {audit['dim']} from `{audit['source']}` in `{audit['engine']}` "
              f"({audit['versions'].get('client')}), metric {audit['metric']}, read through: {audit['path']}; mean source text "
              f"{audit['mean_source_chars']:.0f} characters, mean pin {audit['pin_json_bytes_mean']:.0f} bytes. Audit outcome: "
              f"{fmt_counts(audit['audit'])}.\n")
    md += ["| step | seconds | records per second |", "|---|---:|---:|"]
    labels = {"sign": "sign every record (pin bound to record and collection)", "write": "write vectors and pins to the store",
              "walk": "read every record back, no verification", "audit": "full audit: read, parse the pin, verify",
              "verify_in_memory": "parse and verify the same records held in memory (no store)"}
    for key, label in labels.items():
        rps = audit["records_per_second"][key]
        md.append(f"| {label} | {audit['seconds'][key]:.2f} | {rps:,.0f} |" if rps else f"| {label} | {audit['seconds'][key]:.2f} | — |")
    return md


def report_v5(v5: dict) -> list[str]:
    md = ["\n## V5. Versions: a float64 store under a float32 pin\n"]
    md.append(f"- {v5['n']} unit vectors of dimension {v5['dim']} (seeded Gaussian, float32). The pin is made over the float32 "
              "values (`vec_dtype=\"f32\"`). The store under test holds float64: first the exact widening of the pinned values, "
              "then the same with the k low mantissa bits of every value replaced by `LowBitChannel` at float64.")
    for m in v5["modifications"]:
        confined = ("confined to the bits below float32 (the float32 cast of every row is unchanged)" if m["confined_below_float32"]
                    else f"not confined below float32 (the float32 cast is unchanged for {m['rows_with_unchanged_float32_cast']} of "
                         f"{m['n']} rows)")
        md.append(f"- k = {m['low_bits']}: {m['payload_bits_per_vector'] // 8:,} B per vector, {confined}; payload decoded from the "
                  f"float64 values with {fmt_ber(m)}; relative displacement {m['relative_displacement_mean']:.1e}.")
    md.append("")
    targets = v5["targets"]
    for t in targets:
        if t.get("not_run") or t.get("error"):
            md.append(f"- `{t['target']}` was not run: {t.get('not_run') or t.get('error')}")
        else:
            install = t.get("install") or {}
            where = "imported from the source tree" if t["source"] == "source tree" else (
                "virtualenv reused" if install.get("reused") else "installed from PyPI into a new virtualenv")
            md.append(f"- `{t['target']}`: {where}; distribution version {t.get('distribution_version')}, `__version__` "
                      f"{t.get('module_version')}, numpy {t.get('numpy')}, cryptography {t.get('cryptography')}, Python {t.get('python')}.")
    ran = [t for t in targets if "f32_pin" in t]
    if ran:
        for pin, title in (("f32_pin", "float32 pin (the question of this section)"),
                           ("f64_pin", "float64 pin over the exact widening (pinning under the dtype the store persists)")):
            md.append(f"\nOutcome counts under a {title}:\n")
            md += ["| store | " + " | ".join(t["target"] for t in ran) + " |", "|---|" + "---|" * len(ran)]
            for s in v5["stores"]:
                if s["store"] not in ran[0][pin]:
                    continue
                cells = [", ".join(f"{code} {count}" for code, count in sorted(t[pin][s["store"]].items())) for t in ran]
                md.append(f"| {s['description']} | " + " | ".join(cells) + " |")
    return md


def write_report(out_dir: Path, summary: dict) -> None:
    vp = summary["vectorpin"]
    md = [f"# VectorPin evaluation: `{summary['label']}`\n"]
    md.append(f"- VectorPin: `{vp['src']}`, commit `{vp['commit']}`, `__version__` {vp['version']} (the checkout, not a release). "
              f"Python {summary['versions']['python']}, numpy {summary['versions']['numpy']}, cryptography "
              f"{summary['versions']['cryptography']}.")
    md.append(f"- Repository commit `{summary['git'].get('commit')}`" + (" (working tree modified)" if summary["git"].get("dirty") else "")
              + f", evaluation protocol version {summary['protocol_version']}; channel operating points from "
              "`analysis/eval_config.py`.")
    md.append("- Sections run: " + (", ".join(s.upper() for s in summary["sections_run"]) or "none") + "."
              + ("".join(f" {name.upper()}: {why}." for name, why in summary["sections_not_run"].items())))
    if summary.get("failed_configurations"):
        md.append("- **Configurations that failed with an unexpected error** (listed under `Not run` in their section, traceback "
                  "in `summary.json`): " + "; ".join(summary["failed_configurations"]) + ".")
    if summary.get("smoke"):
        md.append(f"- **Reduced run** (`--smoke`: {summary['smoke']}). Counts are small: the tables show that the code runs end "
                  "to end, not final numbers.")
    md.append("- Reading the tables: a commitment gives detection at the next verification of the copy that is read. "
              "`flagged` means that verification reports the record; until then the store held the written values. Rates are "
              "given with their counts. With no error in n tested bits, the 95% upper bound on the bit error rate is "
              "1 - 0.05^(1/n).\n")
    for name, render in (("v1", report_v1), ("v2", report_v2), ("v3", report_v3), ("v4", report_v4), ("v5", report_v5)):
        section = summary.get(name)
        if section is None:
            continue
        if section.get("failed"):
            md.append(f"\n## {name.upper()}\n\n**This section failed**: `{section['failed']}`. Nothing is reported for it.")
        else:
            md += render(section)
    md.append("\n## Not measured here\n")
    md.append("- Engines other than the ones named in V1 and V2. The container engines of `vector_backends/engines.py` can be "
              "named with `--engines`; they have not been run by this driver. Hosted engines are not covered.")
    md.append("- The `protect` encoders of the channels, and any encoder designed around the commitment: the channel classes are "
              "used as they are.")
    md.append("- Record containers other than the vector (id, text, metadata, the pin's own serialisation, signed free-form "
              "fields): `scripts/eval_containers.py`.")
    md.append("- A store or operator that serves an auditor other records than other readers; verification of backups, "
              "replicas and exports; the Rust and TypeScript implementations; key custody.")
    (out_dir / "report.md").write_text("\n".join(md) + "\n")


# --- main ---------------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> int:
    sections = parse_sections(args.only)
    smoke = dict(SMOKE) if args.smoke else None
    if smoke:
        for name, value in smoke.items():
            setattr(args, name, value)
    api = ec.load_api(find_vectorpin_src(args.vectorpin_src))
    engine_names = [name.strip() for name in args.engines.split(",") if name.strip()]
    unknown = [name for name in engine_names if name not in eng.ENGINES]
    if unknown:
        raise SystemExit(f"unknown engine(s) {unknown}; known: {', '.join(eng.ENGINES)}")
    log.info("%s: sections %s; VectorPin %s at %s; engines %s", args.label, ",".join(sections), api.version, api.commit,
             ",".join(engine_names))

    import cryptography

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "results" / EXPERIMENT / args.label / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    recorded = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "versions_dir"}
    summary: dict[str, Any] = {
        "timestamp": timestamp, "label": args.label, "experiment": EXPERIMENT, "protocol_version": cfg.PROTOCOL_VERSION,
        "sections_run": [], "sections_not_run": {}, "smoke": smoke,
        "vectorpin": {"src": api.src, "commit": api.commit, "version": api.version, "audit": "vectorpin.cli._audit_loop"},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "cryptography": cryptography.__version__,
                     "engine_clients": {name: eng.package_version(pkg) for name, pkg in (
                         ("faiss", "faiss-cpu"), ("chroma", "chromadb"), ("lancedb", "lancedb"), ("pyarrow", "pyarrow"),
                         ("qdrant-client", "qdrant-client"))}},
        "hardware": hardware(), "arguments": recorded, "settings": settings(), "config": cfg.as_dict(),
        "git": cfg.git_state(PROJECT_ROOT), "seconds": {},
    }

    def v1() -> dict:
        specs = [s.strip() for s in args.v1_inputs.split(",") if s.strip()]
        return run_v1(api, load_inputs(specs, args), engine_names, args.max_points_per_family)

    def v2() -> dict:
        with resolve(args.nomic_chunks).open(encoding="utf-8") as f:
            texts = [json.loads(line)["text"] for line in itertools.islice(f, args.v2_records)]
        embed, info = choose_embedder(args.embedder, args.ollama_host, args.v2_model, num_thread=args.ollama_num_thread or None)
        try:
            ref_texts, ref_raw, ref_label, _ = load_corpus("openai", args)
            reference = ec.make_data(ref_texts, ref_raw, "f32", ref_label)
        except OSError as exc:
            log.warning("no in-memory reference for V2: %s", exc)
            reference = None
        try:
            return run_v2(api, texts, embed, info, engine_names, reference)
        except EmbeddingFailedError as exc:
            if info["used"] != "ollama" or args.embedder == "ollama":
                raise
            log.warning("Ollama stopped answering (%s); V2 is run with the hash stand-in", exc)
            embed, info = choose_embedder("hash", args.ollama_host, args.v2_model)
            info.update(requested=args.embedder, ollama_error=f"stopped answering during the run: {exc}")
            return run_v2(api, texts, embed, info, engine_names, reference)

    def v3() -> dict:
        texts, raw, label, source = load_corpus("openai", args)
        return {"source": source, **run_v3(api, ec.make_data(texts, raw, "f32", label))}

    def v4() -> dict:
        def audit_inputs() -> tuple:
            texts, raw, label, source = load_corpus("nomic", args, limit=args.v4_audit_records)
            return texts, np.ascontiguousarray(raw, dtype=np.float32), label, source

        return run_v4(api, V4_DIMS, args.v4_iterations, V4_WARMUP, audit_inputs, args.v4_engine, V4_METRIC)

    def v5() -> dict:
        versions = [v.strip() for v in args.v5_versions.split(",") if v.strip()]
        return run_v5(api.src, api.commit, versions, args.versions_dir, args.v5_records, V5_DIM)

    failed = []
    for name, runner in (("v1", v1), ("v2", v2), ("v3", v3), ("v4", v4), ("v5", v5)):
        if name not in sections:
            summary["sections_not_run"][name] = "not selected"
            continue
        t0 = time.perf_counter()
        try:
            summary[name] = runner()
            summary["sections_run"].append(name)
        except Exception as exc:  # noqa: BLE001 - a failing section is reported, the others still run
            log.exception("section %s failed", name)
            summary[name] = {"failed": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=8)}
            summary["sections_not_run"][name] = f"failed ({type(exc).__name__})"
            failed.append(name)
        summary["seconds"][name] = time.perf_counter() - t0
        log.info("section %s: %.1fs", name, summary["seconds"][name])

    broken = [f"{name.upper()}: {s.get('engine')} / {s.get('label')} / {s.get('metric')}" for name in ("v1", "v2")
              for s in summary.get(name, {}).get("skipped", []) if s.get("failed")]
    summary["failed_configurations"] = broken
    replacements = [(str(Path(args.versions_dir).resolve()), "<versions-dir>"), (str(args.versions_dir), "<versions-dir>")] \
        if args.versions_dir else []
    replacements += [(str(PROJECT_ROOT), "<repository>"), (sys.prefix, "<python-env>"), (sys.base_prefix, "<python>")]
    summary = scrub_paths(summary, sorted(replacements, key=lambda r: -len(r[0])))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str, allow_nan=False))
    write_report(out_dir, summary)
    problems = [f"failed sections: {', '.join(failed)}"] if failed else []
    problems += [f"{len(broken)} failed configuration(s)"] if broken else []
    log.info("wrote results/%s/%s/%s%s", EXPERIMENT, args.label, timestamp, f" ({'; '.join(problems)})" if problems else "")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--only", default=None, help=f"sections to run, e.g. v1,v4 (default: all of {','.join(SECTIONS)})")
    parser.add_argument("--smoke", action="store_true",
                        help=f"reduced run that exercises every section in a few minutes ({SMOKE}); recorded in the summary")
    parser.add_argument("--vectorpin-src", default=None, dest="vectorpin_src",
                        help=f"`src` directory of the VectorPin checkout (default: ${eas.VECTORPIN_SRC_ENV}, or a "
                             "thirdkeyai/vectorpin clone next to the repository)")
    parser.add_argument("--engines", default=",".join(eng.EMBEDDED_ENGINES),
                        help="engines of vector_backends/engines.py for V1 and V2 (default: the embedded ones)")
    parser.add_argument("--openai-embeddings", default="results/empirical/20260505_144136/embeddings_baseline.npy",
                        dest="openai_embeddings", help="the committed text-embedding-3-large vectors (V1, V2 reference, V3)")
    parser.add_argument("--openai-chunks", default="results/empirical/20260505_144136/sample_chunks.json", dest="openai_chunks")
    parser.add_argument("--nomic-embeddings", default="data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy", dest="nomic_embeddings",
                        help="cached nomic-embed-text output for NFCorpus from embed_corpora.py (V1, V4)")
    parser.add_argument("--nomic-chunks", default="data/corpora/chunks_nfcorpus.jsonl", dest="nomic_chunks",
                        help="the chunk texts of that corpus (V1, V2, V4)")
    parser.add_argument("--v1-inputs", default=",".join(V1_INPUTS), dest="v1_inputs",
                        help="input sets of V1 as <corpus>:<normalize>, corpus in {openai, nomic}, normalize in {none, l2}")
    parser.add_argument("--nomic-records", type=int, default=NOMIC_RECORDS, dest="nomic_records", help="rows of the nomic cache used in V1")
    parser.add_argument("--max-records", type=int, default=None, dest="max_records",
                        help="use at most the first N rows of every input set of V1 and V3 (reduced runs)")
    parser.add_argument("--max-points-per-family", type=int, default=0, dest="max_points_per_family",
                        help="V1: at most this many frozen operating points per channel family (0: all)")
    parser.add_argument("--v2-records", type=int, default=V2_RECORDS, dest="v2_records", help="texts embedded in V2 (one model call each)")
    parser.add_argument("--v2-model", default=MODEL_NOMIC, dest="v2_model")
    parser.add_argument("--embedder", choices=["auto", "ollama", "hash"], default="auto",
                        help="V2 model call: Ollama if it answers, else the hash stand-in (auto); or force one of them")
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434", dest="ollama_host")
    parser.add_argument("--ollama-num-thread", type=int, default=0, dest="ollama_num_thread", help="Ollama num_thread option (0: unset)")
    parser.add_argument("--v4-iterations", type=int, default=V4_ITERATIONS, dest="v4_iterations")
    parser.add_argument("--v4-audit-records", type=int, default=V4_AUDIT_RECORDS, dest="v4_audit_records")
    parser.add_argument("--v4-engine", default=V4_ENGINE, dest="v4_engine", choices=list(eng.EMBEDDED_ENGINES))
    parser.add_argument("--v5-versions", default=",".join(V5_VERSIONS), dest="v5_versions", help="released versions to install from PyPI")
    parser.add_argument("--v5-records", type=int, default=V5_RECORDS, dest="v5_records")
    parser.add_argument("--versions-dir", default=None, dest="versions_dir",
                        help="directory for the virtualenvs of V5; kept and reused when given, else a temporary directory "
                             "that is removed afterwards")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
