#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Re-embedding audit: model reproducibility and what a comparison at that tolerance flags (experiment E5).

Question. A defender who holds the text of a record can recompute its
embedding and compare it with the stored vector; a modification larger than
the model's own irreproducibility then shows. That statement needs two
measurements: the tolerance ``tau`` the defender has to allow (how far apart
two honest embeddings of one text can be), and what the comparison "relative
distance above tau" flags at that tolerance.

How.

(a) Reproducibility. For each local model served by Ollama the same texts (at
    most ``MAX_TEXTS``) are embedded repeatedly: a repeated call; several
    requests at a time; after the model was unloaded and loaded again;
    ``num_thread`` 1, 2 and 4; through the batch endpoint ``POST /api/embed``
    instead of the single endpoint ``POST /api/embeddings`` (compared after
    L2-normalising both sides; the report states, from the measured norms,
    which endpoint normalises); and against the cached embeddings an earlier
    run of ``scripts/embed_corpora.py`` left on disk. Per condition: the
    fraction of bit-identical vectors, the distribution of the relative
    distance ``||a - b|| / ||b||`` between the runs, and the number of
    distinct outputs seen per text. A model the server does not have is
    skipped with the reason.
(b) Detection. The channels of ``steganography/channels.py`` are run at the
    frozen operating points of ``analysis/eval_config.py`` on the honest
    vectors, exactly as ``scripts/eval_detection.py`` runs them. For every
    measured tolerance (the largest distance seen under a condition) and for
    the grid ``TAU_GRID`` the report gives how many modified vectors the
    comparison flags, how many honest vectors it flags under every condition
    of (a), and the largest payload among the frozen points of each channel
    family that is not flagged. Models that cannot be measured here are
    analysed on the grid only, from vectors on disk.
(c) The non-blind channel. The receiver of the rotation channel recomputes the
    cover from the text, so its bit error rate depends on how exactly the
    cover is reproduced: bit errors when it decodes with the vector of another
    run of (a), and with a cover displaced by each value of the grid.
(d) Hosted API. Behind ``--openai`` the repeated-call measurement is made
    against the hosted embeddings API. Any error of that API (no key, no
    credits, no network) is recorded and the section is skipped.

A tolerance measured here is a statement about this machine, this server
build and these texts; it is not a property of the model weights.

Model calls sit behind the small ``Embedder`` interface, and every embedding
fetched from a server is written to ``--cache``, so the analysis can be
repeated with ``--offline`` and no model call. Output:
``results/reembedding/<label>/<timestamp>/{summary.json,report.md}``.

Examples::

    python scripts/eval_reembedding.py --label local_sample --corpus sample \\
        --grid-embeddings text-embedding-3-large=results/empirical/20260505_144136/embeddings_baseline.npy

    python scripts/eval_reembedding.py --label smoke --corpus sample --models all-minilm:l6-v2 --n-texts 30

    python scripts/eval_reembedding.py --label local_sample --corpus sample --offline   # analysis only, from the cache
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import math
import os
import platform
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import eval_detection as ed  # noqa: E402

from analysis import eval_config as cfg  # noqa: E402
from analysis import evalkit as ek  # noqa: E402
from analysis.detectors.supervised import reembedding_score  # noqa: E402
from steganography import channels as ch  # noqa: E402

log = logging.getLogger("eval_reembedding")

# --- frozen settings of this experiment (all written to summary.json) -------------
LOCAL_MODELS = ("nomic-embed-text", "all-minilm:l6-v2", "mxbai-embed-large:335m", "snowflake-arctic-embed:335m", "embeddinggemma:300m")
# upper limit on the texts embedded per condition
MAX_TEXTS = 200
CONDITIONS = ("repeat", "concurrent", "batch", "reload", "threads", "cached")
REPEATS = 2
NUM_THREADS = (1, 2, 4)
BATCH_SIZE = 16
WORKERS = 4
# tolerances for models that cannot be measured here, and for comparison with the measured ones
TAU_GRID = (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
QUANTILES = (0.5, 0.9, 0.99)
# a set of vectors counts as unit-norm when every norm is within this of 1 (float32 unit vectors are within 1e-7)
UNIT_NORM_TOLERANCE = 1e-6
# shape of the synthetic cover error of part (c): a payload-free perturbation class of steganography/channels.py
MISMATCH_KIND = "gaussian"
# a text the single endpoint rejects as too long is shortened as scripts/embed_corpora.py shortens it
SHORTEN_FACTOR = 0.8
MAX_SHORTENINGS = 12
SEED_TEXTS = 50_000
SEED_MISMATCH = 60_000
OPENAI_MODEL = "text-embedding-3-large"
OPENAI_TEXTS = 20
OPENAI_REPEATS = 3
REFERENCE = "reference"
CACHED = "cached"
FAMILIES = ("arc_givens", "qim", "low_bit")


# --- model calls ------------------------------------------------------------------


class EmbedError(RuntimeError):
    """A model call failed in a way that repeating it does not fix."""


class ContextLengthError(EmbedError):
    """The server rejected a text as longer than the model's context."""


class Embedder(Protocol):
    """What the experiment needs from a model server. Tests implement it without a network."""

    def describe(self) -> dict:
        """Facts about the server for the provenance record (address, version)."""

    def models(self) -> dict[str, dict]:
        """The models the server has, by name, each with whatever identifies its build (digest)."""

    def embed(self, model: str, texts: Sequence[str], *, endpoint: str = "single", num_thread: int | None = None) -> np.ndarray:
        """Embeddings of ``texts`` as float64 rows holding exactly the values the server returned.

        ``endpoint="single"`` sends one request per text, ``endpoint="batch"`` one request with all of them.
        """

    def unload(self, model: str) -> dict:
        """Make the server drop the model from memory; says whether that was confirmed."""


def _as_matrix(rows: object, n: int, via_float32: bool) -> np.ndarray:
    """Validate a JSON list of embeddings and return it as float64.

    The batch endpoint prints float32 values with the fewest digits that
    identify them; read as float64 such a decimal is not the float32 value.
    ``via_float32`` reads the digits as float32 first, which recovers the bits
    the server computed.
    """
    if not isinstance(rows, list) or len(rows) != n or any(not isinstance(row, list) or not row for row in rows):
        raise EmbedError(f"expected {n} non-empty embeddings in the reply")
    try:
        out = np.asarray(rows, dtype=np.float32 if via_float32 else np.float64).astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise EmbedError(f"embeddings in the reply are not numeric rows of one length: {exc}") from exc
    if out.ndim != 2 or not np.all(np.isfinite(out)) or np.any(np.linalg.norm(out, axis=1) == 0.0):
        raise EmbedError("the reply holds a non-finite or zero embedding")
    return out


class OllamaEmbedder:
    """A local Ollama server.

    ``single`` is ``POST /api/embeddings`` (one text per request; the endpoint
    ``scripts/embed_corpora.py`` used for the cached corpora), ``batch`` is
    ``POST /api/embed`` with ``truncate`` off, so a text that does not fit is
    an error and never a silently different input.
    """

    SINGLE_PATH = "/api/embeddings"
    BATCH_PATH = "/api/embed"

    def __init__(self, host: str, timeout: float = 600.0, retries: int = 3, pause: float = 2.0) -> None:
        self.host = (host if host.startswith("http") else f"http://{host}").rstrip("/")
        self.timeout, self.retries, self.pause = timeout, retries, pause
        # the server is local: never route the request through a proxy from the environment
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(self.host + path, data=data, headers={"Content-Type": "application/json"})
        last = "no attempt made"
        for attempt in range(1 + self.retries):
            try:
                with self._opener.open(request, timeout=timeout or self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                if "context length" in detail:
                    raise ContextLengthError(detail) from exc
                if exc.code < 500:
                    raise EmbedError(f"HTTP {exc.code} from {path}: {detail}") from exc
                last = f"HTTP {exc.code} from {path}: {detail}"
            except (OSError, ValueError) as exc:  # transport errors and replies that are not JSON
                last = f"{type(exc).__name__}: {exc}"
            if attempt < self.retries:
                time.sleep(self.pause * (attempt + 1))
        raise EmbedError(f"{path} failed after {1 + self.retries} attempts: {last}")

    def describe(self) -> dict:
        return {"backend": "ollama", "host": self.host, "server_version": self._request("/api/version", timeout=30).get("version"),
                "single_endpoint": f"POST {self.SINGLE_PATH}", "batch_endpoint": f"POST {self.BATCH_PATH} (truncate off)"}

    def models(self) -> dict[str, dict]:
        entries = self._request("/api/tags", timeout=60).get("models", [])
        return {e["name"]: {"digest": e.get("digest"), "details": e.get("details"), "size": e.get("size")} for e in entries}

    def loaded(self) -> dict[str, dict]:
        """Models currently in memory (``GET /api/ps``)."""
        return {e.get("name"): e for e in self._request("/api/ps", timeout=30).get("models", [])}

    def embed(self, model: str, texts: Sequence[str], *, endpoint: str = "single", num_thread: int | None = None) -> np.ndarray:
        options = {"num_thread": int(num_thread)} if num_thread else None
        if endpoint == "single":
            rows = []
            for text in texts:
                payload: dict = {"model": model, "prompt": text}
                if options:
                    payload["options"] = options
                rows.append(self._request(self.SINGLE_PATH, payload).get("embedding"))
            return _as_matrix(rows, len(texts), via_float32=False)
        if endpoint == "batch":
            payload = {"model": model, "input": list(texts), "truncate": False}
            if options:
                payload["options"] = options
            return _as_matrix(self._request(self.BATCH_PATH, payload).get("embeddings"), len(texts), via_float32=True)
        raise ValueError(f"unknown endpoint: {endpoint}")

    def unload(self, model: str, wait: float = 60.0) -> dict:
        """Unload through the API (an empty request with ``keep_alive: 0``) and wait until ``/api/ps`` no longer lists the model."""
        t0 = time.perf_counter()
        self._request(self.SINGLE_PATH, {"model": model, "prompt": "", "keep_alive": 0})
        while True:
            listed = model in self.loaded()
            if not listed or time.perf_counter() - t0 > wait:
                break
            time.sleep(0.5)
        return {"confirmed": not listed, "seconds": round(time.perf_counter() - t0, 2),
                "how": f"POST {self.SINGLE_PATH} with an empty prompt and keep_alive 0, then GET /api/ps until the model is gone"}


class HostedEmbedder:
    """The hosted embeddings API behind ``--openai`` (``POST <base>/embeddings``).

    Values are requested as base64-encoded float32, so no decimal conversion
    stands between the service's numbers and the comparison. Every failure,
    including a missing key, is an ``EmbedError`` and makes the caller skip
    the section.
    """

    def __init__(self, api_key: str | None, base_url: str = "https://api.openai.com/v1", timeout: float = 120.0) -> None:
        self.api_key, self.base_url, self.timeout = api_key, base_url.rstrip("/"), timeout

    def describe(self) -> dict:
        return {"backend": "hosted embeddings API", "base_url": self.base_url, "encoding": "base64 float32"}

    def models(self) -> dict[str, dict]:
        return {}

    def embed(self, model: str, texts: Sequence[str], *, endpoint: str = "batch", num_thread: int | None = None) -> np.ndarray:
        if not self.api_key:
            raise EmbedError("OPENAI_API_KEY is not set")
        payload = {"model": model, "input": list(texts), "encoding_format": "base64"}
        request = urllib.request.Request(f"{self.base_url}/embeddings", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read())
            items = sorted(body["data"], key=lambda item: item["index"])
            rows = [np.frombuffer(base64.b64decode(item["embedding"]), dtype="<f4").astype(np.float64) for item in items]
            out = np.stack(rows)
        except urllib.error.HTTPError as exc:
            raise EmbedError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}") from exc
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise EmbedError(f"{type(exc).__name__}: {exc}") from exc
        if out.shape[0] != len(texts) or not np.all(np.isfinite(out)):
            raise EmbedError("the reply does not hold one finite embedding per text")
        return out

    def unload(self, model: str) -> dict:
        return {"confirmed": False, "how": "not applicable to a hosted service"}


# --- cache of fetched embeddings --------------------------------------------------


class EmbeddingCache:
    """Every run fetched from a server, in one ``.npz`` file, with when and from which build it came.

    Arrays are kept as float32 when that loses nothing (the local models
    compute in float32), otherwise as float64. The file is rewritten after
    every run, through a temporary file, so an interrupted measurement keeps
    what it has.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.meta: dict[str, dict] = {}
        self.arrays: dict[str, np.ndarray] = {}
        self.hits = 0
        self.stored = 0
        if path is not None and path.exists():
            with np.load(path, allow_pickle=False) as data:
                self.meta = json.loads(str(data["meta"]))
                self.arrays = {key: data[entry["array"]].astype(np.float64) for key, entry in self.meta.items()}

    @staticmethod
    def key(model: str, run: str, texts_sha: str) -> str:
        return f"{model}|{run}|{texts_sha}"

    def get(self, key: str) -> tuple[np.ndarray, dict] | None:
        if key not in self.meta:
            return None
        self.hits += 1
        return self.arrays[key], self.meta[key]

    def put(self, key: str, array: np.ndarray, meta: dict) -> None:
        self.arrays[key] = np.asarray(array, dtype=np.float64)
        self.meta[key] = dict(meta)
        self.stored += 1
        self.save()

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {}
        meta: dict[str, dict] = {}
        for index, (key, array) in enumerate(self.arrays.items()):
            narrow = array.astype(np.float32)
            payload[f"a{index}"] = narrow if np.array_equal(narrow.astype(np.float64), array) else array
            meta[key] = {**self.meta[key], "array": f"a{index}"}
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("wb") as handle:
            np.savez(handle, meta=np.array(json.dumps(meta)), **payload)
        os.replace(tmp, self.path)


# --- texts ------------------------------------------------------------------------


def load_chunks(path: Path) -> list[dict]:
    """``chunks_<corpus>.jsonl`` of ``scripts/embed_corpora.py``: one ``{"idx", "doc_id", "text"}`` per line."""
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def select_texts(n_total: int, n_texts: int, seed: int) -> np.ndarray:
    """Row indices of the texts to embed: all of them, or a seeded draw without replacement, in corpus order."""
    if not 2 <= n_texts <= MAX_TEXTS:
        raise ValueError(f"the number of texts must be between 2 and {MAX_TEXTS}, got {n_texts}")
    if n_total < 2:
        raise ValueError("the corpus needs at least two texts")
    if n_texts >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng([seed, SEED_TEXTS]).choice(n_total, size=n_texts, replace=False))


def texts_digest(texts: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8") + b"\x00")
    return digest.hexdigest()[:20]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shown(path: Path | str) -> str:
    """A path as it is written into the outputs: relative to the repository when it lies inside it."""
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def model_safe(model: str) -> str:
    """Model name as ``scripts/embed_corpora.py`` writes it into file names."""
    return model.replace(":", "_").replace("/", "_")


def resolve_model(name: str, available: dict[str, dict] | None) -> str:
    """The name the server lists a model under: a name without a tag means ``:latest``."""
    if available and name in available:
        return name
    return name if ":" in name else f"{name}:latest"


# --- measurement plan -------------------------------------------------------------


@dataclass(frozen=True)
class RunSpec:
    """One pass over the texts."""

    key: str
    label: str
    endpoint: str = "single"
    num_thread: int | None = None
    batch_size: int = 1
    workers: int = 1
    unload_first: bool = False


@dataclass(frozen=True)
class Comparison:
    """Two runs set against each other. ``view="l2"`` scales both sides to unit norm first."""

    key: str
    label: str
    stored: str
    recomputed: str
    view: str = "raw"
    # whether the pair enters parts (b) and (c): it does when the stored side is the reference run
    audit: bool = True


def plan(conditions: Sequence[str], repeats: int, num_threads: Sequence[int], batch_size: int,
         workers: int) -> tuple[list[RunSpec], list[Comparison]]:
    """Runs to fetch, in order, and the comparisons made between them.

    The ``num_thread`` runs come last: a request with another option makes
    the server load the model again, which the other conditions should not
    inherit.
    """
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise ValueError(f"unknown conditions: {unknown} (expected a subset of {CONDITIONS})")
    specs = [RunSpec(REFERENCE, "single endpoint, server defaults, one request at a time")]
    comparisons: list[Comparison] = []
    if "repeat" in conditions:
        for i in range(1, repeats + 1):
            specs.append(RunSpec(f"repeat{i}", f"repeated call ({i})"))
            comparisons.append(Comparison(f"repeat{i}", f"repeated call ({i})", REFERENCE, f"repeat{i}"))
    if "concurrent" in conditions and workers > 1:
        specs.append(RunSpec("concurrent", f"{workers} requests at a time", workers=workers))
        comparisons.append(Comparison("concurrent", f"{workers} requests at a time", REFERENCE, "concurrent"))
    if "batch" in conditions:
        sizes = (1, batch_size) if batch_size > 1 else (1,)
        for size in sizes:
            specs.append(RunSpec(f"batch{size}", f"batch endpoint, {size} per request", endpoint="batch", batch_size=size))
            comparisons.append(Comparison(f"batch{size}", f"batch endpoint, {size} per request, vs single (both L2-normalised)",
                                          REFERENCE, f"batch{size}", view="l2"))
        if len(sizes) == 2:
            comparisons.append(Comparison("batch_size", f"batch endpoint: {batch_size} per request vs 1 per request (as returned)",
                                          "batch1", f"batch{batch_size}", audit=False))
    if "reload" in conditions:
        specs.append(RunSpec("reload", "after unload and reload", unload_first=True))
        comparisons.append(Comparison("reload", "after unload and reload", REFERENCE, "reload"))
    if "threads" in conditions:
        for t in num_threads:
            specs.append(RunSpec(f"threads{t}", f"num_thread={t}", num_thread=int(t)))
            comparisons.append(Comparison(f"threads{t}", f"num_thread={t}", REFERENCE, f"threads{t}"))
    if "cached" in conditions:
        comparisons.append(Comparison(CACHED, "embeddings cached on an earlier day", REFERENCE, CACHED))
    return specs, comparisons


def fetch_reference(embedder: Embedder, model: str, texts: Sequence[str], spec: RunSpec) -> tuple[np.ndarray, list[int]]:
    """The reference run, and the length each text was sent at.

    Through the single endpoint a text the model rejects as too long is cut
    to 80% of its length until it fits, the rule of ``embed_corpora.py``;
    every later run sends the same shortened text.
    """
    if spec.endpoint != "single":
        return fetch_run(embedder, model, texts, spec), [len(t) for t in texts]
    rows, lengths = [], []
    for index, text in enumerate(texts):
        length = len(text)
        for _ in range(MAX_SHORTENINGS + 1):
            try:
                rows.append(embedder.embed(model, [text[:length]], endpoint="single", num_thread=spec.num_thread)[0])
                break
            except ContextLengthError:
                length = max(16, int(length * SHORTEN_FACTOR))
        else:
            raise EmbedError(f"text {index} does not fit the context of {model} after {MAX_SHORTENINGS} shortenings")
        lengths.append(length)
        if (index + 1) % 50 == 0:
            log.info("  %s %s: %d/%d", model, spec.key, index + 1, len(texts))
    return np.stack(rows), lengths


def fetch_run(embedder: Embedder, model: str, texts: Sequence[str], spec: RunSpec) -> np.ndarray:
    """One pass over ``texts`` as ``spec`` says."""
    if spec.endpoint == "batch":
        size = max(1, spec.batch_size)
        blocks = [embedder.embed(model, texts[s : s + size], endpoint="batch", num_thread=spec.num_thread)
                  for s in range(0, len(texts), size)]
        return np.vstack(blocks)

    def one(text: str) -> np.ndarray:
        return embedder.embed(model, [text], endpoint="single", num_thread=spec.num_thread)[0]

    if spec.workers > 1:
        with ThreadPoolExecutor(max_workers=spec.workers) as pool:
            return np.stack(list(pool.map(one, texts)))
    rows = []
    for index, text in enumerate(texts):
        rows.append(one(text))
        if (index + 1) % 50 == 0:
            log.info("  %s %s: %d/%d", model, spec.key, index + 1, len(texts))
    return np.stack(rows)


def collect_runs(model: str, digest: str | None, embedder: Embedder | None, why_no_calls: str | None, texts: Sequence[str],
                 texts_sha: str, specs: Sequence[RunSpec], cache: EmbeddingCache, refresh: bool = False,
                 server_version: str | None = None) -> tuple[dict[str, np.ndarray], dict[str, dict], dict[str, str]]:
    """Fetch every run of the plan, from the cache where it has it. Returns the runs, their records, and what was skipped and why."""
    runs: dict[str, np.ndarray] = {}
    info: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    lengths: list[int] | None = None
    for spec in specs:
        if spec.key != REFERENCE and REFERENCE not in runs:
            skipped[spec.key] = "there is no reference run to compare it with"
            continue
        key = cache.key(model, spec.key, texts_sha)
        hit = None if refresh else cache.get(key)
        if hit is not None and hit[1].get("run") != asdict(spec):
            # same key, other settings (another number of requests at a time, say): not the run the plan asks for
            log.warning("%s %s: the cached run was made with other settings; not used", model, spec.key)
            hit = None
        if hit is not None and why_no_calls is None and digest and hit[1].get("digest") not in (None, digest):
            log.warning("%s %s: the cached run is of another model build (%s); fetching again", model, spec.key, hit[1].get("digest"))
            hit = None
        if hit is not None:
            array, meta = hit
            meta = {**meta, "from_cache": True}
        elif why_no_calls is not None or embedder is None:
            skipped[spec.key] = why_no_calls or "no model server"
            continue
        else:
            t0 = time.perf_counter()
            try:
                unload = embedder.unload(model) if spec.unload_first else None
                if spec.key == REFERENCE:
                    array, lengths = fetch_reference(embedder, model, texts, spec)
                else:
                    array = fetch_run(embedder, model, [t[:n] for t, n in zip(texts, lengths, strict=True)], spec)
            except EmbedError as exc:
                skipped[spec.key] = f"model call failed: {exc}"
                log.warning("%s %s: %s", model, spec.key, skipped[spec.key])
                continue
            meta = {"model": model, "digest": digest, "run": asdict(spec), "n_texts": len(texts), "texts_sha": texts_sha,
                    "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.perf_counter() - t0, 2),
                    "server_version": server_version}
            if unload is not None:
                meta["unload"] = unload
            if spec.key == REFERENCE:
                meta["lengths"] = lengths
            cache.put(key, array, meta)
            meta = {**meta, "from_cache": False}
            log.info("%s %s: %d texts in %.1f s", model, spec.key, len(texts), meta["seconds"])
        if array.shape[0] != len(texts) or (REFERENCE in runs and array.shape[1] != runs[REFERENCE].shape[1]):
            skipped[spec.key] = f"the run has shape {array.shape}, which does not match the texts or the reference run"
            continue
        if spec.key == REFERENCE:
            lengths = list(meta.get("lengths") or [len(t) for t in texts])
        runs[spec.key] = array
        info[spec.key] = meta
    return runs, info, skipped


# --- statistics (pure numpy) --------------------------------------------------------


def prepare(x: np.ndarray, normalize: str, store_precision: str | None) -> np.ndarray:
    """What the pipeline stores for a model output: the output itself, or its L2-normalised (and rounded) version."""
    x = np.asarray(x, dtype=np.float64)
    if normalize == "l2":
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        if store_precision:
            x = ch.to_precision(x, store_precision)
    return x


def view_pair(stored: np.ndarray, recomputed: np.ndarray, view: str) -> tuple[np.ndarray, np.ndarray]:
    stored = np.asarray(stored, dtype=np.float64)
    recomputed = np.asarray(recomputed, dtype=np.float64)
    if view == "l2":
        return stored / np.linalg.norm(stored, axis=1, keepdims=True), recomputed / np.linalg.norm(recomputed, axis=1, keepdims=True)
    if view != "raw":
        raise ValueError(f"unknown view: {view}")
    return stored, recomputed


def relative_distance(stored: np.ndarray, recomputed: np.ndarray, view: str = "raw") -> np.ndarray:
    """The audit's statistic per vector: ``||stored - recomputed|| / ||recomputed||``, in the given view."""
    return reembedding_score(*view_pair(stored, recomputed, view))


def bit_identical(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per row: the two float64 rows have the same bytes (``0.0`` and ``-0.0`` differ)."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    return np.all(a.view(np.uint64) == b.view(np.uint64), axis=1)


def pair_statistics(stored: np.ndarray, recomputed: np.ndarray, view: str = "raw") -> dict:
    """Bit-identical fraction and the distribution of the relative distance between two runs of the same texts."""
    a, b = view_pair(stored, recomputed, view)
    same = bit_identical(a, b)
    dist = reembedding_score(a, b)
    n, k = int(dist.size), int(same.sum())
    lo, hi = ek.clopper_pearson(k, n)
    differing = np.mean(a != b, axis=1)
    return {
        "n": n, "identical": k, "identical_fraction": k / n, "identical_interval": [lo, hi],
        "distance": {"max": float(dist.max()), "mean": float(dist.mean()),
                     "quantiles": {f"{q:g}": float(np.quantile(dist, q)) for q in QUANTILES}},
        # the tolerance under which none of these n honest pairs is flagged
        "tau": float(dist.max()),
        "differing_coordinates": float(differing[~same].mean()) if k < n else 0.0,
    }


def distinct_outputs(runs: Sequence[np.ndarray]) -> np.ndarray:
    """Per text, the number of different byte patterns among the given runs."""
    arrays = [np.ascontiguousarray(r, dtype=np.float64) for r in runs]
    return np.array([len({a[i].tobytes() for a in arrays}) for i in range(arrays[0].shape[0])], dtype=np.int64)


def distinct_summary(group: str, keys: Sequence[str], runs: dict[str, np.ndarray]) -> dict | None:
    present = [k for k in keys if k in runs]
    if len(present) < 2:
        return None
    counts = distinct_outputs([runs[k] for k in present])
    values, freq = np.unique(counts, return_counts=True)
    return {"group": group, "runs": present, "n": int(counts.size),
            "histogram": {str(int(v)): int(f) for v, f in zip(values, freq, strict=True)},
            "max": int(counts.max()), "mean": float(counts.mean()),
            # a sender who can pick among m genuine outputs of one text selects log2(m) bits without editing anything
            "selection_bits_max": float(math.log2(counts.max())), "selection_bits_mean": float(np.mean(np.log2(counts)))}


def norm_facts(x: np.ndarray) -> dict:
    norms = np.linalg.norm(np.asarray(x, dtype=np.float64), axis=1)
    return {"mean": float(norms.mean()), "sd": float(norms.std()), "min": float(norms.min()), "max": float(norms.max()),
            "unit_norm": bool(np.max(np.abs(norms - 1.0)) < UNIT_NORM_TOLERANCE)}


# --- channels at the frozen operating points ----------------------------------------


def encode_points(covers: np.ndarray, record_ids: Sequence[int], seed: int) -> list[dict]:
    """Every frozen operating point of ``eval_detection.channel_points`` applied to ``covers``.

    As in the detection driver: a distinct random payload per vector, the
    result rounded to the point's storage type and decoded again, and the
    near-constant coordinates the ``skip`` encoders avoid estimated from the
    covers. The ``protect`` encoders need more covers than dimensions and are
    not run here.
    """
    covers = np.asarray(covers, dtype=np.float64)
    n, dim = covers.shape
    precision = ch.native_precision(covers)
    skip = ch.low_variance_coordinates(covers, cfg.SKIP_COORDS)
    points = []
    for index, (name, info, channel, store) in enumerate(ed.channel_points(dim, precision, skip, None)):
        rng = np.random.default_rng([seed, cfg.SEED_ADDED, index])
        bits = channel.capacity_bits(dim)
        payload = ch.random_payload(rng, n, bits)
        stego = ch.to_precision(ch.encode_batch(channel, covers, payload, cfg.KEY, record_ids=record_ids), store)
        decoded = ch.decode_batch(channel, stego, cfg.KEY, record_ids=record_ids, covers=None if channel.blind else covers)
        displacement = ch.relative_displacement(covers, stego)
        points.append({
            "name": name, "family": info["family"], "encoder": info.get("encoder"), "blind": bool(channel.blind), "storage": store,
            "payload_bits": int(bits), "payload_bytes": int(bits // 8),
            "bit_errors": int(np.sum(payload != decoded)), "bits_tested": int(payload.size),
            "displacement": {"mean": float(displacement.mean()), "min": float(displacement.min()), "max": float(displacement.max())},
            "channel": channel, "stego": stego, "payload": payload,
        })
    return points


def flagged(distances: np.ndarray, tau: float) -> int:
    """Number of vectors the comparison "relative distance above tau" flags."""
    return int(np.sum(np.asarray(distances) > tau))


def largest_unflagged(points: Sequence[dict], counts: dict[str, int]) -> dict:
    """Per channel family: the frozen point with the largest payload of which no vector is flagged, if there is one."""
    out = {}
    for family in FAMILIES:
        members = [p for p in points if p["family"] == family]
        passing = [p for p in members if counts[p["name"]] == 0]
        best = max(passing, key=lambda p: (p["payload_bytes"], -p["displacement"]["max"]), default=None)
        out[family] = {
            "n_points": len(members), "n_unflagged": len(passing),
            "point": None if best is None else best["name"],
            "payload_bytes": None if best is None else best["payload_bytes"],
            "displacement_max": None if best is None else best["displacement"]["max"],
            "smallest_displacement_max": min((p["displacement"]["max"] for p in members), default=None),
        }
    return out


def audit(covers: np.ndarray, points: Sequence[dict], pairs: Sequence[dict], grid: Sequence[float]) -> dict:
    """Part (b): what the comparison flags, for every measured tolerance and for the grid.

    ``pairs`` are the conditions of (a) whose stored side is ``covers``; each
    holds the recomputed vectors, the view, and the honest distances. A
    measured tolerance is the largest honest distance of its condition, and
    modified vectors are then compared with the vectors recomputed under that
    same condition. On the grid the recomputation is taken as exact (the
    recomputed vector is the cover).
    """
    n = int(covers.shape[0])
    tolerances = [{"key": p["key"], "label": p["label"], "tau": p["tau"], "source": "measured"} for p in pairs]
    tolerances += [{"key": f"grid:{g:g}", "label": f"{g:g}", "tau": float(g), "source": "grid"} for g in grid]
    false_flags = {t["key"]: {p["key"]: flagged(p["distances"], t["tau"]) for p in pairs} for t in tolerances}
    detection: dict[str, dict[str, int]] = {t["key"]: {} for t in tolerances}
    for point in points:
        exact = relative_distance(point["stego"], covers)
        for g in grid:
            detection[f"grid:{g:g}"][point["name"]] = flagged(exact, g)
        for p in pairs:
            detection[p["key"]][point["name"]] = flagged(relative_distance(point["stego"], p["recomputed"], p["view"]), p["tau"])
    largest = {t["key"]: largest_unflagged(points, detection[t["key"]]) for t in tolerances}
    return {"n": n, "tolerances": tolerances, "false_flags": false_flags, "detection": detection, "largest_payload": largest}


def nonblind(covers: np.ndarray, points: Sequence[dict], record_ids: Sequence[int], pairs: Sequence[dict], grid: Sequence[float],
             seed: int) -> dict:
    """Part (c): bit errors of the non-blind channel when the receiver's cover is not the sender's.

    Measured sources: the receiver holds the vector another run of (a)
    returned for the text. Grid sources: the sender's cover moved by a
    relative distance ``tau`` with the payload-free perturbation class
    ``MISMATCH_KIND`` (exactly ``tau`` for every vector, not rounded).
    """
    covers = np.asarray(covers, dtype=np.float64)
    sources = [{"key": p["key"], "label": p["label"], "kind": "measured", "error_median": float(np.median(p["distances"])),
                "error_max": p["tau"], "cover": p["recomputed"]} for p in pairs]
    for index, g in enumerate(grid):
        cover = covers if g == 0 else ch.perturb(covers, MISMATCH_KIND, g, np.random.default_rng([seed, SEED_MISMATCH, index]))
        sources.append({"key": f"grid:{g:g}", "label": f"{g:g}", "kind": "grid", "error_median": float(g), "error_max": float(g),
                        "cover": cover})
    arc = [p for p in points if not p["blind"]]
    cells: dict[str, dict[str, dict]] = {}
    for point in arc:
        cells[point["name"]] = {}
        for source in sources:
            decoded = ch.decode_batch(point["channel"], point["stego"], cfg.KEY, record_ids=record_ids, covers=source["cover"])
            wrong = np.asarray(point["payload"], dtype=np.uint8) != np.asarray(decoded, dtype=np.uint8)
            cells[point["name"]][source["key"]] = {"bit_errors": int(wrong.sum()), "bits": int(wrong.size),
                                                   "vectors_without_error": int(np.sum(~wrong.any(axis=1))), "n": int(wrong.shape[0])}
    best = {}
    for source in sources:
        clean = [p for p in arc if cells[p["name"]][source["key"]]["bit_errors"] == 0]
        top = max(clean, key=lambda p: (p["payload_bytes"], -p["displacement"]["mean"]), default=None)
        best[source["key"]] = None if top is None else {"point": top["name"], "payload_bytes": top["payload_bytes"],
                                                        "displacement_mean": top["displacement"]["mean"],
                                                        "bits": cells[top["name"]][source["key"]]["bits"]}
    return {"sources": [{k: v for k, v in s.items() if k != "cover"} for s in sources], "cells": cells, "error_free": best,
            "points": {p["name"]: {"eps": p["channel"].eps, "bits_per_pair": p["channel"].bits_per_pair,
                                   "cell_half_width": p["channel"].eps / (1 << p["channel"].bits_per_pair)} for p in arc}}


def analyse(runs: dict[str, np.ndarray], comparisons: Sequence[Comparison], record_ids: Sequence[int], seed: int, normalize: str,
            store_precision: str | None, grid: Sequence[float] = TAU_GRID, hosted: bool = False) -> dict:
    """Parts (a) to (c) for one model from its runs.

    With a reference run everything is computed. Without one but with
    vectors from disk under ``CACHED`` the model was not measured here: the
    channels are then run on those vectors and judged on the grid only.
    ``hosted`` only changes how the runs are named in the report.
    """
    stored = {key: prepare(x, normalize, store_precision) for key, x in runs.items()}
    measured = REFERENCE in stored
    covers = stored[REFERENCE] if measured else stored[CACHED]
    result: dict = {"measured": measured, "n_texts": int(covers.shape[0]), "dim": int(covers.shape[1]),
                    "native_precision": ch.native_precision(covers), "covers": "reference run" if measured else "vectors on disk",
                    "reproducibility": [], "distinct_outputs": [], "endpoint_norms": {}}
    pairs: list[dict] = []
    if measured:
        for c in comparisons:
            if c.stored not in stored or c.recomputed not in stored:
                continue
            # a pipeline that already normalises needs no second normalisation for the comparison
            view = "raw" if normalize == "l2" else c.view
            a, b = stored[c.stored], stored[c.recomputed]
            stats = pair_statistics(a, b, view)
            row = {"key": c.key, "label": c.label, "stored": c.stored, "recomputed": c.recomputed, "view": view, "audit": c.audit, **stats}
            if c.view == "l2" and normalize != "l2":
                # can the batch endpoint's float32 unit vector be reproduced from the single endpoint's output at all?
                rounded = ch.to_precision(a / np.linalg.norm(a, axis=1, keepdims=True), "f32")
                row["identical_after_float32_normalisation"] = int(bit_identical(rounded, b).sum())
            result["reproducibility"].append(row)
            if c.audit and c.stored == REFERENCE:
                pairs.append({"key": c.key, "label": c.label, "view": view, "recomputed": b, "tau": stats["tau"],
                              "distances": relative_distance(a, b, view)})
        batch_keys = [k for k in runs if k.startswith("batch")]
        first = "hosted API and vectors on disk, as returned" if hosted else "single endpoint and vectors on disk, as returned"
        for group, keys in ((first, [k for k in runs if k not in batch_keys]), ("batch endpoint, as returned", batch_keys)):
            summary = distinct_summary(group, keys, runs)
            if summary:
                result["distinct_outputs"].append(summary)
        endpoints = [("hosted", "hosted API", REFERENCE)] if hosted else [
            ("single", "`/api/embeddings`", REFERENCE), ("batch", "`/api/embed`", batch_keys[0] if batch_keys else None)]
        for kind, label, key in endpoints:
            if key in runs:
                result["endpoint_norms"][kind] = {"label": label, **norm_facts(runs[key])}
    points = encode_points(covers, record_ids, seed)
    result["points"] = [{k: v for k, v in p.items() if k not in ("channel", "stego", "payload")} for p in points]
    result["audit"] = audit(covers, points, pairs, grid)
    result["nonblind"] = nonblind(covers, points, record_ids, pairs, grid, seed)
    return result


# --- report -------------------------------------------------------------------------


def _g(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return "0" if value == 0 else f"{value:.{digits}g}"


def _ber(errors: int, bits: int) -> str:
    if errors == 0:
        return f"0 / {bits} (BER < {ek.zero_event_bound(bits):.1e})"
    return f"{errors} / {bits} (BER {errors / bits:.1e})"


def _grouped(items: Sequence[dict], signature) -> list[list[dict]]:
    """Items with equal signatures, in order of first appearance, so that identical rows or columns are printed once."""
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(json.dumps(signature(item), sort_keys=True), []).append(item)
    return list(groups.values())


def _keys(members: Sequence[dict]) -> str:
    return ", ".join(f"`{m['key']}`" for m in members)


def _report_header(md: list[str], name: str, model: dict) -> None:
    md.append(f"\n## Model `{name}`\n")
    if model.get("digest"):
        md.append(f"- Build: digest `{model['digest'][:12]}`, {json.dumps(model.get('details') or {}, sort_keys=True)}")
    md.append(f"- {model['n_texts']} texts, dimension {model['dim']}, native precision of the stored vectors {model['native_precision']}; "
              f"the channels are applied to the {model['covers']}.")
    if model.get("shortened"):
        md.append(f"- {model['shortened']} text(s) were shortened to fit the model's context (rule of `embed_corpora.py`); every run "
                  "sent the same shortened text.")
    runs = model.get("runs", {})
    if runs:
        fetched = [r for r in runs.values() if not r.get("from_cache")]
        versions = sorted({str(r.get("server_version")) for r in runs.values()})
        md.append(f"- Runs: {len(fetched)} fetched in this invocation ({sum(r['seconds'] for r in fetched):.0f} s of model calls), "
                  f"{len(runs) - len(fetched)} read from the cache; fetched between {min(r['fetched_at'] for r in runs.values())} and "
                  f"{max(r['fetched_at'] for r in runs.values())}, server version(s) {', '.join(versions)}.")
    unload = runs.get("reload", {}).get("unload")
    if unload:
        md.append(f"- Unload before the `reload` run: {unload['how']}; confirmed: {'yes' if unload['confirmed'] else 'NO'}.")
    cached = model.get("cached_embeddings")
    if cached and cached.get("used"):
        md.append(f"- Vectors on disk: `{cached['path']}`, written {cached['mtime']}"
                  + (f" ({cached['manifest_note']})" if cached.get("manifest_note") else "") + ".")
    for key, reason in model.get("skipped_conditions", {}).items():
        md.append(f"- Not run: `{key}`: {reason}.")
    if not model["measured"]:
        md.append("- **Not measured here** (" + model.get("not_measured_reason", "no reference run") + "): no tolerance is known for "
                  "this model, so parts (b) and (c) are given on the grid only.")


def _report_reproducibility(md: list[str], model: dict) -> None:
    md.append("\n### (a) Reproducibility\n")
    md.append("Each row sets two embeddings of the same texts against each other. Relative distance: `||a - b|| / ||b||` per "
              "text. The largest distance of a row is the tolerance under which none of its honest pairs is flagged. "
              "\"Coordinates differing\": mean share of coordinates that differ, over the vectors that are not identical.\n")
    md += ["| key | condition | texts | bit-identical | median | 90% | 99% | max (tau) | coordinates differing |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in model["reproducibility"]:
        q = row["distance"]["quantiles"]
        lo, hi = row["identical_interval"]
        md.append(f"| `{row['key']}` | {row['label']} | {row['n']} | {row['identical']}/{row['n']} ({row['identical_fraction']:.3f}; "
                  f"95% CI {lo:.3f}–{hi:.3f}) | {_g(q['0.5'], 3)} | {_g(q['0.9'], 3)} | {_g(q['0.99'], 3)} | "
                  f"{_g(row['distance']['max'], 3)} | "
                  f"{row['differing_coordinates']:.3f} |")
    norms = model["endpoint_norms"]
    if norms:
        md.append("\nNorm of what each endpoint returns:\n")
        md += ["| endpoint | norm mean | sd | min | max | unit norm for every text |", "|---|---:|---:|---:|---:|:---:|"]
        for f in norms.values():
            md.append(f"| {f['label']} | {f['mean']:.9g} | {f['sd']:.2e} | {f['min']:.9g} | {f['max']:.9g} | "
                      f"{'yes' if f['unit_norm'] else 'no'} |")
        if "single" in norms and "batch" in norms:
            if norms["batch"]["unit_norm"] and not norms["single"]["unit_norm"]:
                md.append("\n`/api/embed` returns unit vectors and `/api/embeddings` does not: the batch endpoint normalises, "
                          "the single endpoint returns the model's output as it is.")
            elif norms["batch"]["unit_norm"] and norms["single"]["unit_norm"]:
                md.append("\nBoth endpoints return unit vectors for this model, so this model's output does not show which "
                          "endpoint normalises (a model whose raw output is not unit-norm does).")
            else:
                md.append("\nThe batch endpoint did not return unit vectors for every text.")
        rounded = [f"`{row['key']}` {row['identical_after_float32_normalisation']}/{row['n']}" for row in model["reproducibility"]
                   if "identical_after_float32_normalisation" in row]
        if rounded:
            md.append("\nBit-identity is not expected in the rows compared after normalisation: the server normalises in float32, "
                      "the comparison in float64. Texts for which the batch endpoint's vector equals the single endpoint's vector "
                      "normalised in float64 and then rounded to float32: " + ", ".join(rounded) + ".")
    if model["distinct_outputs"]:
        md.append("\nDistinct outputs per text (different byte patterns among the runs of a group):\n")
        md += ["| group | runs | texts by number of distinct outputs | max | bits selectable, mean / max |", "|---|---|---|---:|---:|"]
        for d in model["distinct_outputs"]:
            hist = ", ".join(f"{count} texts with {m}" for m, count in d["histogram"].items())
            md.append(f"| {d['group']} | {len(d['runs'])}: {', '.join(d['runs'])} | {hist} | {d['max']} | "
                      f"{d['selection_bits_mean']:.2f} / {d['selection_bits_max']:.2f} |")
        md.append("\n\"Bits selectable\": a sender who can call the model under these conditions and store whichever genuine "
                  "output it likes selects log2(distinct outputs) bits per record without editing a vector; an audit that "
                  "accepts every one of these outputs cannot flag that choice.")


def _report_audit(md: list[str], model: dict) -> None:
    aud = model["audit"]
    n = aud["n"]
    points = model["points"]
    names = [p["name"] for p in points]
    measured = [t for t in aud["tolerances"] if t["source"] == "measured"]
    grid = [t for t in aud["tolerances"] if t["source"] == "grid"]
    md.append("\n### (b) What the comparison flags\n")
    md.append(f"Frozen operating points (`analysis/eval_config.py`), distinct random payload per vector, {n} vectors, stored at the "
              "type named in the row. Bit errors are those of the sender's own round trip through that storage type. The "
              "`protect` encoders need more covers than dimensions and are not run.\n")
    md += ["| channel point | blind | payload B/vector | displacement mean | max | bit errors / bits |", "|---|:---:|---:|---:|---:|---|"]
    for p in points:
        md.append(f"| {p['name']} | {'yes' if p['blind'] else 'no'} | {p['payload_bytes']} | {_g(p['displacement']['mean'])} | "
                  f"{_g(p['displacement']['max'])} | {_ber(p['bit_errors'], p['bits_tested'])} |")
    if measured:
        md.append(f"\n**Honest vectors flagged** (of {n}), by tolerance (rows) and by the condition under which the defender "
                  "recomputes (columns, by key of table (a); conditions with the same counts share a column). A measured "
                  "tolerance is the largest honest distance of its own condition, so that cell is 0 by construction; with 0 of "
                  f"{n} flagged the 95% upper bound on the false-flag rate is {ek.zero_event_bound(n):.3f}, which says nothing "
                  "about a store of millions of records.\n")
        columns = _grouped(measured, lambda c: [aud["false_flags"][t["key"]][c["key"]] for t in aud["tolerances"]])
        md += ["| tolerance | " + " | ".join(_keys(group) for group in columns) + " |", "|---|" + "---:|" * len(columns)]
        for group in _grouped(sorted(aud["tolerances"], key=lambda t: t["tau"]), lambda t: t["tau"]):
            origin = [f"`{t['key']}`" for t in group if t["source"] == "measured"]
            origin += ["grid"] if any(t["source"] == "grid" for t in group) else []
            flags = aud["false_flags"][group[0]["key"]]
            md.append(f"| tau = {_g(group[0]['tau'], 3)} ({', '.join(origin)}) | "
                      + " | ".join(f"{flags[c[0]['key']]}/{n}" for c in columns) + " |")
        md.append(f"\n**Modified vectors flagged at each measured tolerance** (of {n}): the defender recomputes under the column's "
                  "condition and flags a relative distance above that condition's tolerance. Conditions with the same tolerance "
                  "and the same counts share a column.\n")
        columns = _grouped(measured, lambda t: [t["tau"], [aud["detection"][t["key"]][name] for name in names]])
        md += ["| channel point | " + " | ".join(f"{_keys(g)} (tau = {_g(g[0]['tau'], 3)})" for g in columns) + " |",
               "|---|" + "---:|" * len(columns)]
        for name in names:
            md.append(f"| {name} | " + " | ".join(f"{aud['detection'][g[0]['key']][name]}/{n}" for g in columns) + " |")
    md.append(f"\n**Modified vectors flagged on the tolerance grid** (of {n}), with the recomputed vector taken as exactly the "
              "cover:\n")
    md += ["| channel point | " + " | ".join(f"tau = {t['label']}" for t in grid) + " |", "|---|" + "---:|" * len(grid)]
    for name in names:
        md.append(f"| {name} | " + " | ".join(f"{aud['detection'][t['key']][name]}/{n}" for t in grid) + " |")
    md.append("\n**Largest payload not flagged**: per channel family, the frozen point with the largest payload of which the "
              f"comparison flags 0 of {n} vectors. Only the frozen points are considered; no channel was adjusted to a tolerance. "
              "\"none\" gives the smallest maximal displacement among the family's points.\n")
    md += ["| tolerance | " + " | ".join(FAMILIES) + " |", "|---|" + "---|" * len(FAMILIES)]

    def payload_row(head: str, key: str) -> str:
        cells = []
        for family in FAMILIES:
            item = aud["largest_payload"][key][family]
            if item["point"] is None:
                cells.append(f"none of {item['n_points']} (smallest max displacement {_g(item['smallest_displacement_max'])})")
            else:
                cells.append(f"{item['payload_bytes']} B/vector: {item['point']} (max displacement {_g(item['displacement_max'])}, "
                             f"0/{n} flagged)")
        return f"| {head} | " + " | ".join(cells) + " |"

    for group in _grouped(measured, lambda t: [t["tau"], aud["largest_payload"][t["key"]]]):
        md.append(payload_row(f"tau = {_g(group[0]['tau'], 3)}, recomputed under {_keys(group)}", group[0]["key"]))
    for t in grid:
        md.append(payload_row(f"tau = {t['label']} (grid, exact recomputation)", t["key"]))


def _report_nonblind(md: list[str], model: dict) -> None:
    nb = model["nonblind"]
    if not nb["cells"]:
        return
    arc = list(nb["cells"])
    payloads = {p["name"]: p["payload_bytes"] for p in model["points"]}
    md.append("\n### (c) The non-blind channel when the receiver recomputes the cover\n")
    md.append("The rotation channel's receiver needs the cover and gets it by embedding the text again. Cells: bit errors / bits "
              "(bit error rate; with no error its 95% upper bound, bits taken as independent), then the vectors decoded without "
              "any error. The cell half-width `eps / 2^b` is the angle by which a pair may be off before a symbol is misread.\n")

    def cell(name: str, key: str) -> str:
        c = nb["cells"][name][key]
        return f"{_ber(c['bit_errors'], c['bits'])}; {c['vectors_without_error']}/{c['n']} vectors"

    for kind in ("measured", "grid"):
        sources = [s for s in nb["sources"] if s["kind"] == kind]
        if not sources:
            continue
        if kind == "measured":
            md.append("**Receiver's cover = the vector another run returned.** Columns: conditions by key of table (a), with the "
                      "cover error (median / max relative distance to the sender's cover); conditions with the same error and "
                      "the same cells share a column.\n")
            groups = _grouped(sources, lambda s: [s["error_median"], s["error_max"], [nb["cells"][name][s["key"]] for name in arc]])
            heads = [f"{_keys(g)} ({_g(g[0]['error_median'], 3)} / {_g(g[0]['error_max'], 3)})" for g in groups]
        else:
            md.append(f"**Receiver's cover = the sender's cover displaced by tau** ({MISMATCH_KIND} perturbation of "
                      "`steganography/channels.py`, the same relative distance for every vector, not rounded).\n")
            groups = [[s] for s in sources]
            heads = [f"tau = {s['label']}" for s in sources]
        md += ["| arc point | payload B/vector | cell half-width (rad) | " + " | ".join(heads) + " |",
               "|---|---:|---:|" + "---|" * len(groups)]
        for name in arc:
            md.append(f"| {name} | {payloads[name]} | {_g(nb['points'][name]['cell_half_width'])} | "
                      + " | ".join(cell(name, g[0]["key"]) for g in groups) + " |")
        md += ["", "| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, "
               "the one with the smaller displacement) |", "|---|---|"]
        for head, group in zip(heads, groups, strict=True):
            best = nb["error_free"][group[0]["key"]]
            md.append(f"| {head} | " + ("none of the frozen arc points" if best is None else (
                f"{best['payload_bytes']} B/vector: {best['point']} (mean displacement {_g(best['displacement_mean'])}; 0 errors in "
                f"{best['bits']} bits)")) + " |")
        md.append("")


def _report_model(md: list[str], name: str, model: dict) -> None:
    _report_header(md, name, model)
    if model["reproducibility"]:
        _report_reproducibility(md, model)
    _report_audit(md, model)
    _report_nonblind(md, model)


def write_report(out_dir: Path, summary: dict) -> None:
    corpus = summary["corpus"]
    server = summary["server"]
    md = [f"# Re-embedding audit: `{summary['label']}`\n"]
    md.append("Question: if the defender recomputes the embedding of the stored text and compares it with the stored vector, what "
              "does that flag, and how much room does the model's own irreproducibility leave?\n")
    if server.get("error"):
        md.append(f"- Model server: **not reachable** ({server['error']}); only cached runs and vectors on disk were used.")
    elif server:
        md.append(f"- Model server: {server.get('backend')} {server.get('server_version')} at `{server.get('host')}`; single endpoint "
                  f"{server.get('single_endpoint')}, batch endpoint {server.get('batch_endpoint')}.")
    else:
        md.append("- Model server: none (`--offline`); only cached runs and vectors on disk were used.")
    machine = summary["machine"]
    md.append(f"- Machine of the analysis: {machine['cpu']} ({machine['cpus']} CPUs), {machine['platform']}. **Every tolerance below "
              "is a statement about this machine, this server build and these texts.** Another CPU, thread count, build or "
              "accelerator can give other numbers.")
    md.append(f"- Texts: {corpus['n_texts']} of the {corpus['n_chunks']} chunks of `{corpus['chunks']}` ({corpus['selection']}); at "
              f"most {MAX_TEXTS} per condition.")
    md.append(f"- Stored vectors: {'the model output as returned' if summary['normalize'] == 'none' else 'L2-normalised model output'}"
              + (f", rounded to {summary['store_precision']}" if summary["store_precision"] else "")
              + f". Conditions requested: {', '.join(summary['conditions'])}.")
    md.append(f"- Fetched embeddings are cached in `{summary['cache']['path']}` ({summary['cache']['stored']} runs written, "
              f"{summary['cache']['hits']} read in this invocation).")
    md.append(f"- Channel operating points: protocol v{summary['protocol_version']}, configuration commit `{summary['git']['commit']}`"
              + (" (working tree had uncommitted changes)" if summary["git"]["dirty"] else "") + f"; seed {summary['seed']}.")
    for name, reason in summary["skipped_models"].items():
        md.append(f"- Model `{name}` skipped: {reason}.")

    measured = {name: m for name, m in summary["models"].items() if m["measured"]}
    if measured:
        md.append("\n## Overview: measured tolerance per model and condition\n")
        md.append("Bit-identical vectors / texts, then the largest relative distance (the tolerance tau a defender needs for no "
                  "false flag on these texts under that condition).\n")
        keys: list[str] = []
        labels: dict[str, str] = {}
        for m in measured.values():
            for row in m["reproducibility"]:
                if row["key"] not in labels:
                    keys.append(row["key"])
                    labels[row["key"]] = row["label"]
        md += ["| condition | " + " | ".join(f"`{name}`" for name in measured) + " |", "|---|" + "---|" * len(measured)]
        for key in keys:
            cells = []
            for m in measured.values():
                row = next((r for r in m["reproducibility"] if r["key"] == key), None)
                cells.append("not run" if row is None else f"{row['identical']}/{row['n']}; max {_g(row['distance']['max'], 3)}")
            md.append(f"| `{key}`: {labels[key]} | " + " | ".join(cells) + " |")
    for name, model in summary["models"].items():
        _report_model(md, name, model)

    hosted = summary["hosted"]
    md.append("\n## (d) Hosted API\n")
    if hosted["status"] == "not requested":
        md.append("Not requested (`--openai`). No statement is made here about the reproducibility of a hosted model.")
    elif hosted["status"] == "skipped":
        md.append(f"Requested for `{hosted['model']}` and **skipped**: {hosted['reason']}. No statement is made here about the "
                  "reproducibility of this model.")
    else:
        md.append(f"Measured for `{hosted['model']}`: see the model's section above ({hosted['n_texts']} texts, "
                  f"{hosted['repeats']} calls).")
    md.append(f"\nRun time: {summary['seconds']:.0f} s wall clock, of which {summary['model_call_seconds']:.0f} s in model calls.")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# --- driver -------------------------------------------------------------------------


def _run_records(info: dict[str, dict]) -> dict[str, dict]:
    return {key: {k: v for k, v in meta.items() if k not in ("lengths", "array")} for key, meta in info.items()}


def machine_facts() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "cpus": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__}


def cached_embeddings(corpus_dir: Path, corpus: str, model: str, n_chunks: int) -> tuple[np.ndarray | None, dict]:
    """The embeddings ``embed_corpora.py`` left on disk for this corpus and model, with where they come from."""
    path = Path(corpus_dir) / f"emb_{corpus}_{model_safe(model)}.npy"
    record: dict = {"path": shown(path), "used": False}
    if not path.exists():
        record["reason"] = "no such file"
        return None, record
    array = np.load(path)
    if array.ndim != 2 or array.shape[0] != n_chunks:
        record["reason"] = f"the file has shape {array.shape}, the corpus has {n_chunks} chunks"
        return None, record
    record.update(used=True, mtime=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(path.stat().st_mtime)), sha256=file_sha256(path),
                  shape=list(array.shape))
    manifest_path = Path(corpus_dir) / "embed_manifest.json"
    if manifest_path.exists():
        try:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
            record["manifest"] = next((e for e in entries if e.get("corpus") == corpus and e.get("model") == model), None)
        except (OSError, ValueError):
            record["manifest"] = None
    record["manifest_note"] = "single endpoint, as written by `embed_corpora.py`; its manifest does not record the server version"
    return array.astype(np.float64), record


def run_model(name: str, embedder: Embedder | None, available: dict[str, dict] | None, why_no_calls: str | None, texts: list[str],
              indices: np.ndarray, specs: Sequence[RunSpec], comparisons: Sequence[Comparison], cache: EmbeddingCache,
              args: argparse.Namespace, server_version: str | None, disk: tuple[np.ndarray | None, dict]) -> dict | str:
    """Everything for one model; a string is the reason the model is skipped altogether."""
    texts_sha = texts_digest(texts)
    reason = why_no_calls
    if reason is None and available is not None and name not in available:
        reason = "the server does not have this model"
    digest = (available or {}).get(name, {}).get("digest")
    runs, info, skipped = collect_runs(name, digest, embedder, reason, texts, texts_sha, specs, cache, refresh=args.refresh,
                                       server_version=server_version)
    disk_array, disk_record = disk
    if "cached" in args.conditions or REFERENCE not in runs:
        if disk_array is not None:
            runs[CACHED] = disk_array[indices]
        elif "cached" in args.conditions:
            skipped[CACHED] = f"no vectors on disk ({disk_record.get('reason')}: {disk_record['path']})"
    if REFERENCE not in runs and CACHED not in runs:
        return (skipped.get(REFERENCE) or reason or "no reference run") + "; and there are no vectors on disk for the grid-only analysis"
    result = analyse(runs, comparisons, [int(i) for i in indices], args.seed, args.normalize, args.store_precision)
    lengths = info.get(REFERENCE, {}).get("lengths") or []
    result.update({
        "model": name, "digest": digest or info.get(REFERENCE, {}).get("digest"), "details": (available or {}).get(name, {}).get("details"),
        "runs": _run_records(info), "skipped_conditions": skipped, "cached_embeddings": {**disk_record, "used": CACHED in runs},
        "shortened": int(sum(1 for text, length in zip(texts, lengths, strict=False) if length < len(text))),
    })
    if not result["measured"]:
        result["not_measured_reason"] = skipped.get(REFERENCE) or reason or "no reference run"
    return result


def run_hosted(args: argparse.Namespace, hosted: Embedder | None, texts: list[str], indices: np.ndarray, cache: EmbeddingCache,
               n_chunks: int) -> tuple[dict, dict | None]:
    """Part (d): the repeated-call measurement against the hosted API, or the reason it was skipped."""
    if not args.openai:
        return {"status": "not requested"}, None
    model = args.openai_model
    n = min(args.openai_texts, len(texts))
    texts, indices = texts[:n], indices[:n]
    hosted = hosted or HostedEmbedder(os.environ.get("OPENAI_API_KEY"))
    specs = [RunSpec(REFERENCE, "hosted API, one request", endpoint="batch", batch_size=n)]
    comparisons = []
    for i in range(1, args.openai_repeats):
        specs.append(RunSpec(f"repeat{i}", f"repeated call ({i})", endpoint="batch", batch_size=n))
        comparisons.append(Comparison(f"repeat{i}", f"repeated call ({i})", REFERENCE, f"repeat{i}"))
    why_no_calls = "not in the cache, and --offline allows no model call" if args.offline else None
    runs, info, skipped = collect_runs(model, None, hosted, why_no_calls, texts, texts_digest(texts), specs, cache, refresh=args.refresh)
    if REFERENCE not in runs:
        reason = skipped.get(REFERENCE, "no reference run")
        log.warning("hosted API section skipped: %s", reason)
        return {"status": "skipped", "model": model, "reason": reason}, None
    committed = Path(args.openai_committed)
    record: dict = {"path": shown(committed), "used": False}
    if committed.exists():
        array = np.load(committed)
        if array.ndim == 2 and array.shape[0] == n_chunks and array.shape[1] == runs[REFERENCE].shape[1]:
            runs[CACHED] = array.astype(np.float64)[indices]
            comparisons.append(Comparison(CACHED, "committed vectors of an earlier day", REFERENCE, CACHED))
            record.update(used=True, mtime=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(committed.stat().st_mtime)),
                          sha256=file_sha256(committed), shape=list(array.shape))
        else:
            record["reason"] = f"shape {array.shape} does not match this corpus ({n_chunks} chunks) and model"
    result = analyse(runs, comparisons, [int(i) for i in indices], args.seed, args.normalize, args.store_precision, hosted=True)
    result.update({"model": model, "digest": None, "details": hosted.describe(), "runs": _run_records(info),
                   "skipped_conditions": skipped, "cached_embeddings": record, "shortened": 0})
    return {"status": "measured", "model": model, "n_texts": n, "repeats": args.openai_repeats}, result


def run(args: argparse.Namespace, embedder: Embedder | None = None, hosted: Embedder | None = None) -> int:
    t_start = time.perf_counter()
    if args.store_precision and args.normalize != "l2":
        raise SystemExit("--store-precision needs --normalize l2 (it is the type the normalised vectors are stored in)")
    try:
        specs, comparisons = plan(args.conditions, args.repeats, args.num_threads, args.batch_size, args.workers)
        chunk_path = Path(args.chunks) if args.chunks else Path(args.corpus_dir) / f"chunks_{args.corpus}.jsonl"
        chunks = load_chunks(chunk_path)
        indices = select_texts(len(chunks), args.n_texts, args.seed)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    texts = [chunks[int(i)]["text"] for i in indices]
    out_root = Path(args.out_root)
    cache = EmbeddingCache(Path(args.cache) if args.cache else out_root / args.label / "embeddings_cache.npz")

    server: dict = {}
    available: dict[str, dict] | None = None
    why_no_calls: str | None = None
    if args.offline:
        why_no_calls = "not in the cache, and --offline allows no model call"
        embedder = None
    else:
        embedder = embedder or OllamaEmbedder(args.host, timeout=args.timeout)
        try:
            server = embedder.describe()
            available = embedder.models()
        except EmbedError as exc:
            server = {"error": str(exc)}
            why_no_calls = f"not in the cache, and the model server is not reachable ({exc})"
            log.warning("model server not reachable: %s", exc)

    models: dict[str, dict] = {}
    skipped_models: dict[str, str] = {}
    for requested in args.models:
        name = resolve_model(requested, available)
        log.info("model %s", name)
        disk = cached_embeddings(Path(args.corpus_dir), args.corpus, name, len(chunks))
        result = run_model(name, embedder, available, why_no_calls, texts, indices, specs, comparisons, cache, args,
                           server.get("server_version"), disk)
        if isinstance(result, str):
            skipped_models[name] = result
            log.warning("%s skipped: %s", name, result)
        else:
            models[name] = result
    for item in args.grid_embeddings:
        name, _, path = item.partition("=")
        if not path or not Path(path).exists():
            skipped_models[name] = f"no vectors at `{path}`"
            continue
        array = np.load(path).astype(np.float64)
        rows = indices if array.shape[0] == len(chunks) else np.arange(min(array.shape[0], MAX_TEXTS))
        result = analyse({CACHED: array[rows]}, [], [int(i) for i in rows], args.seed, args.normalize, args.store_precision)
        result.update({"model": name, "digest": None, "details": None, "runs": {}, "skipped_conditions": {}, "shortened": 0,
                       "cached_embeddings": {"path": shown(path), "used": True, "sha256": file_sha256(Path(path)),
                                             "shape": list(array.shape),
                                             "mtime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(Path(path).stat().st_mtime)),
                                             "manifest_note": "given with --grid-embeddings"},
                       "not_measured_reason": "vectors given with --grid-embeddings; the model is not served here"})
        models[name] = result
    hosted_status, hosted_result = run_hosted(args, hosted, texts, indices, cache, len(chunks))
    if hosted_result is not None:
        models[hosted_status["model"]] = hosted_result

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = out_root / args.label / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp": timestamp, "label": args.label, "experiment": "E5", "protocol_version": cfg.PROTOCOL_VERSION,
        "corpus": {"name": args.corpus, "chunks": shown(chunk_path), "chunks_sha256": file_sha256(chunk_path), "n_chunks": len(chunks),
                   "n_texts": len(texts), "indices": [int(i) for i in indices], "texts_sha": texts_digest(texts),
                   "selection": "all chunks" if len(texts) == len(chunks) else f"seeded draw without replacement, seed {args.seed}"},
        "server": server, "available_models": available, "machine": machine_facts(),
        "models_requested": list(args.models), "conditions": list(args.conditions), "normalize": args.normalize,
        "store_precision": args.store_precision, "seed": args.seed, "offline": bool(args.offline), "refresh": bool(args.refresh),
        "settings": {"MAX_TEXTS": MAX_TEXTS, "repeats": args.repeats, "num_threads": list(args.num_threads), "batch_size": args.batch_size,
                     "workers": args.workers, "TAU_GRID": list(TAU_GRID), "QUANTILES": list(QUANTILES),
                     "UNIT_NORM_TOLERANCE": UNIT_NORM_TOLERANCE, "MISMATCH_KIND": MISMATCH_KIND, "SHORTEN_FACTOR": SHORTEN_FACTOR,
                     "MAX_SHORTENINGS": MAX_SHORTENINGS, "SEED_TEXTS": SEED_TEXTS, "SEED_MISMATCH": SEED_MISMATCH,
                     "timeout": args.timeout, "host": args.host,
                     "openai": {"requested": bool(args.openai), "model": args.openai_model, "texts": args.openai_texts,
                                "repeats": args.openai_repeats, "committed": shown(args.openai_committed)}},
        "plan": {"runs": [asdict(s) for s in specs], "comparisons": [asdict(c) for c in comparisons]},
        "cache": {"path": shown(cache.path), "hits": cache.hits, "stored": cache.stored},
        "config": cfg.as_dict(), "git": cfg.git_state(PROJECT_ROOT),
        "models": models, "skipped_models": skipped_models, "hosted": hosted_status,
        "seconds": time.perf_counter() - t_start,
        "model_call_seconds": float(sum(r["seconds"] for m in models.values() for r in m["runs"].values() if not r.get("from_cache"))),
    }
    write_report(out_dir, summary)
    (out_dir / "summary.json").write_text(json.dumps(ed._json_safe(summary), indent=1, allow_nan=False), encoding="utf-8")
    log.info("wrote %s (%.0f s)", out_dir, summary["seconds"])
    return 0


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main(argv: list[str] | None = None, embedder: Embedder | None = None, hosted: Embedder | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "results" / "reembedding", dest="out_root")
    parser.add_argument("--corpus", default="sample", help="Corpus name in the file names of embed_corpora.py (sample, nfcorpus_first300).")
    parser.add_argument("--corpus-dir", type=Path, default=PROJECT_ROOT / "data" / "corpora", dest="corpus_dir",
                        help="Directory with chunks_<corpus>.jsonl, emb_<corpus>_<model>.npy and embed_manifest.json.")
    parser.add_argument("--chunks", type=Path, default=None, help="Chunk file, if not <corpus-dir>/chunks_<corpus>.jsonl.")
    parser.add_argument("--models", type=_csv, default=list(LOCAL_MODELS), help="Comma-separated model names.")
    parser.add_argument("--n-texts", type=int, default=MAX_TEXTS, dest="n_texts", help=f"Texts per condition (at most {MAX_TEXTS}).")
    parser.add_argument("--conditions", type=_csv, default=list(CONDITIONS), help=f"Subset of {','.join(CONDITIONS)}.")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="Repeated calls after the reference run.")
    parser.add_argument("--num-threads", type=lambda v: [int(t) for t in _csv(v)], default=list(NUM_THREADS), dest="num_threads")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, dest="batch_size", help="Texts per request of the batch endpoint.")
    parser.add_argument("--workers", type=int, default=WORKERS, help="Requests at a time in the `concurrent` condition.")
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    parser.add_argument("--timeout", type=float, default=600.0, help="Seconds per request.")
    parser.add_argument("--cache", type=Path, default=None,
                        help="File the fetched embeddings are kept in (default: <out-root>/<label>/embeddings_cache.npz).")
    parser.add_argument("--offline", action="store_true", help="Make no model call: analyse what the cache and the disk hold.")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached runs and fetch them again.")
    parser.add_argument("--normalize", choices=["none", "l2"], default="none",
                        help="What the store holds: the model output as returned (default) or its L2-normalised version.")
    parser.add_argument("--store-precision", choices=["f16", "f32"], default=None, dest="store_precision",
                        help="With --normalize l2: round the normalised vectors to this type.")
    parser.add_argument("--grid-embeddings", action="append", default=[], dest="grid_embeddings", metavar="NAME=PATH",
                        help="Vectors of a model that cannot be measured here: channels and comparison on the tolerance grid only.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--openai", action="store_true", help="Also measure the hosted embeddings API (needs OPENAI_API_KEY).")
    parser.add_argument("--openai-model", default=OPENAI_MODEL, dest="openai_model")
    parser.add_argument("--openai-texts", type=int, default=OPENAI_TEXTS, dest="openai_texts")
    parser.add_argument("--openai-repeats", type=int, default=OPENAI_REPEATS, dest="openai_repeats", help="Calls in total.")
    parser.add_argument("--openai-committed", type=Path, dest="openai_committed",
                        default=PROJECT_ROOT / "results" / "empirical" / "20260505_144136" / "embeddings_baseline.npy",
                        help="Vectors of the hosted model committed earlier (rows = chunks of the sample corpus).")
    return run(parser.parse_args(argv), embedder=embedder, hosted=hosted)


if __name__ == "__main__":
    raise SystemExit(main())
