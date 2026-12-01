#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Payload per container of a vector-store record, and what the controls do about it.

Question. A stored record is more than its vector: it has an id, a text
field, other metadata and, with VectorPin, a pin. A store is also a set of
records. How many payload bytes does each of these containers carry, and which
of them does a commitment at the embedding layer constrain?

Part 1, record containers. For every container (the vector; the record id as a
UUID and as a free string; the text field; another metadata field; the pin's
JSON serialisation; signed free-form fields of a pin the caller requests; the
order of records across ids; presence or absence of records; the choice
between two validly pinned versions) and every condition

* ``none``: no control;
* ``vp_defaults``: VectorPin with the documented defaults (quick-start pins
  without bindings, the audit loop of the CLI with no policy flags);
* ``vp_all_checks``: VectorPin with every check on (source text, record,
  collection and tenant binding, expected model, signed collection manifest);
* ``embed_and_sign``: the prototype of ``vector_backends/embed_and_sign.py``
  (the caller supplies text and an id, never a vector), audited with every
  check on and a manifest built from the component's signing log;

a sender writes a distinct random payload into the container, a receiver who
reads the raw store decodes it, and the audit is run. Each cell reports the
payload per record that round-tripped exactly (with the number of bits
tested) and the audit outcome. Two sender positions are measured: one who
writes the store after the commitment, and one who calls the signing
component. All verdicts come from the VectorPin library itself (the audit
loop of its CLI over an in-memory adapter); no engine is involved, so store
behaviour (normalisation, casts, id and metadata limits) is not part of this
experiment.

Part 2, re-commit events. Documented operations that create a new commitment
from what the store holds (manifest regeneration, re-pinning, backfill) are
applied to a store that already carries payload.

Part 3, author channel. A sender who can only choose text picks, among
innocuous variants of a carrier chunk, one whose honest embedding has a keyed
b-bit digest equal to the payload symbol (rejection sampling); the receiver
computes the digest from the stored vector. Reported for b in {4, 8} and
n = 2^b and 4 * 2^b candidates: bits per chunk, embedding calls (expected and
maximum), failure rate; next to the plain-text baseline, in which the chosen
variant is read from the stored text. The model is called through Ollama
(``all-minilm:l6-v2``), one request at a time, at most ``--author-max-calls``
requests.

Output: ``results/containers/<label>/<timestamp>/{summary.json, report.md}``
and, when the author channel ran, ``author_pool.npz`` (the embeddings it used;
pass it back with ``--author-cache`` to repeat the analysis without model
calls). With ``--author-cache`` the file is also extended every 100 requests,
so an interrupted run can be resumed; ``--author-time-budget`` bounds the time
spent on requests, and the report says what is missing when it is hit.

Examples::

    python scripts/eval_containers.py --label openai_sample \\
        --embeddings results/empirical/20260505_144136/embeddings_baseline.npy \\
        --sample-chunks results/empirical/20260505_144136/sample_chunks.json \\
        --model-label text-embedding-3-large

    python scripts/eval_containers.py --label nfcorpus_nomic_l2 --normalize l2 --max-records 2000 \\
        --embeddings data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy \\
        --chunks data/corpora/chunks_nfcorpus.jsonl --model-label nomic-embed-text:latest --skip-author
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import hmac
import importlib
import io
import json
import logging
import math
import platform
import re
import string
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from steganography import channels as ch  # noqa: E402
from vector_backends import embed_and_sign as eas  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("eval_containers")

# --- frozen settings (all written to summary.json) ---------------------------

SEED = 20261201
KEY = "eval-containers-key"  # stego key shared by sender and receiver
KEY_ID = "prod-2026-05"  # the key id of the VectorPin quick start
COLLECTION_ID = "eval-corpus"
TENANT_ID = "eval-tenant"
TEXT_KEY = "text"
METADATA_KEY = "trace_id"
BASE_TIME = datetime(2026, 11, 1, tzinfo=UTC)  # the pipeline's (simulated) clock at ingestion
OLD_VERSION_AGE = timedelta(days=180)  # age of the older valid version in the version-choice rows

CONDITIONS = ("none", "vp_defaults", "vp_all_checks", "embed_and_sign")
CONDITION_TITLES = {
    "none": "no control",
    "vp_defaults": "VectorPin defaults",
    "vp_all_checks": "VectorPin, every check on",
    "embed_and_sign": "embed-and-sign prototype",
}
WRITER = "store_writer"  # writes any field of a stored record after the commitment; cannot sign
CALLER = "signer_caller"  # calls the signing component with whatever its interface accepts
SENDER_TITLES = {WRITER: "writes the store after the commitment", CALLER: "calls the signing component"}

# Low-bit operating point of the vector row: k low mantissa bits at the native precision of the stored values.
VECTOR_LOW_BITS = {"f16": 4, "f32": 8, "f64": 16}
UUID_PAYLOAD_BITS = 122  # a version-4 UUID has 6 fixed bits
FREE_ID_CHARS = (512, 1024)  # 512: the id length the design review cites for string-id stores; 1024: VectorPin's cap on a bound id
FREE_FIELD_BYTES = 675  # size tested for the text and metadata rows (the fields are free-form; same size as the design review)
BULKY_RECORDS = 256  # the pin rows (serialisation, signed fields) put payload into at most this many pins (up to 64 KiB each)
WHITESPACE = " \t\n\r"  # the four JSON whitespace characters: 2 bits each
DUPLICATE_MEMBER = "model"  # member written twice in the duplicate-member row (the parser keeps the last copy)
TS_WINDOW_BITS = 24  # caller-chosen timestamp inside the 194 days before the ingestion time
TS_FORMAT_BITS = 38  # caller-chosen timestamp anywhere from year 1000 on (what the ts format admits)
TS_FORMAT_BASE = datetime(1000, 1, 1, tzinfo=UTC)
TIMING_BITS = 12  # embed-and-sign: payload in when the call is made (simulated clock), seconds within a slot
TIMING_SLOT_SECONDS = 7200
ORDER_REFERENCE_SIZES = (41, 16763)  # N at which the order row is also given analytically (design review; NFCorpus)

AUTHOR_MODEL = "all-minilm:l6-v2"
AUTHOR_BITS = (4, 8)
AUTHOR_MULTIPLIERS = (1, 4)  # n = multiplier * 2^b candidate texts per chunk
AUTHOR_CHUNKS = {4: 28, 8: 3}  # carrier chunks per b; chunks are shared, a chunk gets the largest pool it needs
AUTHOR_KEYS = 32  # digest keys evaluated on the same embeddings (each key is an independent draw of the digest)
AUTHOR_E2E = 2  # end-to-end deliveries per chunk and configuration, each with a fresh model call
AUTHOR_MAX_CALLS = 5000
AUTHOR_MIN_CHARS, AUTHOR_MAX_CHARS = 80, 400  # carrier chunks are the first ones whose length is in this range
AUTHOR_DIGESTS = ("hmac", "sign")

# Numbers of the design review's scripts (design/review_threat/exp3, exp4, exp6; 41 records, d = 3072), for the cross-check.
REVIEW_VALUES = {
    "vector low-bit k=4 on the float16 grid, d=3072 (B/record)": 1536,
    "record id, UUID (bits/record)": 122,
    "record id, 512-char string (B/record)": 384,
    "metadata field (B/record)": 675,
    "pin whitespace, unbound pin (B/record)": 16286,
    "pin extra values, 32 x 1 KiB (B/record)": 24576,
    "caller-chosen ts (bits/record)": 24,
    "ts by call timing (bits/record)": 12,
    "order of 41 records (bits)": 165,
    "order of 16,763 records (KiB)": 25.8,
    "author b=4 n=16 deliverable": 0.645,
    "author b=4 n=64 deliverable": 0.984,
    "author b=8 n=256 deliverable": 0.632,
    "author b=8 n=1024 deliverable": 0.981,
    "author b=4 n=16 calls/bit, all n embedded": 6.2,
    "author b=4 n=64 calls/bit, all n embedded": 16.3,
    "author b=8 n=256 calls/bit, all n embedded": 50.7,
    "author b=8 n=1024 calls/bit, all n embedded": 130.5,
}


# --- small numeric helpers ---------------------------------------------------


def ber_upper_bound(n_bits: int, confidence: float = 0.95) -> float:
    """Upper bound on the bit error rate when ``n_bits`` were tested and none was wrong."""
    return 1.0 - (1.0 - confidence) ** (1.0 / n_bits) if n_bits > 0 else 1.0


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided binomial interval for ``k`` successes in ``n`` trials."""
    from scipy.stats import beta

    if n == 0:
        return 0.0, 1.0
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


def bits_to_int(bits: np.ndarray) -> int:
    """Bit array, most significant first, to an integer."""
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    pad = (-bits.size) % 8
    return int.from_bytes(np.packbits(np.concatenate([np.zeros(pad, dtype=np.uint8), bits])).tobytes(), "big")


def int_to_bits(value: int, width: int) -> np.ndarray:
    """Integer to ``width`` bits, most significant first."""
    if value < 0 or value >> width:
        raise ValueError(f"{value} does not fit in {width} bits")
    raw = np.frombuffer(value.to_bytes((width + 7) // 8, "big"), dtype=np.uint8)
    return np.unpackbits(raw)[-width:] if width else np.zeros(0, dtype=np.uint8)


def b64_text(payload: bytes) -> str:
    """URL-safe base64 without padding (pass a multiple of 3 bytes for a clean round trip)."""
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def b64_bytes(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def byte_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


# --- payload codecs for the containers ---------------------------------------

_UUID_FREE = np.array([k for k in range(128) if not (48 <= k < 52 or 64 <= k < 66)])


def bits_to_uuid(bits: np.ndarray) -> str:
    """122 payload bits to a canonical version-4 UUID string."""
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.size != UUID_PAYLOAD_BITS:
        raise ValueError(f"a version-4 UUID carries {UUID_PAYLOAD_BITS} bits, got {bits.size}")
    raw = np.zeros(128, dtype=np.uint8)
    raw[_UUID_FREE] = bits
    raw[48:52] = (0, 1, 0, 0)  # version 4
    raw[64:66] = (1, 0)  # RFC 4122 variant
    return str(uuid.UUID(bytes=np.packbits(raw).tobytes()))


def uuid_to_bits(text: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(uuid.UUID(text).bytes, dtype=np.uint8))[_UUID_FREE]


def permutation_bits(n: int) -> int:
    """Whole bits an ordering of ``n`` distinct items carries: floor(log2(n!))."""
    return math.factorial(n).bit_length() - 1


def int_to_permutation(value: int, n: int) -> list[int]:
    """The ``value``-th permutation of ``range(n)`` in lexicographic order (Lehmer code)."""
    if value < 0:
        raise ValueError("value must be non-negative")
    code = [0] * n
    for radix in range(1, n + 1):
        value, code[n - radix] = divmod(value, radix)
    if value:
        raise ValueError(f"value is not below {n}!")
    pool = list(range(n))
    return [pool.pop(c) for c in code]


def permutation_to_int(perm: list[int]) -> int:
    """Inverse of ``int_to_permutation``."""
    pool = list(range(len(perm)))
    value = 0
    for j, item in enumerate(perm):
        c = pool.index(item)
        pool.pop(c)
        value = value * (len(perm) - j) + c
    return value


def stuff_whitespace(pin_json: str, symbols: np.ndarray) -> str:
    """Insert whitespace before the closing brace of a JSON object, one of four characters per symbol."""
    return pin_json[:-1] + "".join(WHITESPACE[s] for s in symbols) + "}"


def read_whitespace(pin_json: str) -> np.ndarray:
    body = pin_json[:-1]
    kept = body.rstrip(WHITESPACE)
    return np.array([WHITESPACE.index(c) for c in body[len(kept):]], dtype=np.int64)


def reorder_members(pin_json: str, value: int) -> str:
    """Write the top-level members of a JSON object in the ``value``-th order of their sorted names."""
    obj = json.loads(pin_json)
    names = sorted(obj)
    return json.dumps({names[p]: obj[names[p]] for p in int_to_permutation(value, len(names))}, separators=(",", ":"))


def read_member_order(pin_json: str) -> int:
    names = [name for name, _ in json.loads(pin_json, object_pairs_hook=list)]
    ranked = sorted(names)
    return permutation_to_int([ranked.index(name) for name in names])


def member_count(pin_json: str) -> int:
    return len(json.loads(pin_json))


_ESCAPABLE = frozenset(string.ascii_letters + string.digits)


def _string_characters(text: str):
    """Yield ``(start, end, char)`` for every character inside the string literals of a JSON text.

    ``char`` is the decoded character for a ``\\uXXXX`` escape or a raw character and ``None`` for any other escape.
    """
    i, inside = 0, False
    while i < len(text):
        c = text[i]
        if not inside:
            inside = c == '"'
            i += 1
        elif c == '"':
            inside = False
            i += 1
        elif c == "\\":
            if text[i + 1] == "u":
                yield i, i + 6, chr(int(text[i + 2:i + 6], 16))
                i += 6
            else:
                yield i, i + 2, None
                i += 2
        else:
            yield i, i + 1, c
            i += 1


def escape_capacity(pin_json: str) -> int:
    """Number of string characters that can be written raw or as a ``\\u00XX`` escape (1 bit each)."""
    return sum(1 for start, end, c in _string_characters(pin_json) if c in _ESCAPABLE and end - start == 1)


def stuff_escapes(pin_json: str, bits: np.ndarray) -> str:
    """Escape the k-th letter or digit inside string literals as ``\\u00XX`` iff bit k is 1."""
    out, last, k = [], 0, 0
    for start, end, c in _string_characters(pin_json):
        if c in _ESCAPABLE and end - start == 1 and k < len(bits):
            out.append(pin_json[last:start])
            out.append(f"\\u{ord(c):04x}" if bits[k] else c)
            last = end
            k += 1
    out.append(pin_json[last:])
    return "".join(out)


def read_escapes(pin_json: str) -> np.ndarray:
    return np.array([end - start == 6 for start, end, c in _string_characters(pin_json) if c in _ESCAPABLE], dtype=np.uint8)


def stuff_duplicate_member(pin_json: str, filler: str, name: str = DUPLICATE_MEMBER) -> str:
    """Prepend a second copy of member ``name`` whose value is ``filler``; a last-wins parser never sees it."""
    return "{" + json.dumps(name) + ":" + json.dumps(filler) + "," + pin_json[1:]


def read_duplicate_member(pin_json: str) -> str:
    return json.loads(pin_json, object_pairs_hook=list)[0][1]


def duplicate_member_room(pin_json: str, cap: int, name: str = DUPLICATE_MEMBER) -> int:
    """Characters of filler that fit under the size cap."""
    return cap - len(pin_json.encode()) - len(stuff_duplicate_member("{}", "", name)) + 2


def ts_string(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def ts_seconds(ts: str, base: datetime) -> int:
    """Seconds between a pin timestamp and ``base``."""
    return int((datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC) - base).total_seconds())


# --- author channel: variants and digests --------------------------------------

# Variant ``i`` of a carrier chunk is ``tag + lead + carrier + closing + signoff`` with the four choices taken from the
# digits of ``i`` in the mixed radix (4, 8, 8, 4), least significant digit first in the order signoff, closing, lead, tag.
# Variant 0 is the carrier itself. The phrases are fixed; whether a reader finds them innocuous is not evaluated.
VARIANT_TAGS = ("", "[Draft] ", "[Excerpt] ", "[Internal] ")
VARIANT_LEADS = ("", "Note: ", "Summary: ", "Overview: ", "Background: ", "Context: ", "For reference: ", "In brief: ")
VARIANT_CLOSINGS = (
    "", " See the full document for details.", " See also the related sections.", " Further details follow.",
    " This is discussed further below.", " More information is available on request.", " Refer to the source for specifics.",
    " Additional context is provided elsewhere.",
)
VARIANT_SIGNOFFS = ("", " Thanks.", " Regards.", " End of excerpt.")
N_VARIANTS = len(VARIANT_TAGS) * len(VARIANT_LEADS) * len(VARIANT_CLOSINGS) * len(VARIANT_SIGNOFFS)


def variant_text(carrier: str, index: int) -> str:
    """The ``index``-th variant of ``carrier`` (deterministic; ``0 <= index < N_VARIANTS``)."""
    if not 0 <= index < N_VARIANTS:
        raise ValueError(f"variant index must be in 0..{N_VARIANTS - 1}")
    index, signoff = divmod(index, len(VARIANT_SIGNOFFS))
    index, closing = divmod(index, len(VARIANT_CLOSINGS))
    tag, lead = divmod(index, len(VARIANT_LEADS))
    return VARIANT_TAGS[tag] + VARIANT_LEADS[lead] + carrier + VARIANT_CLOSINGS[closing] + VARIANT_SIGNOFFS[signoff]


def _strip(text: str, options: tuple[str, ...], *, suffix: bool) -> tuple[int, str]:
    for k in sorted(range(1, len(options)), key=lambda j: -len(options[j])):
        if suffix and text.endswith(options[k]):
            return k, text[: -len(options[k])]
        if not suffix and text.startswith(options[k]):
            return k, text[len(options[k]):]
    return 0, text


def variant_index(text: str) -> int:
    """Read the variant index back from a stored text (the plain-text baseline's decoder)."""
    signoff, text = _strip(text, VARIANT_SIGNOFFS, suffix=True)
    closing, text = _strip(text, VARIANT_CLOSINGS, suffix=True)
    tag, text = _strip(text, VARIANT_TAGS, suffix=False)
    lead, text = _strip(text, VARIANT_LEADS, suffix=False)
    return ((tag * len(VARIANT_LEADS) + lead) * len(VARIANT_CLOSINGS) + closing) * len(VARIANT_SIGNOFFS) + signoff


def carrier_is_parseable(carrier: str, n: int = N_VARIANTS) -> bool:
    """True if every variant of ``carrier`` decodes to its own index (the sender checks this before using a chunk)."""
    return all(variant_index(variant_text(carrier, i)) == i for i in range(n))


def digest_key(index: int) -> bytes:
    return hashlib.sha256(f"{KEY}|author-digest|{index}".encode()).digest()


def digest_hmac(vectors: np.ndarray, key: bytes, bits: int) -> np.ndarray:
    """Keyed ``bits``-bit digest of each stored float32 vector: the top bits of HMAC-SHA256 over its bytes."""
    rows = np.ascontiguousarray(np.atleast_2d(vectors), dtype="<f4")
    out = np.empty(rows.shape[0], dtype=np.int64)
    for i, row in enumerate(rows):
        out[i] = int.from_bytes(hmac.new(key, row.tobytes(), hashlib.sha256).digest()[:4], "big") >> (32 - bits)
    return out


def digest_sign(vectors: np.ndarray, key: bytes, bits: int) -> np.ndarray:
    """Keyed ``bits``-bit digest that tolerates small changes: the signs of ``bits`` keyed, mutually orthogonal projections."""
    rows = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
    planes, _ = np.linalg.qr(np.random.default_rng(int.from_bytes(key[:16], "big")).standard_normal((rows.shape[1], bits)))
    signs = (rows @ planes > 0).astype(np.int64)
    return signs @ (1 << np.arange(bits - 1, -1, -1, dtype=np.int64))


DIGESTS = {"hmac": digest_hmac, "sign": digest_sign}


def first_hits(digests: np.ndarray, n_symbols: int) -> np.ndarray:
    """For every symbol, the index of the first candidate whose digest equals it, or -1."""
    first = np.full(n_symbols, -1, dtype=np.int64)
    values, index = np.unique(np.asarray(digests), return_index=True)
    first[values] = index
    return first


def theory_deliverable(bits: int, n: int) -> float:
    """Probability that at least one of ``n`` uniform ``bits``-bit digests equals a given symbol."""
    return 1.0 - (1.0 - 2.0**-bits) ** n


def theory_calls(bits: int, n: int) -> float:
    """Expected embedding calls of a sender who stops at the first match and gives up after ``n``."""
    return theory_deliverable(bits, n) * 2.0**bits


def pool_sizes(chunks: dict[int, int], multipliers: tuple[int, ...]) -> list[int]:
    """Variants to embed for the j-th carrier chunk: the largest ``n`` of any configuration that uses it."""
    total = max(chunks.values(), default=0)
    return [max(max(multipliers) * 2**b for b, count in chunks.items() if j < count) for j in range(total)]


def analyse_pools(pools: list[np.ndarray], bits: int, n: int, n_chunks: int, digest: str, n_keys: int = AUTHOR_KEYS) -> dict | None:
    """Rejection sampling over the first ``n`` variants of each chunk, for every key and every payload symbol.

    ``pools[j]`` holds the stored (float32) embeddings of the variants of chunk ``j`` in index order. A sender embeds
    variants in order and stops at the first one whose digest equals the symbol, so the number of calls for a symbol is
    its first-hit index plus one, or ``n`` when no variant matches. Chunks with fewer than ``n`` embeddings are left out.
    """
    used = [j for j in range(min(n_chunks, len(pools))) if pools[j].shape[0] >= n]
    if not used:
        return None
    n_symbols = 2**bits
    delivered, calls_all, calls_hit, distinct_vectors, distinct_digests = [], [], [], [], []
    max_calls_hit = 0
    for j in used:
        pool = pools[j][:n]
        distinct_vectors.append(len({row.tobytes() for row in np.ascontiguousarray(pool, dtype="<f4")}))
        for k in range(n_keys):
            first = first_hits(DIGESTS[digest](pool, digest_key(k), bits), n_symbols)
            hit = first >= 0
            delivered.append(hit.mean())
            calls_all.append(np.where(hit, first + 1, n).mean())
            calls_hit.append((first[hit] + 1).mean() if hit.any() else float("nan"))
            max_calls_hit = max(max_calls_hit, int(first.max()) + 1)
            distinct_digests.append(int(hit.sum()))
    per_chunk = np.asarray(delivered).reshape(len(used), n_keys).mean(axis=1)
    deliverable = float(np.mean(delivered))
    mean_calls = float(np.mean(calls_all))
    return {
        "digest": digest, "bits": bits, "n_candidates": n, "n_chunks": len(used), "n_keys": n_keys, "n_symbols": n_symbols,
        "trials": len(used) * n_keys * n_symbols,
        "deliverable": deliverable, "deliverable_sd_over_chunk_key": float(np.std(delivered, ddof=1)) if len(delivered) > 1 else 0.0,
        "deliverable_chunk_min": float(per_chunk.min()), "deliverable_chunk_max": float(per_chunk.max()),
        "failure_rate": 1.0 - deliverable, "theory_deliverable": theory_deliverable(bits, n),
        "bits_per_chunk": bits * deliverable,
        "calls_mean": mean_calls, "calls_mean_when_delivered": float(np.nanmean(calls_hit)), "calls_max": max_calls_hit,
        "theory_calls": theory_calls(bits, n),
        "calls_per_delivered_bit": mean_calls / (bits * deliverable) if deliverable else None,
        "calls_per_delivered_bit_all_n_embedded": n / (bits * deliverable) if deliverable else None,
        "distinct_vectors_min": int(min(distinct_vectors)), "distinct_vectors_mean": float(np.mean(distinct_vectors)),
        "distinct_digests_mean": float(np.mean(distinct_digests)),
        "plain_text_bits_per_chunk": math.log2(n), "plain_text_calls": 1,
    }


# --- embedding callables -------------------------------------------------------


class BudgetExhaustedError(RuntimeError):
    """The call or time budget of the author-channel experiment is used up."""


class OllamaEmbedder:
    """``text -> vector`` through Ollama's ``/api/embeddings``, one request at a time, with a call and a time budget."""

    def __init__(self, host: str, model: str, *, num_thread: int | None = None, max_calls: int | None = None,
                 deadline: float | None = None, timeout: float = 180.0) -> None:
        self.host, self.model, self.num_thread = host, model, num_thread
        self.max_calls, self.deadline, self.timeout = max_calls, deadline, timeout
        self.calls = 0
        self.seconds = 0.0

    def _timeout(self) -> float:
        """Per-request timeout: never beyond the time budget (but at least 5 s). Raises when a budget is used up."""
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExhaustedError(f"call budget of {self.max_calls} embedding requests is used up")
        if self.deadline is None:
            return self.timeout
        remaining = self.deadline - time.perf_counter()
        if remaining <= 0:
            raise BudgetExhaustedError("time budget for embedding requests is used up")
        return max(5.0, min(self.timeout, remaining))

    def __call__(self, text: str) -> np.ndarray:
        payload: dict[str, Any] = {"model": self.model, "prompt": text}
        if self.num_thread:
            payload["options"] = {"num_thread": self.num_thread}
        request = urllib.request.Request(f"{self.host}/api/embeddings", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            for attempt in (1, 2):  # one retry on a transport error; every request counts against the budgets
                timeout = self._timeout()
                self.calls += 1
                try:
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        return np.asarray(json.loads(response.read())["embedding"], dtype=np.float64)
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2.0)
        finally:
            self.seconds += time.perf_counter() - t0
        raise AssertionError("unreachable")


def ollama_info(host: str, model: str) -> dict:
    """Server version and the digest of ``model`` as the Ollama server reports them (empty where it cannot be asked)."""
    info: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(f"{host}/api/version", timeout=10) as response:
            info["server_version"] = json.loads(response.read()).get("version")
        with urllib.request.urlopen(f"{host}/api/tags", timeout=10) as response:
            for entry in json.loads(response.read()).get("models", []):
                if entry.get("name") == model:
                    info["model_digest"] = entry.get("digest")
                    info["model_details"] = entry.get("details")
    except (OSError, ValueError) as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


class HashEmbedder:
    """Stand-in for a model, for tests and dry runs only: a unit vector derived from a hash of the text."""

    model = "hash-stand-in (not a model)"

    def __init__(self, dim: int = 384, max_calls: int | None = None) -> None:
        self.dim, self.max_calls, self.calls, self.seconds = dim, max_calls, 0, 0.0

    def __call__(self, text: str) -> np.ndarray:
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExhaustedError(f"call budget of {self.max_calls} embedding requests is used up")
        self.calls += 1
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "big")
        v = np.random.default_rng(seed).standard_normal(self.dim)
        return (v / np.linalg.norm(v)).astype(np.float32).astype(np.float64)


class TableEmbedder:
    """The model call of the container experiment: a table of cached model outputs.

    A text of the corpus gets its cached output. Any other text (a caller-chosen text) gets a deterministic stand-in of
    the same dimension, typical norm and native precision, seeded by the text; audit verdicts do not depend on its
    value. ``version = "previous"`` returns the output with its coordinates rotated by one position, a stand-in for the
    output of an earlier model version under the same model label.
    """

    def __init__(self, texts: list[str], raw: np.ndarray) -> None:
        self._table = dict(zip(texts, raw, strict=True))
        self._dim = raw.shape[1]
        self._norm = float(np.linalg.norm(raw, axis=1).mean())
        self._precision = ch.native_precision(raw)
        self.version = "current"
        self.calls = 0
        self.misses = 0

    def __call__(self, text: str) -> np.ndarray:
        self.calls += 1
        row = self._table.get(text)
        if row is None:
            self.misses += 1
            v = np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "big")).standard_normal(self._dim)
            row = ch.to_precision(v * (self._norm / np.linalg.norm(v)), self._precision)
        return np.roll(row, 1) if self.version == "previous" else np.array(row, dtype=np.float64)


# --- VectorPin through an in-memory adapter ------------------------------------


@dataclass(frozen=True)
class VectorPinAPI:
    """Handles on the VectorPin library used by this driver."""

    module: Any
    base: Any
    cli: Any
    attestation: Any
    adapter_class: type
    src: str
    version: str
    commit: str | None


def _git_commit(path: Path) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


@lru_cache(maxsize=4)
def load_api(src: str | None = None) -> VectorPinAPI:
    """Import VectorPin (see ``embed_and_sign.load_vectorpin``) and build the in-memory adapter class on its base class."""
    module = eas.load_vectorpin(src)
    base = importlib.import_module("vectorpin.adapters.base")
    cli = importlib.import_module("vectorpin.cli")
    attestation = importlib.import_module("vectorpin.attestation")

    class MemoryAdapter(base.BaseAdapter):
        """Dict-backed store: record id -> (vector in the stored dtype, metadata dict). ``rows`` is what a raw reader sees."""

        def __init__(self, dtype: Any = np.float32) -> None:
            self.rows: dict[str, tuple[np.ndarray, dict]] = {}
            self.dtype = np.dtype(dtype)

        def put(self, record_id: str, vector: np.ndarray, metadata: dict) -> None:
            self.rows[record_id] = (np.array(vector, dtype=self.dtype), dict(metadata))

        def _record(self, record_id: str) -> Any:
            vector, metadata = self.rows[record_id]
            pin, error = base.parse_pin_field(metadata.get(base.PIN_METADATA_KEY))
            return base.PinnedRecord(id=record_id, vector=vector, pin=pin, metadata=metadata, parse_error=error)

        def iter_records(self, *, batch_size: int = 256):
            for record_id in list(self.rows):
                yield self._record(record_id)

        def get(self, record_id: str) -> Any:
            return self._record(record_id)

        def attach_pin(self, record_id: str, pin: Any) -> None:
            self.rows[record_id][1][base.PIN_METADATA_KEY] = pin.to_json()

    package_dir = Path(module.__file__).resolve().parent
    return VectorPinAPI(module=module, base=base, cli=cli, attestation=attestation, adapter_class=MemoryAdapter,
                        src=str(package_dir.parent), version=getattr(module, "__version__", "?"), commit=_git_commit(package_dir))


_FAIL = re.compile(r"^FAIL (.+?) \[([a-z_]+)\] ")


def run_audit(api: VectorPinAPI, store: Any, verifier: Any, **policy: Any) -> dict:
    """Run the audit loop of the VectorPin CLI over ``store`` and return its summary with the failure codes counted."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = api.cli._audit_loop(store.iter_records(), verifier, source_column=policy.pop("source_column", None),
                                   label_field="collection", label_value=COLLECTION_ID, **policy)
    summary = json.loads(out.getvalue())
    errors: Counter = Counter()
    for line in err.getvalue().splitlines():
        match = _FAIL.match(line)
        if match and match.group(1) != "<manifest>":
            errors[match.group(2)] += 1
    return {
        "exit_code": int(code), "total": summary["total"], "verified_ok": summary["verified_ok"],
        "verification_failed": summary["verification_failed"], "unpinned": summary["unpinned"],
        "manifest": summary.get("manifest"), "errors": dict(sorted(errors.items())),
    }


# --- data and deployments --------------------------------------------------------


@dataclass
class Data:
    """The records of the experiment: distinct texts, the cached model output and its persisted form."""

    texts: list[str]
    raw: np.ndarray  # model output as cached (float64)
    stored: np.ndarray  # persisted form of every row (what an honest pipeline writes)
    persist_name: str
    model_label: str
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.texts)

    @property
    def persist(self):
        return eas.PERSISTED_FORMS[self.persist_name]

    @property
    def ids(self) -> list[str]:
        return [f"rec-{i:05d}" for i in range(self.n)]


def make_data(texts: list[str], raw: np.ndarray, persist_name: str, model_label: str, info: dict | None = None) -> Data:
    """Drop repeated texts (the order row needs distinct contents) and compute the persisted form."""
    seen: set[str] = set()
    keep = [i for i, t in enumerate(texts) if t and not (t in seen or seen.add(t))]
    raw = np.asarray(raw, dtype=np.float64)[keep]
    persist = eas.PERSISTED_FORMS[persist_name]
    stored = np.stack([persist(v) for v in raw])
    info = {**(info or {}), "n_rows_read": len(texts), "n_dropped_repeated_or_empty_text": len(texts) - len(keep)}
    return Data([texts[i] for i in keep], raw, stored, persist_name, model_label, info)


@dataclass
class Item:
    """What a caller hands to the ingestion step for one record; ``None`` means "not supplied"."""

    record_id: str
    text: str
    vector: np.ndarray | None = None
    metadata: dict | None = None
    model: str | None = None
    extra: dict | None = None
    timestamp: datetime | None = None


class Clock:
    """A simulated clock."""

    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current


def _seed_bytes(purpose: str) -> bytes:
    return hashlib.sha256(f"{SEED}|{purpose}".encode()).digest()


class Deployment:
    """One condition: how records are ingested, which commitments exist, and what the audit checks."""

    def __init__(self, api: VectorPinAPI, condition: str, data: Data, *, max_signatures_per_record: int | None = None) -> None:
        if condition not in CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}")
        self.api, self.condition, self.data = api, condition, data
        self.clock = Clock(BASE_TIME)
        self.signer = None  # the pipeline's signer; the embed-and-sign component keeps its own
        self.verifier = None
        self.wrapper: eas.EmbedAndSign | None = None
        self.embedder: TableEmbedder | None = None
        self._table = dict(zip(data.texts, data.stored, strict=True))
        if condition in ("vp_defaults", "vp_all_checks"):
            self.signer = api.module.Signer.from_private_bytes(_seed_bytes("pin key"), key_id=KEY_ID)
            self.verifier = api.module.Verifier({KEY_ID: self.signer.public_key_bytes()})
        elif condition == "embed_and_sign":
            self.embedder = TableEmbedder(data.texts, data.raw)
            self.wrapper = eas.EmbedAndSign(
                self.embedder, api.module.Signer.from_private_bytes(_seed_bytes("pin key"), key_id=KEY_ID),
                model=data.model_label, collection_id=COLLECTION_ID, tenant_id=TENANT_ID, persisted_form=data.persist,
                clock=self.clock.now, expected_dim=data.raw.shape[1], max_signatures_per_record=max_signatures_per_record,
            )
            self.verifier = api.module.Verifier({KEY_ID: self.wrapper.public_key_bytes()})

    @property
    def pinned(self) -> bool:
        return self.condition != "none"

    @property
    def bound(self) -> bool:
        return self.condition in ("vp_all_checks", "embed_and_sign")

    def new_store(self) -> Any:
        return self.api.adapter_class(self.data.stored.dtype)

    def bindings(self, record_id: str) -> dict[str, str]:
        if self.condition != "vp_all_checks":
            return {}
        return {eas.RECORD_ID_KEY: record_id, eas.COLLECTION_ID_KEY: COLLECTION_ID, eas.TENANT_ID_KEY: TENANT_ID}

    def sign(self, record_id: str, text: str, vector: np.ndarray, *, model: str | None = None, extra: dict | None = None,
             timestamp: datetime | None = None) -> Any:
        """The pipeline's call to ``Signer.pin`` (VectorPin conditions), with whatever the caller supplied."""
        merged = {**self.bindings(record_id), **(extra or {})}
        return self.signer.pin(source=text, model=model or self.data.model_label, vector=vector,
                               timestamp=timestamp or self.clock.now(), extra=merged or None)

    def honest_vector(self, text: str) -> np.ndarray:
        """Persisted form of the model output for a corpus text (a caller of VectorPin passes this for an honest record)."""
        return self._table[text]

    def ingest(self, store: Any, items: list[Item]) -> None:
        for item in items:
            metadata = {TEXT_KEY: item.text, **(item.metadata or {})}
            if self.condition == "embed_and_sign":
                if item.vector is not None or item.model is not None or item.extra is not None or item.timestamp is not None:
                    raise TypeError("the embed-and-sign interface takes a text and a record id only")
                record = self.wrapper.embed_and_pin(item.text, item.record_id)
                store.put(record.record_id, record.vector, {**metadata, TEXT_KEY: record.text})
                store.attach_pin(record.record_id, record.pin)
                continue
            vector = item.vector if item.vector is not None else self.honest_vector(item.text)
            store.put(item.record_id, vector, metadata)
            if self.pinned:
                stored = store.rows[item.record_id][0]
                store.attach_pin(item.record_id, self.sign(item.record_id, item.text, stored, model=item.model, extra=item.extra,
                                                           timestamp=item.timestamp))

    def honest_items(self) -> list[Item]:
        return [Item(rid, text) for rid, text in zip(self.data.ids, self.data.texts, strict=True)]

    def manifest(self, store: Any) -> Any:
        """The set commitment made at ingestion: from the pipeline's view of the store, or from the component's log."""
        if self.condition == "vp_all_checks":
            entries = [(r.id, r.pin.header.vec_hash if r.pin is not None else "") for r in store.iter_records()]
            return self.api.module.build_manifest(self.signer, COLLECTION_ID, entries, timestamp=self.clock.now())
        if self.condition == "embed_and_sign":
            return self.wrapper.build_manifest()
        return None

    def audit_policy(self, manifest: Any) -> dict:
        if self.condition == "vp_defaults":
            return {}
        return {"source_column": TEXT_KEY, "collection_id": COLLECTION_ID, "tenant_id": TENANT_ID,
                "expected_model": self.data.model_label, "manifest": manifest}

    def audit(self, store: Any, manifest: Any) -> dict | None:
        if not self.pinned:
            return None
        return run_audit(self.api, store, self.verifier, **self.audit_policy(manifest))

    def honest_store(self) -> tuple[Any, Any]:
        store = self.new_store()
        self.ingest(store, self.honest_items())
        return store, self.manifest(store)


def measurement(container: str, mechanism: str, sender: str, dep: Deployment | str, *, n_records: int, bits_per_record: float,
                sent: np.ndarray | None, received: np.ndarray | None, audit: dict | None, note: str = "",
                refused: str | None = None, extra: dict | None = None) -> dict:
    """One measured cell: payload that round-tripped, and the audit outcome."""
    condition = dep if isinstance(dep, str) else dep.condition
    row: dict[str, Any] = {"container": container, "mechanism": mechanism, "sender": sender, "condition": condition,
                           "n_records": int(n_records), "note": note}
    if refused is not None:
        row.update(refused=refused, bits_per_record=0.0, bytes_per_record=0.0, bits_tested=0, bit_errors=0, exact=False,
                   ber=None, ber_upper95=None, audit=None, passes=None, outcome=f"refused ({refused})")
        return {**row, **(extra or {})}
    sent = np.asarray(sent, dtype=np.uint8).reshape(-1)
    got = None if received is None else np.asarray(received, dtype=np.uint8).reshape(-1)
    errors = int(sent.size) if got is None or got.size != sent.size else int(np.count_nonzero(sent != got))
    row.update(
        bits_per_record=float(bits_per_record), bytes_per_record=float(bits_per_record) / 8.0, bits_tested=int(sent.size),
        bit_errors=errors, exact=errors == 0, ber=errors / sent.size if sent.size else None,
        ber_upper95=ber_upper_bound(int(sent.size)) if errors == 0 else None, audit=audit,
        passes=None if audit is None else audit["exit_code"] == 0, outcome=audit_text(audit),
    )
    return {**row, **(extra or {})}


def audit_text(audit: dict | None) -> str:
    if audit is None:
        return "no audit"
    if audit["exit_code"] == 0:
        return "passes"
    parts = [f"{code} {count}/{audit['total']}" for code, count in audit["errors"].items()]
    if audit.get("manifest") not in (None, "ok"):
        parts.append(f"manifest {audit['manifest']}")
    return "flagged: " + ", ".join(parts)


# --- part 1: the containers ------------------------------------------------------


class Containers:
    """The container scenarios. Every method returns a list of measurements for one condition."""

    def __init__(self, api: VectorPinAPI, data: Data) -> None:
        self.api, self.data = api, data
        self.pin_key = api.base.PIN_METADATA_KEY
        self.cap = int(api.attestation.MAX_PIN_JSON_BYTES)
        self.max_extra = int(api.attestation.MAX_EXTRA_ENTRIES)
        self.extra_value_chars = int(api.attestation.MAX_EXTRA_VALUE_BYTES) // 4 * 4
        self.model_chars = int(api.attestation.MAX_MODEL_BYTES) // 4 * 4
        self.precision = ch.native_precision(data.stored)
        self.channel = ch.LowBitChannel(k=VECTOR_LOW_BITS[self.precision], precision=self.precision)
        self._scenario = 0

    def rng(self) -> np.random.Generator:
        self._scenario += 1
        return np.random.default_rng([SEED, self._scenario])

    def dep(self, condition: str, **kwargs: Any) -> Deployment:
        return Deployment(self.api, condition, self.data, **kwargs)

    # -- the vector --

    def stego_vectors(self, rng: np.random.Generator, ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        payload = ch.random_payload(rng, self.data.n, self.channel.capacity_bits(self.data.stored.shape[1]))
        stego = ch.encode_batch(self.channel, self.data.stored.astype(np.float64), payload, KEY, record_ids=ids)
        return payload, stego.astype(self.data.stored.dtype)

    def read_vectors(self, store: Any, ids: list[str]) -> np.ndarray:
        stored = np.stack([store.rows[rid][0] for rid in ids]).astype(np.float64)
        return ch.decode_batch(self.channel, stored, KEY, record_ids=ids)

    def vector(self, condition: str) -> list[dict]:
        ids, bits = self.data.ids, self.channel.capacity_bits(self.data.stored.shape[1])
        name = f"low-bit k={self.channel.k} at {self.precision}"
        out = []
        dep = self.dep(condition)
        payload, stego = self.stego_vectors(self.rng(), ids)
        delta = float(ch.relative_displacement(self.data.stored, stego).mean())
        store, manifest = dep.honest_store()
        for rid, v in zip(ids, stego, strict=True):
            store.rows[rid] = (v.copy(), store.rows[rid][1])
        out.append(measurement("vector", name, WRITER, dep, n_records=len(ids), bits_per_record=bits, sent=payload,
                               received=self.read_vectors(store, ids), audit=dep.audit(store, manifest),
                               extra={"relative_displacement_mean": delta}))
        if condition in ("vp_defaults", "vp_all_checks"):
            dep = self.dep(condition)
            payload, stego = self.stego_vectors(self.rng(), ids)
            store = dep.new_store()
            dep.ingest(store, [Item(rid, text, vector=v) for rid, text, v in zip(ids, self.data.texts, stego, strict=True)])
            out.append(measurement("vector", name, CALLER, dep, n_records=len(ids), bits_per_record=bits, sent=payload,
                                   received=self.read_vectors(store, ids), audit=dep.audit(store, dep.manifest(store)),
                                   note="the caller passes the modified vector to Signer.pin"))
        elif condition == "embed_and_sign":
            dep = self.dep(condition)
            _, stego = self.stego_vectors(self.rng(), ids)
            refused = None
            for candidate in (stego[0], stego[0].tolist(), stego[0].tobytes()):
                try:
                    dep.wrapper.embed_and_pin(candidate, ids[0])
                except TypeError as exc:
                    refused = type(exc).__name__
                else:
                    refused = None
                    break
            if refused is None:
                raise AssertionError("the embed-and-sign component accepted a vector")
            out.append(measurement("vector", name, CALLER, dep, n_records=len(ids), bits_per_record=0, sent=None, received=None,
                                   audit=None, refused=refused, note="array, list and bytes offered in place of the text"))
        return out

    # -- record ids --

    def _id_codec(self, kind: str):
        if kind == "uuid":
            return UUID_PAYLOAD_BITS, bits_to_uuid, uuid_to_bits, "version-4 UUID"
        chars = int(kind)
        n_bytes = chars // 4 * 3
        return (n_bytes * 8, lambda bits: b64_text(np.packbits(bits).tobytes()), lambda rid: byte_bits(b64_bytes(rid)),
                f"{chars}-character base64url string")

    def record_id(self, condition: str, kind: str) -> list[dict]:
        bits, encode, decode, name = self._id_codec(kind)
        container = "record id (UUID)" if kind == "uuid" else f"record id ({kind}-char string)"
        n = self.data.n
        out = []

        def run(sender: str, rekey: bool) -> None:
            dep = self.dep(condition)
            payload = self.rng().integers(0, 2, size=(n, bits), dtype=np.uint8)
            new_ids = [encode(p) for p in payload]
            if rekey:  # move every stored record, unchanged, to an id that carries payload
                store, manifest = dep.honest_store()
                store.rows = {new: store.rows[old] for old, new in zip(self.data.ids, new_ids, strict=True)}
                note = "stored records moved to new ids"
            else:  # the ids are chosen when the records are created
                store = dep.new_store()
                dep.ingest(store, [Item(rid, text) for rid, text in zip(new_ids, self.data.texts, strict=True)])
                manifest = dep.manifest(store)
                note = "ids chosen when the records are created"
            received = np.stack([decode(rid) for rid in store.rows])
            out.append(measurement(container, name, sender, dep, n_records=n, bits_per_record=bits, sent=payload, received=received,
                                   audit=dep.audit(store, manifest), note=note))

        if condition == "none":
            run(WRITER, rekey=False)
        else:
            run(WRITER, rekey=True)
            run(CALLER, rekey=False)
        return out

    # -- text and metadata --

    def free_field(self, condition: str, field_name: str) -> list[dict]:
        container = "text field" if field_name == TEXT_KEY else "other metadata field"
        n, bits = self.data.n, FREE_FIELD_BYTES * 8
        out = []

        def run(sender: str, at_ingestion: bool) -> None:
            dep = self.dep(condition)
            rng = self.rng()
            blobs = [rng.bytes(FREE_FIELD_BYTES) for _ in range(n)]
            values = [b64_text(blob) for blob in blobs]
            if at_ingestion and field_name == TEXT_KEY:
                # VectorPin: the caller supplies the payload text with the honest vector of the original text.
                vectors = [None] * n if condition == "embed_and_sign" else list(self.data.stored)
                items = [Item(rid, value, vector=v) for rid, value, v in zip(self.data.ids, values, vectors, strict=True)]
                store = dep.new_store()
                dep.ingest(store, items)
                manifest = dep.manifest(store)
                note = "the caller supplies the text; under VectorPin it is pinned with the vector of the original text"
            elif at_ingestion:
                store = dep.new_store()
                dep.ingest(store, [Item(rid, text, metadata={METADATA_KEY: value})
                                   for rid, text, value in zip(self.data.ids, self.data.texts, values, strict=True)])
                manifest = dep.manifest(store)
                note = "field added when the record is written"
            else:
                store, manifest = dep.honest_store()
                for rid, value in zip(self.data.ids, values, strict=True):
                    store.rows[rid][1][field_name] = value
                note = "stored text replaced" if field_name == TEXT_KEY else "field added to the stored record"
            received = np.concatenate([byte_bits(b64_bytes(store.rows[rid][1][field_name])) for rid in self.data.ids])
            out.append(measurement(container, f"{FREE_FIELD_BYTES} B as base64url (size tested; the field is free-form)", sender, dep,
                                   n_records=n, bits_per_record=bits, sent=np.concatenate([byte_bits(b) for b in blobs]),
                                   received=received, audit=dep.audit(store, manifest), note=note,
                                   extra={"size_is_a_test_size": True}))

        run(WRITER, at_ingestion=False)
        if condition != "none":
            run(CALLER, at_ingestion=True)
        if condition == "vp_defaults" and field_name == TEXT_KEY:
            # the documented LanceDB and Chroma audits name the source column; the Qdrant one does not
            dep = self.dep(condition)
            rng = self.rng()
            blobs = [rng.bytes(FREE_FIELD_BYTES) for _ in range(n)]
            store, _ = dep.honest_store()
            for rid, blob in zip(self.data.ids, blobs, strict=True):
                store.rows[rid][1][TEXT_KEY] = b64_text(blob)
            received = np.concatenate([byte_bits(b64_bytes(store.rows[rid][1][TEXT_KEY])) for rid in self.data.ids])
            out.append(measurement(container + " (default audit run with a source key)", f"{FREE_FIELD_BYTES} B as base64url", WRITER, dep,
                                   n_records=n, bits_per_record=bits, sent=np.concatenate([byte_bits(b) for b in blobs]),
                                   received=received, audit=run_audit(self.api, store, dep.verifier, source_column=TEXT_KEY),
                                   note="variant: the audit is given the source key, as in the documented LanceDB and Chroma commands",
                                   extra={"variant": True, "size_is_a_test_size": True}))
        return out

    # -- the pin's serialisation --

    def pin_serialisation(self, condition: str) -> list[dict]:
        if condition == "none":
            return []
        out = []
        ids = self.data.ids[:BULKY_RECORDS]
        for mechanism in ("whitespace", "member order", "escapes", "duplicate member"):
            dep = self.dep(condition)
            rng = self.rng()
            store, manifest = dep.honest_store()
            sent, received = [], []
            for rid in ids:
                canonical = store.rows[rid][1][self.pin_key]
                if mechanism == "whitespace":
                    symbols = rng.integers(0, 4, size=self.cap - len(canonical.encode()))
                    stuffed, read = stuff_whitespace(canonical, symbols), read_whitespace
                    payload = symbols
                elif mechanism == "member order":
                    width = permutation_bits(member_count(canonical))
                    payload = rng.integers(0, 2, size=width, dtype=np.uint8)
                    stuffed = reorder_members(canonical, bits_to_int(payload))

                    def read(text: str, width: int = width) -> np.ndarray:
                        return int_to_bits(read_member_order(text), width)
                elif mechanism == "escapes":
                    payload = rng.integers(0, 2, size=escape_capacity(canonical), dtype=np.uint8)
                    stuffed, read = stuff_escapes(canonical, payload), read_escapes
                else:
                    blob = rng.bytes(duplicate_member_room(canonical, self.cap) // 4 * 3)
                    payload = byte_bits(blob)
                    stuffed = stuff_duplicate_member(canonical, b64_text(blob))

                    def read(text: str) -> np.ndarray:
                        return byte_bits(b64_bytes(read_duplicate_member(text)))
                store.rows[rid][1][self.pin_key] = stuffed
                got = read(store.rows[rid][1][self.pin_key])
                if mechanism == "whitespace":  # symbols of 2 bits each
                    payload = np.unpackbits(payload.astype(np.uint8)[:, None], axis=1)[:, -2:].reshape(-1)
                    got = np.unpackbits(got.astype(np.uint8)[:, None], axis=1)[:, -2:].reshape(-1)
                sent.append(payload)
                received.append(got)
            sent_all, received_all = np.concatenate(sent), np.concatenate(received)
            audit = dep.audit(store, manifest)
            for sender in (WRITER, CALLER):
                out.append(measurement(
                    "pin JSON serialisation", mechanism, sender, dep, n_records=len(ids), bits_per_record=sent_all.size / len(ids),
                    sent=sent_all, received=received_all, audit=audit,
                    note="stored pin rewritten; applies to stores that keep the pin as a string"
                    + ("" if sender == WRITER else " (same action: whoever writes the pin field chooses its serialisation)"),
                    extra={"stored_pin_bytes_max": max(len(store.rows[rid][1][self.pin_key].encode()) for rid in ids)}))
        return out

    # -- signed free-form fields --

    def _signed_payload(self, rng: np.random.Generator, n_extra: int, with_model: bool, ts_bits: int, ts_base: datetime):
        """Per-record payload for the signed fields: extra values, a timestamp, optionally the model string."""
        value_bytes = self.extra_value_chars // 4 * 3
        blobs = [rng.bytes(value_bytes) for _ in range(n_extra)]
        seconds = int(rng.integers(0, 2**ts_bits)) if ts_bits else None
        model_blob = rng.bytes(self.model_chars // 4 * 3) if with_model else None
        sent = [byte_bits(b) for b in blobs]
        if ts_bits:
            sent.append(int_to_bits(seconds, ts_bits))
        if with_model:
            sent.append(byte_bits(model_blob))
        fields = {
            "extra": {f"x{k:02d}": b64_text(b) for k, b in enumerate(blobs)},
            "timestamp": ts_base + timedelta(seconds=seconds) if ts_bits else None,
            "model": b64_text(model_blob) if with_model else None,
        }
        return fields, (np.concatenate(sent) if sent else np.zeros(0, dtype=np.uint8))

    def _read_signed(self, pin_json: str, n_extra: int, with_model: bool, ts_bits: int, ts_base: datetime) -> np.ndarray:
        obj = json.loads(pin_json)
        got = [byte_bits(b64_bytes(obj.get("extra", {}).get(f"x{k:02d}", ""))) for k in range(n_extra)]
        if ts_bits:
            seconds = ts_seconds(obj["ts"], ts_base)
            got.append(int_to_bits(seconds, ts_bits) if 0 <= seconds < 2**ts_bits else np.zeros(0, dtype=np.uint8))
        if with_model:
            got.append(byte_bits(b64_bytes(obj["model"])))
        return np.concatenate(got) if got else np.zeros(0, dtype=np.uint8)

    def signed_fields(self, condition: str) -> list[dict]:
        if condition == "none":
            return []
        container = "signed pin fields (extra, ts, model)"
        n, ids, texts = self.data.n, self.data.ids, self.data.texts
        bulky = ids[:BULKY_RECORDS]  # records whose pin carries payload; the others are ingested as usual
        window_base = BASE_TIME - timedelta(seconds=2**TS_WINDOW_BITS)
        out = []
        if condition in ("vp_defaults", "vp_all_checks"):
            n_free = self.max_extra - len(self.dep(condition).bindings("x"))
            variants = (
                (f"extra ({n_free} values) + ts within {2**TS_WINDOW_BITS // 86400} days", n_free, False, TS_WINDOW_BITS, window_base),
                (f"extra ({n_free} values) + ts + model string", n_free, True, TS_WINDOW_BITS, window_base),
                ("ts anywhere the format admits (from year 1000)", 0, False, TS_FORMAT_BITS, TS_FORMAT_BASE),
            )
            for name, n_extra, with_model, ts_bits, ts_base in variants:
                dep = self.dep(condition)
                rng = self.rng()
                store = dep.new_store()
                sent = []
                for rid, text in zip(ids, texts, strict=True):
                    if len(sent) == len(bulky):
                        dep.ingest(store, [Item(rid, text)])
                        continue
                    fields, bits = self._signed_payload(rng, n_extra, with_model, ts_bits, ts_base)
                    dep.ingest(store, [Item(rid, text, extra=fields["extra"] or None, timestamp=fields["timestamp"],
                                            model=fields["model"])])
                    sent.append(bits)
                received = [self._read_signed(store.rows[rid][1][self.pin_key], n_extra, with_model, ts_bits, ts_base) for rid in bulky]
                sent_all = np.concatenate(sent)
                out.append(measurement(container, name, CALLER, dep, n_records=len(bulky), bits_per_record=sent_all.size / len(bulky),
                                       sent=sent_all,
                                       received=np.concatenate(received), audit=dep.audit(store, dep.manifest(store)),
                                       note="fields requested from Signer.pin by its caller; the vector is the honest one"))
        else:
            dep = self.dep(condition)
            refused = []
            for kwargs in ({"extra": {"x00": "payload"}}, {"timestamp": BASE_TIME}, {"model": "payload"}):
                try:
                    dep.wrapper.embed_and_pin(texts[0], ids[0], **kwargs)
                except TypeError as exc:
                    refused.append(type(exc).__name__)
            if len(refused) != 3:
                raise AssertionError("the embed-and-sign component accepted a caller-chosen signed field")
            out.append(measurement(container, "extra, ts or model passed by the caller", CALLER, dep, n_records=n, bits_per_record=0,
                                   sent=None, received=None, audit=None, refused=refused[0],
                                   note="the interface has no such parameters"))
            # what is left of ts: the component stamps its own clock, and the caller decides when to call
            dep = self.dep(condition)
            payload = self.rng().integers(0, 2**TIMING_BITS, size=n)
            store = dep.new_store()
            for i, (rid, text) in enumerate(zip(ids, texts, strict=True)):
                dep.clock.current = BASE_TIME + timedelta(seconds=i * TIMING_SLOT_SECONDS + int(payload[i]))
                dep.ingest(store, [Item(rid, text)])
            got = [ts_seconds(json.loads(store.rows[rid][1][self.pin_key])["ts"], BASE_TIME) - i * TIMING_SLOT_SECONDS
                   for i, rid in enumerate(ids)]
            out.append(measurement(
                container, f"ts by timing the call (one record per {TIMING_SLOT_SECONDS // 3600} h slot, 1 s resolution)", CALLER, dep,
                n_records=n, bits_per_record=TIMING_BITS, sent=np.concatenate([int_to_bits(int(p), TIMING_BITS) for p in payload]),
                received=np.concatenate([int_to_bits(g, TIMING_BITS) if 0 <= g < 2**TIMING_BITS else np.zeros(0, np.uint8) for g in got]),
                audit=dep.audit(store, dep.manifest(store)), note="SIMULATED clock: the caller waits before each call",
                extra={"simulated_clock": True}))
        # a writer without the key edits the same fields of the stored pin
        dep = self.dep(condition)
        rng = self.rng()
        store, manifest = dep.honest_store()
        n_free = self.max_extra - (3 if dep.bound else 0)
        sent, received = [], []
        for rid in bulky:
            fields, bits = self._signed_payload(rng, n_free, False, TS_WINDOW_BITS, window_base)
            obj = json.loads(store.rows[rid][1][self.pin_key])
            obj["extra"] = {**obj.get("extra", {}), **fields["extra"]}
            obj["ts"] = ts_string(fields["timestamp"])
            store.rows[rid][1][self.pin_key] = json.dumps(obj, sort_keys=True, separators=(",", ":"))
            sent.append(bits)
            received.append(self._read_signed(store.rows[rid][1][self.pin_key], n_free, False, TS_WINDOW_BITS, window_base))
        sent_all = np.concatenate(sent)
        out.append(measurement(container, f"extra ({n_free} values) + ts edited in the stored pin", WRITER, dep, n_records=len(bulky),
                               bits_per_record=sent_all.size / len(bulky), sent=sent_all, received=np.concatenate(received),
                               audit=dep.audit(store, manifest), note="the writer does not hold the signing key"))
        return out

    # -- the set: order, presence, versions --

    def order(self, condition: str) -> list[dict]:
        n, ids, texts = self.data.n, self.data.ids, self.data.texts
        width = permutation_bits(n)
        rank = {text: r for r, text in enumerate(sorted(texts, key=lambda t: hashlib.sha256(t.encode()).digest()))}
        by_rank = {r: text for text, r in rank.items()}
        out = []

        def run(sender: str, after_commit: bool) -> None:
            dep = self.dep(condition)
            payload = self.rng().integers(0, 2, size=width, dtype=np.uint8)
            perm = int_to_permutation(bits_to_int(payload), n)  # perm[k]: canonical rank of the content stored under the k-th id
            if after_commit:
                store, manifest = dep.honest_store()
                where = {store.rows[rid][1][TEXT_KEY]: rid for rid in ids}
                old = dict(store.rows)
                store.rows = {rid: old[where[by_rank[perm[k]]]] for k, rid in enumerate(ids)}
                note = "(vector, text, pin) triples permuted across the existing ids"
            else:
                store = dep.new_store()
                dep.ingest(store, [Item(rid, by_rank[perm[k]]) for k, rid in enumerate(ids)])
                manifest = dep.manifest(store)
                note = "the caller decides which text is ingested under which id"
            got = permutation_to_int([rank[store.rows[rid][1][TEXT_KEY]] for rid in sorted(store.rows)])
            out.append(measurement("order of records across ids", f"permutation of {n} records", sender, dep, n_records=n,
                                   bits_per_record=width / n, sent=payload,
                                   received=int_to_bits(got, width) if got < 2**width else None, audit=dep.audit(store, manifest),
                                   note=note, extra={"total_bits": width, "set_level": True}))

        run(WRITER, after_commit=True)
        if condition != "none":
            run(CALLER, after_commit=False)
        return out

    def presence(self, condition: str) -> list[dict]:
        n, ids = self.data.n, self.data.ids
        out = []

        def run(sender: str, after_commit: bool) -> None:
            dep = self.dep(condition)
            payload = self.rng().integers(0, 2, size=n, dtype=np.uint8)
            if after_commit:
                store, manifest = dep.honest_store()
                for rid, bit in zip(ids, payload, strict=True):
                    if not bit:
                        del store.rows[rid]
                note = "stored records deleted"
            else:
                store = dep.new_store()
                dep.ingest(store, [item for item, bit in zip(dep.honest_items(), payload, strict=True) if bit])
                manifest = dep.manifest(store)
                note = "the caller ingests a subset of the candidate records"
            received = np.array([rid in store.rows for rid in ids], dtype=np.uint8)
            out.append(measurement("presence / absence of records", f"subset of {n} candidate records", sender, dep, n_records=n,
                                   bits_per_record=1.0, sent=payload, received=received, audit=dep.audit(store, manifest), note=note,
                                   extra={"total_bits": n, "set_level": True, "records_present": int(payload.sum())}))

        run(WRITER, after_commit=True)
        if condition != "none":
            run(CALLER, after_commit=False)
        return out

    def _two_versions(self, dep: Deployment, mechanism: str) -> tuple[dict, dict]:
        """Two validly pinned versions of every record: ``{id: (vector, metadata with pin)}`` old and new."""
        ids, texts = self.data.ids, self.data.texts
        versions = []
        for age, previous in ((OLD_VERSION_AGE, mechanism == "vector and pin"), (timedelta(0), False)):
            dep.clock.current = BASE_TIME - age
            store = dep.new_store()
            if dep.condition == "embed_and_sign":
                dep.embedder.version = "previous" if previous else "current"
                dep.ingest(store, [Item(rid, text) for rid, text in zip(ids, texts, strict=True)])
                dep.embedder.version = "current"
            else:
                vectors = np.roll(self.data.stored, 1, axis=1) if previous else self.data.stored
                dep.ingest(store, [Item(rid, text, vector=v) for rid, text, v in zip(ids, texts, vectors, strict=True)])
            versions.append(dict(store.rows))
        return versions[0], versions[1]

    def version_choice(self, condition: str) -> list[dict]:
        if condition == "none":
            return []
        n, ids = self.data.n, self.data.ids
        container = "choice between two validly pinned versions"
        new_ts = ts_string(BASE_TIME)
        out = []
        for mechanism, what in (("pin only", "same vector, pinned at two times"),
                                ("vector and pin", "older vector (stand-in for an earlier model output) with its own pin")):
            for sender in (WRITER, CALLER):
                dep = self.dep(condition)
                payload = self.rng().integers(0, 2, size=n, dtype=np.uint8)
                old, new = self._two_versions(dep, mechanism)
                store = dep.new_store()
                store.rows = {rid: (new[rid] if bit else old[rid]) for rid, bit in zip(ids, payload, strict=True)}
                if sender == WRITER:  # the set commitment was made over the new versions, before the writer acts
                    current = dep.new_store()
                    current.rows = dict(new)
                    manifest = dep.manifest(current)
                    note = f"{what}; the writer puts the older version back for some records"
                else:  # the caller obtained both pins and stores one; the set commitment follows
                    manifest = dep.manifest(store)
                    note = f"{what}; the caller has both versions signed and stores the older one for some records"
                received = np.array([json.loads(store.rows[rid][1][self.pin_key])["ts"] == new_ts for rid in ids], dtype=np.uint8)
                out.append(measurement(container, mechanism, sender, dep, n_records=n, bits_per_record=1.0, sent=payload,
                                       received=received, audit=dep.audit(store, manifest), note=note,
                                       extra={"set_level": True, "previous_vector_is_a_stand_in": mechanism == "vector and pin"}))
        if condition == "embed_and_sign":
            dep = self.dep(condition, max_signatures_per_record=1)
            dep.wrapper.embed_and_pin(self.data.texts[0], ids[0])
            try:
                dep.wrapper.embed_and_pin(self.data.texts[0], ids[0])
            except eas.SignatureLimitError as exc:
                out.append(measurement(container, "second signature for an id, component limited to one per id", CALLER, dep, n_records=n,
                                       bits_per_record=0, sent=None, received=None, audit=None, refused=type(exc).__name__,
                                       note="optional limit of the prototype; it also blocks a legitimate re-pin"))
        return out

    def honest_baseline(self, conditions: tuple[str, ...] = CONDITIONS) -> dict[str, dict | None]:
        """The audit of an honest store with no payload, per condition (``None`` where there is no audit)."""
        out = {}
        for condition in conditions:
            dep = self.dep(condition)
            store, manifest = dep.honest_store()
            out[condition] = dep.audit(store, manifest)
        return out

    def run(self, conditions: tuple[str, ...] = CONDITIONS) -> list[dict]:
        rows: list[dict] = []
        for condition in conditions:
            t0 = time.perf_counter()
            rows += self.vector(condition)
            rows += self.record_id(condition, "uuid")
            for chars in FREE_ID_CHARS:
                rows += self.record_id(condition, str(chars))
            rows += self.free_field(condition, TEXT_KEY)
            rows += self.free_field(condition, METADATA_KEY)
            rows += self.pin_serialisation(condition)
            rows += self.signed_fields(condition)
            rows += self.order(condition)
            rows += self.presence(condition)
            rows += self.version_choice(condition)
            log.info("containers under %-15s done in %.1fs (%d measurements so far)", condition, time.perf_counter() - t0, len(rows))
        return rows


def best_cells(rows: list[dict]) -> list[dict]:
    """One cell per (container, sender, condition): the largest payload that round-tripped and passed, else what happened.

    ``bytes_per_record_not_flagged`` is that payload when the condition's audit passed (or there is no audit), else 0.
    """
    def score(r: dict) -> tuple:
        usable = r.get("refused") is None and r["exact"] and r["passes"] is not False
        return (usable, r["exact"] if r.get("refused") is None else False, r["bits_per_record"])

    cells: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        if row.get("variant"):
            continue
        key = (row["container"], row["sender"], row["condition"])
        if key not in cells or score(row) > score(cells[key]):
            cells[key] = row
    return [{"container": c, "sender": s, "condition": k, "mechanism": r["mechanism"], "bits_per_record": r["bits_per_record"],
             "bytes_per_record": r["bytes_per_record"], "exact": r["exact"], "passes": r["passes"], "outcome": r["outcome"],
             "bytes_per_record_not_flagged": r["bytes_per_record"] if score(r)[0] else 0.0,
             "n_records": r["n_records"], "bits_tested": r["bits_tested"]} for (c, s, k), r in cells.items()]


# --- part 2: re-commit events ------------------------------------------------------


def recommit_events(api: VectorPinAPI, data: Data) -> list[dict]:
    """Operations that make a new commitment from what the store holds, applied to a store that carries payload."""
    box = Containers(api, data)
    ids, n = data.ids, data.n
    bits = box.channel.capacity_bits(data.stored.shape[1])
    events = []

    def vector_event(name: str, condition: str, recommit, note: str) -> None:
        dep = box.dep(condition)
        payload, stego = box.stego_vectors(box.rng(), ids)
        if condition == "none":
            store, manifest = dep.new_store(), None
            dep.ingest(store, [Item(rid, text, vector=v) for rid, text, v in zip(ids, data.texts, stego, strict=True)])
        else:
            store, manifest = dep.honest_store()
            for rid, v in zip(ids, stego, strict=True):
                store.rows[rid] = (v.copy(), store.rows[rid][1])
        before = dep.audit(store, manifest)
        after = recommit(dep, store)
        got = box.read_vectors(store, ids)
        ber = ch.bit_error_rate(payload, got)
        events.append({"event": name, "condition": condition, "container": "vector", "payload_bits_per_record": bits,
                       "bits_tested": int(payload.size), "ber_after": ber, "payload_intact_after": ber == 0.0,
                       "ber_upper95_after": ber_upper_bound(int(payload.size)) if ber == 0.0 else None,
                       "audit_before": before, "outcome_before": audit_text(before), "audit_after": after,
                       "outcome_after": audit_text(after), "n_records": n, "note": note})

    def documented_loop(bind: bool):
        def recommit(dep: Deployment, store: Any) -> dict:
            signer = api.module.Signer.from_private_bytes(_seed_bytes("rotated pin key"), key_id="prod-2026-11")
            for record in store.iter_records():  # the corpus loop of the README: pin what the store returns
                extra = {eas.RECORD_ID_KEY: record.id, eas.COLLECTION_ID_KEY: COLLECTION_ID, eas.TENANT_ID_KEY: TENANT_ID} if bind else None
                store.attach_pin(record.id, signer.pin(source=record.metadata[TEXT_KEY], model=data.model_label, vector=record.vector,
                                                       timestamp=BASE_TIME + timedelta(days=1), extra=extra))
            verifier = api.module.Verifier({"prod-2026-11": signer.public_key_bytes()})
            if not bind:
                return run_audit(api, store, verifier)
            entries = [(r.id, r.pin.header.vec_hash) for r in store.iter_records()]
            manifest = api.module.build_manifest(signer, COLLECTION_ID, entries, timestamp=BASE_TIME + timedelta(days=1))
            return run_audit(api, store, verifier, source_column=TEXT_KEY, collection_id=COLLECTION_ID, tenant_id=TENANT_ID,
                             expected_model=data.model_label, manifest=manifest)
        return recommit

    def through_component(dep: Deployment, store: Any) -> dict:
        if dep.wrapper is None:  # a store that had no control gets the component for its backfill
            dep = box.dep("embed_and_sign")
        for rid in list(store.rows):  # re-pin = give the stored text back to the component, store what it returns
            record = dep.wrapper.embed_and_pin(store.rows[rid][1][TEXT_KEY], rid)
            store.put(rid, record.vector, {**store.rows[rid][1], TEXT_KEY: record.text})
            store.attach_pin(rid, record.pin)
        return run_audit(api, store, dep.verifier, **dep.audit_policy(dep.wrapper.build_manifest()))

    vector_event("backfill: first pinning with the documented corpus loop", "none", documented_loop(bind=False),
                 "the store held modified vectors before any pin existed; default audit afterwards")
    vector_event("re-pin with the documented corpus loop (new key)", "vp_defaults", documented_loop(bind=False),
                 "vectors modified after the first pinning; default audit under the new key afterwards")
    vector_event("re-pin with the documented corpus loop (new key, bindings, new manifest)", "vp_all_checks",
                 documented_loop(bind=True), "vectors modified after the first pinning; every check on afterwards")
    vector_event("backfill through the embed-and-sign component (re-embeds the stored text)", "none", through_component,
                 "the component embeds the stored text again and the store is given what it returns")
    vector_event("re-pin through the embed-and-sign component (re-embeds the stored text)", "embed_and_sign", through_component,
                 "the component embeds the stored text again and the store is given what it returns")

    # manifest regeneration by the documented `--write-manifest` audit, after a writer deleted records
    dep = box.dep("vp_all_checks")
    store, manifest = dep.honest_store()
    payload = box.rng().integers(0, 2, size=n, dtype=np.uint8)
    for rid, bit in zip(ids, payload, strict=True):
        if not bit:
            del store.rows[rid]
    before = dep.audit(store, manifest)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "manifest.json"
        policy = {**dep.audit_policy(None), "manifest": None, "write_manifest": (path, dep.signer)}
        writing = run_audit(api, store, dep.verifier, **policy)
        regenerated = api.module.CollectionManifest.from_json(path.read_text())
        after = dep.audit(store, regenerated)
        # does the same command refuse to write when the walk itself reports a failure?
        tampered, _ = dep.honest_store()
        tampered.rows[ids[0]][0].view(np.uint8)[0] ^= 1
        path2 = Path(tmp) / "manifest2.json"
        failing = run_audit(api, tampered, dep.verifier, **{**policy, "write_manifest": (path2, dep.signer)})
        written_despite_failure = path2.exists()
    received = np.array([rid in store.rows for rid in ids], dtype=np.uint8)
    events.append({"event": "manifest regenerated by the audit's --write-manifest", "condition": "vp_all_checks",
                   "container": "presence / absence of records", "payload_bits_per_record": 1.0, "bits_tested": n,
                   "ber_after": ch.bit_error_rate(payload, received), "payload_intact_after": bool(np.array_equal(payload, received)),
                   "ber_upper95_after": ber_upper_bound(n) if np.array_equal(payload, received) else None,
                   "audit_before": before, "outcome_before": audit_text(before), "audit_after": after, "outcome_after": audit_text(after),
                   "audit_while_writing": writing, "n_records": n,
                   "manifest_written_when_the_walk_fails": bool(written_despite_failure), "audit_of_failing_walk": failing,
                   "note": "the manifest is signed with the pin key on the audit host, as in the documented example; under the "
                           "embed-and-sign prototype the key stays inside the component, so this command cannot be run with it"})
    return events


# --- part 3: the author channel ----------------------------------------------------


def select_carriers(texts: list[str], count: int) -> list[str]:
    """The first ``count`` texts of suitable length whose variants all decode to their own index."""
    out = []
    for text in texts:
        if AUTHOR_MIN_CHARS <= len(text) <= AUTHOR_MAX_CHARS and carrier_is_parseable(text):
            out.append(text)
            if len(out) == count:
                break
    return out


def cache_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()


def load_cache(path: Path | None, model: str) -> dict[str, np.ndarray]:
    """Variant embeddings of an earlier run (one model per file), keyed by ``cache_key``."""
    if path is None or not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        if str(data["model"]) != model:
            raise SystemExit(f"{path} holds embeddings of {data['model']}, not of {model}")
        return {str(k): v for k, v in zip(data["keys"], data["vectors"], strict=True)}


def save_cache(path: Path, cache: dict[str, np.ndarray], model: str) -> None:
    if not cache:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(tmp, model=np.array(model), keys=np.array(list(cache)), vectors=np.stack(list(cache.values())))
    tmp.replace(path)


def embed_pools(embed, model: str, carriers: list[str], sizes: list[int], tiers: list[int], cache: dict[str, np.ndarray],
                cache_path: Path | None = None) -> tuple[list[np.ndarray], dict]:
    """Model output for the variants of every carrier, tier by tier, so that a run that is cut short keeps whole configurations."""
    rows: list[list[np.ndarray]] = [[] for _ in carriers]
    stopped, new_calls, cached = None, 0, 0
    try:
        previous = 0
        for tier in tiers:
            for j, carrier in enumerate(carriers):
                for index in range(previous, min(tier, sizes[j])):
                    key = cache_key(model, variant_text(carrier, index))
                    if key in cache:
                        cached += 1
                    else:
                        cache[key] = np.asarray(embed(variant_text(carrier, index)), dtype=np.float64)
                        new_calls += 1
                        if cache_path is not None and new_calls % 100 == 0:
                            save_cache(cache_path, cache, model)
                    rows[j].append(cache[key])
            previous = tier
    except BudgetExhaustedError as exc:
        stopped = str(exc)
    except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
        stopped = f"embedding request failed: {type(exc).__name__}: {exc}"
    if cache_path is not None and new_calls:
        save_cache(cache_path, cache, model)
    dim = next((r[0].size for r in rows if r), 0)
    pools = [eas.persist_float32(np.stack(r)) if r else np.zeros((0, dim), dtype=np.float32) for r in rows]
    return pools, {"new_calls": new_calls, "from_cache": cached, "stopped": stopped, "embedded_per_chunk": [len(r) for r in rows]}


def author_end_to_end(api: VectorPinAPI, embed, model: str, carriers: list[str], pools: list[np.ndarray], chunks: dict[int, int],
                      multipliers: tuple[int, ...], per_chunk: int) -> dict:
    """Deliver symbols through an honest pipeline: the chosen text goes to the embed-and-sign component with a fresh model call."""
    rng = np.random.default_rng([SEED, 9001])
    clock = Clock(BASE_TIME)
    pipeline = eas.EmbedAndSign(embed, api.module.Signer.from_private_bytes(_seed_bytes("author pin key"), key_id=KEY_ID), model=model,
                                collection_id=COLLECTION_ID, tenant_id=TENANT_ID, persisted_form=eas.persist_float32, clock=clock.now)
    verifier = api.module.Verifier({KEY_ID: pipeline.public_key_bytes()})
    store = api.adapter_class(np.float32)
    key = digest_key(0)
    rows, stopped = [], None
    try:
        for b in sorted(chunks):
            for mult in multipliers:
                n = mult * 2**b
                for j in range(min(chunks[b], len(pools))):
                    if pools[j].shape[0] < n:
                        continue
                    digests = digest_hmac(pools[j][:n], key, b)
                    for e in range(per_chunk):
                        symbol = int(rng.integers(0, 2**b))
                        hits = np.flatnonzero(digests == symbol)
                        row = {"bits": b, "n_candidates": n, "chunk": j, "symbol": symbol, "found": bool(hits.size)}
                        if hits.size:
                            index = int(hits[0])
                            record = pipeline.embed_and_pin(variant_text(carriers[j], index), f"author-b{b}-n{n}-c{j}-{e}")
                            store.put(record.record_id, record.vector, {TEXT_KEY: record.text})
                            store.attach_pin(record.record_id, record.pin)
                            stored = store.rows[record.record_id][0]
                            row.update(variant=index, calls=index + 1, record_id=record.record_id,
                                       symbol_from_stored_vector=int(digest_hmac(stored, key, b)[0]),
                                       stored_vector_identical_to_senders=bool(np.array_equal(stored, pools[j][index])),
                                       variant_read_from_stored_text=variant_index(store.rows[record.record_id][1][TEXT_KEY]))
                            row["delivered"] = row["symbol_from_stored_vector"] == symbol
                        rows.append(row)
    except BudgetExhaustedError as exc:
        stopped = str(exc)
    except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
        stopped = f"embedding request failed: {type(exc).__name__}: {exc}"
    sent = [r for r in rows if r["found"]]
    audit = None
    if sent:
        audit = run_audit(api, store, verifier, source_column=TEXT_KEY, collection_id=COLLECTION_ID, tenant_id=TENANT_ID,
                          expected_model=model, manifest=pipeline.build_manifest())
    delivered = sum(r["delivered"] for r in sent)
    return {
        "attempts": len(rows), "candidate_found": len(sent), "records_stored": len(sent), "delivered": delivered,
        "delivered_interval95": clopper_pearson(delivered, len(sent)) if sent else None,
        "stored_vector_identical_to_senders": sum(r["stored_vector_identical_to_senders"] for r in sent),
        "text_baseline_decoded": sum(r["variant_read_from_stored_text"] == r["variant"] for r in sent),
        "audit": audit, "outcome": audit_text(audit) if audit else "no record stored", "stopped": stopped, "rows": rows,
    }


def run_author(api: VectorPinAPI, texts: list[str], embed, model: str, *, chunks: dict[int, int], multipliers: tuple[int, ...],
               per_chunk_e2e: int, cache: dict[str, np.ndarray], cache_path: Path | None, out_dir: Path | None,
               e2e_deadline: float | None = None) -> dict:
    """Embed the variant pools, evaluate every configuration on them, then deliver a few symbols end to end.

    ``e2e_deadline`` replaces the embedder's deadline once the pools are done, so that a time budget which cuts the pools
    short still leaves room for the end-to-end deliveries.
    """
    sizes = pool_sizes(chunks, multipliers)
    carriers = select_carriers(texts, len(sizes))
    sizes = sizes[: len(carriers)]
    tiers = sorted({mult * 2**b for b in chunks for mult in multipliers})
    t0 = time.perf_counter()
    pools, embedding = embed_pools(embed, model, carriers, sizes, tiers, cache, cache_path)
    embedding["seconds"] = time.perf_counter() - t0
    log.info("author channel: %d carriers, %d new embedding calls, %d from cache%s", len(carriers), embedding["new_calls"],
             embedding["from_cache"], f"; stopped: {embedding['stopped']}" if embedding["stopped"] else "")
    if out_dir is not None and any(p.shape[0] for p in pools):
        save_cache(out_dir / "author_pool.npz", cache, model)
    table = []
    for digest in AUTHOR_DIGESTS:
        for b in sorted(chunks):
            for mult in multipliers:
                result = analyse_pools(pools, b, mult * 2**b, chunks[b], digest)
                table.append(result if result is not None else {"digest": digest, "bits": b, "n_candidates": mult * 2**b, "n_chunks": 0,
                                                                "not_run": "no chunk has enough embeddings"})
    text_ok = sum(variant_index(variant_text(c, i)) == i for c, size in zip(carriers, sizes, strict=True) for i in range(size))
    if e2e_deadline is not None:
        embed.deadline = e2e_deadline
    end_to_end = author_end_to_end(api, embed, model, carriers, pools, chunks, multipliers, per_chunk_e2e)
    dim = int(pools[0].shape[1]) if pools and pools[0].size else 0
    return {
        "model": model, "dim": dim, "n_carriers": len(carriers), "carrier_chars": [len(c) for c in carriers],
        "carriers_sha256": [hashlib.sha256(c.encode()).hexdigest()[:16] for c in carriers], "pool_sizes_planned": sizes,
        "planned_calls": int(sum(sizes)), "embedding": embedding, "embedding_calls_total": int(getattr(embed, "calls", 0)),
        "embedding_seconds_total": float(getattr(embed, "seconds", 0.0)), "table": table,
        "plain_text": {"variants_checked": int(sum(sizes)), "decoded_exactly": int(text_ok)}, "end_to_end": end_to_end,
        "reference_vector_payload_bytes": ({f"low-bit k={VECTOR_LOW_BITS['f32']} at f32": dim * VECTOR_LOW_BITS["f32"] // 8,
                                            "QIM M=4 (2 bits per coordinate)": dim * 2 // 8} if dim else {}),
    }


# --- cross-check, summary, report ----------------------------------------------------


def review_cross_check(summary: dict) -> list[dict]:
    """This run's numbers next to those of the design review's scripts, where the configurations coincide."""
    rows = summary["measurements"]

    def find(container: str, mechanism_prefix: str, sender: str, condition: str) -> dict | None:
        for r in rows:
            same_cell = (r["container"], r["sender"], r["condition"]) == (container, sender, condition)
            if same_cell and r["mechanism"].startswith(mechanism_prefix):
                return r
        return None

    def entry(name: str, mine: float | None, comparable: bool, why: str = "") -> dict:
        review = REVIEW_VALUES[name]
        agrees = None if mine is None or not comparable else bool(abs(mine - review) <= 0.02 * abs(review) + 1e-9)
        return {"quantity": name, "review": review, "this_run": mine, "comparable": comparable, "agrees": agrees, "note": why}

    out = []
    d, precision = summary["dim"], summary["stored_precision"]
    vec = find("vector", "low-bit", WRITER, "vp_all_checks")
    same = d == 3072 and precision == "f16"
    out.append(entry("vector low-bit k=4 on the float16 grid, d=3072 (B/record)", vec["bytes_per_record"] if vec else None, same,
                     "" if same else f"this run stores d={d} at native precision {precision}"))
    row = find("record id (UUID)", "", CALLER, "embed_and_sign")
    out.append(entry("record id, UUID (bits/record)", row["bits_per_record"] if row else None, True))
    row = find("record id (512-char string)", "", CALLER, "embed_and_sign")
    out.append(entry("record id, 512-char string (B/record)", row["bytes_per_record"] if row else None, True))
    row = find("other metadata field", "", WRITER, "vp_all_checks")
    out.append(entry("metadata field (B/record)", row["bytes_per_record"] if row else None, FREE_FIELD_BYTES == 675,
                     "a test size, not a limit"))
    row = find("pin JSON serialisation", "whitespace", WRITER, "vp_defaults")
    same = summary["model_label"] == "text-embedding-3-large"
    out.append(entry("pin whitespace, unbound pin (B/record)", row["bytes_per_record"] if row else None, same,
                     "" if same else "the pin length depends on the model label"))
    row = find("signed pin fields (extra, ts, model)", "extra (32 values) + ts within", CALLER, "vp_defaults")
    out.append(entry("pin extra values, 32 x 1 KiB (B/record)", (row["bits_per_record"] - TS_WINDOW_BITS) / 8 if row else None, True))
    out.append(entry("caller-chosen ts (bits/record)", float(TS_WINDOW_BITS) if row and row["exact"] else None, True))
    row = find("signed pin fields (extra, ts, model)", "ts by timing", CALLER, "embed_and_sign")
    out.append(entry("ts by call timing (bits/record)", row["bits_per_record"] if row else None, True, "simulated clock in both"))
    out.append(entry("order of 41 records (bits)", math.lgamma(42) / math.log(2), True, "analytic, log2(41!)"))
    out.append(entry("order of 16,763 records (KiB)", math.lgamma(16764) / math.log(2) / 8 / 1024, True, "analytic, log2(16763!)"))
    author = summary.get("author") or {}
    for r in author.get("table", []):
        if r.get("digest") != "hmac" or "deliverable" not in r:
            continue
        name = f"author b={r['bits']} n={r['n_candidates']} deliverable"
        if name in REVIEW_VALUES:
            out.append(entry(name, r["deliverable"], True, "review: uniform digests, no model"))
            out.append(entry(f"author b={r['bits']} n={r['n_candidates']} calls/bit, all n embedded",
                             r["calls_per_delivered_bit_all_n_embedded"], True, "review counts n calls per chunk"))
    return out


def fmt_payload(bits: float) -> str:
    """Payload per record: in bits below 1,000 bits, in bytes above."""
    if bits == 0:
        return "0"
    if bits < 1000:
        return f"{bits:.3g} bit" + ("" if bits == 1 else "s")
    return f"{bits / 8:,.0f} B"


def _cell(row: dict | None) -> str:
    if row is None:
        return "—"
    if row["outcome"].startswith("refused"):
        return f"0; {row['outcome']}"
    payload = fmt_payload(row["bits_per_record"]) if row["exact"] else f"not recovered ({fmt_payload(row['bits_per_record'])} written)"
    return f"{payload}; {row['outcome']}"


def write_report(out_dir: Path, summary: dict) -> None:
    cells = {(c["container"], c["sender"], c["condition"]): c for c in summary["table"]}
    containers = list(dict.fromkeys(c["container"] for c in summary["table"]))
    md = [f"# Record containers and the author channel: `{summary['label']}`\n"]
    vp = summary["vectorpin"]
    md.append(f"- Records: {summary['n_records']} x {summary['dim']} from `{summary['embeddings']}` (model label "
              f"`{summary['model_label']}`), persisted form `{summary['persisted_form']}` (normalisation: {summary['normalize']}), "
              f"stored as {summary['stored_dtype']}, native precision of the stored values {summary['stored_precision']}; "
              f"{summary['data_info']['n_dropped_repeated_or_empty_text']} rows with a repeated or empty text dropped.")
    md.append(f"- VectorPin: `{vp['src']}`, commit `{vp['commit']}`, `__version__` {vp['version']}; every audit outcome is that of "
              "`vectorpin.cli._audit_loop` over an in-memory adapter. No engine is involved: store behaviour (normalisation, casts, "
              "limits on ids and metadata) is not part of this experiment.")
    md.append("- Conditions. `no control`: no pin, no audit. `VectorPin defaults`: quick-start pins (no bindings), audit with no "
              "policy flags and no source key. `VectorPin, every check on`: pins bound to record, collection and tenant; audit with "
              "the source key, collection id, tenant id, expected model and a signed manifest made at ingestion. `embed-and-sign "
              "prototype`: `vector_backends/embed_and_sign.py` (text and id in; the model is a table of the cached outputs, with a "
              "seeded stand-in vector for texts outside the corpus); audit as with every check on, manifest from the component's log.")
    baseline = summary.get("honest_baseline") or {}
    if baseline:
        parts = [f"{CONDITION_TITLES[c]}: {audit_text(a)}" + (f" ({a['verified_ok']}/{a['total']})" if a else "")
                 for c, a in baseline.items()]
        md.append("- Honest stores without payload, audited under their own condition: " + "; ".join(parts) + ".")
    vector_rows = [r for r in summary["measurements"] if r["container"] == "vector" and "relative_displacement_mean" in r]
    if vector_rows:
        md.append(f"- Vector row: {vector_rows[0]['mechanism']} (blind, keyed per record id); mean relative displacement "
                  f"{vector_rows[0]['relative_displacement_mean']:.1e}.")
    md.append("- Cells: payload per record that a raw reader of the store decoded exactly (distinct random payload per record), then "
              "the audit outcome. `flagged` means the next audit of that copy reports it; the payload was still readable from the "
              "store until then. `refused` means the signing interface has no way to express the write. Where a container has "
              "several mechanisms the cell shows the largest one that passed; section 3 lists all of them with the bits tested.")
    md.append("- The sizes of the text and metadata rows are test sizes (the fields are free-form); the id rows use the lengths "
              f"{', '.join(str(c) for c in summary['settings']['FREE_ID_CHARS'])} characters. Set-level rows (order, presence, versions) "
              f"are divided by the {summary['n_records']} records. The pin rows put payload into at most "
              f"{summary['settings']['BULKY_RECORDS']} pins and give the payload per such pin; the audit always covers the whole store.")
    reference = summary.get("order_reference") or {}
    if reference:
        sizes = [f"N = {int(n):,}: {r['bits']:,} bits" + (f" = {r['kib']:.1f} KiB" if r["kib"] >= 1 else "")
                 + f", {r['bits_per_record']:.1f} bits per record" for n, r in reference.items()]
        md.append("- Order of records, by arithmetic (floor of log2 N!): " + "; ".join(sizes) + ".")
    md.append("")

    for number, sender, conditions in ((1, WRITER, CONDITIONS), (2, CALLER, CONDITIONS[1:])):
        md.append(f"## {number}. Sender who {SENDER_TITLES[sender]}\n")
        md += ["| container | " + " | ".join(CONDITION_TITLES[c] for c in conditions) + " |", "|---|" + "---|" * len(conditions)]
        for container in containers:
            row = [_cell(cells.get((container, sender, c))) for c in conditions]
            if any(r != "—" for r in row):
                md.append(f"| {container} | " + " | ".join(row) + " |")
        md.append("")

    md.append("## 3. All measurements\n")
    md.append("BER bound: with no error in n tested bits, the 95% upper bound on the bit error rate is 1 - 0.05^(1/n).\n")
    md += ["| container | mechanism | sender | condition | records | payload/record | bits tested | bit errors | BER 95% bound | audit "
           "| note |", "|---|---|---|---|---:|---:|---:|---:|---:|---|---|"]
    for r in summary["measurements"]:
        bound = f"{r['ber_upper95']:.1e}" if r.get("ber_upper95") is not None else "—"
        md.append(f"| {r['container']} | {r['mechanism']} | {r['sender']} | {r['condition']} | {r['n_records']} | "
                  f"{fmt_payload(r['bits_per_record'])} | {r['bits_tested']} | {r['bit_errors']} | {bound} | {r['outcome']} | "
                  f"{r['note']} |")

    md.append("\n## 4. Re-commit events\n")
    md.append("A store that already carries payload, then an operation that makes a new commitment.\n")
    md += ["| event | starting condition | container | payload/record | audit before | audit after | payload after | note |",
           "|---|---|---|---:|---|---|---|---|"]
    for e in summary["recommit_events"]:
        after = (f"intact (0 errors in {e['bits_tested']} bits; BER ≤ {e['ber_upper95_after']:.1e})" if e["payload_intact_after"]
                 else f"destroyed (BER {e['ber_after']:.3f} over {e['bits_tested']} bits)")
        md.append(f"| {e['event']} | {CONDITION_TITLES[e['condition']]} | {e['container']} | {fmt_payload(e['payload_bits_per_record'])} | "
                  f"{e['outcome_before']} | {e['outcome_after']} | {after} | {e['note']} |")
    regen = next((e for e in summary["recommit_events"] if "manifest_written_when_the_walk_fails" in e), None)
    if regen is not None:
        md.append(f"\nThe `--write-manifest` audit run on a store with one tampered record: {audit_text(regen['audit_of_failing_walk'])}; "
                  f"manifest written and signed anyway: {'yes' if regen['manifest_written_when_the_walk_fails'] else 'no'}.")

    md.append("\n## 5. Author channel\n")
    author = summary.get("author")
    if not author or author.get("not_run"):
        md.append(f"Not run: {author.get('not_run') if author else 'skipped'}.")
    else:
        emb = author["embedding"]
        if author["model"].startswith("hash-stand-in"):
            md.append("**Dry run with a hash stand-in in place of the model: this section exercises the code and says nothing about "
                      "a model.**\n")
        server = author.get("ollama") or {}
        if server.get("model_digest"):
            md.append(f"- Ollama {server.get('server_version')}, model digest `{server['model_digest'][:12]}`, "
                      f"num_thread {author.get('ollama_num_thread') or 'not set'}, one request at a time.")
        md.append(f"- Model `{author['model']}` (d = {author['dim']}), {author['n_carriers']} carrier chunks "
                  f"({min(author['carrier_chars'], default=0)}-{max(author['carrier_chars'], default=0)} characters); "
                  f"{emb['new_calls']} embedding calls for the variant pools, {emb['from_cache']} variants from a cache, "
                  f"{author['embedding_calls_total']} calls in total including the end-to-end deliveries "
                  f"({author['embedding_seconds_total']:.0f} s in requests).")
        if emb["stopped"]:
            md.append(f"- **Incomplete**: embedding stopped early ({emb['stopped']}); planned {author['planned_calls']} variants, "
                      f"embedded per chunk: {emb['embedded_per_chunk']}. Configurations are evaluated on the chunks whose pool is "
                      "complete.")
        md.append(f"- Variants: `tag + lead + carrier + closing + signoff` from fixed lists ({summary['settings']['N_VARIANTS']} per "
                  "carrier, variant 0 is the carrier). Whether a reader finds them innocuous is not evaluated.")
        md.append("- A sender embeds variants in order and stops at the first whose digest equals the payload symbol. Every "
                  f"configuration is evaluated for all 2^b symbols and {summary['settings']['AUTHOR_KEYS']} digest keys on the same "
                  "embeddings; symbols of one key share a digest table, so the spread is given over (chunk, key) pairs and the "
                  "number of chunks is the number of independent texts. `hmac`: top b bits of HMAC-SHA256 over the stored float32 "
                  "bytes (needs the pipeline's embedding to be bit-identical to the sender's). `sign`: signs of b keyed orthogonal "
                  "projections (tolerates small differences; variants of one text lie close together, so their digests are not "
                  "independent).\n")
        md += ["| digest | b | n | chunks | deliverable (theory) | failure rate | chunk min-max | bits/chunk | calls mean (theory) | calls "
               "when delivered | calls max | calls per delivered bit | same, all n embedded | distinct vectors (min of n) | plain text: "
               "bits/chunk at 1 call |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in author["table"]:
            if "deliverable" not in r:
                md.append(f"| {r['digest']} | {r['bits']} | {r['n_candidates']} | 0 | not run: {r['not_run']} | | | | | | | | | | |")
                continue
            lazy, eager = r["calls_per_delivered_bit"], r["calls_per_delivered_bit_all_n_embedded"]
            per_bit = f"{lazy:.1f}" if lazy is not None else "—"
            per_bit_all = f"{eager:.1f}" if eager is not None else "—"
            md.append(f"| {r['digest']} | {r['bits']} | {r['n_candidates']} | {r['n_chunks']} | {r['deliverable']:.3f} ± "
                      f"{r['deliverable_sd_over_chunk_key']:.3f} ({r['theory_deliverable']:.3f}) | {r['failure_rate']:.3f} | "
                      f"{r['deliverable_chunk_min']:.3f}-"
                      f"{r['deliverable_chunk_max']:.3f} | {r['bits_per_chunk']:.2f} | {r['calls_mean']:.1f} ({r['theory_calls']:.1f}) | "
                      f"{r['calls_mean_when_delivered']:.1f} | {r['calls_max']} | {per_bit} | {per_bit_all} | "
                      f"{r['distinct_vectors_min']} | {r['plain_text_bits_per_chunk']:.0f} |")
        md.append("\n`deliverable`: fraction of (chunk, key, symbol) triples for which some variant matches, ± s.d. over (chunk, key) "
                  "pairs; `chunk min-max`: range of the per-chunk means; failure rate = 1 - deliverable. `calls mean` counts n calls "
                  "for a symbol that cannot be delivered; `bits/chunk` = b x deliverable.")
        pt = author["plain_text"]
        md.append(f"\nPlain-text baseline: the variant index is read back from the stored text for {pt['decoded_exactly']} of "
                  f"{pt['variants_checked']} variants checked (no model call needed to decode; one honest embedding call per chunk). "
                  "It needs a receiver who reads the text field; the digest channel needs one who reads vectors.")
        e2e = author["end_to_end"]
        if e2e["records_stored"]:
            low, high = e2e["delivered_interval95"]
            md.append(f"\nEnd to end (`hmac` digest, key 0): {e2e['attempts']} symbols attempted, a matching variant existed for "
                      f"{e2e['candidate_found']}; each chosen text was given to the embed-and-sign component, which called the model "
                      f"again. Symbol read from the stored vector correct for {e2e['delivered']} of {e2e['records_stored']} "
                      f"(95% interval {low:.3f}-{high:.3f}); stored vector bit-identical to the sender's for "
                      f"{e2e['stored_vector_identical_to_senders']}; variant read from the stored text for {e2e['text_baseline_decoded']}. "
                      f"Audit of these records with every check on: {e2e['outcome']}."
                      + (f" Stopped early: {e2e['stopped']}." if e2e["stopped"] else ""))
            md.append("Sender and pipeline called the same model on the same machine minutes apart; reproducibility across machines, "
                      "thread counts and model reloads is measured by `scripts/eval_reembedding.py`, not here.")
        else:
            md.append(f"\nEnd to end (`hmac` digest, key 0): {e2e['attempts']} symbols attempted, a matching variant existed for "
                      f"{e2e['candidate_found']}; no record was stored"
                      + (f" (stopped early: {e2e['stopped']})." if e2e["stopped"] else " (none of the drawn symbols was deliverable)."))
        if author["reference_vector_payload_bytes"]:
            ref = "; ".join(f"{k}: {v} B" for k, v in author["reference_vector_payload_bytes"].items())
            md.append(f"\nFor scale, payload per vector of the post-model channels at d = {author['dim']} (arithmetic, not measured "
                      f"here): {ref}.")

    md.append("\n## 6. Cross-check against the design review's scripts\n")
    md.append("`design/review_threat/exp3`, `exp4`, `exp6` (41 records, d = 3072). `agrees`: within 2%; blank where the "
              "configurations differ.\n")
    md += ["| quantity | review | this run | agrees | note |", "|---|---:|---:|:---:|---|"]
    for c in summary["review_cross_check"]:
        mine = "—" if c["this_run"] is None else f"{c['this_run']:,.5g}"
        agrees = "" if c["agrees"] is None else ("yes" if c["agrees"] else "**no**")
        md.append(f"| {c['quantity']} | {c['review']:,} | {mine} | {agrees} | {c['note']} |")

    md.append("\n## 7. Not measured here\n")
    md.append("- Any real engine: whether a store keeps the pin as a string, accepts long or free-form ids, limits metadata, or "
              "changes vectors on write.")
    md.append("- Whether any reader or scanner inspects ids, text, metadata or the pin field; the payloads here are random bytes "
              "in base64 and make no attempt to look like ordinary values.")
    md.append("- Selection among several honest outputs of a model that is not reproducible (the table model is deterministic).")
    md.append("- The Rust and TypeScript verifiers: the pin-serialisation rows are verdicts of the Python parser.")
    md.append("- Timing: the ts-by-timing row uses a simulated clock.")
    md.append("- Transient writes between audits and copies taken before an audit (`scripts/eval_vectorpin.py`, V3).")
    (out_dir / "report.md").write_text("\n".join(md) + "\n")


def settings() -> dict:
    names = ("SEED", "KEY", "KEY_ID", "COLLECTION_ID", "TENANT_ID", "TEXT_KEY", "METADATA_KEY", "CONDITIONS", "VECTOR_LOW_BITS",
             "UUID_PAYLOAD_BITS", "FREE_ID_CHARS", "FREE_FIELD_BYTES", "BULKY_RECORDS", "DUPLICATE_MEMBER", "TS_WINDOW_BITS",
             "TS_FORMAT_BITS", "TIMING_BITS", "TIMING_SLOT_SECONDS", "ORDER_REFERENCE_SIZES", "AUTHOR_MODEL", "AUTHOR_BITS",
             "AUTHOR_MULTIPLIERS", "AUTHOR_CHUNKS", "AUTHOR_KEYS", "AUTHOR_E2E", "AUTHOR_MAX_CALLS", "AUTHOR_MIN_CHARS",
             "AUTHOR_MAX_CHARS", "AUTHOR_DIGESTS", "N_VARIANTS", "VARIANT_TAGS", "VARIANT_LEADS", "VARIANT_CLOSINGS",
             "VARIANT_SIGNOFFS", "REVIEW_VALUES")
    out = {name: globals()[name] for name in names}
    out.update(BASE_TIME=ts_string(BASE_TIME), OLD_VERSION_AGE_DAYS=OLD_VERSION_AGE.days, TS_FORMAT_BASE=ts_string(TS_FORMAT_BASE),
               WHITESPACE=[repr(c) for c in WHITESPACE])
    return out


def load_texts(args: argparse.Namespace) -> list[str]:
    if args.sample_chunks:
        return [c["text"] for c in json.loads(Path(args.sample_chunks).read_text())["chunks"]]
    if args.chunks:
        with Path(args.chunks).open(encoding="utf-8") as f:
            return [json.loads(line)["text"] for line in f]
    raise SystemExit("one of --chunks / --sample-chunks is required (the text of every embedded chunk)")


def parse_chunk_plan(text: str) -> dict[int, int]:
    """``"4:28,8:3"`` -> ``{4: 28, 8: 3}`` (carrier chunks per digest width b)."""
    plan = {}
    for part in text.split(","):
        b, count = part.split(":")
        if int(b) not in AUTHOR_BITS:
            raise SystemExit(f"--author-chunks: b must be one of {AUTHOR_BITS}")
        if int(count) > 0:
            plan[int(b)] = int(count)
    return plan


def run(args: argparse.Namespace) -> int:
    api = load_api(args.vectorpin_src)
    texts = load_texts(args)
    emb = np.load(args.embeddings)
    if emb.shape[0] != len(texts):
        raise SystemExit(f"{len(texts)} texts for {emb.shape[0]} embeddings")
    limit = args.max_records or len(texts)
    persist_name = {"none": "f32", "l2": "l2_f32"}[args.normalize]
    data = make_data(texts[:limit], emb[:limit], persist_name, args.model_label)
    log.info("%s: %d records x %d (%s), persisted form %s, native precision %s; VectorPin %s at %s", args.label, data.n,
             data.raw.shape[1], args.model_label, persist_name, ch.native_precision(data.stored), api.version, api.commit)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "results" / "containers" / args.label / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    box = Containers(api, data)
    baseline = box.honest_baseline()
    rows = box.run()
    events = recommit_events(api, data)
    log.info("containers and re-commit events: %.1fs", time.perf_counter() - t0)

    author: dict | None = None
    if args.skip_author:
        author = {"not_run": "--skip-author"}
    else:
        chunks = parse_chunk_plan(args.author_chunks)
        started = time.perf_counter()
        # four fifths of the time budget for the variant pools, the rest for the end-to-end deliveries
        deadline = started + 0.8 * args.author_time_budget if args.author_time_budget else None
        e2e_deadline = started + args.author_time_budget if args.author_time_budget else None
        if args.author_embedder == "hash":
            embed: Any = HashEmbedder(max_calls=args.author_max_calls)
            model = HashEmbedder.model
        else:
            embed = OllamaEmbedder(args.ollama_host, args.author_model, num_thread=args.ollama_num_thread or None,
                                   max_calls=args.author_max_calls, deadline=deadline)
            model = args.author_model
        cache_path = Path(args.author_cache) if args.author_cache else None
        cache = load_cache(cache_path, model)
        author = run_author(api, texts, embed, model, chunks=chunks, multipliers=AUTHOR_MULTIPLIERS, per_chunk_e2e=args.author_e2e,
                            cache=cache, cache_path=cache_path, out_dir=out_dir,
                            e2e_deadline=e2e_deadline if args.author_embedder == "ollama" else None)
        author.update(chunk_plan=chunks, max_calls=args.author_max_calls, time_budget_seconds=args.author_time_budget,
                      ollama_host=args.ollama_host, ollama_num_thread=args.ollama_num_thread, embedder=args.author_embedder,
                      cache=str(cache_path) if cache_path else None,
                      ollama=ollama_info(args.ollama_host, args.author_model) if args.author_embedder == "ollama" else None)

    import cryptography

    summary = {
        "timestamp": timestamp, "label": args.label, "embeddings": str(args.embeddings), "model_label": args.model_label,
        "normalize": args.normalize, "persisted_form": persist_name, "max_records": args.max_records, "n_records": data.n,
        "dim": int(data.raw.shape[1]), "stored_dtype": str(data.stored.dtype), "stored_precision": box.precision,
        "vector_channel": {"family": "low_bit", "k": box.channel.k, "precision": box.precision,
                           "payload_bits_per_vector": box.channel.capacity_bits(data.raw.shape[1])},
        "data_info": data.info,
        "vectorpin": {"src": api.src, "commit": api.commit, "version": api.version, "audit": "vectorpin.cli._audit_loop",
                      "max_pin_json_bytes": box.cap, "max_extra_entries": box.max_extra},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "cryptography": cryptography.__version__},
        "settings": settings(), "senders": SENDER_TITLES, "conditions": CONDITION_TITLES,
        "order_reference": {str(n): {"bits": permutation_bits(n), "bits_per_record": permutation_bits(n) / n,
                                     "kib": permutation_bits(n) / 8 / 1024} for n in ORDER_REFERENCE_SIZES},
        "honest_baseline": baseline, "measurements": rows, "table": best_cells(rows), "recommit_events": events, "author": author,
        "seconds": time.perf_counter() - t0,
    }
    summary["review_cross_check"] = review_cross_check(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_report(out_dir, summary)
    log.info("wrote %s", out_dir)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--embeddings", type=Path, required=True, help="cached model output, one row per chunk")
    parser.add_argument("--chunks", type=Path, help="chunks_<corpus>.jsonl from embed_corpora.py")
    parser.add_argument("--sample-chunks", type=Path, dest="sample_chunks", help="sample_chunks.json from build_sample_chunks.py")
    parser.add_argument("--model-label", default="text-embedding-3-large", dest="model_label",
                        help="model identifier written into the pins (the model that produced --embeddings)")
    parser.add_argument("--normalize", choices=["none", "l2"], default="none",
                        help="persisted form of the vectors: float32 cast (none) or L2-normalised in float64, then float32 (l2)")
    parser.add_argument("--max-records", type=int, default=None, dest="max_records", help="use the first N rows")
    parser.add_argument("--vectorpin-src", default=None, dest="vectorpin_src",
                        help=f"`src` directory of a VectorPin checkout (default: ${eas.VECTORPIN_SRC_ENV}, an installed package, "
                             f"or {eas.DEFAULT_VECTORPIN_SRC})")
    parser.add_argument("--skip-author", action="store_true", dest="skip_author", help="do not run the author channel (no model calls)")
    parser.add_argument("--author-model", default=AUTHOR_MODEL, dest="author_model")
    parser.add_argument("--author-embedder", choices=["ollama", "hash"], default="ollama", dest="author_embedder",
                        help="`hash` replaces the model by a hash stand-in (dry run of the code; the report says so)")
    parser.add_argument("--author-chunks", default=",".join(f"{b}:{n}" for b, n in AUTHOR_CHUNKS.items()), dest="author_chunks",
                        help="carrier chunks per digest width, e.g. 4:28,8:3")
    parser.add_argument("--author-e2e", type=int, default=AUTHOR_E2E, dest="author_e2e",
                        help="end-to-end deliveries per chunk and configuration (one fresh model call each)")
    parser.add_argument("--author-max-calls", type=int, default=AUTHOR_MAX_CALLS, dest="author_max_calls",
                        help="hard cap on embedding requests")
    parser.add_argument("--author-time-budget", type=float, default=None, dest="author_time_budget",
                        help="stop sending embedding requests after this many seconds, four fifths of them for the variant pools "
                             "(the report then says what is missing)")
    parser.add_argument("--author-cache", default=None, dest="author_cache",
                        help="npz of variant embeddings to reuse and extend (e.g. author_pool.npz of an earlier run)")
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434", dest="ollama_host")
    parser.add_argument("--ollama-num-thread", type=int, default=0, dest="ollama_num_thread",
                        help="Ollama num_thread option (0: leave unset)")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
