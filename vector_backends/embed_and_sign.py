# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Embed-and-sign prototype: a signing component that is given text, never a vector.

VectorPin signs a vector that its caller supplies (``Signer.pin(source, model,
vector)``), so whoever calls the signer decides what is committed. This module
is the prototype the revised evaluation uses for the other placement of the
commitment: one component that

* is given a text and a record id, and nothing else;
* obtains the embedding itself, through an embedding callable that is injected
  when the component is built (tests inject a fake model);
* applies an injected *persisted form* transform, i.e. the arithmetic that turns
  the model's output into the bytes the target store keeps (dtype cast,
  normalisation);
* signs those bytes with VectorPin, binding the record id, the collection id
  and optionally a tenant id, with a timestamp from its own clock;
* keeps a signing log from which the collection manifest is built.

There is no code path that accepts a vector from the caller: ``embed_and_pin``
has two parameters, both strings, and anything that is not a ``str`` is refused
with ``VectorRefusedError``. The signing key is held in a private attribute and
is not exposed; callers get the public key.

Scope. This is an evaluation harness component, not part of VectorPin. The
trust boundary is the constructor: whoever builds the component chooses the
model call and the persisted form. In one Python process nothing stops a
caller from reaching into private attributes; the prototype stands for a
separate service, and the experiments use only its public interface. What the
caller still chooses (the text, the record id, when and how often to call) is
measured by ``scripts/eval_containers.py``; the honest-record failure rate of
the persisted-form transform against real stores by ``scripts/eval_vectorpin.py``.

VectorPin is imported with ``load_vectorpin``, which never writes into a
read-only clone.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

VECTORPIN_SRC_ENV = "VECTORPIN_SRC"
# The read-only clone used by the evaluation sits next to this repository.
DEFAULT_VECTORPIN_SRC = Path(__file__).resolve().parents[2] / "thirdkeyai" / "vectorpin" / "src"

RECORD_ID_KEY = "vectorpin.record_id"
COLLECTION_ID_KEY = "vectorpin.collection_id"
TENANT_ID_KEY = "vectorpin.tenant_id"

EmbedFn = Callable[[str], "Sequence[float] | np.ndarray"]
PersistFn = Callable[[np.ndarray], np.ndarray]


class VectorRefusedError(TypeError):
    """The caller passed something other than text where text is required."""


class SignatureLimitError(RuntimeError):
    """A record id was presented more often than the component's limit allows."""


def load_vectorpin(src: str | os.PathLike | None = None) -> ModuleType:
    """Import and return the ``vectorpin`` package.

    Order: an explicit ``src`` directory (the ``src`` folder of a checkout),
    then the ``VECTORPIN_SRC`` environment variable, then a ``vectorpin`` that
    is already importable, then the clone next to this repository. When the
    package comes from a source tree, ``sys.dont_write_bytecode`` is set first
    and left set, so no ``__pycache__`` is written into that tree.
    """
    explicit = src if src is not None else os.environ.get(VECTORPIN_SRC_ENV)
    if explicit is None:
        try:
            return importlib.import_module("vectorpin")
        except ImportError:
            explicit = DEFAULT_VECTORPIN_SRC
    path = Path(explicit).resolve()
    if not (path / "vectorpin" / "__init__.py").is_file():
        raise ImportError(f"no vectorpin package under {path} (pass the `src` directory of a VectorPin checkout)")
    sys.dont_write_bytecode = True
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    module = importlib.import_module("vectorpin")
    origin = Path(module.__file__).resolve()
    if path not in origin.parents:
        raise ImportError(f"vectorpin is already imported from {origin}, not from {path}")
    return module


# --- persisted forms ---------------------------------------------------------
#
# What a store keeps for a vector it is given. A commitment made before the
# store has to be over these bytes, so the signer must reproduce the store's
# arithmetic exactly; the two normalising variants differ only in where the
# rounding happens, which is enough to change the bytes.


def persist_float32(vector: np.ndarray) -> np.ndarray:
    """Cast to float32 (a store that keeps single precision and does not normalise)."""
    return np.asarray(vector, dtype=np.float64).astype(np.float32)


def persist_float64(vector: np.ndarray) -> np.ndarray:
    """Keep double precision unchanged."""
    return np.array(vector, dtype=np.float64)


def persist_l2_float32(vector: np.ndarray) -> np.ndarray:
    """L2-normalise in float64, then cast to float32."""
    v = np.asarray(vector, dtype=np.float64)
    return (v / np.linalg.norm(v)).astype(np.float32)


def persist_l2_float32_native(vector: np.ndarray) -> np.ndarray:
    """Cast to float32, then L2-normalise in float32 arithmetic (division by the float32 norm)."""
    v = np.asarray(vector, dtype=np.float64).astype(np.float32)
    norm = np.sqrt(np.einsum("i,i->", v, v, dtype=np.float32), dtype=np.float32)
    return (v / norm).astype(np.float32)


PERSISTED_FORMS: dict[str, PersistFn] = {
    "f32": persist_float32,
    "f64": persist_float64,
    "l2_f32": persist_l2_float32,
    "l2_f32_native": persist_l2_float32_native,
}


# --- the component -----------------------------------------------------------


@dataclass(frozen=True)
class SignedRecord:
    """What the component hands back: the record to persist, with its pin.

    ``vector`` is the persisted form that was signed (read-only array) and
    ``pin`` is a ``vectorpin.Pin``.
    """

    record_id: str
    text: str
    vector: np.ndarray
    pin: Any

    def pin_json(self) -> str:
        return self.pin.to_json()


@dataclass(frozen=True)
class SigningLogEntry:
    """One line of the signing log."""

    seq: int
    record_id: str
    vec_hash: str
    source_hash: str
    ts: str


class EmbedAndSign:
    """Embed a text, bring the result to its persisted form, and sign it.

    Args:
        embed: The model call, ``text -> vector``. Injected at construction;
            the component calls it once per ``embed_and_pin``.
        signer: A ``vectorpin.Signer`` (anything with the same ``pin`` method,
            ``key_id`` and ``public_key_bytes``). Use ``generate`` to have the
            component create its own key.
        model: Model identifier written into every pin.
        collection_id: Bound into every pin as ``vectorpin.collection_id``.
        persisted_form: ``vector -> array`` returning the 1-D float32 or
            float64 array the target store keeps; see ``PERSISTED_FORMS``.
        tenant_id: Optional ``vectorpin.tenant_id`` binding.
        model_hash: Optional ``sha256:<hex>`` hash of the model weights.
        clock: Returns the current time (timezone-aware). The component owns
            the timestamp; there is no per-call timestamp argument.
        expected_dim: If given, a model output of another length is an error.
        max_signatures_per_record: If given, a record id is signed at most
            this many times (``SignatureLimitError`` afterwards).
    """

    __slots__ = (
        "_calls", "_clock", "_collection_id", "_counts", "_embed", "_expected_dim", "_limit", "_log",
        "_model", "_model_hash", "_persist", "_signer", "_tenant_id",
    )

    def __init__(
        self,
        embed: EmbedFn,
        signer: Any,
        *,
        model: str,
        collection_id: str,
        persisted_form: PersistFn = persist_float32,
        tenant_id: str | None = None,
        model_hash: str | None = None,
        clock: Callable[[], datetime] | None = None,
        expected_dim: int | None = None,
        max_signatures_per_record: int | None = None,
    ) -> None:
        if not callable(embed) or not callable(persisted_form):
            raise TypeError("embed and persisted_form must be callables")
        if not isinstance(model, str) or not model or not isinstance(collection_id, str) or not collection_id:
            raise ValueError("model and collection_id must be non-empty strings")
        if max_signatures_per_record is not None and max_signatures_per_record < 1:
            raise ValueError("max_signatures_per_record must be at least 1")
        self._embed = embed
        self._signer = signer
        self._model = model
        self._collection_id = collection_id
        self._persist = persisted_form
        self._tenant_id = tenant_id
        self._model_hash = model_hash
        self._clock = clock if clock is not None else (lambda: datetime.now(UTC))
        self._expected_dim = expected_dim
        self._limit = max_signatures_per_record
        self._log: list[SigningLogEntry] = []
        self._counts: dict[str, int] = {}
        self._calls = 0

    @classmethod
    def generate(cls, embed: EmbedFn, *, key_id: str, vectorpin_src: str | os.PathLike | None = None, **kwargs: Any) -> EmbedAndSign:
        """Build a component that creates and keeps its own Ed25519 key."""
        return cls(embed, load_vectorpin(vectorpin_src).Signer.generate(key_id=key_id), **kwargs)

    # -- read-only facts about the component --

    @property
    def key_id(self) -> str:
        return self._signer.key_id

    def public_key_bytes(self) -> bytes:
        return self._signer.public_key_bytes()

    @property
    def model(self) -> str:
        return self._model

    @property
    def collection_id(self) -> str:
        return self._collection_id

    @property
    def tenant_id(self) -> str | None:
        return self._tenant_id

    @property
    def model_calls(self) -> int:
        """Number of times the model was called."""
        return self._calls

    @property
    def signing_log(self) -> tuple[SigningLogEntry, ...]:
        return tuple(self._log)

    # -- the one operation --

    def embed_and_pin(self, text: str, record_id: str) -> SignedRecord:
        """Embed ``text``, sign the persisted form of the result, return the record to store."""
        if not isinstance(text, str):
            raise VectorRefusedError(
                f"embed_and_pin takes text, got {type(text).__name__}: this component embeds the text itself and does not sign "
                "vectors supplied by the caller"
            )
        if not isinstance(record_id, str):
            raise TypeError(f"record_id must be a string, got {type(record_id).__name__}")
        if not text or not record_id:
            raise ValueError("text and record_id must be non-empty")
        if self._limit is not None and self._counts.get(record_id, 0) >= self._limit:
            raise SignatureLimitError(f"record id {record_id!r} has already been signed {self._limit} time(s)")

        self._calls += 1
        output = np.asarray(self._embed(text), dtype=np.float64)
        if output.ndim != 1 or output.size == 0:
            raise ValueError(f"the model returned an array of shape {output.shape}, expected a non-empty 1-D vector")
        if self._expected_dim is not None and output.size != self._expected_dim:
            raise ValueError(f"the model returned {output.size} values, expected {self._expected_dim}")
        if not np.isfinite(output).all():
            raise ValueError("the model returned NaN or infinity")

        persisted = np.array(self._persist(output))  # always a copy the caller of `persisted_form` does not hold
        if persisted.ndim != 1 or persisted.shape != output.shape or persisted.dtype not in (np.float32, np.float64):
            raise ValueError(
                f"persisted_form returned dtype {persisted.dtype}, shape {persisted.shape}; "
                f"expected float32 or float64 of shape {output.shape}"
            )
        persisted.setflags(write=False)

        extra = {RECORD_ID_KEY: record_id, COLLECTION_ID_KEY: self._collection_id}
        if self._tenant_id is not None:
            extra[TENANT_ID_KEY] = self._tenant_id
        pin = self._signer.pin(
            source=text, model=self._model, vector=persisted, model_hash=self._model_hash, timestamp=self._clock(), extra=extra
        )
        self._counts[record_id] = self._counts.get(record_id, 0) + 1
        self._log.append(SigningLogEntry(len(self._log), record_id, pin.header.vec_hash, pin.header.source_hash, pin.header.ts))
        return SignedRecord(record_id=record_id, text=text, vector=persisted, pin=pin)

    # -- set commitment --

    def manifest_entries(self) -> list[tuple[str, str]]:
        """``(record_id, vec_hash)`` of the latest signature for every record id in the log."""
        latest: dict[str, str] = {}
        for entry in self._log:
            latest[entry.record_id] = entry.vec_hash
        return list(latest.items())

    def build_manifest(self) -> Any:
        """A signed ``vectorpin.CollectionManifest`` over ``manifest_entries``, built from the log, not from a store."""
        vectorpin = load_vectorpin()
        return vectorpin.build_manifest(self._signer, self._collection_id, self.manifest_entries(), timestamp=self._clock())
