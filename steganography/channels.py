# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0

"""Steganographic channels for embedding vectors, with explicit encoders and decoders.

``obfuscation.py`` perturbs embeddings but does not define what a receiver
recovers. This module defines *channels*: each has a keyed encoder that hides
a bit string in one vector, a decoder that recovers it from what a vector
store returns, a stated capacity, and a stated requirement on the receiver.

Three channels are provided.

``ArcGivensChannel`` (cover-aware, norm-preserving)
    The key selects disjoint coordinate pairs. Each pair is rotated by an
    angle that encodes ``b`` bits as one of ``2**b`` cell centres in
    ``[-eps, +eps]``. The decoder needs the clean vector. ``eps = pi``
    reproduces the full-circle encoder of ``scripts/payload_capacity.py``;
    a small ``eps`` carries the same number of bits while moving the vector
    by a relative distance of about ``eps * sqrt(2K / 3d)``.

``QIMChannel`` (blind)
    Quantization index modulation (Chen and Wornell, 2001): every coordinate
    is moved to the nearest point of one of ``M`` interleaved lattices, the
    choice of lattice carrying ``log2(M)`` bits. The dither is derived per
    record from the key, so no lattice is shared across vectors. The decoder
    needs only the key.

``LowBitChannel`` (blind)
    Overwrites the ``k`` low mantissa bits of every stored value at a given
    storage precision. At the model's native precision the result stays on
    the same value grid as genuine output.

``ProtectedSubspace`` wraps the arc or the QIM channel so that it only moves
a vector inside the orthogonal complement of chosen directions (coordinate
axes that are nearly constant in clean output, or the smallest-variance
directions of the clean covariance). It is the encoder's answer to a detector
that watches those directions.

The blind channels derive a dither or a keystream per record. The decoder
must be given the same ``record_id`` as the encoder, so the identifier has to
be something the store returns unchanged; ``encode`` and ``decode`` refuse to
run without one. The keyed generator is a stand-in for a stream cipher, not a
cryptographic keystream.

``perturb`` implements the *perturbation classes* of the original study
(noise, offset, scaling, sparse rotation) and two classes that match the
noise shape of the channels (multiplicative noise for low-bit embedding,
dense small-angle rotation for the arc channel), parameterised by relative
displacement ``||v' - v|| / ||v||``. They carry no payload; they exist to
measure how small a change a detector can resolve.

All arithmetic is done in float64. ``to_precision`` models what a store that
persists a narrower type returns.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

_PRECISIONS: dict[str, tuple[type, type, int]] = {
    # name -> (float dtype, unsigned view dtype, mantissa bits)
    "f16": (np.float16, np.uint16, 10),
    "f32": (np.float32, np.uint32, 23),
    "f64": (np.float64, np.uint64, 52),
}


# --- helpers ---------------------------------------------------------------


def to_precision(x: np.ndarray, precision: str | None) -> np.ndarray:
    """Round ``x`` to a storage precision and return it as float64."""
    if precision is None or precision == "f64":
        return np.asarray(x, dtype=np.float64)
    return np.asarray(x, dtype=np.float64).astype(_PRECISIONS[precision][0]).astype(np.float64)


def on_grid(x: np.ndarray, precision: str) -> np.ndarray:
    """Per-vector flag: every component is exactly representable at ``precision``."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    return np.all(to_precision(x, precision) == x, axis=1)


def native_precision(x: np.ndarray) -> str:
    """Narrowest of f16 / f32 / f64 at which every value of ``x`` is exact."""
    x = np.asarray(x, dtype=np.float64)
    for name in ("f16", "f32"):
        if np.array_equal(to_precision(x, name), x):
            return name
    return "f64"


def relative_displacement(cover: np.ndarray, stego: np.ndarray) -> np.ndarray:
    """``||stego - cover|| / ||cover||`` per vector."""
    cover = np.atleast_2d(np.asarray(cover, dtype=np.float64))
    stego = np.atleast_2d(np.asarray(stego, dtype=np.float64))
    return np.linalg.norm(stego - cover, axis=1) / np.linalg.norm(cover, axis=1)


def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    bits = np.asarray(bits, dtype=np.uint8)
    pad = (-bits.size) % 8
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    return bytes(np.packbits(bits))


def _key_bytes(key: bytes | str | int) -> bytes:
    if isinstance(key, bytes):
        return key
    if isinstance(key, int):
        return key.to_bytes(max(1, (key.bit_length() + 7) // 8), "big", signed=False)
    return str(key).encode("utf-8")


def _keyed_rng(key: bytes | str | int, *context: object) -> np.random.Generator:
    """Deterministic generator bound to ``key`` and a context tuple (a simple PRF)."""
    h = hashlib.sha256(_key_bytes(key))
    for item in context:
        h.update(b"\x00" + str(item).encode("utf-8"))
    return np.random.default_rng(int.from_bytes(h.digest()[:16], "big"))


def _bits_to_symbols(bits: np.ndarray, width: int) -> np.ndarray:
    """Pack a flat bit array, MSB first, into integers of ``width`` bits."""
    grid = np.asarray(bits, dtype=np.int64).reshape(-1, width)
    weights = 1 << np.arange(width - 1, -1, -1, dtype=np.int64)
    return grid @ weights


def _symbols_to_bits(symbols: np.ndarray, width: int) -> np.ndarray:
    symbols = np.asarray(symbols, dtype=np.int64)
    shifts = np.arange(width - 1, -1, -1, dtype=np.int64)
    return ((symbols[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)


def _gray_encode(n: np.ndarray) -> np.ndarray:
    """Binary index -> Gray code."""
    return n ^ (n >> 1)


def _gray_decode(g: np.ndarray) -> np.ndarray:
    """Gray code -> binary index."""
    n = np.array(g, dtype=np.int64, copy=True)
    shift = 1
    while shift < 64:
        n ^= n >> shift
        shift <<= 1
    return n


def low_variance_coordinates(x: np.ndarray, n: int) -> tuple[int, ...]:
    """Indices of the ``n`` coordinates with the smallest spread across the rows of ``x``.

    Some models have a few coordinates that are almost constant over all
    inputs. An encoder that moves them by an amount that is normal for
    other coordinates makes them stand out to a per-coordinate test; an
    encoder passes this set as ``exclude`` to leave them alone. The sender
    estimates the set from its own cover vectors.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if n <= 0:
        return ()
    return tuple(int(i) for i in np.sort(np.argsort(x.std(axis=0), kind="stable")[:n]))


def minor_directions(x: np.ndarray, n: int) -> np.ndarray:
    """The ``n`` directions along which the rows of ``x`` vary least, as orthonormal rows.

    These are the eigenvectors of the covariance of ``x`` with the smallest
    eigenvalues, smallest first. A model whose last layer imposes a linear
    constraint (a constant coordinate sum, say) has a direction of almost no
    variance that is not aligned with any single coordinate, so
    ``low_variance_coordinates`` does not find it. An encoder hands the
    result to ``ProtectedSubspace`` to leave those directions alone.

    The covariance has full rank only with more rows than columns; with
    fewer, its null space is an artefact of the sample and says nothing about
    the model, so this raises ``ValueError``.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    rows, dim = x.shape
    if rows <= dim:
        raise ValueError(f"minor_directions needs more vectors than dimensions, got {rows} x {dim}")
    if n <= 0:
        return np.zeros((0, dim))
    centred = x - x.mean(axis=0)
    _, vectors = np.linalg.eigh(centred.T @ centred)  # eigenvalues in increasing order
    return np.ascontiguousarray(vectors[:, : min(n, dim)].T)


def axis_directions(dim: int, coordinates: tuple[int, ...] | list[int] | np.ndarray) -> np.ndarray:
    """Unit vectors along the given coordinates, as rows (for ``ProtectedSubspace``)."""
    coordinates = np.asarray(coordinates, dtype=np.int64).reshape(-1)
    out = np.zeros((coordinates.size, dim))
    out[np.arange(coordinates.size), coordinates] = 1.0
    return out


def _require_record_id(record_id: object, channel: str, purpose: str) -> None:
    """Refuse to derive per-record key material without a record identifier.

    With ``None`` every record would get the same dither or keystream: for
    QIM that is the shared-lattice encoder, for low-bit a two-time pad.
    """
    if record_id is None:
        raise ValueError(f"{channel} derives {purpose} per record: record_id is required (the decoder needs the same id)")


def _usable(dim: int, exclude: tuple[int, ...]) -> np.ndarray:
    """Coordinates an encoder may modify, in increasing order."""
    if not exclude:
        return np.arange(dim)
    mask = np.ones(dim, dtype=bool)
    mask[list(exclude)] = False
    return np.flatnonzero(mask)


def _check_payload(bits: np.ndarray, capacity: int) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if bits.size != capacity:
        raise ValueError(f"payload must be exactly {capacity} bits, got {bits.size}")
    return bits


# --- channels --------------------------------------------------------------


@dataclass(frozen=True)
class ArcGivensChannel:
    """Cover-aware rotation channel with a bounded angle alphabet.

    Args:
        bits_per_pair: Payload bits ``b`` carried by each rotated coordinate pair.
        eps: Half-width of the angle alphabet in radians. ``math.pi`` gives
            the full-circle alphabet of the original study.
        num_pairs: Number ``K`` of disjoint pairs used; ``None`` uses all available pairs.
        gray: Gray-code cell indices so an error into a neighbouring cell costs one bit.
        exclude: Coordinate indices that are never modified (see
            ``low_variance_coordinates``).

    The decoder must be given the clean cover vector. The angular decision
    margin is ``eps / 2**b``: storage rounding and any error in the
    receiver's copy of the cover must stay below it.
    """

    bits_per_pair: int = 10
    eps: float = 0.005
    num_pairs: int | None = None
    gray: bool = True
    exclude: tuple[int, ...] = ()

    name = "arc_givens"
    blind = False

    def _k(self, dim: int) -> int:
        available = (dim - len(self.exclude)) // 2
        k = available if self.num_pairs is None else self.num_pairs
        if not 0 < k <= available:
            raise ValueError(f"num_pairs must be in 1..{available}, got {k}")
        return k

    def capacity_bits(self, dim: int) -> int:
        return self._k(dim) * self.bits_per_pair

    def pairs(self, dim: int, key: bytes | str | int) -> tuple[np.ndarray, np.ndarray]:
        usable = _usable(dim, self.exclude)
        perm = usable[_keyed_rng(key, "arc-pairs", dim).permutation(usable.size)]
        k = self._k(dim)
        return perm[0 : 2 * k : 2], perm[1 : 2 * k : 2]

    def expected_displacement(self, dim: int) -> float:
        """Relative displacement for uniformly random payload on an isotropic cover."""
        frac = 2.0 * self._k(dim) / dim
        # E[2 - 2 cos(theta)] for theta uniform on [-eps, eps]
        mean_sq = 2.0 - 2.0 * (math.sin(self.eps) / self.eps)
        return math.sqrt(frac * mean_sq)

    def encode(self, cover: np.ndarray, bits: np.ndarray, key: bytes | str | int, record_id: object = None) -> np.ndarray:
        v = np.asarray(cover, dtype=np.float64)
        dim = v.shape[0]
        bits = _check_payload(bits, self.capacity_bits(dim))
        i, j = self.pairs(dim, key)
        levels = 1 << self.bits_per_pair
        cell = _bits_to_symbols(bits, self.bits_per_pair)
        if self.gray:
            cell = _gray_decode(cell)
        theta = (cell + 0.5) / levels * (2.0 * self.eps) - self.eps
        c, s = np.cos(theta), np.sin(theta)
        out = v.copy()
        out[i] = c * v[i] - s * v[j]
        out[j] = s * v[i] + c * v[j]
        return out

    def decode(
        self,
        stored: np.ndarray,
        key: bytes | str | int,
        record_id: object = None,
        cover: np.ndarray | None = None,
    ) -> np.ndarray:
        if cover is None:
            raise ValueError("ArcGivensChannel is cover-aware: decode() needs the clean cover vector")
        y = np.asarray(stored, dtype=np.float64)
        v = np.asarray(cover, dtype=np.float64)
        i, j = self.pairs(v.shape[0], key)
        levels = 1 << self.bits_per_pair
        theta = np.arctan2(y[j], y[i]) - np.arctan2(v[j], v[i])
        theta = (theta + math.pi) % (2.0 * math.pi) - math.pi
        cell = np.floor((theta + self.eps) / (2.0 * self.eps) * levels).astype(np.int64)
        cell = np.mod(cell, levels) if self.eps >= math.pi else np.clip(cell, 0, levels - 1)
        if self.gray:
            cell = _gray_encode(cell)
        return _symbols_to_bits(cell, self.bits_per_pair)


@dataclass(frozen=True)
class QIMChannel:
    """Blind quantization-index-modulation channel.

    Args:
        delta_rel: Target relative displacement ``||v' - v|| / ||v||``. The
            lattice step is ``delta_rel * sqrt(12 / d) * ||v||``.
        levels: Number ``M`` of interleaved lattices (a power of two);
            ``log2(M)`` bits are carried per coordinate.
        precision: If set (``"f16"`` or ``"f32"``), the output is rounded to
            that storage precision, and norm compensation is done on that grid.
        norm_compensation: ``"flip"`` restores the cover's norm by moving a few
            coordinates one full lattice step (which keeps their symbol);
            ``"none"`` leaves the norm as quantisation made it.
        shared_dither: Use one dither for all records instead of one per
            record. Insecure (every stego vector then lies on the same
            lattice); provided only to demonstrate that flaw.
        gray: Gray-code lattice indices.
        exclude: Coordinate indices that are never modified and carry no
            symbol (see ``low_variance_coordinates``).

    The step is defined relative to the vector's norm so that the decoder can
    recompute it from the stored vector; norm compensation keeps that norm
    equal to the cover's.

    ``record_id`` selects the dither and is required by ``encode`` and
    ``decode`` (``ValueError`` on ``None``) unless ``shared_dither`` is set.
    """

    delta_rel: float = 0.01
    levels: int = 4
    precision: str | None = None
    norm_compensation: str = "flip"
    shared_dither: bool = False
    gray: bool = True
    exclude: tuple[int, ...] = ()

    name = "qim"
    blind = True

    def __post_init__(self) -> None:
        if self.levels < 2 or self.levels & (self.levels - 1):
            raise ValueError("levels must be a power of two >= 2")
        if self.norm_compensation not in ("flip", "none"):
            raise ValueError("norm_compensation must be 'flip' or 'none'")

    @property
    def bits_per_coordinate(self) -> int:
        return self.levels.bit_length() - 1

    def capacity_bits(self, dim: int) -> int:
        return (dim - len(self.exclude)) * self.bits_per_coordinate

    def _step(self, norm: float, dim: int) -> float:
        return self.delta_rel * math.sqrt(12.0 / dim) * norm

    def symbol_spacing(self, norm: float, dim: int) -> float:
        """Distance between neighbouring points of the union of the ``M`` symbol lattices.

        Each symbol has its own lattice of spacing ``step``; the lattices are
        offset by ``step / M`` from one another, so a stored coordinate lies
        on a lattice of spacing ``step / M`` whatever symbol it carries. This
        is the spacing a key-free lattice test must use
        (``analysis.detectors.supervised.lattice_residue_statistic``).
        """
        return self._step(norm, dim) / self.levels

    def _dither(self, key: bytes | str | int, record_id: object, dim: int) -> np.ndarray:
        context = "shared" if self.shared_dither else record_id
        return _keyed_rng(key, "qim-dither", context, dim).random(dim)

    def encode(self, cover: np.ndarray, bits: np.ndarray, key: bytes | str | int, record_id: object = None) -> np.ndarray:
        if not self.shared_dither:
            _require_record_id(record_id, "QIMChannel", "its dither")
        v = np.asarray(cover, dtype=np.float64)
        dim = v.shape[0]
        bits = _check_payload(bits, self.capacity_bits(dim))
        usable = _usable(dim, self.exclude)
        norm = float(np.linalg.norm(v))
        step = self._step(norm, dim)
        cell = _bits_to_symbols(bits, self.bits_per_coordinate)
        if self.gray:
            cell = _gray_decode(cell)
        offset = (self._dither(key, record_id, dim)[usable] + cell / self.levels) * step
        y = v.copy()
        y[usable] = np.round((v[usable] - offset) / step) * step + offset
        if self.norm_compensation == "flip":
            y = self._restore_norm(y, norm, step, usable)
        return to_precision(y, self.precision)

    def _restore_norm(self, y: np.ndarray, target_norm: float, step: float, usable: np.ndarray, max_moves: int = 400) -> np.ndarray:
        """Bring ``||y||`` back to ``target_norm`` with coset-preserving moves.

        Moving coordinate ``i`` by ``+-step`` keeps its lattice (hence its
        symbol) and changes ``||y||**2`` by ``+-2 * y_i * step + step**2``.
        Greedily pick the move that best reduces the remaining error, each
        coordinate at most once. With thousands of coordinates the available
        changes are dense, so the norm is matched far below rounding of the
        storage precision.
        """
        y = y.copy()
        used = np.ones(y.shape[0], dtype=bool)
        used[usable] = False  # excluded coordinates are never moved
        tol = target_norm**2 * 1e-12
        for _ in range(max_moves):
            err = target_norm**2 - float(self._stored_sq_norm(y))
            if abs(err) <= tol:
                break
            up = 2.0 * y * step + step * step
            down = -2.0 * y * step + step * step
            gain_up = np.where(used, np.inf, np.abs(err - up))
            gain_down = np.where(used, np.inf, np.abs(err - down))
            i_up, i_down = int(np.argmin(gain_up)), int(np.argmin(gain_down))
            if min(gain_up[i_up], gain_down[i_down]) >= abs(err):
                break
            if gain_up[i_up] <= gain_down[i_down]:
                y[i_up] += step
                used[i_up] = True
            else:
                y[i_down] -= step
                used[i_down] = True
        return y

    def _stored_sq_norm(self, y: np.ndarray) -> float:
        stored = to_precision(y, self.precision)
        return float(stored @ stored)

    def decode(
        self,
        stored: np.ndarray,
        key: bytes | str | int,
        record_id: object = None,
        cover: np.ndarray | None = None,
    ) -> np.ndarray:
        if not self.shared_dither:
            _require_record_id(record_id, "QIMChannel", "its dither")
        y = np.asarray(stored, dtype=np.float64)
        dim = y.shape[0]
        usable = _usable(dim, self.exclude)
        step = self._step(float(np.linalg.norm(y)), dim)
        dither = self._dither(key, record_id, dim)[usable] * step
        cell = np.mod(np.rint((y[usable] - dither) / (step / self.levels)).astype(np.int64), self.levels)
        if self.gray:
            cell = _gray_encode(cell)
        return _symbols_to_bits(cell, self.bits_per_coordinate)


@dataclass(frozen=True)
class LowBitChannel:
    """Blind channel in the low mantissa bits of the stored representation.

    Args:
        k: Number of low mantissa bits overwritten per value.
        precision: Storage precision whose bit pattern is edited. Use the
            model's native precision (``native_precision(x)``) to stay on the
            grid of genuine output.
        whiten: XOR the payload with a keyed keystream so the written bits
            are uniform whatever the payload is. The keystream is derived
            per record, so ``record_id`` is then required by ``encode`` and
            ``decode`` (``ValueError`` on ``None``).

    The store must return exactly the bits that were written; a store that
    renormalises or narrows the type destroys this channel.
    """

    k: int = 4
    precision: str = "f16"
    whiten: bool = True

    name = "low_bit"
    blind = True

    def __post_init__(self) -> None:
        mantissa = _PRECISIONS[self.precision][2]
        if not 1 <= self.k <= mantissa:
            raise ValueError(f"k must be in 1..{mantissa} for {self.precision}")

    def capacity_bits(self, dim: int) -> int:
        return dim * self.k

    def _keystream(self, key: bytes | str | int, record_id: object, dim: int) -> np.ndarray:
        return _keyed_rng(key, "lowbit-keystream", record_id, dim).integers(0, 1 << self.k, size=dim, dtype=np.int64)

    def encode(self, cover: np.ndarray, bits: np.ndarray, key: bytes | str | int, record_id: object = None) -> np.ndarray:
        if self.whiten:
            _require_record_id(record_id, "LowBitChannel", "its whitening keystream")
        ftype, utype, _ = _PRECISIONS[self.precision]
        v = np.asarray(cover, dtype=np.float64).astype(ftype)
        dim = v.shape[0]
        bits = _check_payload(bits, self.capacity_bits(dim))
        symbols = _bits_to_symbols(bits, self.k)
        if self.whiten:
            symbols = symbols ^ self._keystream(key, record_id, dim)
        raw = v.view(utype).astype(np.uint64)
        mask = np.uint64((1 << self.k) - 1)
        raw = (raw & ~mask) | symbols.astype(np.uint64)
        return raw.astype(utype).view(ftype).astype(np.float64)

    def decode(
        self,
        stored: np.ndarray,
        key: bytes | str | int,
        record_id: object = None,
        cover: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.whiten:
            _require_record_id(record_id, "LowBitChannel", "its whitening keystream")
        ftype, utype, _ = _PRECISIONS[self.precision]
        y = np.asarray(stored, dtype=np.float64).astype(ftype)
        symbols = (y.view(utype).astype(np.uint64) & np.uint64((1 << self.k) - 1)).astype(np.int64)
        if self.whiten:
            symbols = symbols ^ self._keystream(key, record_id, y.shape[0])
        return _symbols_to_bits(symbols, self.k)


class ProtectedSubspace:
    """Run an arc or QIM channel inside the orthogonal complement of chosen directions.

    Args:
        channel: The inner ``ArcGivensChannel`` or ``QIMChannel``. It must not
            round to a storage precision and must not exclude coordinates
            itself (see below).
        directions: Array of shape ``(r, d)``; each row is a direction the
            stego vector may not move along. The rows need not be orthogonal
            or of unit length; they are orthonormalised here. Use
            ``axis_directions`` for coordinates to be left alone and
            ``minor_directions`` for the low-variance directions of the
            clean covariance, stacked with ``numpy.vstack``.

    The vector is written in an orthonormal frame whose first ``r`` axes span
    the protected directions. The inner channel sees only the other
    ``d - r`` coordinates of that frame and the result is mapped back, so the
    projection of the stego vector on every protected direction equals the
    cover's up to float64 rounding, and so does the norm when the inner
    channel preserves it. The capacity is the inner channel's at dimension
    ``d - r``.

    The frame is the one a Householder QR factorisation of the directions
    gives (LAPACK ``geqrf`` through ``numpy.linalg.qr``): it differs from the
    identity by a matrix of rank ``r``. Away from the protected directions a
    frame coordinate is therefore almost a coordinate of the vector, which
    largely keeps two properties of the inner channel: the shape of its
    noise (the arc channel still moves a coordinate in proportion to its
    partner), and the fact that rounding to a float type is a *relative*
    error per coordinate, on which decoding small-radius pairs depends. The
    second is not kept exactly: the rank-``r`` part spreads a little of the
    rounding error over all frame coordinates. With axis directions only,
    decoding after float16 storage is as exact as for the plain channel; with
    a few dense directions added, the arc channel showed isolated bit errors
    there (about 2e-5 on the 3,072-dimensional sample vectors) and QIM none.

    What it does not do:

    * It works in float64. A store that keeps a narrower type rounds the
      result, which moves each protected projection by the rounding error
      of that type; this cannot be avoided by an encoder that rounds last,
      and it is visible on a direction whose clean spread is itself only
      rounding error. For the same reason the inner QIM channel cannot do
      its norm compensation on the storage grid.
    * ``exclude`` of the inner channel would refer to frame coordinates, not
      to coordinates of the stored vector, so it is rejected; pass the axes
      as protected directions instead.
    * Sender and receiver must hold the same directions, like the key. They
      are a property of the model, estimated from clean vectors. "The same"
      means the same rows in the same order (their sign and length do not
      matter): the frame is built from the rows as given, not from the
      subspace they span, so a receiver holding the rows in another order
      decodes noise, and one holding its own estimate of several minor
      directions from other clean vectors decodes with a bit error rate of
      0.1 to 0.5 (measured on the second model of the study), in both cases
      without any error being raised. A blind inner channel is therefore
      blind only given this array as side information.
    * The inner channel's displacement and decision margins are relative to
      the part of the vector outside the protected directions. Protecting a
      direction that carries much of the vector (the corpus mean, say)
      lowers the displacement accordingly, and it makes the frame
      coordinates differences of nearly equal numbers, for which a narrow
      float type is no longer precise in relative terms: the arc channel
      then loses bits at float16. Low-variance directions and near-constant
      coordinates carry little of the vector and do not have this effect.
    """

    def __init__(self, channel: ArcGivensChannel | QIMChannel, directions: np.ndarray) -> None:
        if not isinstance(channel, (ArcGivensChannel, QIMChannel)):
            raise TypeError("ProtectedSubspace wraps an ArcGivensChannel or a QIMChannel")
        if getattr(channel, "precision", None) is not None:
            raise ValueError("the inner channel must not round (precision=None): round the wrapper's output with to_precision")
        if channel.exclude:
            raise ValueError("the inner channel must not exclude coordinates: add axis_directions(dim, exclude) to the directions")
        rows = np.atleast_2d(np.asarray(directions, dtype=np.float64))
        if rows.ndim != 2 or rows.shape[0] == 0:
            raise ValueError("directions must be a non-empty array of shape (r, d)")
        r, dim = rows.shape
        if r > dim - 2:
            raise ValueError(f"{r} protected directions leave no room for a channel in {dim} dimensions")
        if not np.all(np.isfinite(rows)) or np.any(np.linalg.norm(rows, axis=1) == 0.0):
            raise ValueError("directions must be finite and non-zero")
        # Householder QR of the d x r matrix of directions. The first r columns of the
        # d x d factor span the directions (also when they are linearly dependent, in
        # which case some of those columns are spent on nothing); the rest span the complement.
        frame, _ = np.linalg.qr(rows.T, mode="complete")
        self.channel = channel
        self.dim = int(dim)
        self.n_protected = int(r)
        self.directions = np.ascontiguousarray(frame[:, :r].T)
        self._frame = frame
        self.name = f"{channel.name}_protected"
        self.blind = channel.blind

    def __repr__(self) -> str:
        return f"ProtectedSubspace({self.channel!r}, directions=<{self.n_protected} x {self.dim}>)"

    def _split(self, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates of ``vector`` in the frame: (protected part, part the inner channel may use)."""
        v = np.asarray(vector, dtype=np.float64)
        if v.shape != (self.dim,):
            raise ValueError(f"expected a vector of dimension {self.dim}, got shape {v.shape}")
        z = self._frame.T @ v
        return z[: self.n_protected], z[self.n_protected :]

    def capacity_bits(self, dim: int) -> int:
        if dim != self.dim:
            raise ValueError(f"directions were given for dimension {self.dim}, not {dim}")
        return self.channel.capacity_bits(dim - self.n_protected)

    def encode(self, cover: np.ndarray, bits: np.ndarray, key: bytes | str | int, record_id: object = None) -> np.ndarray:
        kept, free = self._split(cover)
        if np.linalg.norm(free) <= 1e-9 * math.hypot(np.linalg.norm(kept), np.linalg.norm(free)):
            raise ValueError("the cover lies in the protected subspace: nothing is left to encode in")
        moved = self.channel.encode(free, bits, key, record_id)
        r = self.n_protected
        return self._frame[:, :r] @ kept + self._frame[:, r:] @ moved

    def decode(
        self,
        stored: np.ndarray,
        key: bytes | str | int,
        record_id: object = None,
        cover: np.ndarray | None = None,
    ) -> np.ndarray:
        _, free = self._split(stored)
        cover_free = None if cover is None else self._split(cover)[1]
        return self.channel.decode(free, key, record_id, cover=cover_free)


Channel = ArcGivensChannel | QIMChannel | LowBitChannel | ProtectedSubspace


# --- batch helpers ---------------------------------------------------------


def random_payload(rng: np.random.Generator, n_vectors: int, capacity_bits: int) -> np.ndarray:
    """A distinct uniformly random payload per vector, shape ``(n_vectors, capacity_bits)``."""
    return rng.integers(0, 2, size=(n_vectors, capacity_bits), dtype=np.uint8)


def encode_batch(
    channel: Channel,
    covers: np.ndarray,
    payloads: np.ndarray,
    key: bytes | str | int,
    record_ids: list | np.ndarray | None = None,
) -> np.ndarray:
    covers = np.asarray(covers, dtype=np.float64)
    ids = range(covers.shape[0]) if record_ids is None else record_ids
    return np.stack([channel.encode(v, p, key, rid) for v, p, rid in zip(covers, payloads, ids, strict=True)])


def decode_batch(
    channel: Channel,
    stored: np.ndarray,
    key: bytes | str | int,
    record_ids: list | np.ndarray | None = None,
    covers: np.ndarray | None = None,
) -> np.ndarray:
    stored = np.asarray(stored, dtype=np.float64)
    ids = range(stored.shape[0]) if record_ids is None else record_ids
    cov = [None] * stored.shape[0] if covers is None else covers
    return np.stack([channel.decode(y, key, rid, cover=c) for y, rid, c in zip(stored, ids, cov, strict=True)])


def bit_error_rate(sent: np.ndarray, received: np.ndarray) -> float:
    sent = np.asarray(sent, dtype=np.uint8)
    received = np.asarray(received, dtype=np.uint8)
    return float(np.mean(sent != received))


# --- perturbation classes (no payload) ---------------------------------------

PERTURBATION_KINDS = ("gaussian", "uniform", "shared_offset", "scaling", "sparse_rotation", "multiplicative", "dense_rotation")


def perturb(x: np.ndarray, kind: str, delta: float, rng: np.random.Generator, planes: int = 5) -> np.ndarray:
    """Apply a payload-free perturbation with relative displacement ``delta``.

    Kinds:
        ``gaussian``         independent Gaussian noise per element.
        ``uniform``          independent uniform noise per element (what
                             ``EmbeddingObfuscator.apply_offset`` implements).
        ``shared_offset``    one random direction added to every vector (the
                             "fixed offset" of the original paper's text).
        ``scaling``          each vector multiplied by ``1 +- delta``.
        ``sparse_rotation``  ``planes`` random Givens rotations per vector (the
                             shape of ``EmbeddingObfuscator.apply_rotation``),
                             with the angle chosen to reach ``delta``; because
                             only ``2 * planes`` coordinates move, the largest
                             reachable displacement is ``2 * sqrt(energy in
                             those coordinates)`` and larger requests saturate.
        ``multiplicative``   every element multiplied by ``1 + eta`` with
                             ``eta`` independent and uniform on a symmetric
                             interval. The change of a coordinate is
                             proportional to the coordinate, which is the
                             shape of low-bit embedding (a float's low
                             mantissa bits are a bounded fraction of its value).
        ``dense_rotation``   every coordinate is paired with another at
                             random and each pair is rotated by ``+theta`` or
                             ``-theta`` (independent signs, one magnitude per
                             vector). The change of a coordinate is
                             proportional to its partner and the norm is
                             kept, which is the shape of ``ArcGivensChannel``
                             with all pairs in use; the channel spreads its
                             angles over ``[-eps, eps]`` instead of two values.
                             Saturates at ``theta = pi`` (``delta = 2``; with
                             an odd dimension one coordinate stays unpaired).

    ``gaussian``, ``uniform``, ``shared_offset``, ``scaling`` and
    ``multiplicative`` hit ``delta`` exactly for every vector, and so does
    ``dense_rotation`` below its saturation point, so results are comparable
    across models, dimensions and norms. ``uniform`` is the class that
    matches QIM: without the key, a QIM stego vector with a per-record
    dither is its cover plus independent uniform noise one lattice step wide
    (before norm compensation and rounding to the storage grid).
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n, dim = x.shape
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if kind in ("gaussian", "uniform"):
        noise = rng.normal(size=x.shape) if kind == "gaussian" else rng.uniform(-1.0, 1.0, size=x.shape)
        noise *= delta * norms / np.linalg.norm(noise, axis=1, keepdims=True)
        return x + noise
    if kind == "shared_offset":
        direction = rng.normal(size=dim)
        direction /= np.linalg.norm(direction)
        return x + delta * norms * direction
    if kind == "scaling":
        # shrink or grow at random; only grow once shrinking would reach the origin
        signs = rng.choice([-1.0, 1.0], size=(n, 1)) if delta < 1.0 else np.ones((n, 1))
        return x * (1.0 + signs * delta)
    if kind == "multiplicative":
        move = x * rng.uniform(-1.0, 1.0, size=x.shape)
        size = np.linalg.norm(move, axis=1, keepdims=True)
        return x + move * (delta * norms / np.where(size > 0.0, size, 1.0))
    if kind == "dense_rotation":
        half = dim // 2
        if half == 0:
            return x.copy()
        order = rng.permuted(np.tile(np.arange(dim), (n, 1)), axis=1)
        i, j = order[:, :half], order[:, half : 2 * half]
        xi, xj = np.take_along_axis(x, i, axis=1), np.take_along_axis(x, j, axis=1)
        energy = np.sum(xi**2 + xj**2, axis=1, keepdims=True)
        # ||v' - v||^2 = energy * (2 - 2 cos theta) = 4 * energy * sin(theta / 2)^2
        half_sine = np.sqrt(np.divide((delta * norms) ** 2, 4.0 * energy, out=np.zeros_like(energy), where=energy > 0.0))
        theta = 2.0 * np.arcsin(np.minimum(half_sine, 1.0)) * rng.choice([-1.0, 1.0], size=(n, half))
        c, s = np.cos(theta), np.sin(theta)
        out = x.copy()
        np.put_along_axis(out, i, c * xi - s * xj, axis=1)
        np.put_along_axis(out, j, s * xi + c * xj, axis=1)
        return out
    if kind == "sparse_rotation":
        out = x.copy()
        for row in range(n):
            idx = rng.choice(dim, size=2 * planes, replace=False)
            i, j = idx[:planes], idx[planes:]
            energy = float(np.sum(x[row, i] ** 2 + x[row, j] ** 2))
            # ||v' - v||^2 = energy * (2 - 2 cos theta) for a common angle theta
            target = (delta * float(norms[row, 0])) ** 2
            cos_t = max(-1.0, 1.0 - target / (2.0 * energy)) if energy > 0 else 1.0
            theta = math.acos(cos_t) * rng.choice([-1.0, 1.0])
            c, s = math.cos(theta), math.sin(theta)
            out[row, i] = c * x[row, i] - s * x[row, j]
            out[row, j] = s * x[row, i] + c * x[row, j]
        return out
    raise ValueError(f"unknown perturbation kind: {kind} (expected one of {PERTURBATION_KINDS})")


def legacy_delta(kind: str, value: float, dim: int, norm: float = 1.0) -> float:
    """Relative displacement of an ``EmbeddingObfuscator`` setting from the original study.

    ``noise`` with standard deviation ``value``, ``offset`` with range
    ``value`` (independent uniform per element), on vectors of the given norm.
    """
    if kind == "noise":
        return value * math.sqrt(dim) / norm
    if kind == "offset":
        return value / math.sqrt(3.0) * math.sqrt(dim) / norm
    raise ValueError("legacy_delta supports 'noise' and 'offset'")
