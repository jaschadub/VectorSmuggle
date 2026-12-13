# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""A low-bit channel adapted to the half-precision division invariant.

``analysis/detectors/arithmetic.py`` describes a format invariant of the
committed ``text-embedding-3-large`` vectors: each one is ``RN16(u / n)`` for
half-precision ``u`` and one half-precision divisor ``n``, so under its
divisor a known set of binary16 values cannot occur. ``LowBitChannel``
overwrites low mantissa bits of the stored value and lands on those values;
the invariant flags every vector it writes, at ``k = 1`` already.

``DivisionAwareLowBitChannel`` is the counter-move: it embeds *before* the
division instead of after it.

1. Recover the divisor's significand from the cover: the strongest divisor
   under which no coordinate is unreachable (the detector's own search).
2. Invert the division. A stored significand that exactly one dividend
   significand produces identifies that dividend ``u_i``.
3. Overwrite the ``k`` low mantissa bits of ``u_i``, but only where the
   decoder will be able to do step 2 again whatever was written: in aligned
   blocks of ``2**k`` dividend significands whose ``2**k`` quotients all have
   a single preimage ("dry" blocks). Every other coordinate is left
   bit-identical (zeros, subnormals, coordinates whose quotient has two
   preimages, blocks that are not dry).
4. Store ``RN16(u'_i / n)``. The result is again a half-precision quotient
   by the same divisor, so the invariant holds for it exactly as for the
   cover.

The decoder repeats steps 1 to 3 on the stored vector and reads the low bits;
it needs the key and the record id only (blind). The written symbols are
whitened with a keyed per-record keystream as in ``LowBitChannel`` (a
stand-in for a stream cipher), so they are uniform whatever the payload is.

The payload depends on the cover: on its divisor (a divisor significand just
above 1024 leaves few dry blocks, one just below 2048 leaves almost all) and
on how many coordinates fall in dry blocks. ``capacity_bits_for(cover)``
gives it.

Agreeing on the divisor
-----------------------
Sender and receiver look at different vectors, and "the strongest divisor
with no miss" is not the same for both in general. Divisors with adjacent
significands have almost the same image, so a stego vector written under one
divisor can fall entirely inside the image of a stronger neighbour although
the cover did not; the receiver then inverts the wrong division and reads
noise. On the committed sample this happens in 29 of 5,440 encodings (0.5%:
68 covers, k = 1..4, keys ``"key-0"`` .. ``"key-19"``, all-zero payload,
record id = row index), all of them in four covers with divisor fractions 7,
11, 24 and 35, in up to 5 of 20 keys per cover and ``k``. Strong evidence
for the cover's divisor does not prevent it (their evidence is 15, 24, 50
and 72).

The channel therefore spends ``check_bits`` (default 32) of every used
cover on a keyed check word that depends on the divisor. The receiver tries
the divisors that explain the stored vector, strongest first, and accepts the
first one whose check word is found in the first decoded bits; a wrong
divisor passes with probability ``2**-check_bits``. ``encode`` finally
decodes its own output and raises ``DivisorRecoveryError`` if the receiver
would read anything but the payload, so no record is ever written that
decodes to something else. A receiver that finds no check word returns an
empty payload: the record carries nothing under this key, or the store
changed it. ``check_bits=0`` gives the unconfirmed construction (the
receiver takes the strongest divisor), in which ``encode`` raises in the
cases counted above.

Scope and limits. The channel exists for covers that satisfy the invariant
and has been run on the 68 committed vectors only. A store that re-scales,
re-normalises or narrows the vector destroys it, like any low-bit channel.
The block rule is simple, not efficient: coding over all single-preimage
quotients would carry more. The written value is uniform within its block,
which genuine output need not be, and a test pooled over many vectors may
see that. This module claims nothing beyond the invariant: evading it is
not undetectability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from analysis.detectors.arithmetic import (
    FRACTION_BITS,
    MAX_NORMAL_EXPONENT,
    division_tables,
    exact_divisors,
    half_fields,
)

from .channels import _bits_to_symbols, _check_payload, _keyed_rng, _symbols_to_bits


class DivisorRecoveryError(ValueError):
    """A receiver would not read back the payload that ``encode`` was asked to write."""


@dataclass(frozen=True)
class _Fields:
    """Binary16 fields of one vector."""

    sign: np.ndarray
    exponent: np.ndarray
    fraction: np.ndarray


@dataclass(frozen=True)
class DivisionAwareLowBitChannel:
    """Blind low-bit channel that writes before the half-precision division.

    Args:
        k: Low mantissa bits of the dividend overwritten per carrier coordinate (1..10).
        check_bits: Length of the keyed check word by which the receiver
            confirms the divisor; it is taken out of the cover's capacity.
            0 disables the confirmation (see the module docstring).
        whiten: XOR the written symbols with a keyed per-record keystream.

    The interface is that of the channels in ``channels.py`` except that the
    capacity depends on the cover: use ``capacity_bits_for(cover)``.
    ``record_id`` is required, it selects the keystream and the check word.
    Storage precision is binary16 by construction.
    """

    k: int = 4
    check_bits: int = 32
    whiten: bool = True

    name = "division_low_bit"
    blind = True
    precision = "f16"

    def __post_init__(self) -> None:
        if not 1 <= self.k <= FRACTION_BITS:
            raise ValueError(f"k must be in 1..{FRACTION_BITS}")
        if self.check_bits < 0:
            raise ValueError("check_bits must be >= 0")

    # --- capacity ---------------------------------------------------------

    def capacity_bits(self, dim: int) -> int:
        raise NotImplementedError("the capacity of this channel depends on the cover: use capacity_bits_for(cover)")

    def max_capacity_bits(self, dim: int) -> int:
        """Upper bound ``k * dim`` (the capacity of the naive low-bit channel)."""
        return dim * self.k

    def capacity_bits_for(self, cover: np.ndarray) -> int:
        """Payload bits this cover carries (0 if it has no usable divisor or too few carriers)."""
        fields = self._fields(cover, require_exact=True)
        divisors = exact_divisors(np.asarray(cover, dtype=np.float64))
        if divisors.size == 0:
            return 0
        return self._payload_bits(int(self._carriers(fields, int(divisors[0]))[0].sum()))

    def _payload_bits(self, n_carriers: int) -> int:
        return max(0, n_carriers * self.k - self.check_bits)

    # --- what sender and receiver both derive from a vector -----------------

    @staticmethod
    def _fields(vector: np.ndarray, require_exact: bool) -> _Fields:
        v = np.asarray(vector, dtype=np.float64)
        if v.ndim != 1:
            raise ValueError("expected one vector")
        sign, exponent, fraction, exact = half_fields(v)
        if require_exact and not exact.all():
            raise ValueError("cover is not binary16-exact: this channel is defined on half-precision model output")
        return _Fields(sign, exponent, fraction)

    def _carriers(self, fields: _Fields, divisor: int) -> tuple[np.ndarray, np.ndarray]:
        """Carrier mask and, at the carriers, the dividend fraction ``u_i`` under ``divisor``."""
        tables = division_tables()
        quotient, borrow = tables.quotient[divisor], tables.borrow[divisor]
        width = 1 << self.k
        # blocks of 2**k dividend significands whose quotients all have exactly one preimage
        dry = (tables.preimages[divisor][quotient] == 1).reshape(-1, width).all(axis=1)
        # the one block (if any) in which the quotient's exponent depends on the dividend
        borrow_blocks = borrow.reshape(-1, width)
        straddles = borrow_blocks.any(axis=1) & ~borrow_blocks.all(axis=1)

        normal = (fields.exponent >= 1) & (fields.exponent <= MAX_NORMAL_EXPONENT)
        dividend = tables.dividend[divisor][fields.fraction].astype(np.int64)  # -1 unless exactly one preimage
        invertible = normal & (dividend >= 0)
        dividend = np.where(invertible, dividend, 0)
        block = dividend >> self.k
        # Exponent of u relative to the divisor's. It is the same for every member of a block, so the
        # rule below gives the same answer before and after the block's low bits are rewritten.
        u_exponent = fields.exponent + borrow[dividend]
        exponent_safe = ~straddles[block] | ((u_exponent >= 2) & (u_exponent <= MAX_NORMAL_EXPONENT))
        carrier = invertible & dry[block] & exponent_safe
        return carrier, np.where(carrier, dividend, 0)

    def _keystream(self, key: bytes | str | int, record_id: object, dim: int) -> np.ndarray:
        return _keyed_rng(key, "division-lowbit-keystream", record_id, dim, self.k).integers(0, 1 << self.k, size=dim, dtype=np.int64)

    def _check_word(self, key: bytes | str | int, record_id: object, dim: int, divisor: int) -> np.ndarray:
        rng = _keyed_rng(key, "division-lowbit-check", record_id, dim, self.k, divisor)
        return rng.integers(0, 2, size=self.check_bits, dtype=np.uint8)

    @staticmethod
    def _require_record_id(record_id: object) -> None:
        if record_id is None:
            raise ValueError("record_id is required: it selects the per-record keystream and check word")

    # --- encode / decode ----------------------------------------------------

    def encode(self, cover: np.ndarray, bits: np.ndarray, key: bytes | str | int, record_id: object) -> np.ndarray:
        """Stego vector (float64 array of binary16 values) carrying exactly ``capacity_bits_for(cover)`` bits.

        A cover with capacity 0 is returned unchanged.
        """
        self._require_record_id(record_id)
        out = np.asarray(cover, dtype=np.float64).copy()
        fields = self._fields(out, require_exact=True)
        divisors = exact_divisors(out)
        divisor = int(divisors[0]) if divisors.size else -1
        carrier, dividend = self._carriers(fields, divisor) if divisor >= 0 else (np.zeros(out.shape[0], dtype=bool), None)
        index = np.flatnonzero(carrier)
        capacity = self._payload_bits(index.size)
        bits = _check_payload(bits, capacity)
        if capacity > 0:
            stream = np.concatenate([self._check_word(key, record_id, out.shape[0], divisor), bits])
            symbols = _bits_to_symbols(stream, self.k)
            if self.whiten:
                symbols = symbols ^ self._keystream(key, record_id, out.shape[0])[index]
            tables = division_tables()
            quotient, borrow = tables.quotient[divisor], tables.borrow[divisor]
            old = dividend[index]
            new = ((old >> self.k) << self.k) | symbols
            new_exponent = fields.exponent[index] + borrow[old].astype(np.int64) - borrow[new].astype(np.int64)
            raw = (fields.sign[index] << 15) | (new_exponent << FRACTION_BITS) | quotient[new].astype(np.int64)
            out[index] = raw.astype(np.uint16).view(np.float16).astype(np.float64)

        if not np.array_equal(self.decode(out, key, record_id), bits):
            raise DivisorRecoveryError(
                f"a receiver would not read this payload back (cover divisor fraction {divisor}, {index.size} carriers, "
                f"check_bits={self.check_bits}): the stored vector is explained by another divisor that the receiver tries first"
            )
        return out

    def decode(
        self,
        stored: np.ndarray,
        key: bytes | str | int,
        record_id: object,
        cover: np.ndarray | None = None,
    ) -> np.ndarray:
        """Payload bits of the stored vector (``cover`` is ignored: the channel is blind).

        The length is recomputed from the stored vector. The result is empty
        when no divisor's check word is found, i.e. the record carries no
        payload under this key or the store changed it. A stored vector that
        is not binary16-exact is read as a binary16 store would hold it.
        """
        self._require_record_id(record_id)
        with np.errstate(over="ignore", invalid="ignore"):
            y = np.asarray(stored, dtype=np.float64).astype(np.float16).astype(np.float64)
        fields = self._fields(y, require_exact=False)
        keystream = self._keystream(key, record_id, y.shape[0]) if self.whiten else None
        candidates = exact_divisors(y)
        for divisor in candidates if self.check_bits else candidates[:1]:
            carrier, dividend = self._carriers(fields, int(divisor))
            index = np.flatnonzero(carrier)
            if self._payload_bits(index.size) == 0:
                continue
            symbols = dividend[index] & ((1 << self.k) - 1)
            if keystream is not None:
                symbols = symbols ^ keystream[index]
            stream = _symbols_to_bits(symbols, self.k)
            if np.array_equal(stream[: self.check_bits], self._check_word(key, record_id, y.shape[0], int(divisor))):
                return stream[self.check_bits :]
        return np.zeros(0, dtype=np.uint8)


# --- helpers for a channel whose capacity differs per vector ------------------


def random_payloads(channel: DivisionAwareLowBitChannel, covers: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """A distinct uniformly random payload per cover, each of that cover's capacity."""
    return [rng.integers(0, 2, size=channel.capacity_bits_for(v), dtype=np.uint8) for v in np.asarray(covers, dtype=np.float64)]


def decode_all(
    channel: DivisionAwareLowBitChannel,
    stored: np.ndarray,
    key: bytes | str | int,
    record_ids: list | np.ndarray,
) -> list[np.ndarray]:
    """Decode every row; the results differ in length, so they come as a list."""
    return [channel.decode(y, key, rid) for y, rid in zip(np.asarray(stored, dtype=np.float64), record_ids, strict=True)]


def ragged_bit_error_rate(sent: list[np.ndarray], received: list[np.ndarray]) -> float:
    """Bit error rate over all vectors; a payload received with the wrong length counts as all errors.

    Returns 0.0 when nothing was sent.
    """
    errors = total = 0
    for s, r in zip(sent, received, strict=True):
        s = np.asarray(s, dtype=np.uint8).reshape(-1)
        r = np.asarray(r, dtype=np.uint8).reshape(-1)
        total += s.size
        errors += int(np.sum(s != r)) if s.size == r.size else s.size
    return errors / total if total else 0.0
