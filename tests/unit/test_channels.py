# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for steganography/channels.py: every channel must round-trip."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

# Load the module by path: importing the ``steganography`` package pulls in
# optional LLM dependencies that these numeric tests do not need.
_PATH = Path(__file__).resolve().parents[2] / "steganography" / "channels.py"
_spec = importlib.util.spec_from_file_location("vs_channels", _PATH)
ch = importlib.util.module_from_spec(_spec)
sys.modules["vs_channels"] = ch
_spec.loader.exec_module(ch)


def unit_vectors(n: int, dim: int, seed: int = 0, precision: str | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return ch.to_precision(x, precision)


def roundtrip(channel, covers, key="k", storage=None, seed=1):
    rng = np.random.default_rng(seed)
    payload = ch.random_payload(rng, covers.shape[0], channel.capacity_bits(covers.shape[1]))
    stego = ch.encode_batch(channel, covers, payload, key)
    stored = ch.to_precision(stego, storage)
    decoded = ch.decode_batch(channel, stored, key, covers=None if channel.blind else covers)
    return payload, stego, stored, decoded


class TestHelpers:
    def test_bits_bytes_roundtrip(self):
        data = bytes(range(256))
        assert ch.bits_to_bytes(ch.bytes_to_bits(data)) == data

    def test_gray_code_is_a_bijection_with_unit_distance(self):
        n = np.arange(1 << 10)
        g = ch._gray_encode(n)
        assert np.array_equal(ch._gray_decode(g), n)
        flips = np.array([bin(int(a) ^ int(b)).count("1") for a, b in zip(g[:-1], g[1:], strict=True)])
        assert np.all(flips == 1)

    def test_symbol_packing_roundtrip(self):
        rng = np.random.default_rng(0)
        bits = rng.integers(0, 2, size=7 * 33, dtype=np.uint8)
        assert np.array_equal(ch._symbols_to_bits(ch._bits_to_symbols(bits, 7), 7), bits)

    def test_native_precision(self):
        x = unit_vectors(4, 64)
        assert ch.native_precision(x) == "f64"
        assert ch.native_precision(ch.to_precision(x, "f32")) == "f32"
        assert ch.native_precision(ch.to_precision(x, "f16")) == "f16"

    def test_keyed_rng_depends_on_key_and_context(self):
        a = ch._keyed_rng("k", "x", 1).random(4)
        assert np.array_equal(a, ch._keyed_rng("k", "x", 1).random(4))
        assert not np.array_equal(a, ch._keyed_rng("k2", "x", 1).random(4))
        assert not np.array_equal(a, ch._keyed_rng("k", "x", 2).random(4))


class TestArcGivens:
    @pytest.mark.parametrize("dim", [128, 384, 768, 3072])
    def test_roundtrip_exact_float32(self, dim):
        channel = ch.ArcGivensChannel(bits_per_pair=10, eps=0.005)
        covers = unit_vectors(6, dim)
        payload, _, _, decoded = roundtrip(channel, covers, storage="f32")
        assert ch.bit_error_rate(payload, decoded) == 0.0
        assert channel.capacity_bits(dim) == (dim // 2) * 10

    def test_roundtrip_exact_float16_with_wider_cells(self):
        channel = ch.ArcGivensChannel(bits_per_pair=5, eps=0.05)
        covers = unit_vectors(6, 3072, precision="f16")
        payload, _, _, decoded = roundtrip(channel, covers, storage="f16")
        assert ch.bit_error_rate(payload, decoded) == 0.0

    def test_norm_preserved_and_displacement_matches_prediction(self):
        channel = ch.ArcGivensChannel(bits_per_pair=10, eps=0.02)
        covers = unit_vectors(20, 3072)
        _, stego, _, _ = roundtrip(channel, covers)
        assert np.allclose(np.linalg.norm(stego, axis=1), 1.0, atol=1e-12)
        measured = ch.relative_displacement(covers, stego).mean()
        assert measured == pytest.approx(channel.expected_displacement(3072), rel=0.05)

    def test_full_circle_alphabet_destroys_cosine(self):
        channel = ch.ArcGivensChannel(bits_per_pair=10, eps=math.pi, gray=False)
        covers = unit_vectors(10, 1024)
        payload, stego, _, decoded = roundtrip(channel, covers, storage="f32")
        assert ch.bit_error_rate(payload, decoded) == 0.0
        cos = np.einsum("ij,ij->i", covers, stego).mean()
        assert abs(cos) < 0.15

    def test_partial_pairs(self):
        channel = ch.ArcGivensChannel(bits_per_pair=8, eps=0.01, num_pairs=50)
        covers = unit_vectors(3, 256)
        payload, stego, _, decoded = roundtrip(channel, covers, storage="f32")
        assert ch.bit_error_rate(payload, decoded) == 0.0
        assert np.count_nonzero(stego[0] != covers[0]) <= 100

    def test_decode_requires_cover_and_wrong_key_fails(self):
        channel = ch.ArcGivensChannel(bits_per_pair=6, eps=0.01)
        covers = unit_vectors(2, 128)
        payload = ch.random_payload(np.random.default_rng(3), 2, channel.capacity_bits(128))
        stego = ch.encode_batch(channel, covers, payload, "right")
        with pytest.raises(ValueError):
            channel.decode(stego[0], "right")
        wrong = ch.decode_batch(channel, stego, "wrong", covers=covers)
        assert ch.bit_error_rate(payload, wrong) > 0.2

    def test_payload_length_is_checked(self):
        channel = ch.ArcGivensChannel()
        with pytest.raises(ValueError):
            channel.encode(unit_vectors(1, 64)[0], np.zeros(5, dtype=np.uint8), "k")


class TestQIM:
    @pytest.mark.parametrize("levels", [2, 4, 16])
    def test_blind_roundtrip_exact(self, levels):
        channel = ch.QIMChannel(delta_rel=0.01, levels=levels)
        covers = unit_vectors(6, 3072)
        payload, _, _, decoded = roundtrip(channel, covers, storage="f32")
        assert ch.bit_error_rate(payload, decoded) == 0.0
        assert channel.capacity_bits(3072) == 3072 * int(math.log2(levels))

    def test_blind_roundtrip_on_float16_grid(self):
        channel = ch.QIMChannel(delta_rel=0.01, levels=4, precision="f16")
        covers = unit_vectors(8, 3072, precision="f16")
        payload, stego, _, decoded = roundtrip(channel, covers, storage="f16")
        assert ch.bit_error_rate(payload, decoded) == 0.0
        assert np.all(ch.on_grid(stego, "f16"))

    def test_displacement_close_to_target_and_norm_restored(self):
        channel = ch.QIMChannel(delta_rel=0.01, levels=4)
        covers = unit_vectors(10, 3072)
        _, stego, _, _ = roundtrip(channel, covers)
        assert ch.relative_displacement(covers, stego).mean() == pytest.approx(0.01, rel=0.1)
        # far below float32 resolution (6e-8), so the stored norm is the cover's
        assert np.abs(np.linalg.norm(stego, axis=1) - 1.0).max() < 2e-8

    def test_without_compensation_norm_drifts(self):
        covers = unit_vectors(10, 3072)
        _, stego, _, _ = roundtrip(ch.QIMChannel(delta_rel=0.01, levels=2, norm_compensation="none"), covers)
        assert np.abs(np.linalg.norm(stego, axis=1) - 1.0).max() > 1e-6

    def test_works_on_unnormalised_vectors(self):
        channel = ch.QIMChannel(delta_rel=0.01, levels=4)
        covers = unit_vectors(5, 768) * 20.0
        payload, stego, _, decoded = roundtrip(channel, covers, storage="f32")
        assert ch.bit_error_rate(payload, decoded) == 0.0
        assert ch.relative_displacement(covers, stego).mean() == pytest.approx(0.01, rel=0.15)

    def test_per_record_dither_differs_and_shared_dither_puts_vectors_on_one_lattice(self):
        covers = unit_vectors(12, 512)
        rng = np.random.default_rng(5)
        for shared in (False, True):
            channel = ch.QIMChannel(delta_rel=0.02, levels=2, norm_compensation="none", shared_dither=shared)
            payload = ch.random_payload(rng, 12, channel.capacity_bits(512))
            stego = ch.encode_batch(channel, covers, payload, "k")
            step = channel._step(1.0, 512)
            # residue of coordinate differences between two records modulo the sub-lattice step
            residue = np.mod(stego[0] - stego[1], step / 2)
            distance = np.minimum(residue, step / 2 - residue) / (step / 2)
            if shared:
                assert distance.max() < 1e-6
            else:
                assert distance.mean() > 0.1

    def test_wrong_key_gives_noise(self):
        channel = ch.QIMChannel(delta_rel=0.01, levels=4)
        covers = unit_vectors(3, 1024)
        payload = ch.random_payload(np.random.default_rng(2), 3, channel.capacity_bits(1024))
        stego = ch.encode_batch(channel, covers, payload, "right")
        assert ch.bit_error_rate(payload, ch.decode_batch(channel, stego, "wrong")) > 0.3

    def test_rejects_bad_parameters(self):
        with pytest.raises(ValueError):
            ch.QIMChannel(levels=3)
        with pytest.raises(ValueError):
            ch.QIMChannel(norm_compensation="rescale")


class TestLowBit:
    @pytest.mark.parametrize(("precision", "k"), [("f16", 1), ("f16", 4), ("f32", 8), ("f32", 12), ("f64", 20)])
    def test_blind_roundtrip_and_grid(self, precision, k):
        channel = ch.LowBitChannel(k=k, precision=precision)
        covers = unit_vectors(6, 1024, precision=precision)
        payload, stego, _, decoded = roundtrip(channel, covers, storage=precision)
        assert ch.bit_error_rate(payload, decoded) == 0.0
        assert np.all(ch.on_grid(stego, precision))

    def test_narrower_storage_destroys_it(self):
        channel = ch.LowBitChannel(k=8, precision="f32")
        covers = unit_vectors(4, 1024, precision="f32")
        payload, _, _, decoded = roundtrip(channel, covers, storage="f16")
        assert ch.bit_error_rate(payload, decoded) > 0.2

    def test_whitening_makes_constant_payload_look_uniform(self):
        channel = ch.LowBitChannel(k=4, precision="f16")
        covers = unit_vectors(1, 4096, precision="f16")
        zeros = np.zeros(channel.capacity_bits(4096), dtype=np.uint8)
        stego = channel.encode(covers[0], zeros, "k", record_id=7)
        written = stego.astype(np.float16).view(np.uint16) & 0xF
        counts = np.bincount(written, minlength=16)
        assert counts.min() > 150  # 4096 / 16 = 256 expected per value
        assert np.array_equal(channel.decode(stego, "k", record_id=7), zeros)

    def test_displacement_grows_with_k(self):
        covers = unit_vectors(8, 3072, precision="f16")
        deltas = []
        for k in (1, 3, 5):
            _, stego, _, _ = roundtrip(ch.LowBitChannel(k=k, precision="f16"), covers)
            deltas.append(ch.relative_displacement(covers, stego).mean())
        assert deltas[0] < deltas[1] < deltas[2] < 0.02

    def test_rejects_bad_k(self):
        with pytest.raises(ValueError):
            ch.LowBitChannel(k=11, precision="f16")


class TestPerturb:
    @pytest.mark.parametrize("kind", ["gaussian", "uniform", "shared_offset", "scaling"])
    @pytest.mark.parametrize("scale", [1.0, 20.0])
    def test_exact_relative_displacement(self, kind, scale):
        x = unit_vectors(10, 768) * scale
        out = ch.perturb(x, kind, 0.03, np.random.default_rng(0))
        assert np.allclose(ch.relative_displacement(x, out), 0.03, rtol=1e-9)

    def test_sparse_rotation_touches_few_coordinates_and_keeps_norm(self):
        x = unit_vectors(5, 768)
        out = ch.perturb(x, "sparse_rotation", 0.01, np.random.default_rng(0), planes=5)
        assert np.all(np.count_nonzero(out != x, axis=1) <= 10)
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
        assert np.allclose(ch.relative_displacement(x, out), 0.01, rtol=1e-6)

    def test_shared_offset_is_shared(self):
        x = unit_vectors(6, 256)
        out = ch.perturb(x, "shared_offset", 0.1, np.random.default_rng(0))
        diffs = out - x
        assert np.allclose(diffs, diffs[0])

    def test_unknown_kind(self):
        with pytest.raises(ValueError):
            ch.perturb(unit_vectors(1, 8), "nope", 0.1, np.random.default_rng(0))

    def test_legacy_delta_matches_original_settings(self):
        assert ch.legacy_delta("noise", 0.005, 3072) == pytest.approx(0.277, abs=1e-3)
        assert ch.legacy_delta("offset", 0.05, 3072) == pytest.approx(1.600, abs=1e-3)
        assert ch.legacy_delta("noise", 0.01, 768, norm=19.5) == pytest.approx(0.0142, abs=1e-4)


class TestExclusion:
    def test_low_variance_coordinates_finds_the_constant_ones(self):
        x = unit_vectors(50, 64)
        x[:, [5, 40]] = 1e-5 + 1e-7 * np.random.default_rng(0).normal(size=(50, 2))
        assert set(ch.low_variance_coordinates(x, 2)) == {5, 40}
        assert ch.low_variance_coordinates(x, 0) == ()

    @pytest.mark.parametrize("make", [
        lambda ex: ch.ArcGivensChannel(bits_per_pair=8, eps=0.01, exclude=ex),
        lambda ex: ch.QIMChannel(delta_rel=0.01, levels=4, exclude=ex),
    ])
    def test_excluded_coordinates_are_untouched_and_roundtrip_is_exact(self, make):
        covers = unit_vectors(5, 257)
        exclude = (3, 100, 256)
        channel = make(exclude)
        payload, stego, _, decoded = roundtrip(channel, covers, storage="f32")
        assert ch.bit_error_rate(payload, decoded) == 0.0
        assert np.array_equal(stego[:, list(exclude)], covers[:, list(exclude)])
        assert channel.capacity_bits(257) < make(()).capacity_bits(257) or channel.name == "arc_givens"

    def test_capacity_accounts_for_exclusion(self):
        assert ch.QIMChannel(levels=4, exclude=(1, 2)).capacity_bits(100) == 98 * 2
        assert ch.ArcGivensChannel(bits_per_pair=10, exclude=(1, 2, 3)).capacity_bits(100) == 48 * 10
