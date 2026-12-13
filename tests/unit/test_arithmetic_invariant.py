# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the half-precision division invariant and the low-bit channel adapted to it.

The synthetic tests build vectors that are ``RN16(u / n)`` by construction.
The baseline tests use the 68 committed ``text-embedding-3-large`` vectors and
pin the numbers quoted in the module docstrings (how many clean vectors the
invariant explains, what the naive channels and benign processing do to it,
what the adapted channel carries).
"""

import time
from pathlib import Path

import numpy as np
import pytest

from analysis.detectors import arithmetic as ar
from steganography import adapted as ad
from steganography import channels as ch

BASELINE = Path(__file__).resolve().parents[2] / "results" / "empirical" / "20260505_144136" / "embeddings_baseline.npy"
needs_baseline = pytest.mark.skipif(not BASELINE.exists(), reason="committed baseline embeddings not present")

DIM = 3072
KEY = "arithmetic-test-key"


def quotient_vectors(n: int, divisor_fraction: int, seed: int = 0, dim: int = DIM) -> np.ndarray:
    """``RN16(u / d)`` for half-precision Gaussian ``u`` and one half-precision divisor with the given fraction field."""
    u = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float16)
    divisor = np.float16(32.0 * (1024 + divisor_fraction) / 1024)  # about the norm of u
    return (u / divisor).astype(np.float16).astype(np.float64)


def randomise_low_bits(x: np.ndarray, k: int, seed: int = 1) -> np.ndarray:
    raw = x.astype(np.float16).view(np.uint16)
    noise = np.random.default_rng(seed).integers(0, 1 << k, size=x.shape).astype(np.uint16)
    return ((raw & ~np.uint16((1 << k) - 1)) | noise).view(np.float16).astype(np.float64)


@pytest.fixture(scope="module")
def baseline() -> np.ndarray:
    return np.load(BASELINE).astype(np.float64)


class TestDivisionTables:
    def test_quotient_table_is_numpy_half_precision_division(self):
        tables = ar.division_tables()
        significand = (np.arange(1024, 2048) / 1024.0).astype(np.float16)
        raw = (significand[None, :] / significand[:, None]).astype(np.float16).view(np.uint16)  # [divisor, dividend]
        assert np.array_equal(raw & 0x3FF, tables.quotient)
        assert np.array_equal((raw >> 10) & 0x1F, np.where(tables.borrow, 14, 15))

    def test_image_structure(self):
        tables = ar.division_tables()
        unreachable = (tables.preimages == 0).sum(axis=1)
        assert set(np.unique(tables.preimages)) == {0, 1, 2}
        assert np.array_equal((tables.preimages == 2).sum(axis=1), unreachable)
        assert np.array_equal(np.flatnonzero(unreachable == 0), [0, 1023])
        m_n = np.arange(1024, 2048)
        assert np.abs(unreachable - (m_n - 1024) * (2048 - m_n) / m_n).max() < 0.5
        assert unreachable.max() == 176
        # every unreachable significand lies above 2048 * 1024 / M_n
        lowest = np.array([np.flatnonzero(row == 0).min() + 1024 if (row == 0).any() else 4096 for row in tables.preimages])
        assert np.all(lowest > 2048 * 1024 / m_n)

    def test_dividend_table_inverts_the_quotient_where_it_is_unique(self):
        tables = ar.division_tables()
        for m in (1, 37, 408, 900, 1022):
            unique = np.flatnonzero(tables.preimages[m] == 1)
            assert np.array_equal(tables.quotient[m][tables.dividend[m][unique]], unique)
            assert np.all(tables.dividend[m][tables.preimages[m] != 1] == -1)

    def test_tables_are_cached_and_read_only(self):
        tables = ar.division_tables()
        assert tables is ar.division_tables()
        with pytest.raises(ValueError):
            tables.quotient[0, 0] = 1

    def test_chance_model(self):
        assert ar.log_uniform_significand_law().sum() == pytest.approx(1.0)
        rate = ar.chance_miss_rate()
        assert rate[0] == 0 and rate[1023] == 0
        assert 0.14 < rate.max() < 0.16 and 0.10 < np.median(rate) < 0.12
        uniform = ar.chance_miss_rate(np.ones(1024))
        assert uniform.max() == pytest.approx(176 / 1024)
        for bad in (np.ones(10), -np.ones(1024), np.zeros(1024)):
            with pytest.raises(ValueError):
                ar.chance_miss_rate(bad)


class TestDetectorSynthetic:
    @pytest.mark.parametrize("fraction", [150, 408, 700, 950])
    def test_quotients_are_explained_and_the_divisor_is_recovered(self, fraction):
        x = quotient_vectors(6, fraction, seed=fraction)
        found = ar.HalfPrecisionDivisionDetector().explain(x)
        assert np.all(found.score == 0)
        assert np.all(found.explained) and not found.weak.any()
        assert np.all(found.divisor == fraction)
        assert np.all(found.evidence > 100)
        assert all(ar.exact_divisors(v)[0] == fraction for v in x)

    @pytest.mark.parametrize("k", [1, 4])
    def test_rewritten_low_bits_are_flagged(self, k):
        x = quotient_vectors(12, 700, seed=3)
        det = ar.HalfPrecisionDivisionDetector().fit(x)
        assert det.applicable_ and det.clean_summary_["n_flagged"] == 0
        found = det.explain(randomise_low_bits(x, k))
        assert np.all(found.score > 0)
        assert not found.explained.any()
        assert np.all(det.evidence(randomise_low_bits(x, k)) < det.min_evidence)

    def test_score_counts_coordinates_the_divisor_cannot_produce(self):
        x = quotient_vectors(1, 408, seed=5)
        hole = int(np.flatnonzero(ar.division_tables().preimages[408] == 0)[0])
        impossible = np.array([(15 << 10) | hole], dtype=np.uint16).view(np.float16).astype(np.float64)[0]
        det = ar.HalfPrecisionDivisionDetector()
        for count in (1, 2, 4):
            edited = x.copy()
            edited[0, :count] = impossible
            found = det.explain(edited)
            assert found.score[0] == count
            assert found.best_divisor[0] == 408 and found.misses[0] == count
            assert found.expected_misses[0] > 100

    def test_weak_divisors_are_reported_as_weak(self):
        det = ar.HalfPrecisionDivisionDetector()
        near_two = det.explain(quotient_vectors(4, 1020, seed=7))
        assert np.all(near_two.weak) and not near_two.explained.any()
        assert np.all(near_two.divisor == 1020)
        assert np.all((near_two.evidence > 0) & (near_two.evidence < 20))
        assert det.explain(quotient_vectors(4, 1020, seed=7)).summary()["n_weak_evidence"] == 4
        power_of_two = det.explain(quotient_vectors(4, 0, seed=8))
        assert np.all(power_of_two.evidence == 0) and np.all(power_of_two.divisor == 0)
        assert not power_of_two.weak.any() and np.all(power_of_two.score > 0)

    def test_off_grid_coordinates_count_as_misses(self):
        x = quotient_vectors(2, 700, seed=9)
        edited = x.copy()
        edited[0, :5] += 1e-7
        edited[1, 0] = np.nan
        found = ar.HalfPrecisionDivisionDetector().explain(edited)
        assert found.n_off_grid.tolist() == [5, 1]
        assert found.score.tolist() == [5.0, 1.0]
        assert np.all(found.divisor == -1) and np.all(found.evidence == 0)
        assert ar.exact_divisors(edited[0]).size == 0
        # float32 output of a float16 model: every coordinate is off the grid
        wide = np.random.default_rng(0).normal(size=(2, 256)).astype(np.float32).astype(np.float64)
        assert np.all(ar.HalfPrecisionDivisionDetector().score(wide) >= 250)

    def test_not_applicable_when_clean_data_are_not_half_precision(self):
        clean = np.random.default_rng(0).normal(size=(5, 256))
        det = ar.HalfPrecisionDivisionDetector().fit(clean)
        assert det.applicable_ is False
        assert np.all(det.score(clean + 1.0) == 0)
        assert "not_applicable" in det.clean_summary_

    def test_short_vectors_cannot_be_tested(self):
        x = quotient_vectors(3, 700, seed=11, dim=64)
        found = ar.HalfPrecisionDivisionDetector().explain(randomise_low_bits(x, 1))
        assert not found.testable.any()
        assert np.all(found.score == 0) and np.all(found.best_divisor == -1)

    def test_reference_distribution_can_be_supplied(self):
        x = quotient_vectors(8, 700, seed=13)
        pooled = ar.significand_histogram(x).sum(axis=0)
        det = ar.HalfPrecisionDivisionDetector(reference=pooled)
        assert np.all(det.score(x) == 0)
        assert np.all(det.score(randomise_low_bits(x, 1)) > 0)
        assert np.array_equal(ar.unreachable_counts(x)[:, 700], np.zeros(8, dtype=np.int64))

    def test_scores_a_few_hundred_vectors_quickly(self):
        x = np.concatenate([quotient_vectors(150, 700, seed=1), randomise_low_bits(quotient_vectors(150, 300, seed=2), 2)])
        det = ar.HalfPrecisionDivisionDetector()
        start = time.perf_counter()
        scores = det.score(x)
        elapsed = time.perf_counter() - start
        assert np.all(scores[:150] == 0) and np.all(scores[150:] > 0)
        assert elapsed < 15.0  # about 0.3 s on one core; the bound only catches a non-vectorised regression


class TestAdaptedChannelSynthetic:
    @pytest.mark.parametrize("k", [1, 2, 3, 4])
    @pytest.mark.parametrize("fraction", [60, 700])
    def test_blind_roundtrip_keeps_the_invariant(self, k, fraction):
        covers = quotient_vectors(4, fraction, seed=20 + k)
        channel = ad.DivisionAwareLowBitChannel(k=k)
        payloads = ad.random_payloads(channel, covers, np.random.default_rng(k))
        stego = ch.encode_batch(channel, covers, payloads, KEY, record_ids=["a", "b", "c", "d"])
        decoded = ad.decode_all(channel, stego, KEY, ["a", "b", "c", "d"])
        assert all(p.size > 0 for p in payloads)
        assert ad.ragged_bit_error_rate(payloads, decoded) == 0.0
        assert ch.native_precision(stego) == "f16"
        assert np.all(ar.HalfPrecisionDivisionDetector().score(stego) == 0)
        assert np.any(stego != covers)

    def test_only_normal_coordinates_move_and_signs_are_kept(self):
        cover = quotient_vectors(1, 700, seed=31)[0]
        cover[:40] = np.float16(3e-6)  # subnormal
        cover[40:50] = 0.0
        channel = ad.DivisionAwareLowBitChannel(k=4)
        stego = channel.encode(cover, np.ones(channel.capacity_bits_for(cover), dtype=np.uint8), KEY, 0)
        assert np.array_equal(stego[:50], cover[:50])
        assert np.array_equal(np.sign(stego), np.sign(cover))
        assert ch.relative_displacement(cover, stego)[0] < 0.01

    def test_capacity_is_data_dependent_and_checked(self):
        channel = ad.DivisionAwareLowBitChannel(k=2)
        few_dry_blocks = quotient_vectors(1, 60, seed=1)[0]
        many_dry_blocks = quotient_vectors(1, 1000, seed=1)[0]
        assert 0 < channel.capacity_bits_for(few_dry_blocks) < channel.capacity_bits_for(many_dry_blocks) <= channel.max_capacity_bits(DIM)
        with pytest.raises(NotImplementedError):
            channel.capacity_bits(DIM)
        with pytest.raises(ValueError):
            channel.encode(many_dry_blocks, np.zeros(5, dtype=np.uint8), KEY, 0)
        unchecked = ad.DivisionAwareLowBitChannel(k=2, check_bits=0)
        assert unchecked.capacity_bits_for(many_dry_blocks) == channel.capacity_bits_for(many_dry_blocks) + 32

    def test_record_id_and_half_precision_cover_are_required(self):
        channel = ad.DivisionAwareLowBitChannel(k=1)
        cover = quotient_vectors(1, 700, seed=2)[0]
        bits = np.zeros(channel.capacity_bits_for(cover), dtype=np.uint8)
        with pytest.raises(ValueError):
            channel.encode(cover, bits, KEY, None)
        with pytest.raises(ValueError):
            channel.decode(cover, KEY, None)
        with pytest.raises(ValueError):
            channel.capacity_bits_for(cover + 1e-7)
        with pytest.raises(ValueError):
            ad.DivisionAwareLowBitChannel(k=0)
        with pytest.raises(ValueError):
            ad.DivisionAwareLowBitChannel(k=2, check_bits=-1)

    def test_keystream_depends_on_key_and_record(self):
        channel = ad.DivisionAwareLowBitChannel(k=2)
        cover = quotient_vectors(1, 700, seed=4)[0]
        bits = np.zeros(channel.capacity_bits_for(cover), dtype=np.uint8)
        first, second = channel.encode(cover, bits, KEY, 1), channel.encode(cover, bits, KEY, 2)
        assert np.mean(first != second) > 0.5
        assert np.array_equal(first, channel.encode(cover, bits, KEY, 1))
        assert np.array_equal(channel.decode(first, KEY, 1), bits)
        # wrong key or wrong record: no check word, so no payload is reported
        assert channel.decode(first, "other-key", 1).size == 0
        assert channel.decode(first, KEY, 2).size == 0
        clear = ad.DivisionAwareLowBitChannel(k=2, whiten=False)
        assert np.array_equal(clear.decode(clear.encode(cover, bits, KEY, 1), KEY, 1), bits)

    def test_vectors_without_a_divisor_carry_nothing(self):
        channel = ad.DivisionAwareLowBitChannel(k=1)
        naive = randomise_low_bits(quotient_vectors(1, 700, seed=6), 1)[0]
        assert channel.capacity_bits_for(naive) == 0
        assert np.array_equal(channel.encode(naive, np.zeros(0, dtype=np.uint8), KEY, 0), naive)
        assert channel.decode(naive, KEY, 0).size == 0
        clean = quotient_vectors(1, 700, seed=6)[0]
        assert channel.decode(clean, KEY, 0).size == 0  # a clean vector holds no check word

    def test_rescaling_the_stored_vector_destroys_the_payload(self):
        channel = ad.DivisionAwareLowBitChannel(k=2)
        cover = quotient_vectors(1, 700, seed=8)[0]
        bits = np.random.default_rng(0).integers(0, 2, channel.capacity_bits_for(cover), dtype=np.uint8)
        stego = channel.encode(cover, bits, KEY, 0)
        assert channel.decode(ch.to_precision(stego * 1.001, "f16"), KEY, 0).size == 0
        assert np.array_equal(channel.decode(stego.astype(np.float32), KEY, 0), bits)  # a lossless widening is harmless

    def test_ragged_bit_error_rate(self):
        sent = [np.array([0, 1, 1, 0], dtype=np.uint8), np.array([1, 1], dtype=np.uint8), np.zeros(0, dtype=np.uint8)]
        assert ad.ragged_bit_error_rate(sent, sent) == 0.0
        garbled = [np.array([0, 1, 0, 0], dtype=np.uint8), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8)]
        assert ad.ragged_bit_error_rate(sent, garbled) == pytest.approx(3 / 6)
        assert ad.ragged_bit_error_rate([], []) == 0.0


@needs_baseline
class TestCommittedBaseline:
    def test_clean_vectors_are_explained_except_three_weak_ones(self, baseline):
        det = ar.HalfPrecisionDivisionDetector().fit(baseline)
        found = det.explain(baseline)
        assert det.applicable_ and baseline.shape == (68, DIM)
        assert np.all(found.evidence > 0)  # all 68 have an informative divisor with no miss
        assert int(found.explained.sum()) == 65
        assert np.flatnonzero(found.score > 0).tolist() == [6, 25, 61]
        assert np.flatnonzero(found.weak).tolist() == [6, 25, 61]
        assert found.divisor[[6, 25, 61]].tolist() == [1020, 7, 1020]
        assert found.evidence[[6, 25, 61]] == pytest.approx([5.9, 15.1, 5.9], abs=0.05)
        assert np.median(found.evidence) == pytest.approx(127.7, abs=0.05)
        assert det.clean_summary_["n_flagged"] == 3 and det.clean_summary_["flag_rate"] == pytest.approx(3 / 68)
        assert np.array_equal(det.clean_scores_, found.score)
        fractions = np.sort(found.divisor)
        assert fractions[28] == 169 and fractions[29] == 740  # within 1.007..1.165 or 1.723..1.996 of a power of two

    def test_pooled_histogram_reference_reproduces_the_review_figures(self, baseline):
        pooled = ar.significand_histogram(baseline).sum(axis=0)
        found = ar.HalfPrecisionDivisionDetector(reference=pooled).explain(baseline)
        assert np.quantile(found.evidence, [0.0, 0.1, 0.5]) == pytest.approx([5.4, 34.6, 124.5], abs=0.06)
        assert np.flatnonzero(found.weak).tolist() == [6, 25, 61]
        log_uniform = ar.explain_division(baseline)
        assert np.array_equal(found.divisor, log_uniform.divisor)
        assert np.abs(log_uniform.evidence / found.evidence - 1.0).max() < 0.11
        octiles = (pooled / pooled.sum()).reshape(8, 128).sum(axis=1) / ar.log_uniform_significand_law().reshape(8, 128).sum(axis=1)
        assert np.abs(octiles - 1.0).max() < 0.01

    def test_naive_on_grid_channels_are_all_flagged(self, baseline):
        det = ar.HalfPrecisionDivisionDetector().fit(baseline)
        n, dim = baseline.shape
        rng = np.random.default_rng(7)
        low_bit = ch.LowBitChannel(k=1, precision="f16")
        qim = ch.QIMChannel(delta_rel=0.01, levels=4, precision="f16")
        arc = ch.ArcGivensChannel(bits_per_pair=3, eps=0.005)
        stego = {
            "low_bit": ch.encode_batch(low_bit, baseline, ch.random_payload(rng, n, low_bit.capacity_bits(dim)), KEY),
            "qim": ch.encode_batch(qim, baseline, ch.random_payload(rng, n, qim.capacity_bits(dim)), KEY),
            "arc": ch.to_precision(ch.encode_batch(arc, baseline, ch.random_payload(rng, n, arc.capacity_bits(dim)), KEY), "f16"),
        }
        for name, vectors in stego.items():
            assert ch.native_precision(vectors) == "f16", name
            found = det.explain(vectors)
            assert np.all(found.score > 0), name
            assert not found.explained.any(), name
            assert np.all(found.evidence < det.min_evidence), name

    def test_benign_rescaling_destroys_the_invariant(self, baseline):
        det = ar.HalfPrecisionDivisionDetector().fit(baseline)
        rescaled = ch.to_precision(baseline * 1.001, "f16")
        renormalised = ch.to_precision(baseline / np.linalg.norm(baseline, axis=1, keepdims=True), "f16")
        assert int((det.score(rescaled) > 0).sum()) == 65
        assert 20 <= int((det.score(renormalised) > 0).sum()) <= 34  # 27 here; the last bit of the norm is platform-dependent
        assert np.array_equal(det.score(ch.to_precision(baseline, "f32")), det.clean_scores_)

    @pytest.mark.parametrize(("k", "mean_bytes", "min_bytes", "max_bytes"), [
        (1, 333.7, 249.5, 376.5),
        (2, 630.3, 339.2, 754.8),
        (3, 837.8, 171.9, 1132.6),
        (4, 975.5, 96.5, 1511.5),
    ])
    def test_adapted_channel_roundtrip_and_detector_view(self, baseline, k, mean_bytes, min_bytes, max_bytes):
        det = ar.HalfPrecisionDivisionDetector().fit(baseline)
        clean = det.explain(baseline)
        channel = ad.DivisionAwareLowBitChannel(k=k)
        ids = np.arange(baseline.shape[0])
        payloads = ad.random_payloads(channel, baseline, np.random.default_rng(100 + k))
        stego = ch.encode_batch(channel, baseline, payloads, KEY, record_ids=ids)
        decoded = ad.decode_all(channel, stego, KEY, ids)

        assert ad.ragged_bit_error_rate(payloads, decoded) == 0.0
        payload_bytes = np.array([p.size for p in payloads]) / 8
        assert payload_bytes.mean() == pytest.approx(mean_bytes, abs=0.06)
        assert payload_bytes.min() == pytest.approx(min_bytes, abs=0.06)
        assert payload_bytes.max() == pytest.approx(max_bytes, abs=0.06)

        assert ch.native_precision(stego) == "f16"
        assert not np.any(stego == 0)
        found = det.explain(stego)
        assert np.array_equal(found.explained, clean.explained)
        assert np.all(found.score[clean.explained] == 0)
        assert np.array_equal(found.score > 0, clean.score > 0)  # the same three weak vectors, no others
        assert np.array_equal(found.evidence[clean.explained], clean.evidence[clean.explained])
        assert ch.relative_displacement(baseline, stego).mean() < 0.0005 * 2**k

    @pytest.mark.parametrize(("k", "mean_bytes"), [(1, 337.7), (2, 634.3), (3, 841.8), (4, 979.5)])
    def test_payload_without_check_word_matches_the_review(self, baseline, k, mean_bytes):
        channel = ad.DivisionAwareLowBitChannel(k=k, check_bits=0)
        payload_bytes = np.array([channel.capacity_bits_for(v) for v in baseline]) / 8
        assert payload_bytes.mean() == pytest.approx(mean_bytes, abs=0.06)

    def test_check_word_settles_which_divisor_the_receiver_uses(self, baseline):
        """Without it, some encodings of covers with a small divisor fraction decode under a stronger neighbour."""
        divisor = ar.explain_division(baseline).divisor
        rows = np.flatnonzero(divisor <= 40)
        unconfirmed, confirmed = ad.DivisionAwareLowBitChannel(k=2, check_bits=0), ad.DivisionAwareLowBitChannel(k=2)
        failures = second_choice = 0
        for row in rows:
            cover = baseline[row]
            for key in range(20):
                try:
                    unconfirmed.encode(cover, np.zeros(unconfirmed.capacity_bits_for(cover), dtype=np.uint8), f"key-{key}", int(row))
                except ad.DivisorRecoveryError:
                    failures += 1
                bits = np.zeros(confirmed.capacity_bits_for(cover), dtype=np.uint8)
                stego = confirmed.encode(cover, bits, f"key-{key}", int(row))  # raises if it would not decode
                second_choice += int(ar.exact_divisors(stego)[0] != divisor[row])
        assert rows.size == 10
        assert failures >= 1  # 9 of 200 with these keys
        assert second_choice >= 1  # the receiver really had to pass over a stronger divisor
