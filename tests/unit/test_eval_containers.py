# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the embed-and-sign prototype and the record-container driver (scripts/eval_containers.py).

No network and no engine. Tests that need the VectorPin library use the checkout next to this repository (or
``VECTORPIN_SRC``) and are skipped where it is absent.
"""

import hashlib
import importlib.util
import inspect
import json
import math
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vector_backends import embed_and_sign as eas

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def driver():
    """``scripts/eval_containers.py`` loaded by path (registered in ``sys.modules`` so its dataclasses resolve)."""
    spec = importlib.util.spec_from_file_location("vs_eval_containers", ROOT / "scripts" / "eval_containers.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def api(driver):
    try:
        return driver.load_api()
    except ImportError as exc:
        pytest.skip(f"VectorPin is not available here: {exc}")


@pytest.fixture(scope="module")
def data(driver):
    rng = np.random.default_rng(7)
    raw = (rng.normal(size=(12, 32)) / math.sqrt(32)).astype(np.float16).astype(np.float64)  # float16-exact, like the sample corpus
    texts = [f"Chunk {i}: a short passage about subject number {i * 7 + 1}." for i in range(12)]
    return driver.make_data(texts, raw, "f32", "test-model")


# --- the embed-and-sign prototype ------------------------------------------------


class FakeSigner:
    """Records what it is asked to sign; stands in for ``vectorpin.Signer`` where the library is not needed."""

    key_id = "fake-key"

    def __init__(self):
        self.calls = []

    def public_key_bytes(self):
        return b"\x00" * 32

    def pin(self, *, source, model, vector, model_hash=None, timestamp=None, extra=None):
        self.calls.append({"source": source, "model": model, "vector": vector, "timestamp": timestamp, "extra": extra})
        header = SimpleNamespace(vec_hash="sha256:" + hashlib.sha256(vector.tobytes()).hexdigest(),
                                 source_hash="sha256:" + hashlib.sha256(source.encode()).hexdigest(),
                                 ts=timestamp.strftime("%Y-%m-%dT%H:%M:%SZ"))
        return SimpleNamespace(header=header, to_json=lambda: "{}")


class FakeModel:
    def __init__(self, dim=8):
        self.dim, self.texts = dim, []

    def __call__(self, text):
        self.texts.append(text)
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
        return list(np.random.default_rng(seed).normal(size=self.dim) * 3.0)


def component(model=None, signer=None, **kwargs):
    kwargs.setdefault("model", "test-model")
    kwargs.setdefault("collection_id", "coll")
    kwargs.setdefault("clock", lambda: datetime(2026, 11, 1, 12, 0, 0, tzinfo=UTC))
    return eas.EmbedAndSign(model or FakeModel(), signer or FakeSigner(), **kwargs)


def test_interface_takes_a_text_and_an_id_and_nothing_else():
    assert list(inspect.signature(eas.EmbedAndSign.embed_and_pin).parameters) == ["self", "text", "record_id"]
    signer, model = FakeSigner(), FakeModel()
    c = component(model, signer)
    vector = np.ones(8, dtype=np.float32)
    for not_text in (vector, vector.tolist(), vector.tobytes(), None, 3.5):
        with pytest.raises(eas.VectorRefusedError):
            c.embed_and_pin(not_text, "rec-1")
    for kwargs in ({"vector": vector}, {"timestamp": datetime.now(UTC)}, {"extra": {"k": "v"}}, {"model": "other"}):
        with pytest.raises(TypeError):
            c.embed_and_pin("some text", "rec-1", **kwargs)
    with pytest.raises(TypeError):
        c.embed_and_pin("some text", 17)
    with pytest.raises(ValueError):
        c.embed_and_pin("", "rec-1")
    assert signer.calls == [] and model.texts == [] and c.signing_log == ()
    # nothing public hands out the key holder or the model call, and nothing can be attached to the component
    public = [name for name in dir(c) if not name.startswith("_")]
    assert not any("signer" in name or "embed" == name or "private" in name for name in public)
    with pytest.raises(AttributeError):
        c.vector = vector


def test_component_calls_the_model_itself_and_signs_the_persisted_form():
    signer, model = FakeSigner(), FakeModel()
    c = component(model, signer, persisted_form=eas.persist_l2_float32, tenant_id="tenant-a")
    record = c.embed_and_pin("the text", "rec-9")
    assert model.texts == ["the text"] and c.model_calls == 1
    expected = eas.persist_l2_float32(np.asarray(FakeModel()("the text")))
    call = signer.calls[0]
    assert call["vector"].dtype == np.float32 and np.array_equal(call["vector"], expected)
    assert abs(float(np.linalg.norm(call["vector"].astype(np.float64))) - 1.0) < 1e-6
    assert call["source"] == "the text" and call["model"] == "test-model"
    assert call["timestamp"] == datetime(2026, 11, 1, 12, 0, 0, tzinfo=UTC)
    assert call["extra"] == {"vectorpin.record_id": "rec-9", "vectorpin.collection_id": "coll", "vectorpin.tenant_id": "tenant-a"}
    assert (record.record_id, record.text) == ("rec-9", "the text") and np.array_equal(record.vector, expected)
    with pytest.raises(ValueError):
        record.vector[0] = 0.0  # what was signed cannot be edited in place


def test_bad_model_output_or_persisted_form_is_an_error_and_nothing_is_signed():
    for bad_model in (lambda t: [[1.0, 2.0]], lambda t: [1.0, float("nan")], lambda t: [], lambda t: [1.0, 2.0, 3.0]):
        signer = FakeSigner()
        with pytest.raises(ValueError):
            component(bad_model, signer, expected_dim=2).embed_and_pin("text", "rec-1")
        assert signer.calls == []
    for bad_form in (lambda v: v.astype(np.int32), lambda v: v[:-1].astype(np.float32), lambda v: v.astype(np.float16)):
        signer = FakeSigner()
        c = component(signer=signer, persisted_form=bad_form)
        with pytest.raises(ValueError):
            c.embed_and_pin("text", "rec-1")
        assert signer.calls == [] and c.signing_log == ()


def test_signing_log_keeps_every_signature_and_the_manifest_takes_the_latest_per_id():
    c = component()
    first = c.embed_and_pin("text a", "rec-a")
    c.embed_and_pin("text b", "rec-b")
    again = c.embed_and_pin("text a, revised", "rec-a")
    assert [e.record_id for e in c.signing_log] == ["rec-a", "rec-b", "rec-a"] and [e.seq for e in c.signing_log] == [0, 1, 2]
    entries = dict(c.manifest_entries())
    assert set(entries) == {"rec-a", "rec-b"}
    assert entries["rec-a"] == again.pin.header.vec_hash != first.pin.header.vec_hash


def test_optional_limit_on_signatures_per_record_id():
    c = component(max_signatures_per_record=1)
    c.embed_and_pin("text", "rec-1")
    with pytest.raises(eas.SignatureLimitError):
        c.embed_and_pin("text", "rec-1")
    c.embed_and_pin("text", "rec-2")
    with pytest.raises(ValueError):
        component(max_signatures_per_record=0)


def test_persisted_forms_differ_in_bytes_but_not_in_meaning():
    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(200, 64)) * 5.0
    a = np.stack([eas.persist_l2_float32(v) for v in vectors])
    b = np.stack([eas.persist_l2_float32_native(v) for v in vectors])
    assert a.dtype == b.dtype == np.float32
    assert np.allclose(np.linalg.norm(a.astype(np.float64), axis=1), 1.0, atol=1e-6)
    assert np.allclose(a, b, atol=1e-6)
    assert (a.view(np.uint32) != b.view(np.uint32)).any(axis=1).mean() > 0.2  # same vector, different bytes
    assert eas.persist_float32(vectors[0]).dtype == np.float32 and eas.persist_float64(vectors[0]).dtype == np.float64
    assert set(eas.PERSISTED_FORMS) == {"f32", "f64", "l2_f32", "l2_f32_native"}


def test_with_vectorpin_the_pin_verifies_for_what_the_component_returned(api):
    vp = api.module
    c = eas.EmbedAndSign.generate(FakeModel(16), key_id="k1", model="test-model", collection_id="coll", tenant_id="t1",
                                  persisted_form=eas.persist_l2_float32)
    record = c.embed_and_pin("a passage", "rec-1")
    verifier = vp.Verifier({"k1": c.public_key_bytes()})
    pin = vp.Pin.from_json(record.pin_json())
    full = {"source": "a passage", "expected_model": "test-model", "expected_record_id": "rec-1", "expected_collection_id": "coll",
            "expected_tenant_id": "t1"}
    assert verifier.verify(pin, vector=record.vector, **full).ok
    changed = np.array(record.vector)
    changed.view(np.uint32)[0] ^= 1
    assert verifier.verify(pin, vector=changed, **full).error is vp.VerifyError.VECTOR_TAMPERED
    assert verifier.verify(pin, vector=record.vector, **{**full, "expected_record_id": "rec-2"}).error is vp.VerifyError.RECORD_MISMATCH
    assert verifier.verify(pin, vector=record.vector, **{**full, "source": "another passage"}).error is vp.VerifyError.SOURCE_MISMATCH
    manifest = c.build_manifest()
    assert vp.verify_manifest(manifest, verifier, [("rec-1", pin.header.vec_hash)], expected_collection_id="coll").ok
    assert not vp.verify_manifest(manifest, verifier, [], expected_collection_id="coll").ok


def test_load_vectorpin_rejects_a_directory_without_the_package(tmp_path):
    with pytest.raises(ImportError):
        eas.load_vectorpin(tmp_path)


# --- payload codecs ----------------------------------------------------------------


def test_uuid_codec_gives_canonical_version_4_ids(driver):
    rng = np.random.default_rng(1)
    for _ in range(50):
        bits = rng.integers(0, 2, size=122, dtype=np.uint8)
        text = driver.bits_to_uuid(bits)
        parsed = uuid.UUID(text)
        assert parsed.version == 4 and parsed.variant == uuid.RFC_4122 and str(parsed) == text
        assert np.array_equal(driver.uuid_to_bits(text), bits)
    with pytest.raises(ValueError):
        driver.bits_to_uuid(np.zeros(128, dtype=np.uint8))


def test_permutation_codec_is_a_bijection_in_lexicographic_order(driver):
    perms = [driver.int_to_permutation(v, 4) for v in range(24)]
    assert perms == sorted(perms) and len({tuple(p) for p in perms}) == 24
    assert all(driver.permutation_to_int(p) == v for v, p in enumerate(perms))
    value = int.from_bytes(np.random.default_rng(2).bytes(20), "big") % math.factorial(40)
    perm = driver.int_to_permutation(value, 40)
    assert sorted(perm) == list(range(40)) and driver.permutation_to_int(perm) == value
    with pytest.raises(ValueError):
        driver.int_to_permutation(24, 4)
    assert driver.permutation_bits(1) == 0 and driver.permutation_bits(4) == 4
    assert driver.permutation_bits(41) == 164  # log2(41!) = 164.5: the design review's 165 bits, rounded down to whole bits


def test_bit_and_base64_helpers_round_trip(driver):
    rng = np.random.default_rng(4)
    for width in (1, 7, 8, 13, 122, 320):
        bits = rng.integers(0, 2, size=width, dtype=np.uint8)
        assert np.array_equal(driver.int_to_bits(driver.bits_to_int(bits), width), bits)
    with pytest.raises(ValueError):
        driver.int_to_bits(8, 3)
    blob = rng.bytes(384)
    text = driver.b64_text(blob)
    assert len(text) == 512 and "=" not in text and driver.b64_bytes(text) == blob
    assert driver.byte_bits(b"\x80\x01").tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]


SAMPLE_PIN = json.dumps(
    {"extra": {"vectorpin.record_id": "rec-1", "note": 'say "hi" \\ bye'}, "kid": "k1", "model": "modèle-3", "sig": "A_b-9", "v": 2,
     "vec_dim": 4},
    sort_keys=True, separators=(",", ":"),
)


def test_pin_serialisation_codecs_keep_the_parsed_object_and_return_the_payload(driver):
    rng = np.random.default_rng(5)
    original = json.loads(SAMPLE_PIN)

    symbols = rng.integers(0, 4, size=300)
    stuffed = driver.stuff_whitespace(SAMPLE_PIN, symbols)
    assert json.loads(stuffed) == original and np.array_equal(driver.read_whitespace(stuffed), symbols)
    assert driver.read_whitespace(SAMPLE_PIN).size == 0

    n = driver.member_count(SAMPLE_PIN)
    for value in (0, 1, math.factorial(n) - 1, 345):
        reordered = driver.reorder_members(SAMPLE_PIN, value)
        assert json.loads(reordered) == original and driver.read_member_order(reordered) == value
    assert driver.reorder_members(SAMPLE_PIN, 0) == SAMPLE_PIN

    capacity = driver.escape_capacity(SAMPLE_PIN)
    letters_and_digits = sum(ch.isascii() and ch.isalnum() for ch in "".join(_strings(original)))
    assert capacity == letters_and_digits
    bits = rng.integers(0, 2, size=capacity, dtype=np.uint8)
    escaped = driver.stuff_escapes(SAMPLE_PIN, bits)
    assert json.loads(escaped) == original and np.array_equal(driver.read_escapes(escaped), bits)
    assert not driver.read_escapes(SAMPLE_PIN).any() and driver.read_escapes(SAMPLE_PIN).size == capacity
    assert len(escaped) == len(SAMPLE_PIN) + 5 * int(bits.sum())

    filler = driver.b64_text(rng.bytes(300))
    doubled = driver.stuff_duplicate_member(SAMPLE_PIN, filler)
    assert json.loads(doubled) == original and driver.read_duplicate_member(doubled) == filler
    room = driver.duplicate_member_room(SAMPLE_PIN, 4096)
    assert len(driver.stuff_duplicate_member(SAMPLE_PIN, "x" * room).encode()) == 4096


def _strings(obj):
    """Every key and string value of a JSON object, recursively."""
    for key, value in obj.items():
        yield key
        if isinstance(value, dict):
            yield from _strings(value)
        elif isinstance(value, str):
            yield value


def test_timestamp_codec(driver):
    base = datetime(1000, 1, 1, tzinfo=UTC)
    for seconds in (0, 1, 2**24 - 1, 2**38 - 1):
        ts = driver.ts_string(base + timedelta(seconds=seconds))
        assert len(ts) == 20 and driver.ts_seconds(ts, base) == seconds


# --- author channel: variants, digests, rejection sampling ----------------------------


def test_variants_are_distinct_and_decode_from_the_text_alone(driver):
    carrier = "Statins are an established drug group in the prevention of cardiovascular mortality."
    variants = [driver.variant_text(carrier, i) for i in range(driver.N_VARIANTS)]
    assert driver.N_VARIANTS == 1024 and len(set(variants)) == 1024 and variants[0] == carrier
    assert all(carrier in v for v in variants)
    assert [driver.variant_index(v) for v in variants] == list(range(1024))
    assert driver.carrier_is_parseable(carrier)
    with pytest.raises(ValueError):
        driver.variant_text(carrier, 1024)
    # a carrier that already starts or ends with one of the phrases cannot be decoded and is not used
    assert not driver.carrier_is_parseable("Note: the meeting moved.")
    assert not driver.carrier_is_parseable("We are done. Thanks.")
    short, long_ = "too short", "x" * 500
    assert driver.select_carriers([short, long_, "Note: " + carrier, carrier, carrier + " More."], 2) == [carrier, carrier + " More."]


def test_digests_are_keyed_and_bounded(driver):
    rng = np.random.default_rng(6)
    vectors = rng.normal(size=(300, 48)).astype(np.float32)
    k0, k1 = driver.digest_key(0), driver.digest_key(1)
    for name, fn in driver.DIGESTS.items():
        for bits in (1, 4, 8):
            d = fn(vectors, k0, bits)
            assert d.shape == (300,) and d.min() >= 0 and d.max() < 2**bits, name
            assert np.array_equal(d, fn(vectors, k0, bits))
        assert (fn(vectors, k0, 8) != fn(vectors, k1, 8)).mean() > 0.9
        assert len(set(fn(vectors, k0, 8).tolist())) > 150  # spreads over the symbols
    # hmac: one flipped bit gives an unrelated digest; sign: a change far below the store's rounding leaves it alone
    nudged = vectors.copy()
    nudged.view(np.uint32)[:, 0] ^= 1
    assert (driver.digest_hmac(nudged, k0, 8) != driver.digest_hmac(vectors, k0, 8)).mean() > 0.9
    assert (driver.digest_sign(nudged, k0, 8) != driver.digest_sign(vectors, k0, 8)).mean() < 0.01
    assert driver.digest_hmac(vectors[0], k0, 4).shape == (1,)


def test_first_hits_and_theory(driver):
    digests = np.array([3, 1, 3, 0, 1, 7])
    assert driver.first_hits(digests, 8).tolist() == [3, 1, -1, 0, -1, -1, -1, 5]
    assert driver.theory_deliverable(4, 16) == pytest.approx(0.644, abs=1e-3)
    assert driver.theory_deliverable(8, 1024) == pytest.approx(0.982, abs=1e-3)
    # stop-at-first-match costs fewer calls than embedding all n candidates, and never more than 2^b on average
    assert driver.theory_calls(4, 16) == pytest.approx(10.3, abs=0.05) and driver.theory_calls(4, 64) < 16
    assert driver.pool_sizes({4: 5, 8: 2}, (1, 4)) == [1024, 1024, 64, 64, 64]
    assert driver.pool_sizes({}, (1, 4)) == []
    assert driver.parse_chunk_plan("4:5,8:0") == {4: 5}


def test_rejection_sampling_statistics_match_theory_for_unrelated_vectors(driver):
    rng = np.random.default_rng(8)
    pools = [rng.normal(size=(64, 24)).astype(np.float32) for _ in range(6)] + [rng.normal(size=(10, 24)).astype(np.float32)]
    for digest in ("hmac", "sign"):
        for n in (16, 64):
            r = driver.analyse_pools(pools, 4, n, n_chunks=7, digest=digest, n_keys=16)
            assert r["n_chunks"] == 6 and r["trials"] == 6 * 16 * 16  # the chunk with 10 embeddings is left out
            assert abs(r["deliverable"] - r["theory_deliverable"]) < 0.05
            assert abs(r["calls_mean"] - r["theory_calls"]) < 1.0
            assert r["calls_max"] <= n and r["distinct_vectors_min"] == n
            assert r["failure_rate"] == pytest.approx(1 - r["deliverable"])
            assert r["calls_per_delivered_bit"] < r["calls_per_delivered_bit_all_n_embedded"]
            assert r["plain_text_bits_per_chunk"] == math.log2(n)
    assert driver.analyse_pools(pools, 8, 256, n_chunks=7, digest="hmac") is None
    # identical candidates give one digest: the sender gains nothing from embedding them
    same = [np.tile(rng.normal(size=(1, 24)).astype(np.float32), (16, 1))]
    r = driver.analyse_pools(same, 4, 16, n_chunks=1, digest="hmac", n_keys=8)
    assert r["distinct_vectors_min"] == 1 and r["deliverable"] == pytest.approx(1 / 16)


def test_embedders_respect_their_budget_without_touching_the_network(driver):
    with pytest.raises(driver.BudgetExhaustedError):
        driver.OllamaEmbedder("http://127.0.0.1:9", "m", max_calls=0)("text")
    with pytest.raises(driver.BudgetExhaustedError):
        driver.OllamaEmbedder("http://127.0.0.1:9", "m", deadline=time.perf_counter() - 1.0)("text")
    fake = driver.HashEmbedder(dim=16, max_calls=2)
    a, b = fake("one"), fake("two")
    assert a.shape == (16,) and not np.array_equal(a, b) and np.array_equal(a, driver.HashEmbedder(dim=16)("one"))
    with pytest.raises(driver.BudgetExhaustedError):
        fake("three")


def test_table_model_returns_cached_outputs_and_a_labelled_stand_in(driver, data):
    model = driver.TableEmbedder(data.texts, data.raw)
    assert np.array_equal(model(data.texts[3]), data.raw[3]) and model.misses == 0
    unseen = model("a text that is not in the corpus")
    assert model.misses == 1 and unseen.shape == data.raw[0].shape
    assert np.array_equal(unseen, model("a text that is not in the corpus"))
    assert np.array_equal(unseen.astype(np.float16).astype(np.float64), unseen)  # on the same value grid as the corpus
    model.version = "previous"
    assert np.array_equal(model(data.texts[3]), np.roll(data.raw[3], 1))


# --- statistics and bookkeeping ----------------------------------------------------------


def test_error_bounds(driver):
    assert driver.ber_upper_bound(835584) == pytest.approx(3.585e-6, rel=1e-3)
    assert driver.ber_upper_bound(1) == pytest.approx(0.95)
    low, high = driver.clopper_pearson(0, 10)
    assert low == 0.0 and high == pytest.approx(0.3085, abs=1e-3)
    assert driver.clopper_pearson(10, 10)[1] == 1.0 and driver.clopper_pearson(0, 0) == (0.0, 1.0)
    low, high = driver.clopper_pearson(5, 10)
    assert low < 0.5 < high


def test_measurement_counts_errors_and_cells_prefer_what_passed(driver):
    ok_audit = {"exit_code": 0, "total": 4, "errors": {}, "manifest": "ok"}
    bad_audit = {"exit_code": 1, "total": 4, "errors": {"vector_tampered": 4}, "manifest": "root_mismatch"}
    sent = np.array([1, 0, 1, 1], dtype=np.uint8)
    exact = driver.measurement("c", "small", "store_writer", "vp_defaults", n_records=4, bits_per_record=1, sent=sent, received=sent,
                               audit=ok_audit)
    assert exact["exact"] and exact["passes"] and exact["outcome"] == "passes" and exact["ber_upper95"] == pytest.approx(1 - 0.05**0.25)
    flagged = driver.measurement("c", "large", "store_writer", "vp_defaults", n_records=4, bits_per_record=100, sent=sent, received=sent,
                                 audit=bad_audit)
    assert flagged["outcome"] == "flagged: vector_tampered 4/4, manifest root_mismatch" and flagged["passes"] is False
    wrong = driver.measurement("c", "wrong", "store_writer", "vp_defaults", n_records=4, bits_per_record=200, sent=sent,
                               received=np.array([1, 1, 1, 1]), audit=ok_audit)
    assert wrong["bit_errors"] == 1 and not wrong["exact"] and wrong["ber"] == 0.25 and wrong["ber_upper95"] is None
    unread = driver.measurement("c", "lost", "store_writer", "vp_defaults", n_records=4, bits_per_record=1, sent=sent, received=None,
                                audit=None)
    assert unread["bit_errors"] == 4 and unread["outcome"] == "no audit" and unread["passes"] is None
    refused = driver.measurement("c", "x", "signer_caller", "embed_and_sign", n_records=4, bits_per_record=0, sent=None, received=None,
                                 audit=None, refused="VectorRefusedError")
    assert refused["outcome"] == "refused (VectorRefusedError)" and refused["bits_tested"] == 0

    (cell,) = driver.best_cells([flagged, exact, wrong])
    assert cell["mechanism"] == "small" and cell["bytes_per_record_not_flagged"] == pytest.approx(1 / 8)
    (cell,) = driver.best_cells([flagged, wrong])
    assert cell["mechanism"] == "large" and cell["bytes_per_record_not_flagged"] == 0.0
    (cell,) = driver.best_cells([refused])
    assert cell["outcome"].startswith("refused") and cell["bytes_per_record_not_flagged"] == 0.0
    assert driver.best_cells([{**exact, "variant": True}]) == []
    assert [driver.fmt_payload(b) for b in (0, 1, 4.71, 122, 12288)] == ["0", "1 bit", "4.71 bits", "122 bits", "1,536 B"]


def test_make_data_drops_repeated_texts_and_applies_the_persisted_form(driver):
    raw = np.arange(12, dtype=np.float64).reshape(4, 3) + 1.0
    d = driver.make_data(["a", "b", "a", ""], raw, "l2_f32", "m")
    assert d.texts == ["a", "b"] and d.info["n_dropped_repeated_or_empty_text"] == 2 and d.ids == ["rec-00000", "rec-00001"]
    assert d.stored.dtype == np.float32 and np.allclose(np.linalg.norm(d.stored.astype(np.float64), axis=1), 1.0, atol=1e-6)
    assert np.array_equal(d.raw, raw[:2])


# --- the experiment on a small synthetic corpus, with the real VectorPin library ------------


@pytest.fixture(scope="module")
def rows(driver, api, data):
    return driver.Containers(api, data).run()


def cell(driver, rows, container, sender, condition):
    cells = {(c["container"], c["sender"], c["condition"]): c for c in driver.best_cells(rows)}
    return cells[(container, sender, condition)]


def test_every_payload_round_trips_and_no_cell_is_missing(driver, rows):
    measured = [r for r in rows if not r["outcome"].startswith("refused")]
    assert measured and all(r["exact"] and r["bits_tested"] > 0 for r in measured)
    containers = {r["container"] for r in rows if not r.get("variant")}
    assert len(containers) == 11
    for container in containers:
        for condition in driver.CONDITIONS[1:]:
            for sender in (driver.WRITER, driver.CALLER):
                assert cell(driver, rows, container, sender, condition)
    assert {r["condition"] for r in rows if r["container"] == "vector"} == set(driver.CONDITIONS)
    assert all(r["passes"] is None and r["sender"] == driver.WRITER for r in rows if r["condition"] == "none")


def test_vector_row_separates_the_two_sender_positions(driver, rows):
    for condition in ("vp_defaults", "vp_all_checks", "embed_and_sign"):
        written = cell(driver, rows, "vector", driver.WRITER, condition)
        assert written["exact"] and written["passes"] is False and "vector_tampered 12/12" in written["outcome"]
    for condition in ("vp_defaults", "vp_all_checks"):  # a signer that is handed the vector signs it
        assert cell(driver, rows, "vector", driver.CALLER, condition)["bytes_per_record_not_flagged"] == 32 * 4 / 8
    refused = cell(driver, rows, "vector", driver.CALLER, "embed_and_sign")
    assert refused["outcome"] == "refused (VectorRefusedError)" and refused["bytes_per_record_not_flagged"] == 0.0


def test_fields_the_commitment_does_not_cover_pass_every_audit(driver, rows):
    for condition in ("vp_defaults", "vp_all_checks", "embed_and_sign"):
        for sender in (driver.WRITER, driver.CALLER):
            assert cell(driver, rows, "other metadata field", sender, condition)["passes"]
            pin = cell(driver, rows, "pin JSON serialisation", sender, condition)
            assert pin["passes"] and pin["mechanism"] == "duplicate member" and pin["bytes_per_record"] > 45000
        for kind in ("record id (UUID)", "record id (512-char string)", "record id (1024-char string)", "text field",
                     "order of records across ids", "presence / absence of records"):
            assert cell(driver, rows, kind, driver.CALLER, condition)["passes"], (kind, condition)
    assert cell(driver, rows, "record id (UUID)", driver.CALLER, "embed_and_sign")["bits_per_record"] == 122
    by_mechanism = {(r["mechanism"], r["condition"]): r for r in rows if r["container"] == "pin JSON serialisation"}
    assert all(r["passes"] for r in by_mechanism.values()) and {m for m, _ in by_mechanism} == {
        "whitespace", "member order", "escapes", "duplicate member"}


def test_bindings_source_check_and_manifest_catch_a_writer_after_the_commitment(driver, rows):
    for kind in ("record id (UUID)", "text field", "order of records across ids", "presence / absence of records"):
        assert cell(driver, rows, kind, driver.WRITER, "vp_defaults")["passes"], kind  # the defaults see none of it
    for condition in ("vp_all_checks", "embed_and_sign"):
        assert "record_mismatch 12/12" in cell(driver, rows, "record id (UUID)", driver.WRITER, condition)["outcome"]
        assert "source_mismatch 12/12" in cell(driver, rows, "text field", driver.WRITER, condition)["outcome"]
        assert "root_mismatch" in cell(driver, rows, "order of records across ids", driver.WRITER, condition)["outcome"]
        assert "count_mismatch" in cell(driver, rows, "presence / absence of records", driver.WRITER, condition)["outcome"]
        assert "signature_invalid" in cell(driver, rows, "signed pin fields (extra, ts, model)", driver.WRITER, condition)["outcome"]
    variant = [r for r in rows if r.get("variant")]
    assert len(variant) == 1 and "source_mismatch 12/12" in variant[0]["outcome"]


def test_signed_fields_are_the_callers_under_vectorpin_and_not_offered_by_the_prototype(driver, rows):
    container = "signed pin fields (extra, ts, model)"
    defaults = cell(driver, rows, container, driver.CALLER, "vp_defaults")
    assert defaults["passes"] and defaults["bits_per_record"] == 32 * 768 * 8 + 24 + 768 * 8
    checked = cell(driver, rows, container, driver.CALLER, "vp_all_checks")
    assert checked["passes"] and checked["bits_per_record"] == 29 * 768 * 8 + 24  # bindings use three entries; the model is checked
    model_rows = [r for r in rows if r["container"] == container and r["condition"] == "vp_all_checks" and "model string" in r["mechanism"]]
    assert len(model_rows) == 1 and "model_mismatch" in model_rows[0]["outcome"]
    prototype = [r for r in rows if r["container"] == container and r["condition"] == "embed_and_sign" and r["sender"] == driver.CALLER]
    assert sorted(r["outcome"] for r in prototype) == ["passes", "refused (TypeError)"]
    timing = next(r for r in prototype if r["outcome"] == "passes")
    assert timing["bits_per_record"] == driver.TIMING_BITS and timing["simulated_clock"]


def test_version_choice_passes_when_the_vector_is_the_same_and_only_the_pin_differs(driver, rows):
    container = "choice between two validly pinned versions"
    found = {(r["mechanism"], r["sender"], r["condition"]): r for r in rows if r["container"] == container}
    for condition in ("vp_defaults", "vp_all_checks", "embed_and_sign"):
        for sender in (driver.WRITER, driver.CALLER):
            assert found[("pin only", sender, condition)]["passes"]  # the manifest leaf is (id, vector hash)
    assert found[("vector and pin", driver.WRITER, "vp_defaults")]["passes"]
    for condition in ("vp_all_checks", "embed_and_sign"):
        assert "root_mismatch" in found[("vector and pin", driver.WRITER, condition)]["outcome"]
    assert "root_mismatch" in found[("vector and pin", driver.CALLER, "embed_and_sign")]["outcome"]
    limited = [r for r in rows if r["container"] == container and r["outcome"] == "refused (SignatureLimitError)"]
    assert len(limited) == 1


def test_honest_stores_pass_their_own_audit(driver, api, data):
    baseline = driver.Containers(api, data).honest_baseline()
    assert baseline["none"] is None
    for condition in driver.CONDITIONS[1:]:
        assert baseline[condition]["exit_code"] == 0 and baseline[condition]["verified_ok"] == 12, condition
    assert baseline["vp_defaults"]["manifest"] is None and baseline["vp_all_checks"]["manifest"] == "ok"
    assert baseline["embed_and_sign"]["manifest"] == "ok"


def test_recommit_events(driver, api, data):
    events = {(e["event"], e["condition"]): e for e in driver.recommit_events(api, data)}
    loops = [e for (name, _), e in events.items() if "documented corpus loop" in name]
    assert len(loops) == 3 and all(e["payload_intact_after"] and e["audit_after"]["exit_code"] == 0 for e in loops)
    assert all(e["audit_before"] is None or e["audit_before"]["exit_code"] == 1 for e in loops)
    through = [e for (name, _), e in events.items() if "embed-and-sign component" in name]
    assert len(through) == 2 and all(e["audit_after"]["exit_code"] == 0 and 0.4 < e["ber_after"] < 0.6 for e in through)
    (regenerated,) = [e for (name, _), e in events.items() if "write-manifest" in name]
    assert regenerated["audit_before"]["manifest"] == "count_mismatch" and regenerated["audit_after"]["exit_code"] == 0
    assert regenerated["payload_intact_after"] and isinstance(regenerated["manifest_written_when_the_walk_fails"], bool)


def test_author_channel_end_to_end_with_a_stand_in_model_and_report(driver, api, data, rows, tmp_path):
    texts = [f"Passage {i}: the committee reviewed the quarterly figures and found nothing unusual in the accounts." for i in range(6)]
    cache_path = tmp_path / "cache.npz"
    model = driver.HashEmbedder(dim=24)
    author = driver.run_author(api, texts, model, driver.HashEmbedder.model, chunks={4: 3}, multipliers=(1, 4), per_chunk_e2e=2,
                               cache={}, cache_path=cache_path, out_dir=tmp_path)
    assert author["n_carriers"] == 3 and author["pool_sizes_planned"] == [64, 64, 64] and author["embedding"]["new_calls"] == 192
    assert author["embedding"]["stopped"] is None and author["plain_text"]["decoded_exactly"] == 192
    table = {(r["digest"], r["bits"], r["n_candidates"]): r for r in author["table"]}
    assert set(table) == {(d, 4, n) for d in ("hmac", "sign") for n in (16, 64)}
    assert table[("hmac", 4, 64)]["deliverable"] > table[("hmac", 4, 16)]["deliverable"] > 0.4
    e2e = author["end_to_end"]
    assert e2e["attempts"] == 12 and 0 < e2e["records_stored"] == e2e["delivered"] == e2e["stored_vector_identical_to_senders"]
    assert e2e["text_baseline_decoded"] == e2e["records_stored"] and e2e["audit"]["exit_code"] == 0
    assert model.calls == 192 + e2e["records_stored"]  # one fresh model call per delivered record
    # the pool is reusable: a second run makes no call for the variants
    again = driver.HashEmbedder(dim=24)
    cached = driver.load_cache(cache_path, driver.HashEmbedder.model)
    assert len(cached) == 192 and (tmp_path / "author_pool.npz").exists()
    second = driver.run_author(api, texts, again, driver.HashEmbedder.model, chunks={4: 3}, multipliers=(1, 4), per_chunk_e2e=0,
                               cache=cached, cache_path=None, out_dir=None)
    assert second["embedding"]["new_calls"] == 0 and second["embedding"]["from_cache"] == 192 and again.calls == 0
    with pytest.raises(SystemExit):
        driver.load_cache(cache_path, "another-model")
    # a run that is cut short says so and evaluates only what is complete
    short = driver.run_author(api, texts, driver.HashEmbedder(dim=24, max_calls=40), driver.HashEmbedder.model, chunks={4: 3},
                              multipliers=(1, 4), per_chunk_e2e=1, cache={}, cache_path=None, out_dir=None)
    assert short["embedding"]["stopped"] and short["embedding"]["embedded_per_chunk"] == [16, 16, 8]
    by_n = {(r["digest"], r["n_candidates"]): r for r in short["table"]}
    assert by_n[("hmac", 16)]["n_chunks"] == 2 and by_n[("hmac", 64)]["n_chunks"] == 0 and "not_run" in by_n[("hmac", 64)]

    # a model that cannot be reached is reported, not raised
    def unreachable(text):
        raise OSError("connection refused")

    down = driver.run_author(api, texts, unreachable, "some-model", chunks={4: 2}, multipliers=(1, 4), per_chunk_e2e=1, cache={},
                             cache_path=None, out_dir=None)
    assert "connection refused" in down["embedding"]["stopped"] and down["dim"] == 0 and down["end_to_end"]["records_stored"] == 0
    assert all("not_run" in r for r in down["table"])

    summary = {
        "label": "unit", "embeddings": "synthetic", "model_label": data.model_label, "normalize": "none", "persisted_form": "f32",
        "n_records": data.n, "dim": 32, "stored_dtype": "float32", "stored_precision": "f16", "data_info": data.info,
        "vectorpin": {"src": api.src, "commit": api.commit, "version": api.version}, "settings": driver.settings(),
        "honest_baseline": driver.Containers(api, data).honest_baseline(),
        "measurements": rows, "table": driver.best_cells(rows), "recommit_events": driver.recommit_events(api, data), "author": author,
    }
    summary["review_cross_check"] = driver.review_cross_check(summary)
    json.dumps(summary, default=str)
    checks = {c["quantity"]: c for c in summary["review_cross_check"]}
    assert checks["record id, UUID (bits/record)"]["agrees"] and checks["order of 41 records (bits)"]["agrees"]
    assert checks["vector low-bit k=4 on the float16 grid, d=3072 (B/record)"]["agrees"] is None  # another dimension: not compared
    driver.write_report(tmp_path, summary)
    report = (tmp_path / "report.md").read_text()
    for heading in ("## 1. Sender who writes the store after the commitment", "## 2. Sender who calls the signing component",
                    "## 4. Re-commit events", "## 5. Author channel", "## 6. Cross-check", "## 7. Not measured here"):
        assert heading in report
    assert "hash stand-in" in report and "refused (VectorRefusedError)" in report and "Honest stores without payload" in report
    assert "undetectable" not in report.lower()
    driver.write_report(tmp_path, {**summary, "author": down})
    assert "Incomplete" in (tmp_path / "report.md").read_text()
    driver.write_report(tmp_path, {**summary, "author": {"not_run": "--skip-author"}})
    assert "Not run: --skip-author" in (tmp_path / "report.md").read_text()
