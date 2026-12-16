# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the VectorPin evaluation driver (scripts/eval_vectorpin.py).

No network, no container and no model: the engines are replaced by a dict-backed stand-in with a configurable write
transform, the model by the hash stand-in of the containers driver. Tests that need the VectorPin library use the
checkout next to this repository (or ``VECTORPIN_SRC``) and are skipped where it is absent.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from steganography import channels as ch
from vector_backends import engines as eng

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_WORDS = ("undetectable", "closes the channel", "the only")


@pytest.fixture(scope="module")
def driver():
    """``scripts/eval_vectorpin.py`` loaded by path (registered in ``sys.modules`` so its dataclasses resolve)."""
    spec = importlib.util.spec_from_file_location("vs_eval_vectorpin", ROOT / "scripts" / "eval_vectorpin.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def api(driver):
    try:
        return driver.ec.load_api(driver.find_vectorpin_src(None))
    except ImportError as exc:
        pytest.skip(f"VectorPin is not available here: {exc}")


def _texts(n):
    return [f"Chunk {i}: a short passage about subject number {i * 7 + 1}." for i in range(n)]


def _raw(n=6, dim=16, seed=7):
    """Model output that is float16-exact with norms near but not equal to 1, like the committed sample vectors."""
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, dim)) / math.sqrt(dim)).astype(np.float16).astype(np.float64)


# --- an engine stand-in ------------------------------------------------------------


def keep(x, metric):
    return x


def normalise_on_cosine(x, metric):
    if metric != "cosine":
        return x
    return (x / np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.float32), dtype=np.float32)[:, None]).astype(np.float32)


def half_precision(x, metric):
    return x.astype(np.float16).astype(np.float32)


class MemoryEngine(eng.Engine):
    """Dict-backed engine with the interface of ``vector_backends/engines.py`` and a transform applied on every write."""

    name = "memory"

    def __init__(self, transform=keep):
        super().__init__()
        self.transform, self.cols = transform, {}

    def start(self):
        pass

    def stop(self):
        self.cols = {}

    def versions(self):
        return {"client": "memory stand-in", "server": "embedded library"}

    def create(self, name, dim, metric, **options):
        self._register(name, dim, metric, options)
        self.cols[name] = {}

    def drop(self, name):
        self.cols.pop(name, None)
        self._info.pop(name, None)

    def write(self, name, ids, vectors, metadata=None):
        stored = self.transform(np.ascontiguousarray(vectors, dtype=np.float32), self._info[name]["metric"])
        for rid, vector, meta in zip(ids, stored, self._meta(len(ids), metadata), strict=True):
            self.cols[name][rid] = (np.array(vector, dtype=np.float32), meta)

    def read(self, name, ids):
        rows = [self.cols[name][rid] for rid in ids]
        return eng.ReadResult(ids=list(ids), vectors=np.stack([v for v, _ in rows]).astype(np.float64), native_type="memory",
                              metadata=[m for _, m in rows])

    def set_metadata(self, name, ids, metadata):
        for rid, meta in zip(ids, metadata, strict=True):
            self.cols[name][rid] = (self.cols[name][rid][0], meta)


def config(metric="dot", **options):
    return eng.EngineConfig(engine="memory", label="stand-in", metric=metric, options=options)


def engine_kwargs(transform=keep, configs=None):
    return {"open_engine": lambda name: MemoryEngine(transform), "configs_for": lambda name: list(configs or [config()])}


class FakeAdapter:
    """Reads a ``MemoryEngine`` collection the way a VectorPin adapter does; can raise after some records."""

    def __init__(self, api, engine, name, dtype, fail_after=None):
        self.api, self.engine, self.name, self.dtype, self.fail_after = api, engine, name, dtype, fail_after

    def iter_records(self, *, batch_size=256):
        base = self.api.base
        for k, (rid, (vector, meta)) in enumerate(list(self.engine.cols[self.name].items())):
            if self.fail_after is not None and k >= self.fail_after:
                raise ValueError("store returned float64 values that are not exactly representable in float32")
            pin, error = base.parse_pin_field(meta or None)
            yield base.PinnedRecord(id=rid, vector=np.asarray(vector, dtype=self.dtype), pin=pin, metadata={}, parse_error=error)

    def attach_pin(self, record_id, pin):
        self.engine.cols[self.name][record_id] = (self.engine.cols[self.name][record_id][0], pin.to_json())


def collection(driver, api, engine, cfg, n=6, dim=16):
    signer = driver.make_signer(api, "test key", driver.PIPELINE_KEY_ID)
    verifier = api.module.Verifier({driver.PIPELINE_KEY_ID: signer.public_key_bytes()})
    ids = eng.make_ids(n, namespace="test")
    col = driver.PinnedCollection(api, engine, cfg, "vp-test-0001", dim, ids, _texts(n), "test-model", verifier)
    return col, signer, ids


# --- helpers that need no library ----------------------------------------------------


def test_parse_sections(driver):
    assert driver.parse_sections(None) == driver.SECTIONS
    assert driver.parse_sections("all") == driver.SECTIONS
    assert driver.parse_sections("v4, V1") == ("v1", "v4")
    with pytest.raises(ValueError, match="unknown section"):
        driver.parse_sections("v1,v9")


def test_rows_changed_counts_rows_and_signed_zeros(driver):
    a = np.array([[1.0, 2.0], [0.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    b = a.copy()
    assert driver.rows_changed(a, b) == 0
    b[0, 1] = np.nextafter(np.float32(2.0), np.float32(3.0))
    b[1, 0] = -0.0  # equal as a number, different bytes: it changes the hash
    assert driver.rows_changed(a, b) == 2
    assert driver.rows_changed(a, a.astype(np.float64)) == 0


def test_rate_carries_counts_and_interval(driver):
    r = driver.rate(3, 12)
    assert (r["k"], r["n"], r["rate"]) == (3, 12, 0.25)
    assert 0.0 < r["interval95"][0] < 0.25 < r["interval95"][1] < 1.0
    assert driver.rate(0, 8)["interval95"][0] == 0.0


def test_scrub_paths_replaces_prefixes_everywhere(driver):
    value = {"a": "/scratch/env/bin/python failed", "b": ["/repo/x.py", 3, float("nan"), float("inf")], 5: np.float32(1.5)}
    out = driver.scrub_paths(value, [("/scratch/env", "<versions-dir>"), ("/repo", "<repository>")])
    assert out == {"a": "<versions-dir>/bin/python failed", "b": ["<repository>/x.py", 3, None, "inf"], "5": 1.5}
    json.dumps(out, allow_nan=False)


def test_outcome_counts_separates_verdicts_from_records_that_were_not_delivered(driver):
    complete = {"verified_ok": 9, "total": 12, "errors": {"vector_tampered": 3}}
    assert driver.outcome_counts(complete, 12, None) == {"ok": 9, "vector_tampered": 3}
    aborted = {"verified_ok": 4, "total": 5, "errors": {"vector_tampered": 1, "adapter_error": 1}}
    assert driver.outcome_counts(aborted, 12, "ValueError: inexact") == {"ok": 4, "vector_tampered": 1, "adapter_exception": 7}
    assert driver.outcome_counts(aborted, 12, "ValueError: inexact", "read_exception")["read_exception"] == 7
    assert driver.outcome_counts({"verified_ok": 10, "total": 10, "errors": {}}, 12, None) == {"ok": 10, "not_returned": 2}


def test_storage_facts_and_expected_persisted(driver):
    x = _raw().astype(np.float32) * 3.0
    assert driver.storage_facts(config("dot")) == (np.dtype(np.float32), None)
    assert driver.storage_facts(config("cosine", datatype="float16")) == (np.dtype(np.float16), "f16")
    faiss_half = eng.EngineConfig(engine="faiss", label="fp16", metric="l2", options={"index": "sqfp16"})
    assert driver.storage_facts(faiss_half) == (np.dtype(np.float32), "f16")  # FAISS hands back float32 arrays

    same, form = driver.expected_persisted(x, config("dot"))
    assert form == "f32" and driver.rows_changed(same, x) == 0
    unit, form = driver.expected_persisted(x, config("cosine"))
    assert form == "l2_f32" and np.allclose(np.linalg.norm(unit.astype(np.float64), axis=1), 1.0, atol=1e-6)
    half, form = driver.expected_persisted(x, config("cosine", datatype="float16"))
    assert form.endswith("rounded to f16") and half.dtype == np.float32 and ch.native_precision(half) == "f16"


def test_select_points_filters_encoders_and_spreads_over_each_family(driver):
    points = [(f"{family}{i}", {"family": family, "encoder": encoder}, None, "f32")
              for family, count in (("arc_givens", 5), ("qim", 3), ("low_bit", 1))
              for i, encoder in zip(range(count), ("original", "naive", "skip", "protect", "naive"), strict=False)]
    kept = driver.select_points(points, 0)
    assert [p[0] for p in kept] == ["arc_givens0", "arc_givens1", "arc_givens2", "arc_givens4", "qim0", "qim1", "qim2", "low_bit0"]
    assert [p[0] for p in driver.select_points(points, 1)] == ["arc_givens0", "qim0", "low_bit0"]
    assert [p[0] for p in driver.select_points(points, 2)] == ["arc_givens0", "arc_givens4", "qim0", "qim2", "low_bit0"]


def test_time_operation_reports_all_statistics(driver):
    calls = []
    stats = driver.time_operation(lambda: calls.append(1), iterations=20, warmup=3)
    assert len(calls) == 23 and stats["iterations"] == 20 and stats["warmup"] == 3
    assert 0.0 <= stats["min_us"] <= stats["median_us"] <= stats["p95_us"]


def test_make_input_casts_or_normalises_and_describes(driver):
    raw = _raw(5, 16) * 2.0
    plain = driver.make_input("openai", "none", _texts(5), raw, "m", "memory")
    assert plain.vectors.dtype == np.float32 and plain.n == 5 and plain.dim == 16
    assert np.array_equal(plain.vectors.astype(np.float64), raw) and plain.info["float32_cast_of_cached_output_exact"]
    assert plain.info["norm_max_deviation_from_1"] > 0.1 and "as committed" in plain.name
    unit = driver.make_input("nomic", "l2", _texts(5), raw, "m", "memory")
    assert unit.info["norm_max_deviation_from_1"] < 1e-6 and unit.name == "nomic5 L2-normalised"
    assert set(plain.describe()) >= {"name", "n", "dim", "source", "normalize", "form"}
    with pytest.raises(ValueError):
        driver.make_input("nomic", "max", _texts(5), raw, "m", "memory")


def test_v5_arrays_low_bits_below_29_leave_the_float32_cast_unchanged(driver):
    arrays, facts = driver.v5_arrays(4, 24)
    assert arrays["pinned32"].dtype == np.float32 and arrays["exact"].dtype == np.float64
    assert np.array_equal(arrays["exact"], arrays["pinned32"].astype(np.float64))
    by_k = {f["low_bits"]: f for f in facts}
    assert set(by_k) == set(driver.V5_LOW_BITS)
    for k, fact in by_k.items():
        assert fact["bit_errors"] == 0 and fact["payload_bits_per_vector"] == 24 * k
        assert fact["confined_below_float32"] == (k < 29)
        assert not np.array_equal(arrays[f"low{k}"], arrays["exact"])
        if k < 29:
            assert np.array_equal(arrays[f"low{k}"].astype(np.float32), arrays["pinned32"])


def test_ensure_version_env_records_why_an_install_failed(driver, tmp_path):
    python, info = driver.ensure_version_env("0.0.0", tmp_path, python=str(tmp_path / "no-such-python"))
    assert python is None and info["version"] == "0.0.0" and info["reused"] is False
    assert info["error"].startswith("create the virtualenv")


def test_hash_stand_in_is_used_when_the_server_does_not_answer(driver, monkeypatch):
    class Unreachable:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, text):
            raise ConnectionRefusedError("connection refused")

    monkeypatch.setattr(driver.ec, "OllamaEmbedder", Unreachable)
    embed, info = driver.choose_embedder("auto", "http://127.0.0.1:9", "some-model", hash_dim=16)
    assert info["used"] == "hash stand-in" and "ConnectionRefusedError" in info["ollama_error"] and info["dim"] == 16
    assert embed("text").shape == (16,)
    with pytest.raises(RuntimeError, match="did not answer"):
        driver.choose_embedder("ollama", "http://127.0.0.1:9", "some-model")
    assert driver.choose_embedder("hash", "unused", "unused", hash_dim=8)[1]["model_label"].startswith("hash-stand-in")


def test_memo_embedder_calls_the_model_once_per_text(driver):
    calls = []

    def model(text):
        calls.append(text)
        return np.arange(4, dtype=np.float64) + len(text)

    memo = driver.MemoEmbedder(model)
    first = memo("abc")
    first[0] = 99.0  # the caller's copy
    assert memo("abc")[0] == 3.0 and memo("de")[0] == 2.0 and calls == ["abc", "de"] and memo.calls == 2


def test_report_formatters(driver):
    assert driver.fmt_counts({"n": 12, "outcomes": {"ok": 12}}) == "ok 12/12"
    mixed = {"n": 12, "outcomes": {"vector_tampered": 3, "ok": 9, "shape_mismatch": 0}}
    assert driver.fmt_counts(mixed) == "ok 9, vector_tampered 3 (of 12)"
    assert driver.fmt_counts({"n": 12, "outcomes": {"ok": 0, "vector_tampered": 12}}) == "vector_tampered 12 (of 12)"
    assert driver.fmt_counts(None) == "—"
    assert "BER ≤" in driver.fmt_ber({"bit_errors": 0, "bits_tested": 1000, "ber_upper95": 3e-3})
    assert driver.fmt_ber({"bit_errors": 250, "bits_tested": 1000, "ber": 0.25}).startswith("BER 0.250")
    assert driver.fmt_rate(driver.rate(1, 8)).startswith("1/8 (")


# --- a collection of pinned records (VectorPin needed) ----------------------------------


def test_collection_round_trip_and_low_bit_write(driver, api):
    with MemoryEngine() as engine:
        col, signer, ids = collection(driver, api, engine, config("dot"))
        x = _raw().astype(np.float32)
        with col:
            pins = driver.sign_all(signer, ids, _texts(6), x, "test-model")
            cycle, used = driver.honest_cycle(col, x, pins=pins)
            assert col.path == driver.PATH_NATIVE and used == pins
            assert cycle["first"]["outcomes"] == {"ok": 6} and cycle["after_rewrite"]["outcomes"] == {"ok": 6}
            assert cycle["changed_by_write"] == 0 and cycle["changed_by_rewrite"] == 0
            channel, payload, stego = driver.low_bit_modification(x, ids, (1, 2))
            col.write(stego, pins)
            result = driver.modification_result(col, channel, payload, stego, x, x)
            assert result["flagged"] == 6 and result["verifying"] == 0 and result["audit"]["outcomes"] == {"ok": 0, "vector_tampered": 6}
            assert result["bit_errors"] == 0 and result["stored_as_written"] == 6 and result["stored_identical_to_pinned"] == 0
        assert engine.cols == {}  # the collection is dropped on exit


def test_backfill_pins_what_the_store_returns(driver, api):
    with MemoryEngine(normalise_on_cosine) as engine:
        col, signer, ids = collection(driver, api, engine, config("cosine"))
        x = _raw().astype(np.float32) * 5.0
        with col:
            ingest, _ = driver.honest_cycle(col, x, pins=driver.sign_all(signer, ids, _texts(6), x, "test-model"))
            assert ingest["first"]["outcomes"] == {"ok": 0, "vector_tampered": 6} and ingest["changed_by_write"] == 6
        col, signer, ids = collection(driver, api, engine, config("cosine"))
        with col:
            backfill, pins = driver.honest_cycle(col, x, signer=signer)
            assert backfill["first"]["outcomes"] == {"ok": 6} and len(pins) == 6
            assert all(pin.header.extra["vectorpin.record_id"] == rid for pin, rid in zip(pins, ids, strict=True))


def test_adapter_exception_is_its_own_outcome_and_the_native_path_takes_over(driver, api, monkeypatch):
    monkeypatch.setitem(driver.ADAPTERS, "memory", ("fake", lambda api, engine, name, dtype: FakeAdapter(api, engine, name, dtype, 2)))
    with MemoryEngine() as engine:
        col, signer, ids = collection(driver, api, engine, config("dot"))
        x = _raw().astype(np.float32)
        with col:
            assert col.path == driver.PATH_ADAPTER
            col.write(x, driver.sign_all(signer, ids, _texts(6), x, "test-model"))
            audit = col.audit()
            assert audit["path"] == driver.PATH_NATIVE and audit["outcomes"] == {"ok": 6}
            attempt = audit["adapter_attempt"]
            assert attempt["outcomes"] == {"ok": 2, "adapter_exception": 4} and attempt["exception"].startswith("ValueError")
            assert col.adapter_failure["records_before_exception"] == 2
            again = col.audit()  # later audits stay on the native path and keep the reason
            assert again["path"] == driver.PATH_NATIVE and again["adapter_failure"]["exception"].startswith("ValueError")


def test_working_adapter_is_used_for_audit_and_backfill(driver, api, monkeypatch):
    monkeypatch.setitem(driver.ADAPTERS, "memory", ("fake", FakeAdapter))
    with MemoryEngine() as engine:
        col, signer, ids = collection(driver, api, engine, config("dot"))
        x = _raw().astype(np.float32)
        with col:
            col.write(x)
            pins = col.backfill(signer)
            audit = col.audit()
            assert audit["path"] == driver.PATH_ADAPTER and audit["outcomes"] == {"ok": 6} and "adapter_attempt" not in audit
            assert [json.loads(engine.cols[col.name][rid][1])["sig"] for rid in ids] == [json.loads(p.to_json())["sig"] for p in pins]
            assert col.walk() == 6


def test_backfill_falls_back_to_the_native_client(driver, api, monkeypatch):
    monkeypatch.setitem(driver.ADAPTERS, "memory", ("fake", lambda api, engine, name, dtype: FakeAdapter(api, engine, name, dtype, 0)))
    with MemoryEngine() as engine:
        col, signer, _ = collection(driver, api, engine, config("dot"))
        with col:
            col.write(_raw().astype(np.float32))
            assert len(col.backfill(signer)) == 6
            assert col.path == driver.PATH_NATIVE and col.adapter_failure["records_before_exception"] == 0
            assert col.audit()["outcomes"] == {"ok": 6}


# --- V1 -----------------------------------------------------------------------------------


def _input(driver, n=6, dim=16, scale=1.0):
    return driver.make_input("openai", "none", _texts(n), _raw(n, dim) * scale, "test-model", "memory")


def test_v1_on_a_store_that_keeps_what_it_is_given(driver, api):
    out = driver.run_v1(api, [_input(driver)], ["memory"], 1, **engine_kwargs(keep, [config("dot"), config("cosine")]))
    assert [r["metric"] for r in out["rows"]] == ["dot", "cosine"] and out["skipped"] == []
    assert out["honest_failures"] == [] and out["verifying_modifications"] == []
    dot, cosine = out["rows"]
    assert dot["b"]["same_as"] == "a" and cosine["b"]["expected_form"] == "l2_f32" and cosine["b"]["differs_from_model_output"] == 6
    for row in out["rows"]:
        assert row["path"] == driver.PATH_NATIVE and row["a"]["first"]["outcomes"] == {"ok": 6}
        assert row["c"]["after_rewrite"]["outcomes"] == {"ok": 6}
        points = row["channels"]["points"]
        assert {p["family"] for p in points} == {"arc_givens", "qim", "low_bit"} and len(points) == 3
        assert all(p["flagged"] == 6 and p["verifying"] == 0 for p in points)
        assert next(p for p in points if p["family"] == "low_bit")["bit_errors"] == 0


def test_v1_on_a_store_that_normalises_on_write(driver, api):
    out = driver.run_v1(api, [_input(driver, scale=4.0)], ["memory"], 1, **engine_kwargs(normalise_on_cosine, [config("cosine")]))
    (row,) = out["rows"]
    assert row["a"]["first"]["outcomes"] == {"ok": 0, "vector_tampered": 6} and row["a"]["changed_by_write"] == 6
    assert row["c"]["first"]["outcomes"] == {"ok": 6}
    assert row["channels"]["baseline"]["outcomes"] == {"ok": 6}
    failing = {(f["mode"], f["stage"]) for f in out["honest_failures"]}
    assert ("a", "first") in failing and ("c", "first") not in failing
    assert all(f["failing"] == f["n"] - f["outcomes"].get("ok", 0) for f in out["honest_failures"])


def test_v1_reports_a_modification_the_store_undoes(driver, api):
    """A store that keeps half precision rounds an off-grid low-bit edit away: the record verifies, the payload is gone."""
    out = driver.run_v1(api, [_input(driver)], ["memory"], 0, **engine_kwargs(half_precision, [config("dot", datatype="float16")]))
    (row,) = out["rows"]
    assert row["reader_dtype"] == "float16" and row["a"]["first"]["outcomes"] == {"ok": 6}  # the input is float16-exact
    off_grid = next(p for p in row["channels"]["points"] if "off the model's grid" in p["point"])
    assert off_grid["verifying"] == 6 and off_grid["flagged"] == 0 and off_grid["stored_identical_to_pinned"] == 6
    assert 0.3 < off_grid["ber"] < 0.7
    reported = [m for m in out["verifying_modifications"] if m["point"] == off_grid["point"]]
    assert len(reported) == 1 and reported[0]["verifying"] == 6
    on_grid = next(p for p in row["channels"]["points"] if p["point"].startswith("low-bit k=1 at f16"))
    assert on_grid["flagged"] == 6 and on_grid["bit_errors"] == 0


def test_v1_skips_configurations_that_need_more_records_and_survives_a_broken_one(driver, api):
    class Broken(MemoryEngine):
        def create(self, name, dim, metric, **options):
            if metric == "l2":
                raise RuntimeError("boom")
            if metric == "cosine":
                raise eng.ConfigUnsupported("no cosine here")
            super().create(name, dim, metric, **options)

    configs = [config("dot"), config("l2"), config("cosine"),
               eng.EngineConfig(engine="memory", label="needs many", metric="dot", min_records=256)]
    out = driver.run_v1(api, [_input(driver)], ["memory", "missing"], 1, configs_for=lambda name: configs,
                        open_engine=lambda name: Broken() if name == "memory" else _unavailable())
    assert len(out["rows"]) == 1 and out["rows"][0]["metric"] == "dot"
    reasons = {(s.get("label"), s.get("metric")): s for s in out["skipped"]}
    assert "256" in reasons[("needs many", "dot")]["reason"] and reasons[("stand-in", "cosine")]["reason"] == "no cosine here"
    assert reasons[("stand-in", "l2")]["failed"] == "RuntimeError: boom"
    assert any(s["engine"] == "missing" and "engine unavailable" in s["reason"] for s in out["skipped"])


def _unavailable():
    class Unavailable(MemoryEngine):
        def start(self):
            raise eng.EngineUnavailable("not installed")

    return Unavailable()


# --- V2 -----------------------------------------------------------------------------------


def _v2(driver, api, transform, configs, n=6):
    embed = driver.ec.HashEmbedder(dim=16)
    info = {"used": "hash stand-in", "model_label": embed.model, "requested": "hash", "host": "", "model": ""}
    return driver.run_v2(api, _texts(n), embed, info, ["memory"], None, **engine_kwargs(transform, configs))


def test_v2_placements_on_a_store_that_keeps_what_it_is_given(driver, api):
    out = _v2(driver, api, keep, [config("dot"), config("cosine")])
    assert out["embedder"]["model_calls"] == 6 and set(out["refusals"].values()) == {"refused (VectorRefusedError)"}
    assert out["honest_failures"] == []
    for row in out["rows"]:
        assert {form: h["k"] for form, h in row["honest"].items()} == dict.fromkeys(driver.V2_FORMS, 0)
        after, before = row["placements"]["after_signing"], row["placements"]["before_signing"]
        assert after["flagged"] == 6 and after["bit_errors"] == 0  # written after signing: reported by the next audit
        assert before["flagged"] == 0 and before["verifying"] == 6 and before["bit_errors"] == 0  # signed as given: valid pins
    assert {m["placement"] for m in out["verifying_modifications"]} == {"before_signing"}


def test_v2_honest_failures_of_the_prototype_on_a_normalising_store(driver, api):
    out = _v2(driver, api, normalise_on_cosine, [config("cosine")])
    (row,) = out["rows"]
    assert row["expected_form"] == "l2_f32"
    # the hash stand-in returns unit vectors; a float32 re-normalisation by the store still changes some of them
    for form, honest in row["honest"].items():
        assert honest["n"] == 6 and honest["k"] == 6 - honest["audit"]["outcomes"].get("ok", 0)
        assert honest["k"] == honest["changed_by_write"], form
    assert len(out["honest_failures"]) == sum(1 for h in row["honest"].values() if h["k"])


def test_v2_reports_a_model_server_that_stops_answering(driver, api):
    calls = []

    def flaky(text):
        calls.append(text)
        if len(calls) > 2:
            raise TimeoutError("timed out")
        return np.ones(16)

    info = {"used": "ollama", "model_label": "m", "requested": "auto", "host": "", "model": "m"}
    with pytest.raises(driver.EmbeddingFailedError, match="TimeoutError"):
        driver.run_v2(api, _texts(6), flaky, info, ["memory"], None, **engine_kwargs())


# --- V3 -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def v3(driver, api):
    data = driver.ec.make_data(_texts(10), _raw(10, 32), "f32", "test-model")
    return driver.run_v3(api, data)


def _row(v3, case, condition, mechanism=None):
    rows = [r for r in v3["rows"] if r["case"].startswith(case) and r["condition"] == condition
            and (mechanism is None or r["mechanism"].startswith(mechanism))]
    assert len(rows) == 1, (case, condition, mechanism, len(rows))
    return rows[0]


def test_v3_covers_every_case_under_both_conditions(v3, driver):
    cases = {r["case"].split(" (")[0] for r in v3["rows"]}
    assert cases == {"replay across ids", "rollback to an older valid", "pin stripping", "deletion", "insertion", "transient write",
                     "copy taken before an audit"}
    assert {r["condition"] for r in v3["rows"]} == set(driver.V3_CONDITIONS)
    assert all(r["sender"] == driver.ec.WRITER and r["exact"] for r in v3["rows"])
    assert {r["computed_by"].split(".")[0] for r in v3["rows"]} == {"eval_containers", "this driver"}


def test_v3_transient_write_and_copy_before_audit(v3):
    for condition in ("vp_defaults", "vp_all_checks"):
        transient, copied = _row(v3, "transient write", condition), _row(v3, "copy taken before an audit", condition)
        assert transient["passes"] is True and transient["audit_before"]["exit_code"] == 0
        assert transient["verified_reads_flagged_during_window"] == 10 and transient["reported_by_the_audit_of_the_window"] is False
        assert copied["passes"] is False and copied["audit"]["errors"] == {"vector_tampered": 10}
        assert transient["bit_errors"] == 0 and transient["window_payload_bits"] == transient["bits_tested"] > 0
    assert v3["window"]["measured"]["bytes_per_window"] == 10 * v3["window"]["measured"]["payload_bits_per_vector"] / 8
    assert all(c["agrees"] for c in v3["review_cross_check"])


def test_v3_pin_stripping_and_insertion(v3):
    removed = _row(v3, "pin stripping", "vp_defaults", "pin field removed")
    assert removed["audit"]["errors"] == {"unpinned": removed["records_changed"]}
    assert removed["audit_unpinned_tolerated"]["exit_code"] == 0  # the tolerant audit accepts a stripped pin without a manifest
    bound = _row(v3, "pin stripping", "vp_all_checks", "pin field removed")
    assert bound["audit_unpinned_tolerated"]["manifest"] == "root_mismatch"
    blanked = _row(v3, "pin stripping", "vp_defaults", "pin field blanked")
    assert blanked["audit_unpinned_tolerated"]["errors"] == {"parse_error": blanked["records_changed"]}
    copies = _row(v3, "insertion", "vp_defaults", "copies")
    assert copies["passes"] is True
    assert _row(v3, "insertion", "vp_all_checks", "copies")["audit"]["errors"] == {"record_mismatch": copies_count(v3)}
    unpinned = _row(v3, "insertion", "vp_all_checks", "new records")
    assert unpinned["audit"]["manifest"] == "count_mismatch" and unpinned["audit_unpinned_tolerated"]["manifest"] == "count_mismatch"


def copies_count(v3):
    return _row(v3, "insertion", "vp_all_checks", "copies")["records_changed"]


def test_v3_recommit_events_come_from_the_containers_driver(v3):
    events = {e["event"]: e for e in v3["recommit_events"]}
    assert len(events) == 6
    loop = next(e for name, e in events.items() if name.startswith("re-pin with the documented corpus loop (new key, bindings"))
    assert loop["audit_before"]["exit_code"] == 1 and loop["audit_after"]["exit_code"] == 0 and loop["payload_intact_after"]


# --- V4 -----------------------------------------------------------------------------------


def test_v4_latency_and_pin_sizes(driver, api):
    latency, sizes = driver.latency_rows(api, (16, 64), iterations=5, warmup=1)
    assert len(latency) == 2 * 6 and {r["dim"] for r in latency} == {16, 64}
    assert all(r["iterations"] == 5 and r["median_us"] > 0 and r["p95_us"] >= r["median_us"] for r in latency)
    assert {r["operation"] for r in latency} >= {"hash_vector", "verify, signature only", "verify, source + vector + bindings"}
    assert len(sizes) == 4
    for row in sizes:
        assert row["float32_vector_bytes"] == 4 * row["dim"] and row["overhead"] == row["pin_json_bytes"] / row["float32_vector_bytes"]
    plain, bound = (next(r for r in sizes if r["dim"] == 16 and r["pin"].startswith(kind)) for kind in ("without", "bound"))
    assert 300 < plain["pin_json_bytes"] < bound["pin_json_bytes"] < 1024


def test_v4_audit_throughput(driver, api):
    x = _raw(20, 16).astype(np.float32)
    out = driver.audit_throughput(api, "memory", "dot", _texts(20), x, "test-model", open_engine=lambda name: MemoryEngine())
    assert out["n"] == 20 and out["walked"] == 20 and out["verified_in_memory"] == 20 and out["audit"]["outcomes"] == {"ok": 20}
    assert set(out["seconds"]) == {"sign", "write", "walk", "audit", "verify_in_memory"}
    assert all(v is None or v > 0 for v in out["records_per_second"].values())


# --- V5 -----------------------------------------------------------------------------------


def test_v5_checkout_refuses_a_float64_store_under_a_float32_pin(driver, api, tmp_path):
    """The probe against the checkout only (no install): one local subprocess."""
    out = driver.run_v5(api.src, api.commit, [], tmp_path, records=3, dim=16)
    (target,) = out["targets"]
    assert target["source"] == "source tree" and "error" not in target and target["distribution_version"] is None
    f32 = target["f32_pin"]
    assert f32["pinned32"] == {"ok": 3} and f32["exact"] == {"shape_mismatch": 3}
    assert all(f32[f"low{k}"] == {"shape_mismatch": 3} for k in driver.V5_LOW_BITS)
    f64 = target["f64_pin"]
    assert f64["exact"] == {"ok": 3} and all(f64[f"low{k}"] == {"vector_tampered": 3} for k in driver.V5_LOW_BITS)
    assert [s["store"] for s in out["stores"]] == ["pinned32", "exact", *(f"low{k}" for k in driver.V5_LOW_BITS)]
    assert (tmp_path / "v5_probe.py").is_file()  # a directory that was given is kept


def test_v5_records_a_version_that_cannot_be_installed(driver, api, tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "ensure_version_env", lambda version, root, python: (None, {"version": version, "error": "no network"}))
    out = driver.run_v5(api.src, api.commit, ["9.9.9"], tmp_path, records=2, dim=8)
    released = out["targets"][1]
    assert released["target"] == "vectorpin==9.9.9" and released["not_run"] == "no network" and "f32_pin" not in released
    assert "was not run" in "\n".join(driver.report_v5(out))


# --- the report ---------------------------------------------------------------------------


def test_report_renders_every_section_without_forbidden_wording(driver, api, v3, tmp_path):
    v1 = driver.run_v1(api, [_input(driver)], ["memory"], 0,
                       **engine_kwargs(half_precision, [config("dot", datatype="float16"), config("cosine")]))
    v2 = _v2(driver, api, normalise_on_cosine, [config("cosine")])
    reference = driver.ec.make_data(_texts(6), _raw(6, 32), "f32", "test-model")
    embed = driver.ec.HashEmbedder(dim=16)
    info = {"used": "hash stand-in", "model_label": embed.model, "requested": "hash", "host": "", "model": ""}
    v2 = driver.run_v2(api, _texts(6), embed, info, ["memory"], reference, **engine_kwargs(normalise_on_cosine, [config("cosine")]))
    v4 = driver.run_v4(api, (16,), 3, 1, None)
    v5 = driver.run_v5(api.src, api.commit, [], tmp_path / "versions", records=2, dim=8)
    summary = driver.scrub_paths({
        "label": "unit", "protocol_version": 3, "sections_run": ["v1", "v2", "v3", "v4", "v5"], "sections_not_run": {}, "smoke": None,
        "vectorpin": {"src": api.src, "commit": api.commit, "version": api.version},
        "versions": {"python": "3", "numpy": np.__version__, "cryptography": "x"}, "git": {"commit": "abc", "dirty": False},
        "v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5,
    }, [(str(tmp_path), "<tmp>")])
    json.dumps(summary, allow_nan=False, default=str)
    driver.write_report(tmp_path, summary)
    text = (tmp_path / "report.md").read_text()
    for heading in ("## V1.", "## V2.", "## V3.", "## V4.", "## V5.", "## Not measured here"):
        assert heading in text
    assert "Modified records that verify" in text and "off the model's grid" in text
    assert "hash stand-in" in text and "in-memory adapter" in text
    assert not [word for word in FORBIDDEN_WORDS if word in text.lower()]
    assert str(tmp_path) not in text

    failed = {**summary, "v2": {"failed": "RuntimeError: boom"}}
    driver.write_report(tmp_path, failed)
    assert "**This section failed**: `RuntimeError: boom`" in (tmp_path / "report.md").read_text()
