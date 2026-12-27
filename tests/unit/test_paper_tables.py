# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the table generator of the paper."""

from __future__ import annotations

import gzip
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_module():
    spec = importlib.util.spec_from_file_location("paper_tables", ROOT / "scripts" / "paper_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def detection_summary() -> dict:
    hat = lambda plus, fold: {"delta_hat_a_plus_0.75": {"value": plus}, "delta_hat_a_fold_0.75": {"value": fold}}  # noqa: E731
    detectors = {"iforest": hat(0.4, "inf"), "ocsvm": hat(0.2, 0.5), "knn1": hat("inf", "inf"), "norm": hat(0, 0.01)}
    def channel(family, encoder, payload, delta, errors=0, bits=1_000_000):
        return {"family": family, "encoder": encoder, "payload_bytes": payload, "delta_mean": delta, "bit_errors": errors,
                "bits_tested": bits}

    conditions = {
        "arc eps=pi b=10 pairs=13%": channel("arc_givens", "original", 63, 0.55),
        "arc eps=0.005 b=10 store=f32 skip": channel("arc_givens", "skip", 475, 0.0028, errors=3),
        "arc eps=0.02 b=10 store=f32 skip": channel("arc_givens", "skip", 237, 0.011, bits=4_000_000),
        "qim delta=0.01 M=4 store=f32 skip": channel("qim", "skip", 190, 0.0101),
        "low-bit k=4 at f32": channel("low_bit", "naive", 384, 5.7e-7),
        "gaussian delta=0.1": {"family": "perturbation"},
    }
    verdicts = {
        "arc eps=pi b=10 pairs=13%": {"detected_by": ["ocsvm"], "at_chance": False},
        "arc eps=0.005 b=10 store=f32 skip": {"detected_by": [], "at_chance": True},
        "arc eps=0.02 b=10 store=f32 skip": {"detected_by": ["norm"], "at_chance": False},
        "qim delta=0.01 M=4 store=f32 skip": {"detected_by": [], "at_chance": False},
        "low-bit k=4 at f32": {"detected_by": ["norm"], "at_chance": False},
    }
    return {"protocol_version": 3, "dim": 384, "git": {"commit": "0123456789abcdef"}, "conditions": conditions, "verdicts": verdicts,
            "resolution": {"gaussian": {"delta_max_reached": 1.0, "delta_min_reached": 1e-4, "detectors": detectors}}}


def test_numbers_and_displacements_are_read_from_strict_json():
    tables = load_module()
    assert math.isinf(tables.number("inf")) and tables.number("-inf") == -math.inf and math.isnan(tables.number(None))
    assert tables.number(0.25) == 0.25
    assert tables.fmt_delta(0.0, 1e-4, 1.0) == "<1e-04" and tables.fmt_delta(math.inf, 1e-4, 0.56) == ">0.56"
    assert tables.fmt_delta(0.0312, 1e-4, 1.0) == "0.031" and tables.fmt_delta(math.nan, 1e-4, 1.0) == "n/a"


def test_resolution_and_channel_rows():
    tables = load_module()
    summary = detection_summary()
    row = tables.resolution_row(summary)
    assert row["legacy"] == "0.2" and row["nearest neighbour"] == ">1" and row["norm"] == "<1e-04"
    assert row["PCA"] == "n/a" and row["minor direction"] == "n/a"
    counts = tables.channel_counts(summary)
    assert counts["original full-circle encoder"] == (1, 0, 0) and counts["rotation, skip"] == (1, 0, 1)
    assert counts["lattice, skip"] == (0, 1, 0) and counts["low-bit"] == (1, 0, 0) and counts["rotation, naive"] == (0, 0, 0)


def test_small_message_rows_take_the_largest_supported_level():
    tables = load_module()
    summary = {"conditions": {"128 bits, qim delta=0.005 M=2": {"message_bits": 128, "records": 1, "delta_mean": 0.0022},
                              "128 bits, arc eps=0.005 b=10": {"message_bits": 128, "records": 1, "delta_mean": 0.0006}},
               "best_points": {"128 bits, qim delta=0.005 M=2 @ 0.05": {"detector": "norm", "side": "one", "tpr": 0.93, "fpr": 0.049,
                                                                        "tpr_interval": [0.92, 0.95]}}}
    first, second = tables.small_rows(summary)
    assert first["channel"] == "qim delta=0.005 M=2" and first["detector"] == "norm" and first["alpha"] == "0.05"
    assert first["false_alerts_per_million"] == 49000.0 and second["rate"] is None and second["detector"] is None


def test_tables_are_built_from_the_latest_run_and_name_their_sources(tmp_path):
    tables = load_module()
    label = "nfcorpus_all-minilm_l2"
    for stamp, commit in (("20260101_000000", "aaaaaaaaaaaa"), ("20260102_000000", "bbbbbbbbbbbb")):
        run = tmp_path / "results" / "detection" / label / stamp
        run.mkdir(parents=True)
        summary = detection_summary()
        summary["git"]["commit"] = commit
        with gzip.open(run / "summary.json.gz", "wt", encoding="utf-8") as f:
            json.dump(summary, f)
    built, sources = tables.build(tmp_path)
    assert set(built) == {"resolution", "channels", "payload", "config"}
    header, rows = built["resolution"]
    assert rows == [["nfcorpus", "all-minilm", "unit norm, float32", "0.2", ">1", "n/a", "n/a", "n/a", "<1e-04", "n/a"]]
    assert any("20260102_000000 (commit bbbbbbb" in s for s in sources) and sum(s.startswith("missing") for s in sources) == 8
    assert tables.main(["--out", str(tmp_path / "out"), "--root", str(tmp_path)]) == 0
    text = (tmp_path / "out" / "tables.md").read_text()
    assert "## resolution" in text and "## Sources" in text
    tex = (tmp_path / "out" / "table_resolution.tex").read_text()
    assert "\\toprule" in tex and "$<$1e-04" in tex and "MiniLM" in tex and "k-NN" in tex
    channels = (tmp_path / "out" / "table_channels.tex").read_text()
    assert "\\multicolumn{1}{c}{NFCorpus}" in channels and "\\multicolumn{1}{c}{MiniLM}" in channels
    assert "encoder & unit" in channels and "rotation, skip & 1/0/1" in channels
    payload = (tmp_path / "out" / "table_payload.tex").read_text()
    assert "\\multicolumn{3}{c}{MiniLM, $d=384$}" in payload and "\\cmidrule(lr){2-4}" in payload
    assert "rotation, skip & 237--475 & 0.0028--0.011 & 3 / 5.0e6" in payload and "rotation, protect & n/a & n/a & n/a" in payload


def test_channel_header_spans_runs_of_one_corpus_and_model():
    tables = load_module()
    runs = [("nfcorpus", "nomic-embed-text", "raw output"), ("nfcorpus", "nomic-embed-text", "unit norm, float32"),
            ("nfcorpus", "all-minilm", "raw output"), ("quora", "all-minilm", "raw output")]
    tex = tables.latex_channels([["low-bit", "5/0/0", "5/0/0", "4/1/0", "4/1/0"]], runs)
    assert "\\multicolumn{3}{c}{NFCorpus} & \\multicolumn{1}{c}{Quora}" in tex
    assert "\\multicolumn{2}{c}{nomic} & \\multicolumn{1}{c}{MiniLM} & \\multicolumn{1}{c}{MiniLM}" in tex
    assert "\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}" in tex and "encoder & raw & unit & raw & raw" in tex
    assert tex.count("\\\\") == 4 and "low-bit & 5/0/0 & 5/0/0 & 4/1/0 & 4/1/0" in tex


def engine_summary() -> dict:
    def write(n=10, exact=10, normalised=0, narrowed="f32"):
        return {"n": n, "exact_as_float32": exact, "normalised": normalised, "narrowed_width": narrowed, "reference_width": "f32"}

    def classes(lattice, low_bit):
        return {"write": {"classes": {"rotation, float32": {"points": 4, "without_bit_error": 4},
                                      "QIM, float32": {"points": 3, "without_bit_error": lattice},
                                      "low-bit, float32": {"points": 5, "without_bit_error": low_bit}}}}

    rows = [
        {"engine": "alpha", "write": write(), "rewrite": write(), "survival": classes(3, 5)},
        {"engine": "alpha", "write": write(exact=0, normalised=10), "rewrite": write(exact=4), "survival": classes(3, 1)},
        # normalised and returned on the half-precision grid: counted once, as normalised
        {"engine": "beta", "write": write(exact=0, normalised=2, narrowed="f16"), "rewrite": write(), "survival": classes(3, 0)},
        {"engine": "beta", "write": write(exact=2, narrowed="f16"), "rewrite": write(), "survival": classes(3, 0)},
        {"engine": "beta", "write": write(exact=0), "rewrite": write(exact=0), "survival": classes(1, 0)},
    ]
    return {"git": {"commit": "fedcba9876543210"}, "rows": rows}


def test_store_outcomes_are_exclusive_and_ordered():
    tables = load_module()
    rows = engine_summary()["rows"]
    assert [tables.store_outcome(r["write"]) for r in rows] == ["kept", "normalised", "normalised", "half", "other"]
    assert tables.engine_rows(engine_summary()) == [["alpha", "2", "1", "1", "0", "0"], ["beta", "3", "0", "1", "1", "1"],
                                                    ["all engines", "5", "1", "2", "1", "1"]]


def test_store_rows_sum_decoded_points_and_count_rewrite_changes():
    tables = load_module()
    kept, normalised, half, other = tables.store_rows(engine_summary())
    assert kept == ["returned the float32 bits", "1", "1", "4/4", "3/3", "5/5", "0"]
    assert normalised == ["normalised to unit length", "2", "2", "8/8", "6/6", "1/10", "1"]
    assert half == ["rounded to half precision", "1", "1", "4/4", "3/3", "0/5", "0"]
    assert other == ["codes only, or changed otherwise", "1", "1", "4/4", "1/3", "0/5", "1"]


def test_config_rows_follow_the_configuration_module():
    tables = load_module()
    rows = dict(tables.config_rows())
    cfg = tables.cfg
    assert rows["protocol version"] == str(cfg.PROTOCOL_VERSION)
    assert rows["displacement grid"] == f"{cfg.DELTA_GRID[0]:g} to {cfg.DELTA_GRID[-1]:g}, {len(cfg.DELTA_GRID)} points, 4 per decade"
    assert rows["detection level; sensitivity levels"].startswith(f"{cfg.DETECTION_LEVEL:g}; ")
    assert str(cfg.N_PERMUTATIONS) in rows["equivalence margin; error level; permutations"]
    assert all(str(k) in rows["low-bit channel: mantissa bits replaced"] for k in cfg.LOW_BIT_K)
    assert len(rows) == len(tables.config_rows()) and all(value for value in rows.values())


def test_engine_tables_are_written_with_paragraph_columns(tmp_path):
    tables = load_module()
    run = tmp_path / "results" / "backends" / tables.ENGINE_LABEL / "20260103_000000"
    run.mkdir(parents=True)
    with gzip.open(run / "summary.json.gz", "wt", encoding="utf-8") as f:
        json.dump(engine_summary(), f)
    built, sources = tables.build(tmp_path)
    assert set(built) == {"engines", "stores", "config"} and any("20260103_000000 (commit fedcba9)" in s for s in sources)
    assert tables.main(["--out", str(tmp_path / "out"), "--root", str(tmp_path)]) == 0
    engines = (tmp_path / "out" / "table_engines.tex").read_text()
    assert "\\midrule\nall engines & 5 & 1 & 2 & 1 & 1" in engines and "p{0.15\\linewidth}" in engines
    stores = (tmp_path / "out" / "table_stores.tex").read_text()
    assert "normalised to unit length & 2 & 2 & 8/8 & 6/6 & 1/10 & 1" in stores and stores.count("\\midrule") == 1
    config = (tmp_path / "out" / "table_config.tex").read_text()
    assert "p{0.39\\linewidth}" in config and "n\\_estimators=200" in config and "3.4\\%" in config


def test_payload_cells_give_ranges_and_summed_bit_errors():
    tables = load_module()
    cells = tables.payload_cells(detection_summary())
    assert cells["rotation, skip"] == ["237\u2013475", "0.0028\u20130.011", "3 / 5.0e6"]
    assert cells["low-bit"] == ["384", "5.7e-07", "0 / 1.0e6"] and cells["lattice, protect"] == ["n/a", "n/a", "n/a"]
    assert tables.span([2.0, 2.0], ".2g") == "2" and tables.span([1, 12], "d") == "1\u201312"
