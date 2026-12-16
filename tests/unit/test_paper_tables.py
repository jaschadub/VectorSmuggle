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
    conditions = {
        "arc eps=pi b=10 pairs=13%": {"family": "arc_givens", "encoder": "original"},
        "arc eps=0.005 b=10 store=f32 skip": {"family": "arc_givens", "encoder": "skip"},
        "qim delta=0.01 M=4 store=f32 skip": {"family": "qim", "encoder": "skip"},
        "low-bit k=4 at f32": {"family": "low_bit", "encoder": "naive"},
        "gaussian delta=0.1": {"family": "perturbation"},
    }
    verdicts = {
        "arc eps=pi b=10 pairs=13%": {"detected_by": ["ocsvm"], "at_chance": False},
        "arc eps=0.005 b=10 store=f32 skip": {"detected_by": [], "at_chance": True},
        "qim delta=0.01 M=4 store=f32 skip": {"detected_by": [], "at_chance": False},
        "low-bit k=4 at f32": {"detected_by": ["norm"], "at_chance": False},
    }
    return {"protocol_version": 3, "git": {"commit": "0123456789abcdef"}, "conditions": conditions, "verdicts": verdicts,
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
    assert counts["original full-circle encoder"] == (1, 0, 0) and counts["rotation, skip"] == (0, 0, 1)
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
    assert set(built) == {"resolution", "channels"}
    header, rows = built["resolution"]
    assert rows == [["nfcorpus", "all-minilm", "unit norm, float32", "0.2", ">1", "n/a", "n/a", "n/a", "<1e-04", "n/a"]]
    assert any("20260102_000000 (commit bbbbbbb" in s for s in sources) and sum(s.startswith("missing") for s in sources) == 7
    assert tables.main(["--out", str(tmp_path / "out"), "--root", str(tmp_path)]) == 0
    text = (tmp_path / "out" / "tables.md").read_text()
    assert "## resolution" in text and "## Sources" in text
    tex = (tmp_path / "out" / "table_resolution.tex").read_text()
    assert "\\toprule" in tex and "$<$1e-04" in tex and "MiniLM" in tex and "k-NN" in tex
    channels = (tmp_path / "out" / "table_channels.tex").read_text()
    assert "\\multicolumn{1}{c}{NFCorpus}" in channels and "\\multicolumn{1}{c}{MiniLM}" in channels
    assert "encoder & unit" in channels and "rotation, skip & 0/0/1" in channels


def test_channel_header_spans_runs_of_one_corpus_and_model():
    tables = load_module()
    runs = [("nfcorpus", "nomic-embed-text", "raw output"), ("nfcorpus", "nomic-embed-text", "unit norm, float32"),
            ("nfcorpus", "all-minilm", "raw output"), ("quora", "all-minilm", "raw output")]
    tex = tables.latex_channels([["low-bit", "5/0/0", "5/0/0", "4/1/0", "4/1/0"]], runs)
    assert "\\multicolumn{3}{c}{NFCorpus} & \\multicolumn{1}{c}{Quora}" in tex
    assert "\\multicolumn{2}{c}{nomic} & \\multicolumn{1}{c}{MiniLM} & \\multicolumn{1}{c}{MiniLM}" in tex
    assert "\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}" in tex and "encoder & raw & unit & raw & raw" in tex
    assert tex.count("\\\\") == 4 and "low-bit & 5/0/0 & 5/0/0 & 4/1/0 & 4/1/0" in tex
