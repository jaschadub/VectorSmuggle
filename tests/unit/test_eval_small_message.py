# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the small-message driver (experiment E12)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis import eval_config as cfg

ROOT = Path(__file__).resolve().parents[2]


def load_driver():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("eval_small_message", ROOT / "scripts" / "eval_small_message.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def corpus(n_docs: int, per_doc: int, dim: int, seed: int):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_docs, dim))
    x = np.repeat(centres, per_doc, axis=0) + 0.3 * rng.normal(size=(n_docs * per_doc, dim))
    return x.astype(np.float32).astype(np.float64), np.repeat(np.arange(n_docs), per_doc)


def test_layout_uses_as_few_records_as_possible_and_splits_evenly():
    driver = load_driver()
    assert driver.layout(128, 760) == (1, 128)
    assert driver.layout(760, 760) == (1, 760)
    assert driver.layout(8192, 760) == (11, 745)
    records, share = driver.layout(8192, 3064)
    assert records == 3 and records * share >= 8192 > records * (share - 1)
    with pytest.raises(ValueError):
        driver.layout(0, 10)


def test_message_points_carry_the_share_and_leave_the_skipped_coordinates_alone():
    driver = load_driver()
    dim, skip = 768, (3, 17, 400)
    points = driver.message_points(dim, "f32", skip, seed=1)
    assert len(points) == 3 * len(driver.MESSAGE_BITS)
    for name, info, channel, _store in points:
        per_record = channel.capacity_bits(dim)
        # the records together hold the message; one record less would not (padded rows hold more)
        assert info["records"] * per_record >= info["message_bits"], name
        if not info["padded"]:
            assert (info["records"] - 1) * per_record < info["message_bits"], name
            assert set(skip) <= set(channel.exclude), name
    by_name = {name: (info, channel) for name, info, channel, _ in points}
    info, channel = by_name["128 bits, qim delta=0.005 M=2"]
    assert info["records"] == 1 and info["carriers"] == 128 and dim - len(channel.exclude) == 128
    info, channel = by_name["128 bits, arc eps=0.005 b=10"]
    assert info["carriers"] == 13 and channel.num_pairs == 13
    info, _ = by_name[f"8192 bits, low-bit k={cfg.LOW_BIT_K['f32'][0]} at f32"]
    assert info["padded"] and info["records"] == 3
    # the carrier coordinates depend on the split seed only
    again = driver.message_points(dim, "f32", skip, seed=1)
    other = driver.message_points(dim, "f32", skip, seed=2)
    assert points[0][2].exclude == again[0][2].exclude != other[0][2].exclude


def test_exact_checks_and_best_points():
    driver = load_driver()
    point = {"fpr": 0.05, "tpr": 0.2, "tpr_interval": [0.1, 0.3]}
    better = {"fpr": 0.04, "tpr": 0.6, "tpr_interval": [0.5, 0.7]}
    summary = {"table": [
        {"condition": "a", "detector": "grid", "a_plus": 1.0, "a_plus_splits": [1.0, 1.0, 1.0], "degenerate": True, "interval": {},
         "fixed_fpr": {"0.05": {"one": point, "two": point}}},
        {"condition": "a", "detector": "knn1", "a_plus": 0.7, "a_plus_splits": [0.6, 0.7, 0.8], "degenerate": False, "interval": {},
         "fixed_fpr": {"0.05": {"one": better, "two": point}}},
        {"condition": "b", "detector": "grid", "a_plus": 1.0, "a_plus_splits": [1.0, 1.0, 1.0], "interval": None, "fixed_fpr": {}},
        {"condition": "b", "detector": "norm", "a_plus": 0.99, "a_plus_splits": [0.98, 1.0, 1.0], "interval": None, "fixed_fpr": {}},
    ]}
    assert driver.exact_checks(summary) == {"a": ["grid"], "b": ["grid"]}
    best = driver.best_points(summary)
    assert best[("a", "0.05")]["detector"] == "knn1" and best[("a", "0.05")]["side"] == "one"


def test_driver_runs_end_to_end_on_a_small_corpus(tmp_path, monkeypatch):
    driver = load_driver()
    x, groups = corpus(n_docs=36, per_doc=4, dim=48, seed=5)
    np.save(tmp_path / "emb.npy", x)
    with (tmp_path / "chunks.jsonl").open("w") as f:
        for g in groups:
            f.write(json.dumps({"doc_id": f"doc{g}"}) + "\n")
    monkeypatch.setattr(driver, "MESSAGE_BITS", (16, 64))
    assert driver.main(["--label", "tiny", "--out-root", str(tmp_path / "out"), "--embeddings", str(tmp_path / "emb.npy"),
                        "--chunks", str(tmp_path / "chunks.jsonl"), "--splits", "2", "--bootstrap", "20"]) == 0
    (out,) = (tmp_path / "out" / "tiny").iterdir()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["experiment"] == "E12" and summary["n_units"] == 36 and summary["message_bits"] == [16, 64]
    assert summary["overrides"] == "splits = 2, bootstrap replicates = 20" and "commit" in summary["git"]
    assert len(summary["conditions"]) == 6
    for name, c in summary["conditions"].items():
        assert c["bit_errors"] == 0 and c["bits_tested"] > 0, name
        assert name in summary["verdicts"]
    small, large = summary["conditions"]["16 bits, qim delta=0.005 M=2"], summary["conditions"]["64 bits, qim delta=0.005 M=2"]
    assert small["records"] == 1 and large["records"] == 2 and small["delta_mean"] < large["delta_mean"]
    rows = {(r["condition"], r["detector"]): r for r in summary["table"]}
    lo, hi = rows[("16 bits, qim delta=0.005 M=2", "knn1")]["interval"]["a_plus"]
    assert lo <= 0.5 <= hi
    report = (out / "report.md").read_text()
    assert "## 1. Footprint" in report and "## 3. Searching a store" in report and "No level is supported" in report
    assert (out / "cells.csv").exists()
