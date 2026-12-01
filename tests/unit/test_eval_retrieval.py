# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the retrieval-utility driver (scripts/eval_retrieval.py).

Pure numpy on small synthetic data: no network, no model, no vector store.
"""

import argparse
import importlib.util
import json
import math
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, filename: str):
    """A script by path; skipped where its optional imports are missing."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while the class is built
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        del sys.modules[name]
        pytest.skip(f"{filename} cannot be imported here: {exc}", allow_module_level=True)
    return module


er = _load("vs_eval_retrieval", "eval_retrieval.py")
ch = er.ch


# --- metrics -------------------------------------------------------------------


def test_ndcg_uses_the_grade_as_gain_and_the_ideal_over_all_judged_items():
    gains = np.array([[0.0, 2.0, 1.0, 0.0, 1.0]])
    order = np.array([[1, 0, 2, 3, 4]])
    dcg = 2.0 / math.log2(2) + 0.0 / math.log2(3) + 1.0 / math.log2(4)
    ideal = er.ideal_dcg([2, 1, 1], 3)
    assert ideal == pytest.approx(2.0 + 1.0 / math.log2(3) + 0.5)
    assert er.ndcg_at_k(order, gains, np.array([ideal]), 3)[0] == pytest.approx(dcg / ideal)
    # a judged document of grade 2 that the corpus does not hold lowers the score: it is in the ideal ranking
    with_absent = er.ideal_dcg([2, 1, 1, 2], 3)
    assert with_absent == pytest.approx(2.0 + 2.0 / math.log2(3) + 0.5)
    assert er.ndcg_at_k(order, gains, np.array([with_absent]), 3)[0] < er.ndcg_at_k(order, gains, np.array([ideal]), 3)[0]
    # a perfect ranking scores 1, a query without relevant items 0, a cut-off beyond the corpus is not an error
    assert er.ndcg_at_k(np.array([[1, 2, 4, 0, 3]]), gains, np.array([er.ideal_dcg([2, 1, 1], 10)]), 10)[0] == pytest.approx(1.0)
    assert er.ndcg_at_k(order, np.zeros((1, 5)), np.array([0.0]), 3)[0] == 0.0


def test_recall_and_reciprocal_rank():
    gains = np.array([[0.0, 2.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0, 0.0]])
    order = np.array([[0, 1, 3, 2, 4], [0, 1, 2, 4, 3]])
    n_relevant = np.array([4, 1])  # the first query has one relevant document outside the corpus
    assert er.recall_at_k(order, gains, n_relevant, 2).tolist() == [0.25, 0.0]
    assert er.recall_at_k(order, gains, n_relevant, 5).tolist() == [0.75, 1.0]
    assert er.reciprocal_rank(order, gains).tolist() == [0.5, 0.2]
    assert er.reciprocal_rank(order, np.zeros_like(gains)).tolist() == [0.0, 0.0]


def test_group_max_is_the_maximum_over_a_documents_chunks_in_any_chunk_order():
    scores = np.array([[0.1, 0.9, 0.3, 0.2, 0.8], [0.5, 0.4, 0.7, 0.6, 0.1]])
    groups = np.array([2, 0, 1, 0, 2])  # chunks of a document need not be adjacent
    assert er.group_max(scores, groups, 3).tolist() == [[0.9, 0.3, 0.8], [0.6, 0.7, 0.5]]
    assert er.group_max(scores, np.arange(5), 5).tolist() == scores.tolist()
    with pytest.raises(ValueError):
        er.group_max(scores, np.array([0, 0, 2, 2, 2]), 3)  # document 1 has no chunk


def test_rank_order_keeps_file_order_for_equal_scores_and_ranks_invert_it():
    scores = np.array([[0.5, 0.9, 0.5, 0.9, 0.1]])
    order = er.rank_order(scores)
    assert order.tolist() == [[1, 3, 0, 2, 4]]
    ranks = er.ranks_from_order(order)
    assert ranks.tolist() == [[2, 0, 3, 1, 4]]
    assert np.array_equal(np.take_along_axis(ranks, order, axis=1), np.arange(5)[None, :])
    assert er.rank_order_ties_reversed(scores).tolist() == [[3, 1, 2, 0, 4]]  # the other order of each tied pair


def test_top_k_overlap():
    a = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
    b = np.array([[1, 0, 9, 8], [5, 6, 7, 8]])
    assert er.top_k_overlap(a, b, 2).tolist() == [1.0, 0.0]
    assert er.top_k_overlap(a, b, 3).tolist() == [pytest.approx(2 / 3), 0.0]


# --- tasks ---------------------------------------------------------------------

DOC_IDS = ["a", "a", "b", "c", "c", "c"]
QUERY_IDS = ["q1", "q2", "q3", "q4"]
QRELS = {"q1": {"a": 2, "zzz": 1}, "q2": {"b": 0}, "q3": {"c": 1, "a": 1}}  # q4 has no judgements


def test_beir_task_numbers_documents_by_first_appearance_and_follows_trec_eval_on_absent_documents():
    task, chunk_keep, query_keep = er.build_beir_task(DOC_IDS, QUERY_IDS, QRELS)
    assert chunk_keep.tolist() == [0, 1, 2, 3, 4, 5]
    assert task.item_of_chunk.tolist() == [0, 0, 1, 2, 2, 2] and task.n_items == 3
    assert query_keep.tolist() == [0, 2]  # q2 has no relevant document (grade 0), q4 no judgement
    assert task.gains.tolist() == [[2.0, 0.0, 0.0], [1.0, 0.0, 1.0]]
    assert task.n_relevant.tolist() == [2, 2]  # "zzz" is not in the corpus but stays in the denominator
    assert task.idcg[0] == pytest.approx(er.ideal_dcg([2, 1], 10)) and task.idcg[1] == pytest.approx(er.ideal_dcg([1, 1], 10))
    assert task.info["relevant_pairs_absent_from_corpus"] == 1 and task.info["queries_without_relevant_document"] == 2
    assert task.info["judged_pairs"] == 4 and not task.info["restricted_to_first_documents"]
    assert task.metrics == ("ndcg@10", "recall@100") and task.n_units == 2


def test_beir_task_restricted_to_first_documents_restricts_the_judgements_too():
    task, chunk_keep, query_keep = er.build_beir_task(DOC_IDS, QUERY_IDS, QRELS, max_docs=2)
    assert chunk_keep.tolist() == [0, 1, 2] and task.n_items == 2
    assert query_keep.tolist() == [0, 2]
    assert task.gains.tolist() == [[2.0, 0.0], [1.0, 0.0]]
    assert task.n_relevant.tolist() == [1, 1] and task.info["restricted_to_first_documents"]
    assert task.info["relevant_pairs_absent_from_corpus"] == 0
    one, _, kept = er.build_beir_task(DOC_IDS, QUERY_IDS, QRELS, max_queries=1)
    assert kept.tolist() == [0] and one.n_queries == 1 and one.info["judged_pairs"] == 2
    with pytest.raises(ValueError):
        er.build_beir_task(DOC_IDS, ["q2", "q4"], QRELS)


def test_paraphrase_task_has_one_relevant_chunk_per_query_and_resamples_by_chunk():
    task = er.build_paraphrase_task([3, 3, 2])
    assert task.n_queries == 8 and task.n_items == 3 and task.n_units == 3
    assert task.clusters.tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    assert task.gains.sum(axis=1).tolist() == [1.0] * 8 and task.gains[3:6, 1].tolist() == [1.0, 1.0, 1.0]
    order = np.tile(np.array([1, 0, 2]), (8, 1))
    assert er.metric_values("recall@1", order, task).tolist() == [0, 0, 0, 1, 1, 1, 0, 0]
    assert er.metric_values("mrr", order, task)[0] == 0.5
    assert er.metric_values("ndcg@10", order, task)[6] == pytest.approx(1.0 / math.log2(4))
    with pytest.raises(ValueError):
        er.metric_values("precision@3", order, task)


# --- statistics ----------------------------------------------------------------


def test_paired_bootstrap_interval_covers_a_known_mean_at_about_the_nominal_rate():
    rng = np.random.default_rng(0)
    truth, covered, trials = 0.02, 0, 200
    for trial in range(trials):
        b = er.paired_bootstrap(rng.normal(truth, 0.1, size=100), n_boot=400, seed=trial)
        covered += b["ci_low"] <= truth <= b["ci_high"]
        assert b["ci_low"] <= b["mean"] <= b["ci_high"]
    assert 0.88 <= covered / trials <= 0.99


def test_paired_bootstrap_resamples_clusters_together():
    rng = np.random.default_rng(1)
    per_cluster = rng.normal(0.0, 0.1, size=40)
    values = np.repeat(per_cluster, 3)  # the three queries of a chunk move together
    by_query = er.paired_bootstrap(values, n_boot=2000)
    by_cluster = er.paired_bootstrap(values, np.repeat(np.arange(40), 3), n_boot=2000)
    assert by_query["n_units"] == 120 and by_cluster["n_units"] == 40
    assert by_cluster["mean"] == pytest.approx(by_query["mean"])
    assert (by_cluster["ci_high"] - by_cluster["ci_low"]) > 1.4 * (by_query["ci_high"] - by_query["ci_low"])
    # the same seed gives the same interval; one unit gives none
    assert er.paired_bootstrap(values, n_boot=500) == er.paired_bootstrap(values, n_boot=500)
    assert er.paired_bootstrap(np.array([0.3]))["ci_low"] is None


def test_sign_flip_p_is_exact_for_few_changes_and_does_not_call_a_handful_a_difference():
    assert er.sign_flip_p(np.zeros(50)) is None
    assert er.sign_flip_p(np.array([0.0, -0.2, 0.0, -0.1, -0.3, -0.05])) == 2 / 16  # four changes, one direction
    assert er.sign_flip_p(np.array([-0.1] * 6 + [0.0] * 300)) == 2 / 64
    assert er.sign_flip_p(np.array([0.1, -0.1, 0.0])) == 1.0
    assert er.sign_flip_p(np.array([-0.5])) == 1.0  # one changed query can never be told from zero
    # the three queries of a chunk are one unit: six values, two informative units
    assert er.sign_flip_p(np.array([-0.1, -0.1, -0.1, -0.2, 0.0, -0.1]), np.array([0, 0, 0, 1, 1, 1])) == 2 / 4
    rng = np.random.default_rng(4)
    assert er.sign_flip_p(rng.normal(0.5, 1.0, size=60)) < 0.01  # many units: random sign patterns
    below = [er.sign_flip_p(rng.normal(0.0, 1.0, size=40), n_perm=500, seed=trial) < 0.05 for trial in range(300)]
    assert 0.01 < np.mean(below) < 0.10  # calibrated when there is no difference


def test_bounds_for_zero_events():
    assert er.no_change_bound(323) == pytest.approx(1.0 - 0.05 ** (1.0 / 323))
    assert er.no_change_bound(323) < 0.01 < er.no_change_bound(200)
    assert er.ber_upper_bound(10**6) == pytest.approx(2.9957e-6, rel=1e-3)
    assert er.ber_upper_bound(10**12) == pytest.approx(-math.log(0.05) / 10**12, rel=1e-6)  # no loss of precision for many bits


def test_equivalence_verdict():
    m = 0.01
    assert er.equivalence_verdict(-0.004, 0.003, m, 12, 323) == "equivalent"
    assert er.equivalence_verdict(-0.004, -0.001, m, 12, 323) == "equivalent"  # a real but small loss
    assert er.equivalence_verdict(-0.20, -0.05, m, 300, 323) == "loss beyond margin"
    assert er.equivalence_verdict(0.02, 0.05, m, 300, 323) == "gain beyond margin"
    assert er.equivalence_verdict(-0.02, 0.001, m, 12, 323) == "inconclusive"
    assert er.equivalence_verdict(-0.004, 0.01, m, 12, 323) == "inconclusive"  # the margin itself is outside
    assert er.equivalence_verdict(None, None, m, 1, 1) == "inconclusive"
    # nothing changed: equivalent only if the bound on the share of changing queries is below the margin
    assert er.equivalence_verdict(0.0, 0.0, m, 0, 323) == "equivalent (no query changed)"
    assert er.equivalence_verdict(0.0, 0.0, m, 0, 68) == "no change observed (too few queries)"


def test_paired_summary_counts_changed_queries_and_units():
    clean = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    stego = np.array([[0.5, 0.4, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.3, 0.5, 0.5, 0.5]])
    s = er.paired_summary(clean, stego, np.array([0, 0, 1, 1, 2, 2]), 0.01, n_boot=500)
    assert s["n_changed_queries"] == 2 and s["n_changed_units"] == 2 and s["n_units"] == 3
    assert s["diff_mean"] == pytest.approx((-0.05 - 0.1) / 6) and s["repeat_means"] == pytest.approx([-0.1 / 6, -0.2 / 6])
    assert s["diff_min"] == pytest.approx(-0.1) and s["diff_max"] == 0.0
    assert s["sign_flip_p"] == 0.5 and not s["differs_from_zero"]  # two changed units cannot be told from zero
    same = er.paired_summary(clean, clean[None, :], np.arange(6), 0.01, n_boot=500)
    assert same["n_changed_units"] == 0 and same["verdict"] == "no change observed (too few queries)"
    assert same["no_change_bound"] == pytest.approx(er.no_change_bound(6)) and not same["differs_from_zero"]
    assert same["sign_flip_p"] is None
    many = er.paired_summary(np.full(40, 0.5), np.full((1, 40), 0.3), np.arange(40), 0.01, n_boot=500)
    assert many["differs_from_zero"] and many["sign_flip_p"] < 0.001 and many["verdict"] == "loss beyond margin"


# --- the sender ----------------------------------------------------------------


def test_operating_points_are_those_of_the_design():
    names = {c.name: c for c in er.build_conditions(768, "f32", ("naive", "skip"), skip=(1, 2, 3, 4, 5, 6, 7, 8))}
    for expected in ("clean, cast to f16", "gaussian delta=0.01", "gaussian delta=1", "arc eps=pi b=10 pairs=3.4%",
                     "arc eps=pi b=10 pairs=100%", "arc eps=0.005 b=10 store=f32 naive", "arc eps=0.2 b=7 store=f32 skip",
                     "qim delta=0.01 M=4 store=f32 naive", "qim delta=0.05 M=16 store=f32 skip", "low-bit k=4 at f32",
                     "low-bit k=16 at f32"):
        assert expected in names, expected
    assert len(names) == 1 + 5 + 4 + 8 + 8 + 5
    assert [names[f"arc eps=pi b=10 pairs={f}"].info["pairs"] for f in ("3.4%", "13%", "27%", "100%")] == [13, 51, 102, 384]
    bits = {name: c.channel.capacity_bits(768) for name, c in names.items() if c.channel is not None}
    assert bits["arc eps=0.005 b=10 store=f32 naive"] == 3840 and bits["arc eps=0.005 b=10 store=f32 skip"] == 3800
    assert bits["qim delta=0.01 M=4 store=f32 naive"] == 1536 and bits["qim delta=0.01 M=4 store=f32 skip"] == 1520
    assert bits["low-bit k=8 at f32"] == 6144 and bits["arc eps=pi b=10 pairs=3.4%"] == 130
    half = {c.name for c in er.build_conditions(3072, "f16", ("naive",))}
    assert "low-bit k=8 at f32 (off the model's grid)" in half and "low-bit k=1 at f16" in half
    assert not any(name.startswith("clean, cast") for name in half)  # nothing narrower than the corpus
    assert er.EQUIVALENCE_MARGIN["ndcg@10"] == 0.01 and er.FRACTIONS == (1.0, 0.1)
    assert set(er.frozen_config()) == set(er.FROZEN_NAMES) and json.dumps(er.frozen_config())


def test_channel_rows_carry_the_names_of_the_detection_driver():
    """A cross-check, not a requirement: the other driver is free to change, and then this warns."""
    spec = importlib.util.spec_from_file_location("vs_eval_detection_for_retrieval", ROOT / "scripts" / "eval_detection.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        theirs = {name for name, *_ in module.channel_points(768, "f32", (1, 2, 3, 4, 5, 6, 7, 8))}
    except Exception as exc:  # noqa: BLE001 - whatever the other driver needs or has become
        pytest.skip(f"eval_detection.channel_points is not usable here: {exc}")
    ours = {c.name for c in er.build_conditions(768, "f32", ("naive", "skip"), skip=(1, 2, 3, 4, 5, 6, 7, 8)) if c.channel is not None}
    if ours != theirs:
        warnings.warn(f"operating points differ from eval_detection: only here {sorted(ours - theirs)}, "
                      f"only there {sorted(theirs - ours)}", stacklevel=1)


def test_config_mismatches_reports_names_the_frozen_config_defines_differently(monkeypatch):
    import analysis

    fake = types.ModuleType("analysis.eval_config")
    fake.K_NDCG = 20
    fake.FRACTIONS = (1.0, 0.1)
    fake.SOMETHING_ELSE = 1
    monkeypatch.setitem(sys.modules, "analysis.eval_config", fake)
    monkeypatch.setattr(analysis, "eval_config", fake, raising=False)
    assert er.config_mismatches() == {"K_NDCG": {"driver": 10, "eval_config": 20}}


def test_modified_subset_is_a_seeded_sample_without_replacement():
    assert er.modified_subset(50, 1.0, 0, 0).tolist() == list(range(50))
    a, b, c = er.modified_subset(1000, 0.1, 0, 0), er.modified_subset(1000, 0.1, 0, 0), er.modified_subset(1000, 0.1, 0, 1)
    assert a.size == 100 and np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() < 1000
    assert er.modified_subset(68, 0.1, 0, 0).size == 7 and er.modified_subset(3, 0.1, 0, 0).size == 1
    with pytest.raises(ValueError):
        er.modified_subset(10, 0.0, 0, 0)
    one, two = er.condition_rng(0, 0, 1.0, "x").random(3), er.condition_rng(0, 0, 1.0, "y").random(3)
    assert not np.array_equal(one, two) and np.array_equal(one, er.condition_rng(0, 0, 1.0, "x").random(3))


def _covers(n: int = 40, dim: int = 64, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return ch.to_precision(rng.normal(size=(n, dim)) + 0.5, "f32")


def test_write_records_round_trips_the_payload_through_the_storage_type():
    covers = _covers()
    ids = np.arange(100, 140)
    for cond in er.build_conditions(64, "f32", ("naive",)):
        written = er.write_records(cond, covers, ids, er.condition_rng(0, 0, 1.0, cond.name), block=16)
        assert written.stego.shape == covers.shape and np.all(ch.on_grid(written.stego, cond.store)), cond.name
        if cond.channel is None:
            assert written.payload_bits == 0 and written.bits_tested == 0
            continue
        assert written.bits_tested == 40 * cond.channel.capacity_bits(64)
        if cond.family in ("qim", "low_bit") or cond.name.startswith("arc eps=0.2"):
            assert written.bit_errors == 0, cond.name
        assert written.bit_errors < 1e-3 * written.bits_tested, cond.name
    # the blocks draw distinct payloads: no two records of a low-bit row store the same low bits
    low = next(c for c in er.build_conditions(64, "f32", ("naive",)) if c.name == "low-bit k=16 at f32")
    stored = er.write_records(low, np.tile(covers[:1], (40, 1)), ids, er.condition_rng(0, 0, 1.0, low.name), block=16).stego
    assert np.unique(stored, axis=0).shape[0] == 40


def test_gaussian_reference_has_the_stated_displacement_and_casts_are_payload_free():
    covers = _covers()
    moved = er.gaussian_reference(covers, 0.03, np.random.default_rng(0))
    assert ch.relative_displacement(covers, moved) == pytest.approx(np.full(40, 0.03), rel=1e-9)
    cast = next(c for c in er.build_conditions(64, "f32") if c.family == "benign")
    written = er.write_records(cast, covers, np.arange(40), np.random.default_rng(0))
    assert np.array_equal(written.stego, ch.to_precision(covers, "f16")) and written.bits_tested == 0


def test_record_shift_stats_follow_modified_records_from_the_clean_top():
    task = er.build_paraphrase_task([0, 1, 0, 1])  # four records; query 0 is about record 1, query 1 about record 3
    clean = er.score_task(task, np.array([[0.9, 0.8, 0.7, 0.1], [0.1, 0.2, 0.3, 0.4]]))
    stego = er.score_task(task, np.array([[0.9, 0.6, 0.7, 0.1], [0.1, 0.2, 0.3, 0.4]]))
    modified = np.array([False, True, False, True])
    stats = er.record_shift_stats(clean, stego, modified, depth=2)
    # query 0: record 1 (clean rank 1) falls to rank 2; query 1: record 3 (clean rank 0) stays
    assert stats["pairs"] == 2 and stats["rank_changed_frac"] == 0.5
    assert stats["rank_shift_mean_abs"] == 0.5 and stats["rank_shift_max_abs"] == 1 and stats["kept_in_top_frac"] == 0.5
    assert stats["score_shift_mean"] == pytest.approx(-0.1) and stats["score_shift_mean_abs"] == pytest.approx(0.1)
    assert er.record_shift_stats(clean, stego, np.zeros(4, dtype=bool), depth=2)["pairs"] == 0
    assert clean.metrics["mrr"].tolist() == [0.5, 1.0] and stego.metrics["mrr"].tolist() == [pytest.approx(1 / 3), 1.0]
    assert clean.ranks.tolist() == [[0, 1, 2, 3], [3, 2, 1, 0]] and stego.top_items[0].tolist() == [0, 2, 1, 3]


# --- the experiment ------------------------------------------------------------


def synthetic_beir(n_docs: int = 40, per_doc: int = 3, dim: int = 48, n_queries: int = 60, seed: int = 5):
    """Clustered documents, queries near one document each; that document has grade 2 and its neighbour grade 1."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_docs, dim))
    corpus = np.repeat(centres, per_doc, axis=0) + 0.25 * rng.normal(size=(n_docs * per_doc, dim))
    corpus = ch.to_precision(3.0 * corpus, "f32")  # not unit-norm, exact at float32
    target = rng.integers(0, n_docs, size=n_queries)
    queries = centres[target] + 0.6 * rng.normal(size=(n_queries, dim))
    doc_ids = [f"d{i}" for i in range(n_docs) for _ in range(per_doc)]
    query_ids = [f"q{i}" for i in range(n_queries)]
    qrels = {f"q{i}": {f"d{t}": 2, f"d{(t + 1) % n_docs}": 1} for i, t in enumerate(target)}
    return corpus, queries, doc_ids, query_ids, qrels


@pytest.fixture(scope="module")
def beir_result():
    corpus, queries, doc_ids, query_ids, qrels = synthetic_beir()
    task, _, _ = er.build_beir_task(doc_ids, query_ids, qrels)
    result = er.run_conditions(task, corpus, queries, "f32", fractions=(1.0, 0.25), repeats=1, n_boot=300)
    return task, result


def _row(result: dict, fraction: float, name: str) -> dict:
    block = next(b for b in result["fractions"] if b["fraction"] == fraction)
    return next(r for r in block["conditions"] if r["name"] == name)


def test_run_conditions_baseline_and_shape(beir_result):
    task, result = beir_result
    base = result["baseline"]
    assert base["recomputation_identical"] and base["queries_with_tied_scores_in_top"] == 0
    assert base["tie_order_effect"]["ndcg@10"] == {"mean_diff": 0.0, "n_changed_queries": 0, "max_abs_diff": 0.0}
    ndcg = base["metrics"]["ndcg@10"]
    assert 0.5 < ndcg["ci_low"] <= ndcg["mean"] <= ndcg["ci_high"] <= 1.0 and ndcg["n_units"] == 60
    assert [b["n_modified"] for b in result["fractions"]] == [120, 30]
    assert all(len(b["conditions"]) == 31 for b in result["fractions"])
    assert result["per_query"]["ndcg@10|clean"].shape == (60,)
    assert result["per_query"]["recall@100|0.25|low-bit k=4 at f32"].shape == (60,)
    for block in result["fractions"]:
        for row in block["conditions"]:
            assert row["n_records"] == 120 and row["repeats"] == 1 and set(row["metrics"]) == {"ndcg@10", "recall@100"}
            assert not any(key.startswith("_") for key in row)
            json.dumps(row)


def test_small_displacements_leave_retrieval_alone_and_large_ones_do_not(beir_result):
    _, result = beir_result
    low = _row(result, 1.0, "low-bit k=4 at f32")
    assert low["delta_mean"] < 1e-5 and low["bit_errors"] == 0 and low["payload_bytes"] == 48 * 4 // 8
    assert low["ber_upper_95"] == pytest.approx(er.ber_upper_bound(120 * 48 * 4))
    assert abs(low["metrics"]["ndcg@10"]["diff_mean"]) < 1e-3
    assert low["metrics"]["ndcg@10"]["verdict"] in ("equivalent", "no change observed (too few queries)")
    assert low["top_overlap"] > 0.99 and low["records"]["pairs"] == 60 * er.RANK_DEPTH and low["records"]["kept_in_top_frac"] > 0.99
    full = _row(result, 1.0, "arc eps=pi b=10 pairs=100%")
    assert full["metrics"]["ndcg@10"]["verdict"] == "loss beyond margin" and full["metrics"]["ndcg@10"]["diff_mean"] < -0.3
    assert full["metrics"]["ndcg@10"]["differs_from_zero"] and full["top_overlap"] < 0.6
    assert full["records"]["rank_changed_frac"] > 0.9 and full["records"]["score_shift_mean"] < 0.0
    assert full["records"]["kept_in_top_frac"] < 0.5
    noise = _row(result, 1.0, "gaussian delta=1")
    assert noise["delta_mean"] == pytest.approx(1.0, rel=1e-5) and noise["payload_bits"] == 0 and noise["ber"] is None
    # noise as large as the vector turns it by about 45 degrees: every cosine score shrinks, whatever the ranking does
    assert noise["cos_mean"] == pytest.approx(1.0 / math.sqrt(2.0), abs=0.05) and noise["records"]["score_shift_mean"] < 0.0
    cast = _row(result, 1.0, "clean, cast to f16")
    assert 0.0 < cast["delta_mean"] < 1e-3 and cast["storage"] == "f16"
    for name in ("qim delta=0.01 M=4 store=f32 naive", "qim delta=0.05 M=16 store=f32 skip", "low-bit k=16 at f32"):
        assert _row(result, 1.0, name)["bit_errors"] == 0, name


def test_a_modified_tenth_changes_less_than_a_modified_whole(beir_result):
    _, result = beir_result
    whole, part = _row(result, 1.0, "arc eps=pi b=10 pairs=100%"), _row(result, 0.25, "arc eps=pi b=10 pairs=100%")
    assert part["n_modified"] == 30 and part["bits_tested"] == 30 * 24 * 10
    assert whole["metrics"]["ndcg@10"]["diff_mean"] < part["metrics"]["ndcg@10"]["diff_mean"] < 0.0
    # scores of unmodified records are untouched: only modified records can lose cosine similarity
    assert 0 < part["records"]["pairs"] < 60 * er.RANK_DEPTH and part["records"]["score_shift_mean"] < 0.0


def test_identical_records_make_the_baseline_depend_on_an_arbitrary_order():
    rng = np.random.default_rng(11)
    one = rng.normal(size=16)
    corpus = ch.to_precision(np.stack([one, one, rng.normal(size=16), rng.normal(size=16)]), "f32")  # documents a and b are copies
    task, _, _ = er.build_beir_task(["a", "b", "c", "d"], ["q"], {"q": {"b": 1}})
    result = er.run_conditions(task, corpus, one[None, :], "f32", fractions=(1.0,), repeats=1, encoders=("naive",), n_boot=50)
    base = result["baseline"]
    # file order puts the irrelevant copy first; the other order puts the relevant one first
    assert base["metrics"]["ndcg@10"]["mean"] == pytest.approx(1.0 / math.log2(3)) and base["queries_with_tied_scores_in_top"] == 1
    effect = base["tie_order_effect"]["ndcg@10"]
    assert effect["n_changed_queries"] == 1 and effect["mean_diff"] == pytest.approx(1.0 - 1.0 / math.log2(3))
    # any modification decides the tie anew: a payload in the last bits is enough to change this query or leave it
    low = _row(result, 1.0, "low-bit k=4 at f32")["metrics"]["ndcg@10"]
    assert low["diff_mean"] in (0.0, pytest.approx(effect["mean_diff"]))


def test_repeats_average_the_senders_randomness():
    corpus, queries, doc_ids, query_ids, qrels = synthetic_beir(n_docs=20, n_queries=30)
    task, _, _ = er.build_beir_task(doc_ids, query_ids, qrels)
    result = er.run_conditions(task, corpus, queries, "f32", fractions=(0.5,), repeats=3, encoders=("naive",), n_boot=200)
    row = _row(result, 0.5, "gaussian delta=0.3")
    m = row["metrics"]["ndcg@10"]
    assert row["repeats"] == 3 and len(m["repeat_means"]) == 3 and len(set(m["repeat_means"])) > 1
    assert m["diff_mean"] == pytest.approx(np.mean(m["repeat_means"]))
    assert _row(result, 0.5, "low-bit k=8 at f32")["bits_tested"] == 3 * 30 * 48 * 8
    with pytest.raises(ValueError):
        er.run_conditions(task, corpus[:-1], queries, "f32")


def test_paraphrase_task_end_to_end():
    rng = np.random.default_rng(9)
    corpus = ch.to_precision(rng.normal(size=(24, 32)), "f32")
    task = er.build_paraphrase_task([3] * 24)
    queries = np.repeat(corpus, 3, axis=0) + 0.2 * rng.normal(size=(72, 32))
    result = er.run_conditions(task, corpus, queries, "f32", fractions=(1.0,), repeats=1, encoders=("naive",), n_boot=200)
    base = result["baseline"]["metrics"]
    assert set(base) == {"ndcg@10", "mrr", "recall@1", "recall@5"} and base["recall@1"]["mean"] > 0.9
    assert base["ndcg@10"]["n_units"] == 24  # chunks, not the 72 queries
    row = _row(result, 1.0, "arc eps=pi b=10 pairs=100%")
    assert row["metrics"]["recall@1"]["verdict"] == "loss beyond margin" and row["metrics"]["mrr"]["n_units"] == 24
    assert _row(result, 1.0, "low-bit k=4 at f32")["metrics"]["ndcg@10"]["verdict"] == "no change observed (too few queries)"


# --- files, helper, report -------------------------------------------------------


def test_signed_numbers_do_not_print_a_small_difference_as_zero():
    assert er._signed(0.0) == "0" and er._signed(0.00123) == "+0.0012" and er._signed(-0.25) == "-0.2500"
    assert er._signed(-0.00001) == "-1e-05" and er._signed(0.00004) == "+4e-05"


def _sample_chunks(path: Path, n_chunks: int = 5, per_chunk: int = 3) -> Path:
    data = {
        "chunks": [{"idx": i, "source": f"doc{i % 2}.txt", "text": f"chunk {i}"} for i in range(n_chunks)],
        "paraphrases": [[f"query {j} about chunk {i}" for j in range(per_chunk)] for i in range(n_chunks)],
    }
    path.write_text(json.dumps(data))
    return path


def test_embed_paraphrases_writes_rows_in_query_order_and_a_record_that_is_checked(tmp_path):
    sample = _sample_chunks(tmp_path / "sample_chunks.json")
    texts, counts, sources = er.paraphrase_queries(sample)
    assert len(texts) == 15 and counts == [3] * 5 and texts[4] == "query 1 about chunk 1"
    assert sources == ["doc0.txt", "doc1.txt", "doc0.txt", "doc1.txt", "doc0.txt"]
    calls = []

    def fake(text: str) -> list[float]:
        calls.append(text)
        return [float(len(calls)), 0.5, -1.0]

    out = tmp_path / "qemb_sample_paraphrases_fake-model_v1.npy"
    matrix = er.embed_paraphrases(sample, "fake-model:v1", out, embed=fake)
    assert calls == texts and matrix.shape == (15, 3) and np.array_equal(np.load(out)[:, 0], np.arange(1, 16))
    record = json.loads(out.with_suffix(".json").read_text())
    assert record["model"] == "fake-model:v1" and record["n_queries"] == 15 and record["texts_sha256"] == er.texts_digest(texts)
    with pytest.raises(FileExistsError):
        er.embed_paraphrases(sample, "fake-model:v1", out, embed=fake)
    assert er.check_query_sidecar(out, texts, tmp_path / "emb_sample_fake-model_v1.npy")["model"] == "fake-model:v1"
    with pytest.raises(SystemExit):
        er.check_query_sidecar(out, texts[:-1] + ["another query"], tmp_path / "emb_sample_fake-model_v1.npy")
    assert er.check_query_sidecar(tmp_path / "unrecorded.npy", texts, tmp_path / "emb.npy") is None


def test_published_baseline_is_matched_on_corpus_and_model_and_never_for_a_reduced_task():
    entry = er.published_baseline(Path("data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy"), restricted=False)
    assert entry is not None and 0.34 < entry["values"]["nomic-embed-text-v1.5"] < 0.36 and "prefix" in entry["conditions"]
    assert {"source", "here", "note"} <= set(entry)
    assert er.published_baseline(Path("data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy"), restricted=True) is None
    assert er.published_baseline(Path("data/corpora/emb_quora_nomic-embed-text_latest.npy"), restricted=False) is None


def _namespace(tmp_path: Path, **overrides) -> argparse.Namespace:
    base = {
        "label": "unit", "out_root": tmp_path / "out", "embeddings": None, "query_embeddings": None, "chunks": None, "queries": None,
        "qrels": None, "sample_chunks": None, "normalize": "none", "store_precision": None, "fractions": "1.0,0.2",
        "encoders": "naive", "repeats": 1, "seed": 0, "bootstrap": 200, "max_docs": None, "max_queries": None,
        "published_ndcg10": None, "published_source": None,
    }
    return argparse.Namespace(**{**base, **overrides})


def test_run_writes_summary_report_and_per_query_values(tmp_path):
    corpus, queries, doc_ids, query_ids, qrels = synthetic_beir(n_docs=20, n_queries=30)
    np.save(tmp_path / "emb_tiny_model.npy", corpus)
    np.save(tmp_path / "qemb_tiny_model.npy", queries)
    (tmp_path / "chunks.jsonl").write_text("".join(json.dumps({"idx": i, "doc_id": d, "text": "t"}) + "\n" for i, d in enumerate(doc_ids)))
    (tmp_path / "queries.jsonl").write_text("".join(json.dumps({"qid": q, "text": "t"}) + "\n" for q in query_ids))
    (tmp_path / "qrels.json").write_text(json.dumps(qrels))
    args = _namespace(tmp_path, embeddings=tmp_path / "emb_tiny_model.npy", query_embeddings=tmp_path / "qemb_tiny_model.npy",
                      chunks=tmp_path / "chunks.jsonl", queries=tmp_path / "queries.jsonl", qrels=tmp_path / "qrels.json",
                      normalize="l2", store_precision="f32", published_ndcg10=0.5, published_source="a test")
    assert er.run(args) == 0
    (out_dir,) = (tmp_path / "out" / "unit").iterdir()
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["task"] == "beir" and summary["stored_precision"] == "f32" and summary["norm_mean"] == pytest.approx(1.0, abs=1e-6)
    assert summary["config"]["EQUIVALENCE_MARGIN"]["ndcg@10"] == 0.01 and summary["fractions"] == [1.0, 0.2]
    assert summary["chunk_to_document_rule"] == "document score = maximum over its chunks"
    assert len(summary["provenance"]["driver_sha256"]) == 64 and summary["published"]["values"] == {"given on the command line": 0.5}
    assert [b["n_modified"] for b in summary["results"]] == [60, 12]
    report = (out_dir / "report.md").read_text()
    for needle in ("A document's score is the maximum over its chunks", "ndcg@10 0.01", "loss beyond margin", "## 1. Clean baseline",
                   "100% of the records modified (60 of 60)", "20% of the records modified (12 of 60)", "a test", "## 4. Reading",
                   "arc eps=pi b=10 pairs=100%", "not the same measurement", "measured minus published", "bits (≤",
                   "sign-flip permutation test", "Putting every tied pair in the other order", "records kept in top 10",
                   "a document can lose a chunk and keep its rank"):
        assert needle in report, needle
    for banned in ("undetectable", "capacity", "at chance"):
        assert banned not in report.lower(), banned
    with np.load(out_dir / "per_query.npz") as per_query:
        assert per_query["ndcg@10|clean"].shape == (30,) and "recall@100|0.2|gaussian delta=0.1" in per_query.files
    # the report is a function of the summary alone
    er.write_report(tmp_path, summary)
    assert (tmp_path / "report.md").read_text() == report


def test_run_paraphrase_task_checks_its_inputs(tmp_path):
    sample = _sample_chunks(tmp_path / "sample_chunks.json", n_chunks=12)
    rng = np.random.default_rng(2)
    corpus = ch.to_precision(rng.normal(size=(12, 16)), "f32")
    np.save(tmp_path / "emb_sample_fake-model_v1.npy", corpus)
    out = tmp_path / "qemb_sample_paraphrases_fake-model_v1.npy"
    noisy = iter(np.repeat(corpus, 3, axis=0) + 0.1 * rng.normal(size=(36, 16)))
    er.embed_paraphrases(sample, "fake-model:v1", out, embed=lambda text: next(noisy).tolist())
    args = _namespace(tmp_path, embeddings=tmp_path / "emb_sample_fake-model_v1.npy", query_embeddings=out, sample_chunks=sample,
                      fractions="1.0")
    assert er.run(args) == 0
    (out_dir,) = (tmp_path / "out" / "unit").iterdir()
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["task"] == "paraphrase" and summary["n_queries"] == 36 and summary["n_units"] == 12
    assert summary["query_embedding_record"]["model"] == "fake-model:v1" and summary["published"] is None
    report = (out_dir / "report.md").read_text()
    assert "**Secondary experiment.**" in report and "source chunks" in report and "digest of the query texts verified" in report
    assert "12-chunk sample corpus" in report and "has 2 source documents" in report and summary["task_info"]["n_source_documents"] == 2
    with pytest.raises(SystemExit):  # the smoke-test switches belong to the BEIR task
        er.run(_namespace(tmp_path, embeddings=tmp_path / "emb_sample_fake-model_v1.npy", query_embeddings=out, sample_chunks=sample,
                          max_docs=5))
    np.save(tmp_path / "qemb_other_dim.npy", np.zeros((36, 8)))
    with pytest.raises(SystemExit):  # query vectors of another dimension are not from the corpus model
        er.run(_namespace(tmp_path, embeddings=tmp_path / "emb_sample_fake-model_v1.npy", query_embeddings=tmp_path / "qemb_other_dim.npy",
                          sample_chunks=sample))
    with pytest.raises(SystemExit):
        er.run(_namespace(tmp_path, embeddings=tmp_path / "emb_sample_fake-model_v1.npy", query_embeddings=out))
