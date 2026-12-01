#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Retrieval utility of a store whose vectors carry payload (experiment E6).

Question: does a corpus whose stored vectors were replaced by their stego
versions return something else to legitimate queries than the clean corpus?
If it does, ordinary retrieval-quality monitoring is a control. If it does
not, the statement has to be an *equivalence within a margin fixed in
advance*, not the absence of a significant difference.

How. Queries are never modified. Every stored chunk vector is scored against
every query by exact cosine similarity in float64, once for the clean corpus
and once for a corpus in which a fraction of the records (``--fractions``,
default all and a random tenth) was replaced by what a channel writes: a
distinct random payload per record, rounded to the storage precision, decoded
again so that the bit error rate of the stored vectors is known. For every
query the difference *stego minus clean* of each metric is taken (a paired
design), averaged over ``--repeats`` independent draws of the sender's
randomness (payload, and which records are modified). The report gives the
mean difference with a percentile-bootstrap interval over queries and a
verdict against the margin ``EQUIVALENCE_MARGIN``:

``equivalent``           the whole interval lies inside (-m, +m)
``loss beyond margin``   the whole interval lies below -m
``gain beyond margin``   the whole interval lies above +m
``inconclusive``         the interval reaches across a margin

When no query changes at all there is nothing to resample; the report then
gives the 95% bound ``1 - 0.05 ** (1 / n)`` on the share of queries that
change and calls the row equivalent only if that bound is below the margin.
A mean difference is marked as different from zero by a paired sign-flip
permutation test, not by the interval.

The metrics are per judged item. What happens to the modified records
themselves is reported next to them: of the modified records among the best
``RANK_DEPTH`` records of a query on the clean corpus, the share whose rank
changed, their mean rank change, the share still among the best
``RANK_DEPTH``, and the change of their cosine score. The baseline section
states how many stored vectors are exact copies of another and how much the
arbitrary order of their tied scores moves each metric.

Rows: every channel operating point of ``scripts/eval_detection.py`` (arc,
QIM and low-bit, by the ``naive`` encoder and by the ``skip`` encoder that
leaves the least-variable coordinates of its covers alone), the original
full-circle encoder at the pair fractions of the paper, and two kinds of
payload-free rows that give the scale: isotropic Gaussian noise at fixed
relative displacements (how large a change the metrics react to) and a cast
of the clean vectors to a narrower float type (what an honest store may do).
The ``protect`` encoders of the detection driver are not run here; they
move a vector by what the channel they wrap moves it.

Two tasks:

(a) *Primary*: BEIR test queries with relevance judgements (NFCorpus).
    Judgements are per document and the store holds chunks, so the rule is
    fixed here: **a document's score is the maximum over its chunks**.
    Metrics follow ``trec_eval`` as used by BEIR: nDCG@10 with the relevance
    grade as gain, recall@100 over the judged-relevant documents.
(b) *Secondary*: the paraphrase queries of the 68-chunk sample corpus
    (``sample_chunks.json``: three paraphrases per chunk, 204 queries). The
    relevant item of a query is the chunk it paraphrases. The three queries
    of a chunk are resampled together; the corpus has nine documents, so the
    interval describes these chunks and not new documents. The queries must
    be embedded by the model that embedded the corpus (``--query-embeddings``).
    For the committed ``text-embedding-3-large`` matrix no such file exists
    and none can be made without API calls, so (b) is run for local models.

Output: ``results/retrieval/<label>/<timestamp>/{summary.json, report.md,
per_query.npz}``.

Examples::

    # (a) NFCorpus under nomic-embed-text, vectors stored as the model returned them
    python scripts/eval_retrieval.py --label nfcorpus_nomic_raw \\
        --embeddings data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy \\
        --chunks data/corpora/chunks_nfcorpus.jsonl \\
        --queries data/corpora/queries_nfcorpus.jsonl --qrels data/corpora/qrels_nfcorpus.json \\
        --query-embeddings data/corpora/qemb_nfcorpus_nomic-embed-text_latest.npy

    # the same store after L2 normalisation, held as float32
    python scripts/eval_retrieval.py --label nfcorpus_nomic_l2 --normalize l2 --store-precision f32 ...

    # (b) step 1: embed the 204 paraphrase queries with a local model (Ollama, one request at a time);
    #     the corpus side comes from `python scripts/embed_corpora.py --corpora sample --models all-minilm:l6-v2`
    python scripts/eval_retrieval.py --embed-paraphrases all-minilm:l6-v2 \\
        --sample-chunks results/empirical/20260505_144136/sample_chunks.json \\
        --query-embeddings data/corpora/qemb_sample_paraphrases_all-minilm_l6-v2.npy

    # (b) step 2
    python scripts/eval_retrieval.py --label sample_minilm_paraphrases \\
        --embeddings data/corpora/emb_sample_all-minilm_l6-v2.npy \\
        --sample-chunks results/empirical/20260505_144136/sample_chunks.json \\
        --query-embeddings data/corpora/qemb_sample_paraphrases_all-minilm_l6-v2.npy

A query-embedding file made elsewhere (a hosted model, say) must hold one row
per paraphrase in the order ``paraphrases[0][0], paraphrases[0][1],
paraphrases[0][2], paraphrases[1][0], ...`` of ``sample_chunks.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
import urllib.request
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from steganography import channels as ch  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("eval_retrieval")

# --- frozen configuration ----------------------------------------------------
# Everything an analyst could otherwise choose after seeing results. All of it is written
# to summary.json. These constants move to analysis/eval_config.py once that module exists;
# `config_mismatches` reports any name that it defines with a different value.

K_NDCG = 10
K_RECALL = 100
PRIMARY_METRIC = "ndcg@10"
BEIR_METRICS = ("ndcg@10", "recall@100")
PARAPHRASE_METRICS = ("ndcg@10", "mrr", "recall@1", "recall@5")
# Absolute equivalence margins, stated before any run. 0.01 on nDCG@10 is the design's;
# the same 0.01 was adopted in this driver for the other metrics before its first run.
EQUIVALENCE_MARGIN = {"ndcg@10": 0.01, "recall@100": 0.01, "mrr": 0.01, "recall@1": 0.01, "recall@5": 0.01}
CI_LEVEL = 0.95
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261201
PERMUTATIONS = 10000  # sign-flip permutations behind the `*` mark
PERMUTATION_LEVEL = 0.05
FRACTIONS = (1.0, 0.1)  # share of the stored records that is modified
REPEATS = 3  # independent draws of the sender's randomness (payload; which records are modified)
SEED = 0
KEY = "eval-retrieval-key"
RANK_DEPTH = 10  # modified records are followed if they are among the best RANK_DEPTH records of a query on the clean corpus
TOP_OVERLAP_K = 10
SKIP_COORDS = 8  # least-variable coordinates the `skip` encoders leave untouched
ENCODERS = ("naive", "skip")

# Channel operating points: those of scripts/eval_detection.py, with the same row names.
ORIGINAL_ARC_PAIR_FRACTIONS = (("3.4%", 52 / 1536), ("13%", 205 / 1536), ("27%", 410 / 1536), ("100%", 1.0))
ORIGINAL_ARC_BITS = 10
ARC_POINTS = ((0.005, 10, "f32"), (0.02, 10, "f32"), (0.05, 5, "native"), (0.2, 7, "native"))  # (eps, bits per pair, storage)
QIM_POINTS = ((0.005, 2), (0.01, 4), (0.02, 4), (0.05, 16))  # (relative step, levels)
LOW_BIT_K = {"f16": (1, 2, 3, 4, 5, 6), "f32": (4, 8, 12, 14, 16), "f64": (16, 24, 32)}
LOW_BIT_OFF_GRID_K = 8  # float32 low bits of a model whose output is float16-exact
# Payload-free rows that give the scale of the metrics.
REFERENCE_DELTAS = (0.01, 0.03, 0.1, 0.3, 1.0)  # isotropic Gaussian noise at this relative displacement
BENIGN_CASTS = ("f16",)  # cast of the clean vectors to a narrower type, where the corpus is wider

FROZEN_NAMES = (
    "K_NDCG", "K_RECALL", "PRIMARY_METRIC", "BEIR_METRICS", "PARAPHRASE_METRICS", "EQUIVALENCE_MARGIN", "CI_LEVEL",
    "BOOTSTRAP_REPLICATES", "BOOTSTRAP_SEED", "PERMUTATIONS", "PERMUTATION_LEVEL", "FRACTIONS", "REPEATS", "SEED", "KEY",
    "RANK_DEPTH", "TOP_OVERLAP_K", "SKIP_COORDS", "ENCODERS", "ORIGINAL_ARC_PAIR_FRACTIONS", "ORIGINAL_ARC_BITS", "ARC_POINTS",
    "QIM_POINTS", "LOW_BIT_K", "LOW_BIT_OFF_GRID_K", "REFERENCE_DELTAS", "BENIGN_CASTS",
)

# Published nDCG@10 for (corpus, model), matched on the name of the embeddings file.
# Source: the `model-index` (MTEB, NFCorpus, test split, ndcg_at_10) of the model cards
# huggingface.co/nomic-ai/nomic-embed-text-v1.5 (34.673) and .../nomic-embed-text-v1 (35.028), read 2026-12-01.
PUBLISHED_NDCG10 = (
    {
        "corpus": "nfcorpus", "model": "nomic-embed-text",
        "values": {"nomic-embed-text-v1.5": 0.34673, "nomic-embed-text-v1": 0.35028},
        "source": "MTEB NFCorpus (test) ndcg_at_10 in the model cards nomic-ai/nomic-embed-text-v1.5 and "
                  "nomic-ai/nomic-embed-text-v1 on Hugging Face, read 2026-12-01",
        "conditions": "task prefixes `search_query:` / `search_document:`, one vector per whole document, the released "
                      "float32 weights",
        "here": "the cached vectors come from `scripts/embed_corpora.py`, which calls the model without task prefixes (as the "
                "original paper did), on 512-character chunks, through Ollama's `/api/embeddings`",
        "note": "The GGUF file behind Ollama's `nomic-embed-text:latest` (F16) does not say which of the two versions it "
                "is; the Ollama library lists it as v1.5, which was not verified here.",
    },
)

_PRECISION_WIDTH = {"f16": 16, "f32": 32, "f64": 64}
_FAMILY_ORDER = ("benign", "reference", "original_arc", "arc_givens", "qim", "low_bit")
_FAMILY_TITLE = {
    "benign": "benign processing (no payload)", "reference": "payload-free reference", "original_arc": "original full-circle encoder",
    "arc_givens": "arc channel", "qim": "QIM channel", "low_bit": "low-bit channel",
}


def frozen_config() -> dict:
    return {name: globals()[name] for name in FROZEN_NAMES}


def config_mismatches() -> dict | None:
    """Names that ``analysis/eval_config.py`` defines with another value; ``None`` while it does not exist."""
    try:
        from analysis import eval_config
    except ImportError:
        return None
    ours = json.loads(json.dumps(frozen_config()))
    out = {}
    for name, value in ours.items():
        if hasattr(eval_config, name):
            theirs = json.loads(json.dumps(getattr(eval_config, name), default=str))
            if theirs != value:
                out[name] = {"driver": value, "eval_config": theirs}
    return out


def provenance() -> dict:
    """Commit of the tree, whether tracked files differ from it, and hashes of the code this run executed."""

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    status = git("--no-optional-locks", "status", "--porcelain", "--untracked-files=no")
    tracked = git("ls-files", "--", "scripts/eval_retrieval.py")
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
        "driver_tracked": None if tracked is None else bool(tracked),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "channels_sha256": hashlib.sha256(Path(ch.__file__).read_bytes()).hexdigest(),
    }


# --- ranking and metrics -----------------------------------------------------


def unit_rows(x: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length (a zero row stays zero)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0.0)


def group_max(scores: np.ndarray, group_of_column: np.ndarray, n_groups: int) -> np.ndarray:
    """Largest score per group of columns: a document's score is the maximum over its chunks."""
    group_of_column = np.asarray(group_of_column, dtype=np.int64)
    order = np.argsort(group_of_column, kind="stable")
    grouped = group_of_column[order]
    starts = np.searchsorted(grouped, np.arange(n_groups))
    if grouped.size == 0 or grouped[0] != 0 or grouped[-1] != n_groups - 1 or np.any(np.diff(grouped) > 1):
        raise ValueError("every group 0..n_groups-1 needs at least one column")
    if not np.array_equal(order, np.arange(order.size)):
        scores = scores[:, order]
    return np.maximum.reduceat(scores, starts, axis=1)


def rank_order(scores: np.ndarray) -> np.ndarray:
    """Column indices by decreasing score per row; equal scores keep their column order."""
    return np.argsort(-np.asarray(scores, dtype=np.float64), axis=1, kind="stable")


def rank_order_ties_reversed(scores: np.ndarray) -> np.ndarray:
    """Like ``rank_order``, but equal scores are put in reverse column order (the other arbitrary choice)."""
    scores = np.asarray(scores, dtype=np.float64)
    return scores.shape[1] - 1 - np.argsort(-scores[:, ::-1], axis=1, kind="stable")


def ranks_from_order(order: np.ndarray) -> np.ndarray:
    """Rank (0 = best) of every column, from the output of ``rank_order``."""
    ranks = np.empty(order.shape, dtype=np.int32)
    np.put_along_axis(ranks, order, np.arange(order.shape[1], dtype=np.int32)[None, :], axis=1)
    return ranks


def ideal_dcg(grades: Sequence[float], k: int) -> float:
    """DCG of the best possible ranking of the judged items, gain = grade, discount ``1 / log2(rank + 1)``."""
    best = np.sort(np.asarray(grades, dtype=np.float64))[::-1][:k]
    return float(best @ (1.0 / np.log2(np.arange(2, best.size + 2))))


def ndcg_at_k(order: np.ndarray, gains: np.ndarray, idcg: np.ndarray, k: int) -> np.ndarray:
    """nDCG@k per query as ``trec_eval`` computes it (gain = relevance grade).

    ``gains[q, i]`` is the grade of item ``i`` for query ``q`` (0 if not
    relevant or not judged); ``idcg[q]`` is the ideal DCG@k over *all* judged
    items of the query, including any that the corpus does not hold.
    """
    top = order[:, :k]
    found = np.take_along_axis(gains, top, axis=1)
    dcg = found @ (1.0 / np.log2(np.arange(2, top.shape[1] + 2)))
    return np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0.0)


def recall_at_k(order: np.ndarray, gains: np.ndarray, n_relevant: np.ndarray, k: int) -> np.ndarray:
    """Share of a query's relevant items (grade > 0) that are among the best ``k``."""
    hits = (np.take_along_axis(gains, order[:, :k], axis=1) > 0.0).sum(axis=1).astype(np.float64)
    return np.divide(hits, n_relevant, out=np.zeros_like(hits), where=n_relevant > 0)


def reciprocal_rank(order: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """``1 / rank`` of the best-ranked relevant item, 0 if the corpus holds none."""
    relevant = np.take_along_axis(gains, order, axis=1) > 0.0
    return np.where(relevant.any(axis=1), 1.0 / (relevant.argmax(axis=1) + 1.0), 0.0)


def top_k_overlap(order_a: np.ndarray, order_b: np.ndarray, k: int) -> np.ndarray:
    """Per query: share of the best ``k`` items of ranking ``a`` that are also among the best ``k`` of ``b``."""
    a, b = order_a[:, :k], order_b[:, :k]
    return (a[:, :, None] == b[:, None, :]).any(axis=2).mean(axis=1)


@dataclass
class Task:
    """A retrieval task over stored records (chunks).

    ``item_of_chunk`` maps every stored record to the unit that relevance is
    judged on (the document for BEIR, the chunk itself for the paraphrase
    queries); an item's score is the maximum over its records.
    """

    kind: str
    item_of_chunk: np.ndarray
    n_items: int
    gains: np.ndarray
    idcg: np.ndarray
    n_relevant: np.ndarray
    clusters: np.ndarray
    metrics: tuple[str, ...]
    info: dict = field(default_factory=dict)

    @property
    def n_queries(self) -> int:
        return int(self.gains.shape[0])

    @property
    def n_units(self) -> int:
        return int(np.unique(self.clusters).size)


def metric_values(name: str, order: np.ndarray, task: Task) -> np.ndarray:
    kind, _, depth = name.partition("@")
    if kind == "ndcg":
        if int(depth) != K_NDCG:
            raise ValueError(f"the ideal DCG of a task is stored for k = {K_NDCG}")
        return ndcg_at_k(order, task.gains, task.idcg, K_NDCG)
    if kind == "recall":
        return recall_at_k(order, task.gains, task.n_relevant, int(depth))
    if kind == "mrr":
        return reciprocal_rank(order, task.gains)
    raise ValueError(f"unknown metric: {name}")


def build_beir_task(
    chunk_doc_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: dict[str, dict[str, int]],
    max_docs: int | None = None,
    max_queries: int | None = None,
) -> tuple[Task, np.ndarray, np.ndarray]:
    """Document-level task from chunk document ids, query ids and relevance judgements.

    Returns the task, the indices of the chunks that are kept and the indices
    of the queries that are kept (rows of the two embedding matrices).

    Documents are numbered in the order they first appear. A query is kept if
    at least one document is judged relevant (grade > 0) for it. Judged
    documents that the corpus does not hold stay in the ideal DCG and in the
    recall denominator, as in ``trec_eval``. ``max_docs`` (first documents of
    the file) and ``max_queries`` (first kept queries) make a smaller task for
    smoke tests; the judgements are then restricted to the documents kept, so
    the numbers are not those of the benchmark.
    """
    doc_index: dict[str, int] = {}
    for doc in chunk_doc_ids:
        doc_index.setdefault(doc, len(doc_index))
    n_docs_total = len(doc_index)
    restricted = max_docs is not None and max_docs < n_docs_total
    n_docs = max_docs if restricted else n_docs_total
    chunk_keep = np.array([i for i, doc in enumerate(chunk_doc_ids) if doc_index[doc] < n_docs], dtype=np.int64)
    item_of_chunk = np.array([doc_index[chunk_doc_ids[i]] for i in chunk_keep], dtype=np.int64)

    rows: list[tuple[int, dict[int, int], list[int], int]] = []
    dropped = 0
    for qi, qid in enumerate(query_ids):
        present: dict[int, int] = {}
        grades: list[int] = []
        absent = 0
        for doc, grade in qrels.get(qid, {}).items():
            index = doc_index.get(doc)
            if index is not None and index < n_docs:
                present[index] = int(grade)
                grades.append(int(grade))
            elif not restricted:
                grades.append(int(grade))
                absent += int(grade > 0)
        if not any(g > 0 for g in grades):
            dropped += 1
            continue
        rows.append((qi, present, grades, absent))
    if max_queries is not None:
        rows = rows[:max_queries]
    if not rows:
        raise ValueError("no query has a relevant document in the corpus")
    judged_pairs = sum(len(grades) for _, _, grades, _ in rows)
    absent_pairs = sum(absent for _, _, _, absent in rows)

    gains = np.zeros((len(rows), n_docs))
    idcg = np.zeros(len(rows))
    n_relevant = np.zeros(len(rows), dtype=np.int64)
    for row, (_, present, grades, _) in enumerate(rows):
        for index, grade in present.items():
            gains[row, index] = max(grade, 0)
        idcg[row] = ideal_dcg([max(g, 0) for g in grades], K_NDCG)
        n_relevant[row] = sum(g > 0 for g in grades)
    info = {
        "n_chunks": int(chunk_keep.size), "n_documents": int(n_docs), "n_documents_in_file": int(n_docs_total),
        "n_queries": len(rows), "n_queries_in_file": len(query_ids), "queries_without_relevant_document": int(dropped),
        "restricted_to_first_documents": bool(restricted), "max_queries": max_queries,
        "judged_pairs": int(judged_pairs), "relevant_pairs_absent_from_corpus": int(absent_pairs),
        "median_relevant_per_query": float(np.median(n_relevant)),
        "resampling_unit": "query",
    }
    task = Task("beir", item_of_chunk, int(n_docs), gains, idcg, n_relevant, np.arange(len(rows)), BEIR_METRICS, info)
    return task, chunk_keep, np.array([qi for qi, _, _, _ in rows], dtype=np.int64)


def build_paraphrase_task(paraphrase_counts: Sequence[int]) -> Task:
    """Chunk-level task: query ``j`` of chunk ``i`` has chunk ``i`` as its only relevant item.

    Queries are in the flat order of ``paraphrase_queries``. The resampling
    unit is the source chunk, whose paraphrases travel together.
    """
    counts = np.asarray(paraphrase_counts, dtype=np.int64)
    n_chunks = int(counts.size)
    truth = np.repeat(np.arange(n_chunks), counts)
    gains = np.zeros((truth.size, n_chunks))
    gains[np.arange(truth.size), truth] = 1.0
    info = {
        "n_chunks": n_chunks, "n_documents": n_chunks, "n_queries": int(truth.size),
        "resampling_unit": "source chunk (its paraphrases are resampled together)",
    }
    return Task("paraphrase", np.arange(n_chunks), n_chunks, gains, np.ones(truth.size), np.ones(truth.size, dtype=np.int64),
                truth, PARAPHRASE_METRICS, info)


@dataclass
class Scored:
    scores: np.ndarray  # (queries, records) cosine
    ranks: np.ndarray  # (queries, records) rank of every record, 0 = best
    top_items: np.ndarray  # (queries, TOP_OVERLAP_K) best items
    metrics: dict[str, np.ndarray]


def score_task(task: Task, scores: np.ndarray) -> Scored:
    """All per-query metrics of ``task`` for a matrix of record scores."""
    items_are_records = task.n_items == scores.shape[1] and np.array_equal(task.item_of_chunk, np.arange(task.n_items))
    record_order = rank_order(scores)
    order = record_order if items_are_records else rank_order(group_max(scores, task.item_of_chunk, task.n_items))
    metrics = {name: metric_values(name, order, task) for name in task.metrics}
    return Scored(scores, ranks_from_order(record_order), order[:, :TOP_OVERLAP_K].copy(), metrics)


def record_shift_stats(clean: Scored, stego: Scored, modified: np.ndarray, depth: int = RANK_DEPTH) -> dict:
    """What happens to the modified records themselves.

    Taken over all (query, modified record) pairs in which the record is
    among the best ``depth`` records of the query on the clean corpus: the
    share whose rank among all records changed, the mean and largest absolute
    rank change, the share that is still among the best ``depth``, and the
    mean signed and absolute change of the cosine score.
    """
    chosen = (clean.ranks < depth) & np.asarray(modified, dtype=bool)[None, :]
    pairs = int(chosen.sum())
    if pairs == 0:
        return {"pairs": 0, "rank_changed_frac": None, "rank_shift_mean_abs": None, "rank_shift_max_abs": None,
                "kept_in_top_frac": None, "score_shift_mean": None, "score_shift_mean_abs": None}
    rank_shift = np.abs(stego.ranks[chosen].astype(np.int64) - clean.ranks[chosen].astype(np.int64))
    score_shift = stego.scores[chosen] - clean.scores[chosen]
    return {
        "pairs": pairs,
        "rank_changed_frac": float(np.mean(rank_shift > 0)),
        "rank_shift_mean_abs": float(rank_shift.mean()),
        "rank_shift_max_abs": int(rank_shift.max()),
        "kept_in_top_frac": float(np.mean(stego.ranks[chosen] < depth)),
        "score_shift_mean": float(score_shift.mean()),
        "score_shift_mean_abs": float(np.abs(score_shift).mean()),
    }


# --- statistics --------------------------------------------------------------


def paired_bootstrap(
    values: np.ndarray,
    clusters: np.ndarray | None = None,
    n_boot: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    level: float = CI_LEVEL,
) -> dict:
    """Mean of ``values`` with a percentile-bootstrap interval over resampling units.

    ``values`` holds one number per query (a paired difference, or a metric).
    Without ``clusters`` the query is the unit. With ``clusters`` all queries
    of a cluster are drawn together and a replicate is the mean over the
    queries drawn. The same ``seed`` gives the same resamples for every row
    of a report.
    """
    values = np.asarray(values, dtype=np.float64)
    if clusters is None:
        sums, sizes = values, np.ones(values.size)
    else:
        _, inverse = np.unique(np.asarray(clusters), return_inverse=True)
        sums, sizes = np.bincount(inverse, weights=values), np.bincount(inverse).astype(np.float64)
    units = int(sums.size)
    out = {"mean": float(values.mean()), "ci_low": None, "ci_high": None, "n_units": units, "n_boot": int(n_boot), "level": level}
    if units < 2:
        return out
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    block = max(1, min(n_boot, 4_000_000 // units))
    for start in range(0, n_boot, block):
        draw = rng.integers(0, units, size=(min(block, n_boot - start), units))
        means[start : start + draw.shape[0]] = sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)
    tail = (1.0 - level) / 2.0
    out["ci_low"], out["ci_high"] = (float(q) for q in np.quantile(means, [tail, 1.0 - tail]))
    return out


def sign_flip_p(
    values: np.ndarray, clusters: np.ndarray | None = None, n_perm: int = PERMUTATIONS, seed: int = BOOTSTRAP_SEED
) -> float | None:
    """Two-sided paired sign-flip permutation p-value for a mean difference of zero.

    The resampling unit (query, or cluster of queries) keeps the size of its
    summed difference and gets a random sign. Units with a sum of zero carry
    no information; with none left the result is ``None``. Up to 14
    informative units all sign patterns are enumerated, so the p-value is
    exact; beyond that ``n_perm`` random patterns are drawn. Unlike the
    percentile bootstrap this does not call a handful of changes, all in one
    direction, a difference: with ``k`` informative units the smallest
    possible p-value is ``2 / 2**k``.
    """
    values = np.asarray(values, dtype=np.float64)
    if clusters is None:
        sums = values
    else:
        _, inverse = np.unique(np.asarray(clusters), return_inverse=True)
        sums = np.bincount(inverse, weights=values)
    live = sums[sums != 0.0]
    if live.size == 0:
        return None
    observed = abs(live.sum()) * (1.0 - 1e-12)
    if live.size <= 14:
        patterns = ((np.arange(1 << live.size)[:, None] >> np.arange(live.size)) & 1) * 2.0 - 1.0
        return float(np.mean(np.abs(patterns @ live) >= observed))
    signs = np.random.default_rng(seed).integers(0, 2, size=(n_perm, live.size), dtype=np.int8) * 2 - 1
    return float((1 + np.count_nonzero(np.abs(signs @ live) >= observed)) / (1 + n_perm))


def no_change_bound(n_units: int, level: float = CI_LEVEL) -> float:
    """Upper bound, at ``level``, on the share of units that change when none of ``n_units`` did."""
    return float(-np.expm1(np.log1p(-level) / n_units))


def ber_upper_bound(n_bits: int, level: float = CI_LEVEL) -> float:
    """Upper bound, at ``level``, on the bit error rate when ``n_bits`` bits decoded without an error."""
    return float(-np.expm1(np.log1p(-level) / n_bits))


def equivalence_verdict(
    ci_low: float | None, ci_high: float | None, margin: float, n_changed_units: int, n_units: int, level: float = CI_LEVEL
) -> str:
    """Verdict on a paired mean difference against an absolute margin (see the module docstring).

    With no changed unit the interval is a point and says nothing about
    queries that were not drawn; the metric lies in [0, 1], so the mean
    difference over the query population is bounded by the share of queries
    that change, and the row is equivalent only if the bound on that share is
    below the margin.
    """
    if n_changed_units == 0:
        return "equivalent (no query changed)" if no_change_bound(n_units, level) < margin else "no change observed (too few queries)"
    if ci_low is None or ci_high is None:
        return "inconclusive"
    if -margin < ci_low and ci_high < margin:
        return "equivalent"
    if ci_high < -margin:
        return "loss beyond margin"
    if ci_low > margin:
        return "gain beyond margin"
    return "inconclusive"


def paired_summary(clean: np.ndarray, stego: np.ndarray, clusters: np.ndarray, margin: float, n_boot: int = BOOTSTRAP_REPLICATES) -> dict:
    """Paired comparison of one metric: ``clean`` is (queries,), ``stego`` is (repeats, queries)."""
    stego = np.atleast_2d(np.asarray(stego, dtype=np.float64))
    per_repeat = stego - np.asarray(clean, dtype=np.float64)[None, :]
    diff = per_repeat.mean(axis=0)
    boot = paired_bootstrap(diff, clusters, n_boot=n_boot)
    changed = np.any(per_repeat != 0.0, axis=0)
    _, inverse = np.unique(np.asarray(clusters), return_inverse=True)
    changed_units = int(np.count_nonzero(np.bincount(inverse, weights=changed) > 0))
    low, high = boot["ci_low"], boot["ci_high"]
    p_value = sign_flip_p(diff, clusters)
    return {
        "clean_mean": float(np.mean(clean)), "stego_mean": float(stego.mean()),
        "diff_mean": boot["mean"], "ci_low": low, "ci_high": high,
        "diff_min": float(diff.min()), "diff_max": float(diff.max()),
        "repeat_means": [float(m) for m in per_repeat.mean(axis=1)],
        "n_queries": int(diff.size), "n_units": boot["n_units"],
        "n_changed_queries": int(np.count_nonzero(changed)), "n_changed_units": changed_units,
        "no_change_bound": no_change_bound(boot["n_units"]) if changed_units == 0 else None,
        "margin": margin,
        "sign_flip_p": p_value, "differs_from_zero": bool(p_value is not None and p_value < PERMUTATION_LEVEL),
        "verdict": equivalence_verdict(low, high, margin, changed_units, boot["n_units"]),
    }


# --- the sender ----------------------------------------------------------------


@dataclass(frozen=True)
class Condition:
    """One row: what replaces the selected records."""

    name: str
    family: str
    info: dict
    store: str
    channel: object | None = None  # a channel of steganography.channels
    delta: float | None = None  # relative displacement of a payload-free Gaussian reference


def build_conditions(dim: int, precision: str, encoders: Sequence[str] = ENCODERS, skip: tuple[int, ...] = ()) -> list[Condition]:
    """Every row for a corpus of dimension ``dim`` whose stored values are exact at ``precision``.

    Channel rows carry the names ``scripts/eval_detection.py`` gives them.
    ``skip`` is the set of coordinates the ``skip`` encoders leave untouched.
    """
    out: list[Condition] = []
    for target in BENIGN_CASTS:
        if _PRECISION_WIDTH[target] < _PRECISION_WIDTH[precision]:
            out.append(Condition(f"clean, cast to {target}", "benign", {"cast": target}, target))
    for delta in REFERENCE_DELTAS:
        out.append(Condition(f"gaussian delta={delta:g}", "reference", {"delta_target": delta}, precision, delta=delta))
    half = dim // 2
    for frac_name, frac in ORIGINAL_ARC_PAIR_FRACTIONS:
        pairs = max(1, round(frac * half))
        out.append(Condition(
            f"arc eps=pi b={ORIGINAL_ARC_BITS} pairs={frac_name}", "original_arc",
            {"eps": math.pi, "bits": ORIGINAL_ARC_BITS, "pairs": pairs}, "f32",
            channel=ch.ArcGivensChannel(bits_per_pair=ORIGINAL_ARC_BITS, eps=math.pi, num_pairs=pairs, gray=False),
        ))
    for eps, bits, storage in ARC_POINTS:
        store = precision if storage == "native" else storage
        for label in encoders:
            exclude = tuple(skip) if label == "skip" else ()
            out.append(Condition(
                f"arc eps={eps:g} b={bits} store={store} {label}", "arc_givens",
                {"eps": eps, "bits": bits, "encoder": label, "skipped": len(exclude)}, store,
                channel=ch.ArcGivensChannel(bits_per_pair=bits, eps=eps, exclude=exclude),
            ))
    for delta_rel, levels in QIM_POINTS:
        for label in encoders:
            exclude = tuple(skip) if label == "skip" else ()
            out.append(Condition(
                f"qim delta={delta_rel:g} M={levels} store={precision} {label}", "qim",
                {"delta_rel": delta_rel, "levels": levels, "encoder": label, "skipped": len(exclude)}, precision,
                channel=ch.QIMChannel(delta_rel=delta_rel, levels=levels, precision=precision, exclude=exclude),
            ))
    for k in LOW_BIT_K[precision]:
        channel = ch.LowBitChannel(k=k, precision=precision)
        out.append(Condition(f"low-bit k={k} at {precision}", "low_bit", {"k": k}, precision, channel=channel))
    if precision == "f16":
        out.append(Condition(
            f"low-bit k={LOW_BIT_OFF_GRID_K} at f32 (off the model's grid)", "low_bit",
            {"k": LOW_BIT_OFF_GRID_K, "note": "ignores the model's precision grid"}, "f32",
            channel=ch.LowBitChannel(k=LOW_BIT_OFF_GRID_K, precision="f32"),
        ))
    return out


def gaussian_reference(x: np.ndarray, delta: float, rng: np.random.Generator) -> np.ndarray:
    """``x`` plus isotropic Gaussian noise scaled so that ``||x' - x|| / ||x||`` is exactly ``delta`` for every row."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    noise = rng.normal(size=x.shape)
    noise *= delta * np.linalg.norm(x, axis=1, keepdims=True) / np.linalg.norm(noise, axis=1, keepdims=True)
    return x + noise


def modified_subset(n_records: int, fraction: float, seed: int, repeat: int) -> np.ndarray:
    """Sorted indices of the records that are modified: all of them, or a uniform random sample without replacement."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    count = n_records if fraction >= 1.0 else max(1, round(fraction * n_records))
    if count >= n_records:
        return np.arange(n_records)
    rng = np.random.default_rng([seed, repeat, zlib.crc32(b"subset"), round(fraction * 1e6)])
    return np.sort(rng.choice(n_records, size=count, replace=False))


def condition_rng(seed: int, repeat: int, fraction: float, name: str) -> np.random.Generator:
    """Random stream of one row, independent of which other rows are run."""
    return np.random.default_rng([seed, repeat, round(fraction * 1e6), zlib.crc32(name.encode("utf-8"))])


@dataclass
class Written:
    stego: np.ndarray  # what the store holds for the selected records, as float64
    payload_bits: int  # per record; 0 for payload-free rows
    bits_tested: int
    bit_errors: int


def write_records(cond: Condition, covers: np.ndarray, record_ids: np.ndarray, rng: np.random.Generator, block: int = 1024) -> Written:
    """What the store holds after ``cond`` is applied to ``covers``.

    Channel rows: a distinct uniformly random payload per record, encoded
    with the record's id, rounded to the row's storage precision and decoded
    again from the rounded values (the arc channel is given the cover).
    """
    covers = np.asarray(covers, dtype=np.float64)
    if cond.channel is None:
        moved = covers if cond.delta is None else gaussian_reference(covers, cond.delta, rng)
        return Written(ch.to_precision(moved, cond.store), 0, 0, 0)
    channel = cond.channel
    payload_bits = int(channel.capacity_bits(covers.shape[1]))
    stego = np.empty_like(covers)
    errors = 0
    for start in range(0, covers.shape[0], block):
        part = slice(start, start + block)
        ids = [int(i) for i in record_ids[part]]
        payload = ch.random_payload(rng, len(ids), payload_bits)
        stego[part] = ch.to_precision(ch.encode_batch(channel, covers[part], payload, KEY, record_ids=ids), cond.store)
        decoded = ch.decode_batch(channel, stego[part], KEY, record_ids=ids, covers=None if channel.blind else covers[part])
        errors += int(np.count_nonzero(payload != decoded))
    return Written(stego, payload_bits, payload_bits * covers.shape[0], errors)


# --- the experiment ----------------------------------------------------------


def run_conditions(
    task: Task,
    corpus: np.ndarray,
    queries: np.ndarray,
    precision: str,
    fractions: Sequence[float] = FRACTIONS,
    repeats: int = REPEATS,
    seed: int = SEED,
    encoders: Sequence[str] = ENCODERS,
    n_boot: int = BOOTSTRAP_REPLICATES,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Clean baseline and, per fraction, one result per condition.

    ``corpus`` is what the clean store holds (float64 values exact at
    ``precision``), one row per record of ``task``; ``queries`` has one row
    per query. Returns ``{"baseline", "fractions", "per_query"}``.
    """
    corpus = np.asarray(corpus, dtype=np.float64)
    n_records, dim = corpus.shape
    if n_records != task.item_of_chunk.size or queries.shape[0] != task.n_queries or queries.shape[1] != dim:
        raise ValueError(f"shapes do not fit the task: corpus {corpus.shape}, queries {queries.shape}, "
                         f"task {task.item_of_chunk.size} records x {task.n_queries} queries")
    say = progress or (lambda message: None)
    q_unit = unit_rows(queries)
    clean = score_task(task, q_unit @ unit_rows(corpus).T)
    again = score_task(task, q_unit @ unit_rows(corpus).T)
    item_scores = group_max(clean.scores, task.item_of_chunk, task.n_items)
    best = -np.sort(-item_scores, axis=1)[:, : K_RECALL + 1]
    other_order = rank_order_ties_reversed(item_scores)
    tie_effect = {}
    for name in task.metrics:
        change = metric_values(name, other_order, task) - clean.metrics[name]
        tie_effect[name] = {"mean_diff": float(change.mean()), "n_changed_queries": int(np.count_nonzero(change)),
                            "max_abs_diff": float(np.abs(change).max())}
    baseline = {
        "metrics": {name: paired_bootstrap(clean.metrics[name], task.clusters, n_boot=n_boot) for name in task.metrics},
        "recomputation_identical": bool(all(np.array_equal(clean.metrics[m], again.metrics[m]) for m in task.metrics)
                                        and np.array_equal(clean.ranks, again.ranks)),
        "queries_with_tied_scores_in_top": int(np.count_nonzero(np.any(np.diff(best, axis=1) == 0.0, axis=1))),
        "tie_depth": int(best.shape[1]),
        "tie_order_effect": tie_effect,
    }
    del again
    per_query = {f"{name}|clean": clean.metrics[name] for name in task.metrics}

    by_fraction = []
    for fraction in fractions:
        rows: dict[str, dict] = {}
        n_modified = 0
        for repeat in range(repeats):
            subset = modified_subset(n_records, fraction, seed, repeat)
            n_modified = int(subset.size)
            covers = corpus[subset]
            mask = np.zeros(n_records, dtype=bool)
            mask[subset] = True
            skip = ch.low_variance_coordinates(covers, SKIP_COORDS) if "skip" in encoders else ()
            for cond in build_conditions(dim, precision, encoders, skip):
                t0 = time.perf_counter()
                written = write_records(cond, covers, subset, condition_rng(seed, repeat, fraction, cond.name))
                t1 = time.perf_counter()
                scores = clean.scores.copy()
                scores[:, subset] = q_unit @ unit_rows(written.stego).T
                scored = score_task(task, scores)
                displacement = ch.relative_displacement(covers, written.stego)
                cosine = np.einsum("ij,ij->i", unit_rows(covers), unit_rows(written.stego))
                row = rows.setdefault(cond.name, {
                    "name": cond.name, "family": cond.family, "info": cond.info, "storage": cond.store,
                    "blind": None if cond.channel is None else bool(cond.channel.blind),
                    "payload_bits": written.payload_bits, "bits_tested": 0, "bit_errors": 0,
                    "_metrics": {name: [] for name in task.metrics}, "_overlap": [], "_records": [], "_delta": [], "_delta_max": [],
                    "_cos": [], "_seconds_write": [], "_seconds_score": [],
                })
                row["bits_tested"] += written.bits_tested
                row["bit_errors"] += written.bit_errors
                for name in task.metrics:
                    row["_metrics"][name].append(scored.metrics[name])
                row["_overlap"].append(float(top_k_overlap(clean.top_items, scored.top_items, TOP_OVERLAP_K).mean()))
                row["_records"].append(record_shift_stats(clean, scored, mask))
                row["_delta"].append(float(displacement.mean()))
                row["_delta_max"].append(float(displacement.max()))
                row["_cos"].append(float(cosine.mean()))
                row["_seconds_write"].append(t1 - t0)
                row["_seconds_score"].append(time.perf_counter() - t1)
                say(f"fraction {fraction:g} repeat {repeat + 1}/{repeats}: {cond.name}: write {t1 - t0:.1f}s, "
                    f"score {time.perf_counter() - t1:.1f}s")
        finished = []
        for row in rows.values():
            collected = row.pop("_metrics")
            stacked = {name: np.stack(collected[name]) for name in task.metrics}
            for name in task.metrics:
                per_query[f"{name}|{fraction:g}|{row['name']}"] = stacked[name].mean(axis=0)
            records = row.pop("_records")
            bits, errors = row["bits_tested"], row["bit_errors"]
            row.update({
                "fraction": fraction, "n_modified": n_modified, "n_records": int(n_records), "repeats": repeats,
                "payload_bytes": row["payload_bits"] // 8,
                "ber": errors / bits if bits else None,
                "ber_upper_95": ber_upper_bound(bits) if bits and not errors else None,
                "delta_mean": float(np.mean(row.pop("_delta"))), "delta_max": float(np.max(row.pop("_delta_max"))),
                "cos_mean": float(np.mean(row.pop("_cos"))),
                "top_overlap": float(np.mean(row.pop("_overlap"))),
                "records": _mean_records(records),
                "seconds_write": float(np.sum(row.pop("_seconds_write"))), "seconds_score": float(np.sum(row.pop("_seconds_score"))),
                "metrics": {name: paired_summary(clean.metrics[name], stacked[name], task.clusters, EQUIVALENCE_MARGIN[name], n_boot)
                            for name in task.metrics},
            })
            finished.append(row)
        by_fraction.append({"fraction": fraction, "n_modified": n_modified, "conditions": finished})
    return {"baseline": baseline, "fractions": by_fraction, "per_query": per_query}


def _mean_records(per_repeat: list[dict]) -> dict:
    """Record statistics over repeats: pairs are summed, the largest shift is a maximum, the rest are means."""
    live = [r for r in per_repeat if r["pairs"]]
    if not live:
        return dict(per_repeat[0])
    out = {key: float(np.mean([r[key] for r in live])) for key in live[0] if key not in ("pairs", "rank_shift_max_abs")}
    out["pairs"] = int(sum(r["pairs"] for r in live))
    out["rank_shift_max_abs"] = int(max(r["rank_shift_max_abs"] for r in live))
    return out


# --- inputs ------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def paraphrase_queries(sample_chunks: Path) -> tuple[list[str], list[int], list[str]]:
    """The paraphrase queries of ``sample_chunks.json`` in flat order, how many each chunk has, and each chunk's source document."""
    data = json.loads(Path(sample_chunks).read_text())
    if len(data["paraphrases"]) != len(data["chunks"]):
        raise ValueError("sample_chunks.json: one list of paraphrases per chunk is expected")
    texts = [q for group in data["paraphrases"] for q in group]
    return texts, [len(group) for group in data["paraphrases"]], [str(c.get("source", "")) for c in data["chunks"]]


def texts_digest(texts: Sequence[str]) -> str:
    return hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()


def model_safe(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def ollama_embed(host: str, model: str, text: str, num_thread: int | None = None, timeout: float = 300.0) -> list[float]:
    """One request to Ollama's legacy ``/api/embeddings`` endpoint (the model's raw output)."""
    payload: dict = {"model": model, "prompt": text}
    if num_thread:
        payload["options"] = {"num_thread": num_thread}
    body = json.dumps(payload).encode()
    request = urllib.request.Request(f"{host}/api/embeddings", data=body, headers={"Content-Type": "application/json"})
    last: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())["embedding"]
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"embedding request failed after retries: {last}")


def embed_paraphrases(
    sample_chunks: Path,
    model: str,
    out: Path,
    host: str = "http://127.0.0.1:11434",
    num_thread: int | None = None,
    embed: Callable[[str], Sequence[float]] | None = None,
) -> np.ndarray:
    """Embed the paraphrase queries one request at a time and save them for ``--query-embeddings``.

    Writes ``out`` (float64, one row per query in the order of
    ``paraphrase_queries``, the model's raw output) and ``out`` with suffix
    ``.json`` (model, endpoint and a digest of the query texts, which the
    evaluation checks). Refuses to overwrite an existing file.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; remove it to embed again")
    texts, counts, _ = paraphrase_queries(sample_chunks)
    embed = embed or (lambda text: ollama_embed(host, model, text, num_thread))
    t0 = time.perf_counter()
    rows = []
    for i, text in enumerate(texts):
        rows.append(embed(text))
        if (i + 1) % 50 == 0 or i + 1 == len(texts):
            log.info("  %d/%d queries (%.1f/s)", i + 1, len(texts), (i + 1) / (time.perf_counter() - t0))
    matrix = np.asarray(rows, dtype=np.float64)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, matrix)
    out.with_suffix(".json").write_text(json.dumps({
        "model": model, "endpoint": f"{host}/api/embeddings", "num_thread": num_thread, "requests": "one at a time",
        "sample_chunks": str(sample_chunks), "n_queries": len(texts), "n_chunks": len(counts), "dim": int(matrix.shape[1]),
        "texts_sha256": texts_digest(texts), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seconds": round(time.perf_counter() - t0, 1),
    }, indent=2))
    return matrix


def published_baseline(embeddings: Path, restricted: bool) -> dict | None:
    """The published nDCG@10 entry for the corpus and model named in the embeddings file, if this driver knows one."""
    if restricted:
        return None
    name = Path(embeddings).name.lower()
    for entry in PUBLISHED_NDCG10:
        if entry["corpus"] in name and entry["model"] in name:
            return dict(entry)
    return None


def load_corpus(args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    emb = np.load(args.embeddings).astype(np.float64)
    raw_norms = np.linalg.norm(emb, axis=1)
    info = {"raw_norm_mean": float(raw_norms.mean()), "raw_norm_std": float(raw_norms.std()), "precision_as_read": ch.native_precision(emb)}
    if args.normalize == "l2":
        emb = emb / raw_norms[:, None]
    if args.store_precision:
        emb = ch.to_precision(emb, args.store_precision)
    return emb, info


def check_query_sidecar(path: Path, texts: Sequence[str], embeddings: Path) -> dict | None:
    """Compare the record ``embed_paraphrases`` left next to a query-embedding file with the queries in use."""
    sidecar = Path(path).with_suffix(".json")
    if not sidecar.exists():
        log.warning("no %s: the origin of the query embeddings cannot be checked; they must come from the corpus model", sidecar.name)
        return None
    meta = json.loads(sidecar.read_text())
    if meta.get("texts_sha256") != texts_digest(texts):
        raise SystemExit(f"{sidecar}: the query embeddings were made from other query texts than --sample-chunks holds")
    if model_safe(str(meta.get("model", ""))) not in Path(embeddings).name:
        log.warning("query embeddings are from model %s, which the corpus file name %s does not mention", meta.get("model"),
                    Path(embeddings).name)
    return meta


def run(args: argparse.Namespace) -> int:
    fractions = tuple(float(f) for f in args.fractions.split(","))
    encoders = tuple(e.strip() for e in args.encoders.split(",") if e.strip())
    if any(e not in ENCODERS for e in encoders) or not encoders:
        raise SystemExit(f"--encoders takes a subset of {ENCODERS}")
    corpus, corpus_info = load_corpus(args)
    queries = np.load(args.query_embeddings).astype(np.float64)
    sidecar = None
    if args.sample_chunks:
        if args.max_docs or args.max_queries:
            raise SystemExit("--max-docs / --max-queries apply to the BEIR task only")
        texts, counts, sources = paraphrase_queries(args.sample_chunks)
        task = build_paraphrase_task(counts)
        task.info["n_source_documents"] = len(set(sources))
        sidecar = check_query_sidecar(args.query_embeddings, texts, args.embeddings)
        if corpus.shape[0] != task.n_items or queries.shape[0] != task.n_queries:
            raise SystemExit(f"{corpus.shape[0]} corpus vectors and {queries.shape[0]} query vectors for {task.n_items} chunks "
                             f"and {task.n_queries} paraphrases")
    elif args.chunks and args.queries and args.qrels:
        doc_ids = [str(c["doc_id"]) for c in read_jsonl(args.chunks)]
        query_ids = [str(q["qid"]) for q in read_jsonl(args.queries)]
        if corpus.shape[0] != len(doc_ids) or queries.shape[0] != len(query_ids):
            raise SystemExit(f"{corpus.shape[0]} corpus vectors for {len(doc_ids)} chunks, {queries.shape[0]} query vectors for "
                             f"{len(query_ids)} queries")
        task, chunk_keep, query_keep = build_beir_task(doc_ids, query_ids, json.loads(Path(args.qrels).read_text()),
                                                       args.max_docs, args.max_queries)
        corpus, queries = corpus[chunk_keep], queries[query_keep]
    else:
        raise SystemExit("give --chunks, --queries and --qrels (BEIR task) or --sample-chunks (paraphrase task)")
    if corpus.shape[1] != queries.shape[1]:
        raise SystemExit(f"corpus vectors have dimension {corpus.shape[1]}, query vectors {queries.shape[1]}: not the same model")
    precision = ch.native_precision(corpus)
    n_records, dim = corpus.shape
    copies = int(n_records - len({row.tobytes() for row in np.ascontiguousarray(corpus)}))
    norms = np.linalg.norm(corpus, axis=1)
    log.info("%s: %s task, %d records x %d, %d items, %d queries (%d resampling units), stored precision %s, norm %.4f +- %.2e",
             args.label, task.kind, n_records, dim, task.n_items, task.n_queries, task.n_units, precision, norms.mean(), norms.std())
    mismatches = config_mismatches()
    if mismatches:
        log.warning("analysis/eval_config.py defines other values for: %s", ", ".join(mismatches))

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / args.label / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    result = run_conditions(task, corpus, queries, precision, fractions, args.repeats, args.seed, encoders, args.bootstrap,
                            progress=log.info)
    seconds = time.perf_counter() - t0
    if not result["baseline"]["recomputation_identical"]:
        log.warning("scoring the clean corpus twice did not give identical rankings")

    published = None
    if task.kind == "beir":
        published = published_baseline(args.embeddings, task.info["restricted_to_first_documents"] or bool(args.max_queries))
        if args.published_ndcg10 is not None:
            published = {"values": {"given on the command line": args.published_ndcg10}, "source": args.published_source or "not stated",
                         "conditions": "conditions that were not given to this driver",
                         "here": "the vectors of this run are whatever `--embeddings` holds", "note": ""}
    np.savez_compressed(out_dir / "per_query.npz", **result["per_query"])
    summary = {
        "timestamp": timestamp, "label": args.label, "task": task.kind, "task_info": task.info,
        "embeddings": str(args.embeddings), "query_embeddings": str(args.query_embeddings),
        "chunks": str(args.chunks) if args.chunks else None, "queries": str(args.queries) if args.queries else None,
        "qrels": str(args.qrels) if args.qrels else None, "sample_chunks": str(args.sample_chunks) if args.sample_chunks else None,
        "query_embedding_record": sidecar,
        "normalize": args.normalize, "store_precision_flag": args.store_precision, "stored_precision": precision,
        "n_records": int(n_records), "dim": int(dim), "records_identical_to_an_earlier_record": copies,
        "norm_mean": float(norms.mean()), "norm_std": float(norms.std()), **corpus_info,
        "n_queries": task.n_queries, "n_units": task.n_units, "metrics": list(task.metrics),
        "fractions": list(fractions), "repeats": args.repeats, "seed": args.seed, "encoders": list(encoders),
        "bootstrap_replicates": args.bootstrap, "max_docs": args.max_docs, "max_queries": args.max_queries,
        "scoring": "exact cosine similarity in float64 between unmodified query vectors and stored record vectors",
        "chunk_to_document_rule": "document score = maximum over its chunks",
        "tie_rule": "equal scores keep file order",
        "config": frozen_config(), "eval_config_mismatches": mismatches, "provenance": provenance(),
        "published": published, "baseline": result["baseline"], "results": result["fractions"],
        "seconds": round(seconds, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(out_dir, summary)
    log.info("wrote %s (%.0fs)", out_dir, seconds)
    return 0


# --- report ------------------------------------------------------------------


def _signed(value: float) -> str:
    """Four decimals with a sign; a non-zero value that would print as zero is given in scientific notation."""
    if value == 0.0:
        return "0"
    text = f"{value:+.4f}"
    return f"{value:+.0e}" if text.strip("+-0.") == "" else text


def _diff_cell(m: dict) -> str:
    """Mean paired difference with its interval, or the no-change statement."""
    if m["n_changed_units"] == 0:
        return f"0 (none changed; bound {m['no_change_bound']:.2%})"
    if m["ci_low"] is None:
        return f"{_signed(m['diff_mean'])} [n/a]"
    mark = "\\*" if m["differs_from_zero"] else ""
    return f"{_signed(m['diff_mean'])} [{_signed(m['ci_low'])}, {_signed(m['ci_high'])}]{mark}"


def _ber_cell(row: dict) -> str:
    if not row["bits_tested"]:
        return "—"
    if row["bit_errors"] == 0:
        return f"0 of {row['bits_tested']:.3g} bits (≤{row['ber_upper_95']:.1e})"
    return f"{row['ber']:.1e} ({row['bit_errors']} of {row['bits_tested']:.3g} bits)"


def _records_cell(records: dict) -> str:
    """The four record columns of a row: rank changed, absolute rank change, kept in the top, change of cosine."""
    if not records["pairs"]:
        return "— | — | — | —"
    shift = f"{records['rank_shift_mean_abs']:.2f} (max {records['rank_shift_max_abs']})"
    return f"{records['rank_changed_frac']:.1%} | {shift} | {records['kept_in_top_frac']:.1%} | {records['score_shift_mean']:+.1e}"


def _interval_cell(b: dict) -> str:
    if b["ci_low"] is None:
        return f"{b['mean']:.4f}"
    return f"{b['mean']:.4f} [{b['ci_low']:.4f}, {b['ci_high']:.4f}]"


def write_report(out_dir: Path, summary: dict) -> None:
    info, metrics, config = summary["task_info"], summary["metrics"], summary["config"]
    margin = config["EQUIVALENCE_MARGIN"]
    beir = summary["task"] == "beir"
    unit = "queries" if beir else "source chunks"
    md = [f"# Retrieval utility of a corpus that carries payload: `{summary['label']}`\n"]
    if not beir:
        md.append(f"**Secondary experiment.** Paraphrase queries of the {info['n_chunks']}-chunk sample corpus; the relevant item of "
                  f"a query is the chunk it paraphrases. The corpus has {info.get('n_source_documents', 'few')} source documents, so "
                  "intervals describe these chunks, not new documents, and the primary retrieval result is the BEIR task. The "
                  "queries have to be embedded by the model that "
                  "embedded the corpus; for the committed `text-embedding-3-large` matrix no query embeddings exist and none can be "
                  "made without API calls, so this part is run for local models only.\n")
    md.append(f"- Corpus: `{summary['embeddings']}`: {summary['n_records']} stored records x {summary['dim']}, "
              f"{info['n_documents']} {'documents' if beir else 'chunks as retrieval units'}; normalisation `{summary['normalize']}`"
              f"{', rounded to ' + summary['store_precision_flag'] if summary['store_precision_flag'] else ''}; values exact at "
              f"{summary['stored_precision']}; norm {summary['norm_mean']:.4f} ± {summary['norm_std']:.1e} "
              f"(as read: {summary['raw_norm_mean']:.3f} ± {summary['raw_norm_std']:.1e}, {summary['precision_as_read']}).")
    md.append(f"- Queries: `{summary['query_embeddings']}`: {summary['n_queries']} queries, never modified; resampling unit: "
              f"{info['resampling_unit']} ({summary['n_units']} units).")
    if beir:
        md.append(f"- Judgements: `{summary['qrels']}`: {info['judged_pairs']} judged (query, document) pairs, median "
                  f"{info['median_relevant_per_query']:g} relevant documents per query; {info['queries_without_relevant_document']} of "
                  f"{info['n_queries_in_file']} queries dropped for having no relevant document; "
                  f"{info['relevant_pairs_absent_from_corpus']} relevant pairs name a document the corpus does not hold "
                  "(kept in the ideal DCG and in the recall denominator).")
        if info["restricted_to_first_documents"] or info["max_queries"]:
            md.append(f"- **Reduced task (smoke test)**: the first {info['n_documents']} of {info['n_documents_in_file']} documents"
                      f"{', the first ' + str(info['max_queries']) + ' queries' if info['max_queries'] else ''}, judgements "
                      "restricted to them. The numbers are not those of the benchmark.")
        md.append("- Scoring: exact cosine similarity in float64 between each query vector and each stored chunk vector. "
                  "**A document's score is the maximum over its chunks.** Equal scores keep file order. nDCG@10 uses the relevance "
                  "grade as gain and the ideal ranking of all judged documents (`trec_eval` as used by BEIR); recall@100 is the "
                  "share of a query's relevant documents among the best 100.")
    else:
        record = summary.get("query_embedding_record")
        md.append("- Query embeddings: " + (f"model `{record['model']}`, endpoint `{record['endpoint']}`, {record['requests']}, digest "
                                             "of the query texts verified." if record else "no record of their origin next to the file."))
        md.append("- Scoring: exact cosine similarity in float64; chunks are ranked directly. Equal scores keep file order. With one "
                  "relevant chunk per query, nDCG@10 is `1 / log2(rank + 1)` inside the best 10 and 0 outside; `mrr` is the "
                  "reciprocal rank; recall@k is the share of queries whose chunk is among the best k.")
    md.append(f"- Sender: each modified record gets a distinct uniformly random payload under its record id; the stored value is "
              f"rounded to the row's storage type and decoded again (BER column: bits tested, and the 95% upper bound when no "
              f"error was seen). `skip` encoders leave the {config['SKIP_COORDS']} least-variable coordinates of their own covers "
              f"untouched. {summary['repeats']} independent draw{'s' if summary['repeats'] != 1 else ''} of the sender's randomness "
              "(payload; which records are modified), "
              f"seed {summary['seed']}; a query's difference is its mean over the draws.")
    md.append(f"- Statistics: per query, stego minus clean; mean difference with a {config['CI_LEVEL']:.0%} percentile-bootstrap "
              f"interval over {unit} ({summary['bootstrap_replicates']} replicates, the same resamples for every row). `*` marks a "
              f"mean difference that a paired sign-flip permutation test over {unit} distinguishes from zero at the "
              f"{config['PERMUTATION_LEVEL']:.0%} level (two-sided; exact up to 14 changed {unit}, else {config['PERMUTATIONS']} "
              "permutations; not corrected for the number of rows, so about one mark in twenty is expected where nothing differs).")
    md.append("- Margins, fixed before any run (absolute): " + ", ".join(f"{m} {margin[m]:g}" for m in metrics) +
              f". Primary metric: {config['PRIMARY_METRIC']}. Verdicts: `equivalent` = the whole interval is inside ±margin; "
              "`loss beyond margin` / `gain beyond margin` = the whole interval is outside; `inconclusive` = the interval reaches "
              "across a margin. If no query changed there is nothing to resample: the cell gives the 95% bound "
              f"`1 - 0.05^(1/n)` on the share of {unit} that change (n = {summary['n_units']}: "
              f"{-math.expm1(math.log(0.05) / summary['n_units']):.2%}), and the row counts as equivalent only if that bound is "
              "below the margin.")
    prov = summary["provenance"]
    md.append(f"- Code: commit `{prov['commit']}`{' with uncommitted changes' if prov['dirty'] else ''}; this driver "
              f"{'is not yet tracked; ' if prov['driver_tracked'] is False else ''}sha256 `{prov['driver_sha256'][:16]}`; "
              f"`steganography/channels.py` sha256 `{prov['channels_sha256'][:16]}`. Run time {summary['seconds']:.0f} s.")
    if summary["eval_config_mismatches"]:
        md.append(f"- **Configuration**: `analysis/eval_config.py` defines other values for "
                  f"{', '.join('`' + k + '`' for k in summary['eval_config_mismatches'])}; this run used the driver's constants.")
    elif summary["eval_config_mismatches"] is None:
        md.append("- Configuration: `analysis/eval_config.py` did not exist; operating points are this driver's module constants "
                  "(copied from `scripts/eval_detection.py`).")

    base = summary["baseline"]
    md.append("\n## 1. Clean baseline\n")
    md += [f"| metric | clean corpus, mean [{config['CI_LEVEL']:.0%} interval] | queries | {unit} resampled |", "|---|---:|---:|---:|"]
    for name in metrics:
        md.append(f"| {name} | {_interval_cell(base['metrics'][name])} | {summary['n_queries']} | {base['metrics'][name]['n_units']} |")
    md.append("")
    md.append("- Scoring the clean corpus a second time gave " + ("identical rankings and metric values for every query (exact "
              "search has no noise floor of its own)." if base["recomputation_identical"] else "**different** rankings: "
              "differences below that are not attributable to the channel."))
    md.append(f"- {summary['records_identical_to_an_earlier_record']} of {summary['n_records']} stored vectors are identical to an "
              f"earlier record's (as identical chunk texts give). {base['queries_with_tied_scores_in_top']} of "
              f"{summary['n_queries']} queries "
              f"have two exactly equal scores among their best {base['tie_depth']} {'documents' if beir else 'chunks'} on the clean "
              "corpus; the order of such a pair is decided by file position, and any change of either vector decides it anew. "
              "Putting every tied pair in the other order changes "
              + "; ".join(f"{name} for {e['n_changed_queries']} queries (mean {_signed(e['mean_diff'])}, largest single-query change "
                          f"{e['max_abs_diff']:.3f})" for name, e in base["tie_order_effect"].items())
              + ("." if not any(e["n_changed_queries"] for e in base["tie_order_effect"].values()) else
                 ". Differences of that size are within what the arbitrary order of identical records produces."))
    if beir:
        pub = summary["published"]
        clean_ndcg = base["metrics"]["ndcg@10"]["mean"]
        if pub:
            values = "; ".join(f"{name}: {value:.3f}" for name, value in pub["values"].items())
            gaps = ", ".join(f"{clean_ndcg - value:+.3f}" for value in pub["values"].values())
            md.append(f"- Published nDCG@10 ({pub['source']}): {values}. Measured here: {clean_ndcg:.3f} (measured minus published: "
                      f"{gaps}). The two are **not the same measurement**: the published values use {pub['conditions']}; "
                      f"{pub['here']}, and a document is scored by its best chunk. {pub['note']} The comparison shows whether the "
                      "baseline is in the range of the model as published, nothing more.")
        else:
            md.append(f"- No published nDCG@10 is given for this corpus and model"
                      f"{' (reduced task)' if info['restricted_to_first_documents'] or info['max_queries'] else ''}: the baseline "
                      f"of {clean_ndcg:.3f} is not compared with a benchmark value. Embeddings made by `scripts/embed_corpora.py` "
                      "(512-character chunks, the bare text as prompt) would not be comparable with one either.")

    for index, block in enumerate(summary["results"]):
        fraction = block["fraction"]
        md.append(f"\n## {index + 2}. Stego corpus against clean corpus: {fraction:.0%} of the records modified "
                  f"({block['n_modified']} of {summary['n_records']})\n")
        md.append(f"n = {summary['n_queries']} queries ({summary['n_units']} {unit} resampled); draws per row: {summary['repeats']}. "
                  f"`B/vec` is the payload per modified record at the stated displacement and storage type. `top-{TOP_OVERLAP_K} "
                  f"kept`: mean share of the clean top {TOP_OVERLAP_K} {'documents' if beir else 'chunks'} that is still in the top "
                  f"{TOP_OVERLAP_K}. The last four columns follow the modified records themselves, over all (query, record) pairs "
                  f"in which a modified record is among the best {config['RANK_DEPTH']} records of the query on the clean corpus: "
                  "share whose rank among all records changed, mean (largest) absolute rank change, share still among the best "
                  f"{config['RANK_DEPTH']} records, mean change of their cosine score.\n")
        head = "| condition | B/vec | store | BER | delta | modified | " + " | ".join(f"Δ {m} [interval] | verdict" for m in metrics)
        head += (f" | queries changed ({config['PRIMARY_METRIC']}) | top-{TOP_OVERLAP_K} kept | rank changed | \\|Δrank\\| | "
                 f"records kept in top {config['RANK_DEPTH']} | Δcos |")
        md += [head, "|---|---:|---|---|---:|---:|" + "---|---|" * len(metrics) + "---:|---:|---:|---:|---:|---:|"]
        for family in _FAMILY_ORDER:
            for row in (r for r in block["conditions"] if r["family"] == family):
                cells = " | ".join(f"{_diff_cell(row['metrics'][m])} | {row['metrics'][m]['verdict']}" for m in metrics)
                primary = row["metrics"][config["PRIMARY_METRIC"]]
                md.append(f"| {row['name']} | {row['payload_bytes'] if row['payload_bits'] else '—'} | {row['storage']} | "
                          f"{_ber_cell(row)} | {row['delta_mean']:.2g} | {row['n_modified']} | {cells} | "
                          f"{primary['n_changed_queries']} of {primary['n_queries']} | {row['top_overlap']:.3f} | "
                          f"{_records_cell(row['records'])} |")

    md.append(f"\n## {len(summary['results']) + 2}. Reading\n")
    md += _reading(summary)
    md.append(f"\n## {len(summary['results']) + 3}. Limits\n")
    md.append("- Exact search in float64. An approximate index, or scoring in float32, adds a noise floor of its own that is not "
              "measured here; rank changes below it would not be seen in a deployed store.")
    md.append("- The interval is over queries (and, for the paraphrase task, source chunks) for the sender draws that were made; "
              "the spread over draws is in `summary.json` (`repeat_means`). A bootstrap cannot see a kind of query that is "
              f"rarer than about 3 / n; with n = {summary['n_units']} that is {3 / summary['n_units']:.1%} of {unit}.")
    md.append("- One corpus, one model, one chunking; cosine similarity only. A dot-product or Euclidean store also reacts to a "
              "change of norm, which cosine ignores.")
    md.append("- A verdict of `equivalent` is a statement about these retrieval metrics at this margin and n, not about any other "
              "way of examining the store."
              + (" The metrics are per document, scored by its best chunk: a document can lose a chunk and keep its rank, so "
                 "they say little about a modified record itself; the record columns do." if beir else ""))
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


VERDICTS = ("equivalent", "no change observed (too few queries)", "inconclusive", "loss beyond margin", "gain beyond margin")


def _verdict_kind(row: dict, metric: str) -> str:
    """The verdict of a row on a metric, with both ways of being equivalent counted as one."""
    verdict = row["metrics"][metric]["verdict"]
    return "equivalent" if verdict.startswith("equivalent") else verdict


def _reading(summary: dict) -> list[str]:
    """Statements computed from the rows; nothing here is chosen by hand."""
    primary = summary["config"]["PRIMARY_METRIC"]
    margins = summary["config"]["EQUIVALENCE_MARGIN"]
    out = []
    for block in summary["results"]:
        rows = block["conditions"]
        channels = [r for r in rows if r["payload_bits"]]
        kind = _verdict_kind
        out.append(f"**{block['fraction']:.0%} of the records modified**: verdicts of the {len(channels)} channel rows\n")
        out += ["| metric (margin) | " + " | ".join(VERDICTS) + " |", "|---|" + "---:|" * len(VERDICTS)]
        for metric in summary["metrics"]:
            counts = [sum(kind(r, metric) == v for r in channels) for v in VERDICTS]
            label = f"{metric} ({margins[metric]:g}){', primary' if metric == primary else ''}"
            out.append(f"| {label} | " + " | ".join(map(str, counts)) + " |")
        out.append("")
        equivalent = [r for r in channels if kind(r, primary) == "equivalent"]
        if equivalent:
            largest = max(equivalent, key=lambda r: r["payload_bytes"])
            out.append(f"- The largest payload among the rows that are equivalent on {primary} is {largest['payload_bytes']} B per "
                       f"modified record (`{largest['name']}`, displacement {largest['delta_mean']:.2g}, stored as {largest['storage']}).")
            followed = [r for r in equivalent if r["records"]["pairs"]]
            if followed:
                depth = summary["config"]["RANK_DEPTH"]
                low = min(followed, key=lambda r: r["records"]["kept_in_top_frac"])
                high = max(followed, key=lambda r: r["records"]["kept_in_top_frac"])
                out.append(f"- Among those equivalent rows, the share of modified records from a query's clean top {depth} that are "
                           f"still in its top {depth} ranges from {low['records']['kept_in_top_frac']:.1%} (`{low['name']}`) to "
                           f"{high['records']['kept_in_top_frac']:.1%} (`{high['name']}`).")
        for label in VERDICTS[1:]:
            names = [r["name"] for r in channels if kind(r, primary) == label]
            if names:
                out.append(f"- {primary}, `{label}`: " + "; ".join(f"`{n}`" for n in names) + ".")
        elsewhere = [f"`{r['name']}` ({m})" for r in channels for m in summary["metrics"]
                     if m != primary and kind(r, m) == "loss beyond margin" and kind(r, primary) != "loss beyond margin"]
        if elsewhere:
            out.append("- A loss beyond the margin on another metric only: " + "; ".join(elsewhere) + ".")
        reference = sorted((r for r in rows if r["family"] == "reference"), key=lambda r: r["info"]["delta_target"])
        if reference:
            grid = [r["info"]["delta_target"] for r in reference]
            lost = [r["info"]["delta_target"] for r in reference if kind(r, primary) == "loss beyond margin"]
            same = [r["info"]["delta_target"] for r in reference if kind(r, primary) == "equivalent"]
            first = f"equivalent at the relative displacements {', '.join(f'{d:g}' for d in same)}" if same else \
                "equivalent at no tested displacement"
            second = f"a loss beyond the margin at {', '.join(f'{d:g}' for d in lost)}" if lost else \
                "no loss beyond the margin at any tested displacement"
            out.append(f"- Payload-free Gaussian noise ({primary}): {first}; {second} (grid {', '.join(f'{d:g}' for d in grid)}).")
        failed = [f"`{r['name']}` ({r['bit_errors']} of {r['bits_tested']:.3g} bits)" for r in channels if r["bit_errors"]]
        out.append("- Every channel row decoded without a bit error." if not failed else
                   "- Bit errors after the storage round trip: " + "; ".join(failed) + ".")
        out.append("")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--label", help="Name of the run (output directory under --out-root).")
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "results" / "retrieval", dest="out_root",
                        help="Where <label>/<timestamp>/ is created (default: results/retrieval/).")
    parser.add_argument("--embeddings", type=Path, help="Corpus vectors, one row per chunk (emb_<corpus>_<model>.npy).")
    parser.add_argument("--query-embeddings", type=Path, dest="query_embeddings",
                        help="Query vectors from the same model, one row per query (never modified).")
    parser.add_argument("--chunks", type=Path, help="BEIR task: chunks_<corpus>.jsonl from embed_corpora.py (document id per chunk).")
    parser.add_argument("--queries", type=Path, help="BEIR task: queries_<corpus>.jsonl, in the row order of --query-embeddings.")
    parser.add_argument("--qrels", type=Path, help="BEIR task: qrels_<corpus>.json, {query id: {document id: grade}}.")
    parser.add_argument("--sample-chunks", type=Path, dest="sample_chunks",
                        help="Paraphrase task: sample_chunks.json from build_sample_chunks.py (chunks and their paraphrase queries).")
    parser.add_argument("--normalize", choices=["none", "l2"], default="none",
                        help="How the clean store holds the corpus vectors: as the model returned them (default) or L2-normalised.")
    parser.add_argument("--store-precision", choices=["f16", "f32"], default=None, dest="store_precision",
                        help="Round the clean corpus vectors to this type (use f32 with --normalize l2 for a float32 store).")
    parser.add_argument("--fractions", default=",".join(f"{f:g}" for f in FRACTIONS), help="Shares of the records that are modified.")
    parser.add_argument("--encoders", default=",".join(ENCODERS), help="Encoder variants of the arc and QIM rows (naive, skip).")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="Independent draws of the sender's randomness.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_REPLICATES, help="Bootstrap replicates.")
    parser.add_argument("--max-docs", type=int, default=None, dest="max_docs",
                        help="BEIR task, smoke tests only: keep the first N documents (judgements restricted to them).")
    parser.add_argument("--max-queries", type=int, default=None, dest="max_queries", help="BEIR task, smoke tests only: first N queries.")
    parser.add_argument("--published-ndcg10", type=float, default=None, dest="published_ndcg10",
                        help="Published nDCG@10 of the model on the corpus, to print next to the clean baseline.")
    parser.add_argument("--published-source", default=None, dest="published_source")
    parser.add_argument("--embed-paraphrases", metavar="MODEL", default=None, dest="embed_paraphrases",
                        help="Helper: embed the paraphrase queries of --sample-chunks with this Ollama model, one request at a time, "
                             "write them to --query-embeddings and exit.")
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), help="Ollama, for --embed-paraphrases.")
    parser.add_argument("--num-thread", type=int, default=None, dest="num_thread",
                        help="Ollama num_thread for --embed-paraphrases; use what the corpus was embedded with (default: unset).")
    args = parser.parse_args()

    if args.embed_paraphrases:
        if not (args.sample_chunks and args.query_embeddings):
            parser.error("--embed-paraphrases needs --sample-chunks and --query-embeddings (the file to write)")
        host = args.host if args.host.startswith("http") else f"http://{args.host}"
        matrix = embed_paraphrases(args.sample_chunks, args.embed_paraphrases, args.query_embeddings, host, args.num_thread)
        log.info("wrote %s %s", args.query_embeddings, matrix.shape)
        return 0
    if not (args.label and args.embeddings and args.query_embeddings):
        parser.error("--label, --embeddings and --query-embeddings are required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
