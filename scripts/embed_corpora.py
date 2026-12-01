#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Embed the evaluation corpora with local Ollama models and cache the result.

The revised evaluation needs three things the earlier scripts did not keep:

  * the *document id* of every chunk, so detector train/test splits can be
    made by document instead of by chunk;
  * the embeddings of the corpus under several models, cached once and reused
    by every experiment;
  * (optionally) the BEIR queries and relevance judgements, so retrieval
    utility can be measured with real queries instead of self-queries.

Chunking is byte-for-byte the procedure of ``multi_corpus_study.py``
(``RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)`` over
``title + "\\n" + text`` for NFCorpus and over ``text`` for the first
``--quora-n`` Quora documents), and embeddings are requested from the same
legacy Ollama endpoint (``POST /api/embeddings``), one chunk per request.
That endpoint returns the model's *raw* output: for ``nomic-embed-text`` the
vectors are not unit-norm (norm about 20). Nothing is normalised here; the
analysis code decides explicitly whether to normalise.

Cache layout (``--cache-dir``, default ``data/corpora/``, git-ignored), which
is the layout ``multi_corpus_study.py`` and ``payload_capacity.py`` read:

    chunks_<corpus>.jsonl                 {"idx", "doc_id", "text"} per line
    emb_<corpus>_<model>.npy              float64, shape (n_chunks, dim)
    queries_<corpus>.jsonl                {"qid", "text"} per line   (--queries)
    qrels_<corpus>.json                   {qid: {doc_id: grade}}      (--queries)
    qemb_<corpus>_<model>.npy             float64, shape (n_queries, dim)

Usage::

    python scripts/embed_corpora.py --corpora nfcorpus,quora \\
        --models nomic-embed-text:latest --queries
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("embed_corpora")

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50


# --- corpora ---------------------------------------------------------------


def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", url)
    req = urllib.request.Request(url, headers={"User-Agent": "VectorSmuggle/research"})
    with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as f:
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            f.write(block)
    return dest


def _read_jsonl_member(zip_path: Path, suffix: str, max_rows: int | None = None) -> list[dict]:
    """Read one ``*.jsonl`` member of a BEIR zip without extracting the archive."""
    out: list[dict] = []
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith("/" + suffix) or n == suffix)
        with zf.open(member) as f, io.TextIOWrapper(f, encoding="utf-8") as tf:
            for raw in tf:
                line = raw.strip()
                if not line:
                    continue
                out.append(json.loads(line))
                if max_rows is not None and len(out) >= max_rows:
                    break
    return out


def _read_qrels(zip_path: Path, split: str) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(f"qrels/{split}.tsv"))
        with zf.open(member) as f, io.TextIOWrapper(f, encoding="utf-8") as tf:
            next(tf)  # header: query-id, corpus-id, score
            for raw in tf:
                parts = raw.rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                qid, did, score = parts
                qrels.setdefault(qid, {})[did] = int(score)
    return qrels


def _chunk(docs: list[tuple[str, str]]) -> list[dict]:
    """Split ``(doc_id, text)`` pairs into chunks, keeping the document id."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks: list[dict] = []
    for doc_id, text in docs:
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append({"idx": len(chunks), "doc_id": doc_id, "text": piece})
    return chunks


def load_beir_chunks(name: str, cache_dir: Path, quora_n: int, nfcorpus_docs: int | None = None) -> tuple[list[dict], Path]:
    zip_path = _download(f"{BEIR_BASE_URL}/{name}.zip", cache_dir / f"{name}.zip")
    if name == "nfcorpus":
        objs = _read_jsonl_member(zip_path, "corpus.jsonl", max_rows=nfcorpus_docs)
        docs = [(o["_id"], (o.get("title", "") + "\n" + o.get("text", "")).strip()) for o in objs]
    elif name == "quora":
        objs = _read_jsonl_member(zip_path, "corpus.jsonl", max_rows=quora_n)
        docs = [(o["_id"], o.get("text", "").strip()) for o in objs]
    else:
        raise ValueError(f"unknown BEIR corpus: {name}")
    docs = [(d, t) for d, t in docs if t]
    log.info("%s: %d documents", name, len(docs))
    return _chunk(docs), zip_path


def load_sample_chunks(path: Path) -> list[dict]:
    """Load the 68-chunk sample corpus from a pre-built JSON file.

    The file is produced by ``scripts/build_sample_chunks.py`` and lists the
    chunks of ``sample_docs/`` in the order used by the committed embedding
    matrix, each with the name of the source document it came from.
    """
    data = json.loads(path.read_text())
    return [{"idx": c["idx"], "doc_id": c["source"], "text": c["text"]} for c in data["chunks"]]


# --- embedding -------------------------------------------------------------


TRUNCATED: list[int] = []  # lengths of texts that had to be shortened to fit a model's context


def _ollama_embed_one(host: str, model: str, text: str, num_thread: int | None = None) -> list[float]:
    """Embed one text through Ollama's legacy endpoint.

    That endpoint does not truncate: a text longer than the model's context
    (256 tokens for all-minilm) is rejected. Such a text is shortened by 20%
    at a time until it fits, and the event is recorded in ``TRUNCATED``.
    """
    last: Exception | None = None
    original_len = len(text)
    for attempt in range(12):
        payload: dict = {"model": model, "prompt": text}
        if num_thread:
            payload["options"] = {"num_thread": num_thread}
        req = urllib.request.Request(
            f"{host}/api/embeddings", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                if len(text) != original_len:
                    TRUNCATED.append(original_len)
                return json.loads(resp.read())["embedding"]
        except urllib.error.HTTPError as e:
            last = e
            detail = e.read().decode("utf-8", "replace")
            if "exceeds the context length" in detail:
                text = text[: max(16, int(len(text) * 0.8))]
                continue
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:  # noqa: BLE001 - retry any transport error
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"embedding request failed after retries: {last}")


def embed_texts(
    host: str, model: str, texts: list[str], cache_path: Path, workers: int, num_thread: int | None = None
) -> np.ndarray:
    """Embed ``texts`` in order, resuming from a partial file if one exists."""
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(texts):
            log.info("cached: %s %s", cache_path.name, arr.shape)
            return arr
        log.warning("cache %s has %d rows, expected %d; re-embedding", cache_path.name, arr.shape[0], len(texts))
    partial_path = cache_path.with_suffix(".partial.npy")
    out: list[list[float]] = []
    if partial_path.exists():
        done = np.load(partial_path)
        if 0 < done.shape[0] <= len(texts):
            out = done.tolist()
            log.info("resuming %s from %d/%d", cache_path.name, len(out), len(texts))
    log.info("embedding %d texts with %s -> %s", len(texts) - len(out), model, cache_path.name)
    t0 = time.perf_counter()
    first = len(out)
    step = 1000
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(first, len(texts), step):
            block = texts[start : start + step]
            out.extend(pool.map(lambda t: _ollama_embed_one(host, model, t, num_thread), block))
            np.save(partial_path, np.asarray(out, dtype=np.float64))
            rate = (len(out) - first) / (time.perf_counter() - t0)
            log.info("  %d/%d (%.1f texts/s)", len(out), len(texts), rate)
    arr = np.asarray(out, dtype=np.float64)
    np.save(cache_path, arr)
    partial_path.unlink(missing_ok=True)
    return arr


def model_safe(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


# --- driver ----------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--corpora", default="nfcorpus,quora", help="Subset of {sample, nfcorpus, quora}.")
    parser.add_argument("--models", default="nomic-embed-text:latest", help="Comma-separated Ollama model names.")
    parser.add_argument("--quora-n", type=int, default=10000, dest="quora_n")
    parser.add_argument(
        "--nfcorpus-docs", type=int, default=None, dest="nfcorpus_docs",
        help="Use only the first N NFCorpus documents; the corpus is then cached as 'nfcorpus_firstN'.",
    )
    parser.add_argument(
        "--num-thread", type=int, default=None, dest="num_thread",
        help="Ollama num_thread option (leave unset to match the original runs).",
    )
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "data" / "corpora", dest="cache_dir")
    parser.add_argument(
        "--sample-chunks", type=Path, default=PROJECT_ROOT / "results" / "empirical" / "20260505_144136" / "sample_chunks.json",
        dest="sample_chunks", help="JSON produced by build_sample_chunks.py (needed for the 'sample' corpus).",
    )
    parser.add_argument("--queries", action="store_true", help="Also embed BEIR test queries and save qrels.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    args = parser.parse_args()

    host = args.host if args.host.startswith("http") else f"http://{args.host}"
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    manifest: list[dict] = []
    for corpus in corpora:
        zip_path: Path | None = None
        if corpus == "sample":
            chunks = load_sample_chunks(args.sample_chunks)
        else:
            chunks, zip_path = load_beir_chunks(corpus, args.cache_dir, args.quora_n, args.nfcorpus_docs)
            if corpus == "nfcorpus" and args.nfcorpus_docs:
                corpus = f"nfcorpus_first{args.nfcorpus_docs}"
        chunk_file = args.cache_dir / f"chunks_{corpus}.jsonl"
        with chunk_file.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        n_docs = len({c["doc_id"] for c in chunks})
        log.info("%s: %d chunks from %d documents -> %s", corpus, len(chunks), n_docs, chunk_file.name)

        queries: list[dict] = []
        if args.queries and zip_path is not None:
            qrels = _read_qrels(zip_path, "test")
            all_queries = _read_jsonl_member(zip_path, "queries.jsonl")
            queries = [{"qid": q["_id"], "text": q["text"]} for q in all_queries if q["_id"] in qrels]
            with (args.cache_dir / f"queries_{corpus}.jsonl").open("w", encoding="utf-8") as f:
                for q in queries:
                    f.write(json.dumps(q, ensure_ascii=False) + "\n")
            (args.cache_dir / f"qrels_{corpus}.json").write_text(json.dumps(qrels))
            log.info("%s: %d test queries with relevance judgements", corpus, len(queries))

        for model in models:
            safe = model_safe(model)
            t0 = time.perf_counter()
            emb = embed_texts(
                host, model, [c["text"] for c in chunks], args.cache_dir / f"emb_{corpus}_{safe}.npy",
                args.workers, args.num_thread,
            )
            norms = np.linalg.norm(emb, axis=1)
            if TRUNCATED:
                log.warning("%s / %s: %d texts shortened to fit the model context", corpus, model, len(TRUNCATED))
            entry = {
                "corpus": corpus, "model": model, "n_chunks": int(emb.shape[0]), "n_docs": n_docs,
                "dim": int(emb.shape[1]), "norm_mean": float(norms.mean()), "norm_std": float(norms.std()),
                "seconds": round(time.perf_counter() - t0, 1), "n_texts_shortened_this_run": len(TRUNCATED),
            }
            TRUNCATED.clear()
            if queries:
                qemb = embed_texts(
                    host, model, [q["text"] for q in queries], args.cache_dir / f"qemb_{corpus}_{safe}.npy",
                    args.workers, args.num_thread,
                )
                entry["n_queries"] = int(qemb.shape[0])
            manifest.append(entry)
            log.info("%s", entry)

    manifest_path = args.cache_dir / "embed_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    keep = [e for e in previous if (e["corpus"], e["model"]) not in {(m["corpus"], m["model"]) for m in manifest}]
    manifest_path.write_text(json.dumps(keep + manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
