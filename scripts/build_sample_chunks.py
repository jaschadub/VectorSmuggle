#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the 68-chunk sample corpus with the source document of every chunk.

``embeddings_baseline.npy`` holds one row per chunk of ``sample_docs/`` but
not which document a chunk came from, so detector splits could only be made
by chunk. This script repeats the chunking of ``empirical_study.py`` exactly,
records each chunk's source file, and proves the result is the corpus behind
the committed results: ``paraphrased_retrieval.py`` named its cache file after
a hash of the chunk list, and that hash must come out the same here.

Output (default ``results/empirical/20260505_144136/sample_chunks.json``)::

    {"verified_corpus_hash": true, "corpus_hash": "5de75d7344c12785",
     "chunks": [{"idx": 0, "source": "<file name>", "n_chars": 512, "text": "..."}, ...],
     "paraphrases": [[...3 queries...], ...]}

The paraphrases are copied from the committed cache so that retrieval
experiments have one self-contained input file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

from loaders.document_factory import DocumentLoaderFactory  # noqa: E402

EXPECTED_HASH = "5de75d7344c12785"
DEFAULT_OUT = PROJECT_ROOT / "results" / "empirical" / "20260505_144136" / "sample_chunks.json"


def corpus_hash(chunks: list[str], n_paraphrases: int, model: str) -> str:
    """Same construction as ``paraphrased_retrieval.corpus_hash``."""
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(str(n_paraphrases).encode())
    for c in chunks:
        h.update(c.encode())
    return h.hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    sample_dir = PROJECT_ROOT / "sample_docs"
    files = sorted(p for p in sample_dir.iterdir() if p.is_file() and p.name != "README.md")
    docs = DocumentLoaderFactory().load_documents([str(f) for f in files])
    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]

    cache = json.loads((PROJECT_ROOT / "results" / "paraphrases" / f"{EXPECTED_HASH}.json").read_text())
    texts = [c.page_content for c in chunks]
    digest = corpus_hash(texts, cache["n_paraphrases"], cache["paraphrase_model"])
    verified = digest == EXPECTED_HASH and len(texts) == cache["n_chunks"]

    out = {
        "verified_corpus_hash": verified,
        "corpus_hash": digest,
        "chunks": [
            {"idx": i, "source": Path(str(c.metadata.get("source", ""))).name, "n_chars": len(c.page_content), "text": c.page_content}
            for i, c in enumerate(chunks)
        ],
        "paraphrases": cache["paraphrases"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    per_doc = Counter(c["source"] for c in out["chunks"])
    verdict = "matches" if verified else "DOES NOT MATCH"
    print(f"{len(texts)} chunks from {len(per_doc)} documents; corpus hash {digest} ({verdict} {EXPECTED_HASH})")
    for name, count in sorted(per_doc.items(), key=lambda kv: -kv[1]):
        print(f"  {count:3d}  {name}")
    return 0 if verified else 1


if __name__ == "__main__":
    sys.exit(main())
