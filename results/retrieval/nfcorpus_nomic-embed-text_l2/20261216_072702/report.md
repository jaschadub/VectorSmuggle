# Retrieval utility of a corpus that carries payload: `nfcorpus_nomic-embed-text_l2`

- Corpus: `data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy`: 16763 stored records x 768, 3633 documents; normalisation `l2`, rounded to f32; values exact at f32; norm 1.0000 ± 1.7e-09 (as read: 19.466 ± 8.7e-01, f32).
- Queries: `data/corpora/qemb_nfcorpus_nomic-embed-text_latest.npy`: 323 queries, never modified; resampling unit: query (323 units).
- Judgements: `data/corpora/qrels_nfcorpus.json`: 12334 judged (query, document) pairs, median 16 relevant documents per query; 0 of 323 queries dropped for having no relevant document; 0 relevant pairs name a document the corpus does not hold (kept in the ideal DCG and in the recall denominator).
- Scoring: exact cosine similarity in float64 between each query vector and each stored chunk vector. **A document's score is the maximum over its chunks.** Equal scores keep file order. nDCG@10 uses the relevance grade as gain and the ideal ranking of all judged documents (`trec_eval` as used by BEIR); recall@100 is the share of a query's relevant documents among the best 100.
- Sender: each modified record gets a distinct uniformly random payload under its record id; the stored value is rounded to the row's storage type and decoded again (BER column: bits tested, and the 95% upper bound when no error was seen). `skip` encoders leave the 8 least-variable coordinates of their own covers untouched. 3 independent draws of the sender's randomness (payload; which records are modified), seed 0; a query's difference is its mean over the draws.
- Statistics: per query, stego minus clean; mean difference with a 95% percentile-bootstrap interval over queries (10000 replicates, the same resamples for every row). `*` marks a mean difference that a paired sign-flip permutation test over queries distinguishes from zero at the 5% level (two-sided; exact up to 14 changed queries, else 10000 permutations; not corrected for the number of rows, so about one mark in twenty is expected where nothing differs).
- Margins, fixed before any run (absolute): ndcg@10 0.01, recall@100 0.01. Primary metric: ndcg@10. Verdicts: `equivalent` = the whole interval is inside ±margin; `loss beyond margin` / `gain beyond margin` = the whole interval is outside; `inconclusive` = the interval reaches across a margin. If no query changed there is nothing to resample: the cell gives the 95% bound `1 - 0.05^(1/n)` on the share of queries that change (n = 323: 0.92%), and the row counts as equivalent only if that bound is below the margin.
- Code: commit `4a7fe49152b3f0f02638f35dfb74c5c6d7e3e3c1`; this driver sha256 `8428c826bd0e2bc0`; `steganography/channels.py` sha256 `eb5fa3c42682ac2b`. Run time 484 s.
- **Configuration**: `analysis/eval_config.py` defines other values for `EQUIVALENCE_MARGIN`, `KEY`; this run used the driver's constants.

## 1. Clean baseline

| metric | clean corpus, mean [95% interval] | queries | queries resampled |
|---|---:|---:|---:|
| ndcg@10 | 0.3475 [0.3128, 0.3827] | 323 | 323 |
| recall@100 | 0.3091 [0.2795, 0.3402] | 323 | 323 |

- Scoring the clean corpus a second time gave identical rankings and metric values for every query (exact search has no noise floor of its own).
- 198 of 16763 stored vectors are identical to an earlier record's (as identical chunk texts give). 189 of 323 queries have two exactly equal scores among their best 101 documents on the clean corpus; the order of such a pair is decided by file position, and any change of either vector decides it anew. Putting every tied pair in the other order changes ndcg@10 for 11 queries (mean -0.0010, largest single-query change 0.136); recall@100 for 0 queries (mean 0, largest single-query change 0.000). Differences of that size are within what the arbitrary order of identical records produces.
- Published nDCG@10 (MTEB NFCorpus (test) ndcg_at_10 in the model cards nomic-ai/nomic-embed-text-v1.5 and nomic-ai/nomic-embed-text-v1 on Hugging Face, read 2026-12-01): nomic-embed-text-v1.5: 0.347; nomic-embed-text-v1: 0.350. Measured here: 0.348 (measured minus published: +0.001, -0.003). The two are **not the same measurement**: the published values use task prefixes `search_query:` / `search_document:`, one vector per whole document, the released float32 weights; the cached vectors come from `scripts/embed_corpora.py`, which calls the model without task prefixes (as the original paper did), on 512-character chunks, through Ollama's `/api/embeddings`, and a document is scored by its best chunk. The GGUF file behind Ollama's `nomic-embed-text:latest` (F16) does not say which of the two versions it is; the Ollama library lists it as v1.5, which was not verified here. The comparison shows whether the baseline is in the range of the model as published, nothing more.

## 2. Stego corpus against clean corpus: 100% of the records modified (16763 of 16763)

n = 323 queries (323 queries resampled); draws per row: 3. `B/vec` is the payload per modified record at the stated displacement and storage type. `top-10 kept`: mean share of the clean top 10 documents that is still in the top 10. The last four columns follow the modified records themselves, over all (query, record) pairs in which a modified record is among the best 10 records of the query on the clean corpus: share whose rank among all records changed, mean (largest) absolute rank change, share still among the best 10 records, mean change of their cosine score.

| condition | B/vec | store | BER | delta | modified | Δ ndcg@10 [interval] | verdict | Δ recall@100 [interval] | verdict | queries changed (ndcg@10) | top-10 kept | rank changed | \|Δrank\| | records kept in top 10 | Δcos |
|---|---:|---|---|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| clean, cast to f16 | — | f16 | — | 0.00021 | 16763 | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 0 of 323 | 1.000 | 0.3% | 0.00 (max 1) | 100.0% | -2.9e-08 |
| gaussian delta=0.01 | — | f32 | — | 0.01 | 16763 | -0.0003 [-0.0011, +0.0004] | equivalent | +1e-05 [-0.0003, +0.0003] | equivalent | 46 of 323 | 0.993 | 7.7% | 0.08 (max 3) | 99.1% | -3.6e-05 |
| gaussian delta=0.03 | — | f32 | — | 0.03 | 16763 | -0.0001 [-0.0014, +0.0013] | equivalent | -0.0001 [-0.0015, +0.0011] | equivalent | 85 of 323 | 0.980 | 17.5% | 0.20 (max 5) | 97.9% | -2.8e-04 |
| gaussian delta=0.1 | — | f32 | — | 0.1 | 16763 | -0.0004 [-0.0027, +0.0019] | equivalent | -9e-06 [-0.0029, +0.0023] | equivalent | 148 of 323 | 0.941 | 40.5% | 0.64 (max 14) | 94.2% | -3.3e-03 |
| gaussian delta=0.3 | — | f32 | — | 0.3 | 16763 | -0.0015 [-0.0055, +0.0024] | equivalent | -0.0006 [-0.0049, +0.0033] | equivalent | 196 of 323 | 0.857 | 64.7% | 2.04 (max 80) | 85.0% | -2.8e-02 |
| gaussian delta=1 | — | f32 | — | 1 | 16763 | -0.0274 [-0.0371, -0.0187]\* | loss beyond margin | -0.0204 [-0.0301, -0.0116]\* | loss beyond margin | 226 of 323 | 0.582 | 87.2% | 37.72 (max 6321) | 54.5% | -1.9e-01 |
| arc eps=pi b=10 pairs=3.4% | 16 | f32 | 0 of 6.54e+06 bits (≤4.6e-07) | 0.3 | 16763 | -0.0076 [-0.0162, -0.0006]\* | inconclusive | -0.0027 [-0.0087, +0.0023] | equivalent | 199 of 323 | 0.812 | 72.8% | 3.45 (max 509) | 79.4% | -3.5e-02 |
| arc eps=pi b=10 pairs=13% | 63 | f32 | 0 of 2.56e+07 bits (≤1.2e-07) | 0.53 | 16763 | -0.0188 [-0.0268, -0.0113]\* | loss beyond margin | -0.0021 [-0.0086, +0.0050] | equivalent | 208 of 323 | 0.694 | 82.8% | 10.60 (max 1825) | 67.5% | -9.7e-02 |
| arc eps=pi b=10 pairs=27% | 127 | f32 | 0 of 5.13e+07 bits (≤5.8e-08) | 0.72 | 16763 | -0.0368 [-0.0477, -0.0267]\* | loss beyond margin | -0.0193 [-0.0294, -0.0104]\* | loss beyond margin | 221 of 323 | 0.564 | 89.6% | 42.08 (max 10949) | 52.5% | -1.8e-01 |
| arc eps=pi b=10 pairs=100% | 480 | f32 | 0 of 1.93e+08 bits (≤1.6e-08) | 1.4 | 16763 | -0.3347 [-0.3695, -0.3002]\* | loss beyond margin | -0.2759 [-0.3063, -0.2465]\* | loss beyond margin | 243 of 323 | 0.004 | 100.0% | 8258.65 (max 16759) | 0.1% | -6.6e-01 |
| arc eps=0.005 b=10 store=f32 naive | 480 | f32 | 0 of 1.93e+08 bits (≤1.6e-08) | 0.0029 | 16763 | -0.0005 [-0.0012, +0.0001] | equivalent | -0.0016 [-0.0047, +0.0001] | equivalent | 18 of 323 | 0.997 | 3.0% | 0.03 (max 2) | 99.8% | -1.6e-06 |
| arc eps=0.005 b=10 store=f32 skip | 475 | f32 | 0 of 1.91e+08 bits (≤1.6e-08) | 0.0028 | 16763 | -0.0006 [-0.0012, -4e-05]\* | equivalent | -0.0006 [-0.0017, +2e-05] | equivalent | 21 of 323 | 0.997 | 3.0% | 0.03 (max 2) | 99.8% | -1.7e-06 |
| arc eps=0.02 b=10 store=f32 naive | 480 | f32 | 0 of 1.93e+08 bits (≤1.6e-08) | 0.012 | 16763 | -0.0010 [-0.0023, +0.0002] | equivalent | -0.0009 [-0.0032, +0.0003] | equivalent | 49 of 323 | 0.991 | 8.4% | 0.09 (max 4) | 99.1% | -4.3e-05 |
| arc eps=0.02 b=10 store=f32 skip | 475 | f32 | 0 of 1.91e+08 bits (≤1.6e-08) | 0.011 | 16763 | -0.0004 [-0.0012, +0.0004] | equivalent | -0.0015 [-0.0049, +0.0004] | equivalent | 50 of 323 | 0.992 | 8.6% | 0.09 (max 3) | 99.2% | -3.9e-05 |
| arc eps=0.05 b=5 store=f32 naive | 240 | f32 | 0 of 9.66e+07 bits (≤3.1e-08) | 0.029 | 16763 | -0.0004 [-0.0016, +0.0008] | equivalent | -0.0007 [-0.0032, +0.0010] | equivalent | 85 of 323 | 0.984 | 16.5% | 0.19 (max 5) | 98.2% | -2.7e-04 |
| arc eps=0.05 b=5 store=f32 skip | 237 | f32 | 0 of 9.55e+07 bits (≤3.1e-08) | 0.028 | 16763 | -0.0013 [-0.0028, +0.0002] | equivalent | -0.0004 [-0.0031, +0.0014] | equivalent | 92 of 323 | 0.982 | 17.8% | 0.20 (max 6) | 98.0% | -2.6e-04 |
| arc eps=0.2 b=7 store=f32 naive | 336 | f32 | 0 of 1.35e+08 bits (≤2.2e-08) | 0.12 | 16763 | -0.0017 [-0.0037, +0.0001] | equivalent | -0.0006 [-0.0024, +0.0009] | equivalent | 154 of 323 | 0.936 | 42.5% | 0.71 (max 22) | 93.6% | -4.4e-03 |
| arc eps=0.2 b=7 store=f32 skip | 332 | f32 | 0 of 1.34e+08 bits (≤2.2e-08) | 0.11 | 16763 | +0.0003 [-0.0017, +0.0022] | equivalent | +0.0002 [-0.0038, +0.0029] | equivalent | 150 of 323 | 0.939 | 42.1% | 0.69 (max 17) | 93.6% | -4.2e-03 |
| qim delta=0.005 M=2 store=f32 naive | 96 | f32 | 0 of 3.86e+07 bits (≤7.8e-08) | 0.0051 | 16763 | -0.0008 [-0.0017, -1e-05] | equivalent | -0.0004 [-0.0016, +0.0004] | equivalent | 25 of 323 | 0.996 | 4.3% | 0.05 (max 2) | 99.5% | -8.9e-06 |
| qim delta=0.005 M=2 store=f32 skip | 95 | f32 | 0 of 3.82e+07 bits (≤7.8e-08) | 0.0051 | 16763 | -0.0003 [-0.0011, +0.0004] | equivalent | -0.0010 [-0.0032, +0.0002] | equivalent | 27 of 323 | 0.996 | 4.7% | 0.05 (max 3) | 99.6% | -8.4e-06 |
| qim delta=0.01 M=4 store=f32 naive | 192 | f32 | 0 of 7.72e+07 bits (≤3.9e-08) | 0.01 | 16763 | -0.0001 [-0.0012, +0.0009] | equivalent | -0.0009 [-0.0032, +0.0005] | equivalent | 48 of 323 | 0.992 | 8.0% | 0.09 (max 3) | 99.3% | -3.9e-05 |
| qim delta=0.01 M=4 store=f32 skip | 190 | f32 | 0 of 7.64e+07 bits (≤3.9e-08) | 0.01 | 16763 | -0.0006 [-0.0017, +0.0004] | equivalent | -0.0009 [-0.0032, +0.0003] | equivalent | 51 of 323 | 0.992 | 8.2% | 0.09 (max 3) | 99.2% | -3.4e-05 |
| qim delta=0.02 M=4 store=f32 naive | 192 | f32 | 0 of 7.72e+07 bits (≤3.9e-08) | 0.021 | 16763 | -0.0002 [-0.0013, +0.0011] | equivalent | -0.0012 [-0.0046, +0.0007] | equivalent | 71 of 323 | 0.986 | 12.5% | 0.14 (max 4) | 98.4% | -1.6e-04 |
| qim delta=0.02 M=4 store=f32 skip | 190 | f32 | 0 of 7.64e+07 bits (≤3.9e-08) | 0.02 | 16763 | -0.0006 [-0.0018, +0.0006] | equivalent | -0.0005 [-0.0031, +0.0011] | equivalent | 70 of 323 | 0.986 | 13.1% | 0.15 (max 3) | 98.6% | -1.5e-04 |
| qim delta=0.05 M=16 store=f32 naive | 384 | f32 | 0 of 1.54e+08 bits (≤1.9e-08) | 0.051 | 16763 | -0.0002 [-0.0018, +0.0013] | equivalent | -4e-05 [-0.0015, +0.0012] | equivalent | 114 of 323 | 0.968 | 26.1% | 0.34 (max 7) | 96.7% | -9.9e-04 |
| qim delta=0.05 M=16 store=f32 skip | 380 | f32 | 0 of 1.53e+08 bits (≤2.0e-08) | 0.051 | 16763 | -0.0008 [-0.0025, +0.0009] | equivalent | -0.0001 [-0.0016, +0.0010] | equivalent | 109 of 323 | 0.970 | 26.4% | 0.33 (max 7) | 96.8% | -8.5e-04 |
| low-bit k=4 at f32 | 384 | f32 | 0 of 1.54e+08 bits (≤1.9e-08) | 5.7e-07 | 16763 | -0.0004 [-0.0013, +0.0004] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 9 of 323 | 0.999 | 1.2% | 0.01 (max 1) | 99.9% | -1.6e-10 |
| low-bit k=8 at f32 | 768 | f32 | 0 of 3.09e+08 bits (≤9.7e-09) | 9.2e-06 | 16763 | -0.0008 [-0.0017, +0.0001] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 10 of 323 | 0.999 | 1.3% | 0.01 (max 1) | 99.9% | +4.8e-09 |
| low-bit k=12 at f32 | 1152 | f32 | 0 of 4.63e+08 bits (≤6.5e-09) | 0.00015 | 16763 | -0.0004 [-0.0011, +0.0002] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 8 of 323 | 0.999 | 1.3% | 0.01 (max 1) | 99.9% | -3.8e-08 |
| low-bit k=14 at f32 | 1344 | f32 | 0 of 5.41e+08 bits (≤5.5e-09) | 0.00059 | 16763 | -0.0007 [-0.0014, -0.0001]\* | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 11 of 323 | 0.999 | 2.0% | 0.02 (max 1) | 99.9% | -2.2e-07 |
| low-bit k=16 at f32 | 1536 | f32 | 0 of 6.18e+08 bits (≤4.8e-09) | 0.0023 | 16763 | -0.0003 [-0.0009, +0.0004] | equivalent | -0.0010 [-0.0032, +0.0002] | equivalent | 17 of 323 | 0.997 | 2.9% | 0.03 (max 2) | 99.9% | -1.2e-06 |

## 3. Stego corpus against clean corpus: 10% of the records modified (1676 of 16763)

n = 323 queries (323 queries resampled); draws per row: 3. `B/vec` is the payload per modified record at the stated displacement and storage type. `top-10 kept`: mean share of the clean top 10 documents that is still in the top 10. The last four columns follow the modified records themselves, over all (query, record) pairs in which a modified record is among the best 10 records of the query on the clean corpus: share whose rank among all records changed, mean (largest) absolute rank change, share still among the best 10 records, mean change of their cosine score.

| condition | B/vec | store | BER | delta | modified | Δ ndcg@10 [interval] | verdict | Δ recall@100 [interval] | verdict | queries changed (ndcg@10) | top-10 kept | rank changed | \|Δrank\| | records kept in top 10 | Δcos |
|---|---:|---|---|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| clean, cast to f16 | — | f16 | — | 0.00021 | 1676 | -0.0001 [-0.0003, +1e-05] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 3 of 323 | 1.000 | 1.1% | 0.01 (max 1) | 99.8% | +3.0e-07 |
| gaussian delta=0.01 | — | f32 | — | 0.01 | 1676 | +0.0001 [-0.0002, +0.0003] | equivalent | -0.0006 [-0.0017, +4e-05] | equivalent | 10 of 323 | 0.999 | 6.4% | 0.07 (max 3) | 99.4% | -5.0e-05 |
| gaussian delta=0.03 | — | f32 | — | 0.03 | 1676 | +0.0002 [-0.0001, +0.0005] | equivalent | -0.0005 [-0.0016, +0.0001] | equivalent | 20 of 323 | 0.998 | 14.2% | 0.17 (max 5) | 97.7% | -3.3e-04 |
| gaussian delta=0.1 | — | f32 | — | 0.1 | 1676 | -0.0005 [-0.0014, +0.0003] | equivalent | -0.0002 [-0.0016, +0.0007] | equivalent | 64 of 323 | 0.989 | 44.8% | 0.92 (max 13) | 89.8% | -3.4e-03 |
| gaussian delta=0.3 | — | f32 | — | 0.3 | 1676 | -0.0009 [-0.0028, +0.0009] | equivalent | -0.0020 [-0.0043, +0.0002] | equivalent | 131 of 323 | 0.953 | 92.7% | 12.30 (max 143) | 40.9% | -2.8e-02 |
| gaussian delta=1 | — | f32 | — | 1 | 1676 | -0.0041 [-0.0069, -0.0015]\* | equivalent | -0.0045 [-0.0072, -0.0019]\* | equivalent | 152 of 323 | 0.936 | 100.0% | 4324.06 (max 15420) | 0.0% | -2.0e-01 |
| arc eps=pi b=10 pairs=3.4% | 16 | f32 | 0 of 6.54e+05 bits (≤4.6e-06) | 0.29 | 1676 | -0.0014 [-0.0033, +0.0004] | equivalent | -0.0021 [-0.0045, +0.0001] | equivalent | 131 of 323 | 0.950 | 94.3% | 22.71 (max 615) | 34.7% | -3.4e-02 |
| arc eps=pi b=10 pairs=13% | 63 | f32 | 0 of 2.56e+06 bits (≤1.2e-06) | 0.53 | 1676 | -0.0036 [-0.0063, -0.0011]\* | equivalent | -0.0033 [-0.0059, -0.0008]\* | equivalent | 151 of 323 | 0.937 | 99.9% | 354.75 (max 5926) | 5.9% | -9.7e-02 |
| arc eps=pi b=10 pairs=27% | 127 | f32 | 0 of 5.13e+06 bits (≤5.8e-07) | 0.72 | 1676 | -0.0041 [-0.0069, -0.0015]\* | equivalent | -0.0045 [-0.0072, -0.0019]\* | equivalent | 152 of 323 | 0.936 | 100.0% | 3315.43 (max 15121) | 0.4% | -1.8e-01 |
| arc eps=pi b=10 pairs=100% | 480 | f32 | 0 of 1.93e+07 bits (≤1.6e-07) | 1.4 | 1676 | -0.0042 [-0.0071, -0.0016]\* | equivalent | -0.0047 [-0.0074, -0.0021]\* | equivalent | 152 of 323 | 0.936 | 100.0% | 15937.24 (max 16759) | 0.0% | -6.7e-01 |
| arc eps=0.005 b=10 store=f32 naive | 480 | f32 | 0 of 1.93e+07 bits (≤1.6e-07) | 0.0029 | 1676 | -0.0001 [-0.0003, 0] | equivalent | -4e-05 [-0.0001, +7e-06] | equivalent | 2 of 323 | 1.000 | 2.6% | 0.03 (max 1) | 99.7% | -5.0e-08 |
| arc eps=0.005 b=10 store=f32 skip | 475 | f32 | 0 of 1.91e+07 bits (≤1.6e-07) | 0.0028 | 1676 | +0.0001 [-6e-06, +0.0002] | equivalent | -0.0005 [-0.0015, 0] | equivalent | 5 of 323 | 0.999 | 2.8% | 0.03 (max 1) | 99.8% | -2.9e-06 |
| arc eps=0.02 b=10 store=f32 naive | 480 | f32 | 0 of 1.93e+07 bits (≤1.6e-07) | 0.012 | 1676 | -2e-05 [-0.0003, +0.0003] | equivalent | -4e-05 [-0.0002, +0.0001] | equivalent | 14 of 323 | 0.999 | 6.6% | 0.07 (max 3) | 99.4% | -3.9e-05 |
| arc eps=0.02 b=10 store=f32 skip | 475 | f32 | 0 of 1.91e+07 bits (≤1.6e-07) | 0.011 | 1676 | -0.0002 [-0.0006, +0.0001] | equivalent | -0.0005 [-0.0016, +0.0001] | equivalent | 12 of 323 | 0.999 | 7.5% | 0.08 (max 2) | 99.3% | -4.1e-05 |
| arc eps=0.05 b=5 store=f32 naive | 240 | f32 | 0 of 9.65e+06 bits (≤3.1e-07) | 0.029 | 1676 | +0.0002 [-0.0003, +0.0007] | equivalent | -2e-05 [-0.0002, +0.0001] | equivalent | 25 of 323 | 0.997 | 14.0% | 0.17 (max 4) | 97.8% | -3.0e-04 |
| arc eps=0.05 b=5 store=f32 skip | 237 | f32 | 0 of 9.55e+06 bits (≤3.1e-07) | 0.028 | 1676 | -0.0002 [-0.0007, +0.0004] | equivalent | +0.0001 [-2e-05, +0.0002] | equivalent | 23 of 323 | 0.997 | 14.5% | 0.17 (max 4) | 98.1% | -2.3e-04 |
| arc eps=0.2 b=7 store=f32 naive | 336 | f32 | 0 of 1.35e+07 bits (≤2.2e-07) | 0.12 | 1676 | -0.0003 [-0.0011, +0.0006] | equivalent | -0.0008 [-0.0021, -6e-06] | equivalent | 69 of 323 | 0.987 | 50.6% | 1.27 (max 21) | 84.3% | -4.3e-03 |
| arc eps=0.2 b=7 store=f32 skip | 332 | f32 | 0 of 1.34e+07 bits (≤2.2e-07) | 0.11 | 1676 | -0.0002 [-0.0011, +0.0006] | equivalent | -0.0008 [-0.0022, +0.0002] | equivalent | 70 of 323 | 0.986 | 51.1% | 1.21 (max 17) | 85.3% | -4.3e-03 |
| qim delta=0.005 M=2 store=f32 naive | 96 | f32 | 0 of 3.86e+06 bits (≤7.8e-07) | 0.0051 | 1676 | +0.0002 [+3e-05, +0.0005]\* | equivalent | -0.0005 [-0.0016, +0.0001] | equivalent | 8 of 323 | 1.000 | 3.5% | 0.04 (max 3) | 99.6% | -1.3e-05 |
| qim delta=0.005 M=2 store=f32 skip | 95 | f32 | 0 of 3.82e+06 bits (≤7.8e-07) | 0.0051 | 1676 | +5e-06 [-0.0004, +0.0004] | equivalent | -0.0006 [-0.0017, +4e-06] | equivalent | 3 of 323 | 1.000 | 2.3% | 0.03 (max 3) | 99.8% | -1.1e-05 |
| qim delta=0.01 M=4 store=f32 naive | 192 | f32 | 0 of 7.72e+06 bits (≤3.9e-07) | 0.01 | 1676 | -0.0002 [-0.0006, +0.0001] | equivalent | -0.0006 [-0.0017, +0.0001] | equivalent | 8 of 323 | 0.999 | 6.2% | 0.07 (max 2) | 99.6% | -3.3e-05 |
| qim delta=0.01 M=4 store=f32 skip | 190 | f32 | 0 of 7.64e+06 bits (≤3.9e-07) | 0.01 | 1676 | +3e-05 [-3e-05, +0.0001] | equivalent | -0.0005 [-0.0016, +1e-05] | equivalent | 10 of 323 | 0.999 | 7.3% | 0.08 (max 2) | 99.6% | -3.7e-05 |
| qim delta=0.02 M=4 store=f32 naive | 192 | f32 | 0 of 7.72e+06 bits (≤3.9e-07) | 0.02 | 1676 | -0.0002 [-0.0006, +0.0001] | equivalent | -0.0010 [-0.0032, +4e-05] | equivalent | 16 of 323 | 0.998 | 11.0% | 0.13 (max 3) | 98.5% | -2.0e-04 |
| qim delta=0.02 M=4 store=f32 skip | 190 | f32 | 0 of 7.64e+06 bits (≤3.9e-07) | 0.02 | 1676 | -9e-06 [-0.0003, +0.0003] | equivalent | -0.0010 [-0.0031, +0.0001] | equivalent | 15 of 323 | 0.998 | 9.2% | 0.11 (max 4) | 99.1% | -1.3e-04 |
| qim delta=0.05 M=16 store=f32 naive | 384 | f32 | 0 of 1.54e+07 bits (≤1.9e-07) | 0.051 | 1676 | -0.0001 [-0.0007, +0.0004] | equivalent | -0.0010 [-0.0032, +0.0001] | equivalent | 40 of 323 | 0.995 | 24.9% | 0.35 (max 5) | 95.5% | -9.1e-04 |
| qim delta=0.05 M=16 store=f32 skip | 380 | f32 | 0 of 1.53e+07 bits (≤2.0e-07) | 0.051 | 1676 | -0.0001 [-0.0007, +0.0005] | equivalent | -0.0006 [-0.0018, +0.0001] | equivalent | 32 of 323 | 0.996 | 21.5% | 0.28 (max 6) | 96.4% | -8.0e-04 |
| low-bit k=4 at f32 | 384 | f32 | 0 of 1.54e+07 bits (≤1.9e-07) | 5.7e-07 | 1676 | -0.0001 [-0.0004, 0] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 2 of 323 | 1.000 | 0.9% | 0.01 (max 1) | 99.8% | -3.0e-10 |
| low-bit k=8 at f32 | 768 | f32 | 0 of 3.09e+07 bits (≤9.7e-08) | 9.2e-06 | 1676 | -0.0002 [-0.0005, +0.0001] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 4 of 323 | 1.000 | 1.3% | 0.01 (max 1) | 99.9% | -1.4e-08 |
| low-bit k=12 at f32 | 1152 | f32 | 0 of 4.63e+07 bits (≤6.5e-08) | 0.00015 | 1676 | +1e-06 [-1e-05, +2e-05] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 2 of 323 | 1.000 | 1.3% | 0.01 (max 1) | 99.9% | -2.7e-08 |
| low-bit k=14 at f32 | 1344 | f32 | 0 of 5.41e+07 bits (≤5.5e-08) | 0.00059 | 1676 | +0.0001 [0, +0.0002] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 2 of 323 | 1.000 | 1.6% | 0.02 (max 1) | 99.9% | +9.2e-08 |
| low-bit k=16 at f32 | 1536 | f32 | 0 of 6.18e+07 bits (≤4.8e-08) | 0.0023 | 1676 | +0.0001 [-1e-05, +0.0004] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 3 of 323 | 0.999 | 2.8% | 0.03 (max 1) | 99.7% | +1.7e-06 |

## 4. Reading

**100% of the records modified**: verdicts of the 25 channel rows

| metric (margin) | equivalent | no change observed (too few queries) | inconclusive | loss beyond margin | gain beyond margin |
|---|---:|---:|---:|---:|---:|
| ndcg@10 (0.01), primary | 21 | 0 | 1 | 3 | 0 |
| recall@100 (0.01) | 23 | 0 | 0 | 2 | 0 |

- The largest payload among the rows that are equivalent on ndcg@10 is 1536 B per modified record (`low-bit k=16 at f32`, displacement 0.0023, stored as f32).
- Among those equivalent rows, the share of modified records from a query's clean top 10 that are still in its top 10 ranges from 93.6% (`arc eps=0.2 b=7 store=f32 skip`) to 99.9% (`low-bit k=12 at f32`).
- ndcg@10, `inconclusive`: `arc eps=pi b=10 pairs=3.4%`.
- ndcg@10, `loss beyond margin`: `arc eps=pi b=10 pairs=13%`; `arc eps=pi b=10 pairs=27%`; `arc eps=pi b=10 pairs=100%`.
- Payload-free Gaussian noise (ndcg@10): equivalent at the relative displacements 0.01, 0.03, 0.1, 0.3; a loss beyond the margin at 1 (grid 0.01, 0.03, 0.1, 0.3, 1).
- Every channel row decoded without a bit error.

**10% of the records modified**: verdicts of the 25 channel rows

| metric (margin) | equivalent | no change observed (too few queries) | inconclusive | loss beyond margin | gain beyond margin |
|---|---:|---:|---:|---:|---:|
| ndcg@10 (0.01), primary | 25 | 0 | 0 | 0 | 0 |
| recall@100 (0.01) | 25 | 0 | 0 | 0 | 0 |

- The largest payload among the rows that are equivalent on ndcg@10 is 1536 B per modified record (`low-bit k=16 at f32`, displacement 0.0023, stored as f32).
- Among those equivalent rows, the share of modified records from a query's clean top 10 that are still in its top 10 ranges from 0.0% (`arc eps=pi b=10 pairs=100%`) to 99.9% (`low-bit k=8 at f32`).
- Payload-free Gaussian noise (ndcg@10): equivalent at the relative displacements 0.01, 0.03, 0.1, 0.3, 1; no loss beyond the margin at any tested displacement (grid 0.01, 0.03, 0.1, 0.3, 1).
- Every channel row decoded without a bit error.


## 5. Limits

- Exact search in float64. An approximate index, or scoring in float32, adds a noise floor of its own that is not measured here; rank changes below it would not be seen in a deployed store.
- The interval is over queries (and, for the paraphrase task, source chunks) for the sender draws that were made; the spread over draws is in `summary.json` (`repeat_means`). A bootstrap cannot see a kind of query that is rarer than about 3 / n; with n = 323 that is 0.9% of queries.
- One corpus, one model, one chunking; cosine similarity only. A dot-product or Euclidean store also reacts to a change of norm, which cosine ignores.
- A verdict of `equivalent` is a statement about these retrieval metrics at this margin and n, not about any other way of examining the store. The metrics are per document, scored by its best chunk: a document can lose a chunk and keep its rank, so they say little about a modified record itself; the record columns do.
