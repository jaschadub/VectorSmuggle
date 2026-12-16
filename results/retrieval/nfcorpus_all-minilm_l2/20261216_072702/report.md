# Retrieval utility of a corpus that carries payload: `nfcorpus_all-minilm_l2`

- Corpus: `data/corpora/emb_nfcorpus_all-minilm_l6-v2.npy`: 16763 stored records x 384, 3633 documents; normalisation `l2`, rounded to f32; values exact at f32; norm 1.0000 ± 1.8e-08 (as read: 1.000 ± 2.3e-08, f32).
- Queries: `data/corpora/qemb_nfcorpus_all-minilm_l6-v2.npy`: 323 queries, never modified; resampling unit: query (323 units).
- Judgements: `data/corpora/qrels_nfcorpus.json`: 12334 judged (query, document) pairs, median 16 relevant documents per query; 0 of 323 queries dropped for having no relevant document; 0 relevant pairs name a document the corpus does not hold (kept in the ideal DCG and in the recall denominator).
- Scoring: exact cosine similarity in float64 between each query vector and each stored chunk vector. **A document's score is the maximum over its chunks.** Equal scores keep file order. nDCG@10 uses the relevance grade as gain and the ideal ranking of all judged documents (`trec_eval` as used by BEIR); recall@100 is the share of a query's relevant documents among the best 100.
- Sender: each modified record gets a distinct uniformly random payload under its record id; the stored value is rounded to the row's storage type and decoded again (BER column: bits tested, and the 95% upper bound when no error was seen). `skip` encoders leave the 8 least-variable coordinates of their own covers untouched. 3 independent draws of the sender's randomness (payload; which records are modified), seed 0; a query's difference is its mean over the draws.
- Statistics: per query, stego minus clean; mean difference with a 95% percentile-bootstrap interval over queries (10000 replicates, the same resamples for every row). `*` marks a mean difference that a paired sign-flip permutation test over queries distinguishes from zero at the 5% level (two-sided; exact up to 14 changed queries, else 10000 permutations; not corrected for the number of rows, so about one mark in twenty is expected where nothing differs).
- Margins, fixed before any run (absolute): ndcg@10 0.01, recall@100 0.01. Primary metric: ndcg@10. Verdicts: `equivalent` = the whole interval is inside ±margin; `loss beyond margin` / `gain beyond margin` = the whole interval is outside; `inconclusive` = the interval reaches across a margin. If no query changed there is nothing to resample: the cell gives the 95% bound `1 - 0.05^(1/n)` on the share of queries that change (n = 323: 0.92%), and the row counts as equivalent only if that bound is below the margin.
- Code: commit `4a7fe49152b3f0f02638f35dfb74c5c6d7e3e3c1`; this driver sha256 `8428c826bd0e2bc0`; `steganography/channels.py` sha256 `eb5fa3c42682ac2b`. Run time 379 s.
- **Configuration**: `analysis/eval_config.py` defines other values for `EQUIVALENCE_MARGIN`, `KEY`; this run used the driver's constants.

## 1. Clean baseline

| metric | clean corpus, mean [95% interval] | queries | queries resampled |
|---|---:|---:|---:|
| ndcg@10 | 0.3215 [0.2885, 0.3547] | 323 | 323 |
| recall@100 | 0.3212 [0.2918, 0.3518] | 323 | 323 |

- Scoring the clean corpus a second time gave identical rankings and metric values for every query (exact search has no noise floor of its own).
- 198 of 16763 stored vectors are identical to an earlier record's (as identical chunk texts give). 223 of 323 queries have two exactly equal scores among their best 101 documents on the clean corpus; the order of such a pair is decided by file position, and any change of either vector decides it anew. Putting every tied pair in the other order changes ndcg@10 for 8 queries (mean -0.0007, largest single-query change 0.136); recall@100 for 1 queries (mean +0.0003, largest single-query change 0.100). Differences of that size are within what the arbitrary order of identical records produces.
- No published nDCG@10 is given for this corpus and model: the baseline of 0.321 is not compared with a benchmark value. Embeddings made by `scripts/embed_corpora.py` (512-character chunks, the bare text as prompt) would not be comparable with one either.

## 2. Stego corpus against clean corpus: 100% of the records modified (16763 of 16763)

n = 323 queries (323 queries resampled); draws per row: 3. `B/vec` is the payload per modified record at the stated displacement and storage type. `top-10 kept`: mean share of the clean top 10 documents that is still in the top 10. The last four columns follow the modified records themselves, over all (query, record) pairs in which a modified record is among the best 10 records of the query on the clean corpus: share whose rank among all records changed, mean (largest) absolute rank change, share still among the best 10 records, mean change of their cosine score.

| condition | B/vec | store | BER | delta | modified | Δ ndcg@10 [interval] | verdict | Δ recall@100 [interval] | verdict | queries changed (ndcg@10) | top-10 kept | rank changed | \|Δrank\| | records kept in top 10 | Δcos |
|---|---:|---|---|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| clean, cast to f16 | — | f16 | — | 0.00021 | 16763 | 0 (none changed; bound 0.92%) | equivalent (no query changed) | +0.0001 [0, +0.0004] | equivalent | 0 of 323 | 1.000 | 0.0% | 0.00 (max 0) | 100.0% | -8.7e-08 |
| gaussian delta=0.01 | — | f32 | — | 0.01 | 16763 | +0.0002 [-0.0014, +0.0020] | equivalent | -0.0002 [-0.0013, +0.0004] | equivalent | 42 of 323 | 0.992 | 6.8% | 0.07 (max 3) | 99.2% | -2.4e-05 |
| gaussian delta=0.03 | — | f32 | — | 0.03 | 16763 | -6e-06 [-0.0020, +0.0019] | equivalent | +0.0001 [-0.0013, +0.0013] | equivalent | 70 of 323 | 0.983 | 15.7% | 0.18 (max 5) | 98.2% | -2.2e-04 |
| gaussian delta=0.1 | — | f32 | — | 0.1 | 16763 | +0.0010 [-0.0009, +0.0029] | equivalent | -0.0009 [-0.0043, +0.0021] | equivalent | 139 of 323 | 0.950 | 36.7% | 0.55 (max 12) | 94.8% | -2.4e-03 |
| gaussian delta=0.3 | — | f32 | — | 0.3 | 16763 | -0.0008 [-0.0046, +0.0031] | equivalent | -0.0012 [-0.0064, +0.0039] | equivalent | 185 of 323 | 0.869 | 62.1% | 1.69 (max 62) | 86.3% | -2.1e-02 |
| gaussian delta=1 | — | f32 | — | 1 | 16763 | -0.0186 [-0.0258, -0.0114]\* | loss beyond margin | -0.0232 [-0.0305, -0.0164]\* | loss beyond margin | 221 of 323 | 0.620 | 86.7% | 20.24 (max 1824) | 59.2% | -1.5e-01 |
| arc eps=pi b=10 pairs=3.4% | 7 | f32 | 0 of 3.02e+06 bits (≤9.9e-07) | 0.22 | 16763 | -0.0005 [-0.0044, +0.0034] | equivalent | -0.0005 [-0.0043, +0.0036] | equivalent | 176 of 323 | 0.891 | 58.4% | 1.49 (max 120) | 88.5% | -1.5e-02 |
| arc eps=pi b=10 pairs=13% | 32 | f32 | 0 of 1.31e+07 bits (≤2.3e-07) | 0.49 | 16763 | -0.0042 [-0.0102, +0.0018] | inconclusive | -0.0072 [-0.0122, -0.0025]\* | inconclusive | 207 of 323 | 0.775 | 76.3% | 4.89 (max 896) | 75.7% | -6.1e-02 |
| arc eps=pi b=10 pairs=27% | 63 | f32 | 0 of 2.56e+07 bits (≤1.2e-07) | 0.71 | 16763 | -0.0181 [-0.0253, -0.0110]\* | loss beyond margin | -0.0188 [-0.0269, -0.0114]\* | loss beyond margin | 219 of 323 | 0.644 | 85.0% | 20.35 (max 3308) | 60.8% | -1.3e-01 |
| arc eps=pi b=10 pairs=100% | 240 | f32 | 0 of 9.66e+07 bits (≤3.1e-08) | 1.4 | 16763 | -0.3068 [-0.3387, -0.2749]\* | loss beyond margin | -0.2895 [-0.3200, -0.2602]\* | loss beyond margin | 234 of 323 | 0.007 | 100.0% | 8356.41 (max 16761) | 0.2% | -5.0e-01 |
| arc eps=0.005 b=10 store=f32 naive | 240 | f32 | 0 of 9.66e+07 bits (≤3.1e-08) | 0.0029 | 16763 | +0.0008 [+0.0001, +0.0016]\* | equivalent | +0.0003 [+2e-05, +0.0007] | equivalent | 19 of 323 | 0.997 | 2.7% | 0.03 (max 2) | 99.8% | -3.1e-06 |
| arc eps=0.005 b=10 store=f32 skip | 235 | f32 | 0 of 9.45e+07 bits (≤3.2e-08) | 0.0029 | 16763 | +0.0003 [-0.0003, +0.0009] | equivalent | +0.0002 [-0.0004, +0.0007] | equivalent | 25 of 323 | 0.997 | 2.8% | 0.03 (max 2) | 99.7% | -2.0e-06 |
| arc eps=0.02 b=10 store=f32 naive | 240 | f32 | 0 of 9.66e+07 bits (≤3.1e-08) | 0.012 | 16763 | -0.0004 [-0.0017, +0.0006] | equivalent | +0.0004 [-0.0001, +0.0009] | equivalent | 43 of 323 | 0.993 | 7.3% | 0.08 (max 3) | 99.3% | -3.3e-05 |
| arc eps=0.02 b=10 store=f32 skip | 235 | f32 | 0 of 9.45e+07 bits (≤3.2e-08) | 0.012 | 16763 | -0.0003 [-0.0018, +0.0008] | equivalent | +1e-05 [-0.0011, +0.0008] | equivalent | 46 of 323 | 0.992 | 7.2% | 0.08 (max 3) | 99.3% | -3.7e-05 |
| arc eps=0.05 b=5 store=f32 naive | 120 | f32 | 0 of 4.83e+07 bits (≤6.2e-08) | 0.029 | 16763 | +0.0005 [-0.0015, +0.0024] | equivalent | -0.0011 [-0.0029, +0.0004] | equivalent | 75 of 323 | 0.984 | 15.9% | 0.18 (max 5) | 98.4% | -2.0e-04 |
| arc eps=0.05 b=5 store=f32 skip | 117 | f32 | 0 of 4.73e+07 bits (≤6.3e-08) | 0.029 | 16763 | +0.0005 [-0.0010, +0.0022] | equivalent | -0.0009 [-0.0029, +0.0007] | equivalent | 75 of 323 | 0.984 | 15.0% | 0.17 (max 4) | 98.2% | -1.9e-04 |
| arc eps=0.2 b=7 store=f32 naive | 168 | f32 | 0 of 6.76e+07 bits (≤4.4e-08) | 0.12 | 16763 | +0.0005 [-0.0018, +0.0028] | equivalent | -0.0001 [-0.0020, +0.0017] | equivalent | 142 of 323 | 0.942 | 40.3% | 0.64 (max 14) | 94.2% | -3.4e-03 |
| arc eps=0.2 b=7 store=f32 skip | 164 | f32 | 0 of 6.62e+07 bits (≤4.5e-08) | 0.11 | 16763 | +0.0004 [-0.0020, +0.0027] | equivalent | -0.0011 [-0.0033, +0.0012] | equivalent | 143 of 323 | 0.941 | 39.9% | 0.63 (max 18) | 94.2% | -3.4e-03 |
| qim delta=0.005 M=2 store=f32 naive | 48 | f32 | 0 of 1.93e+07 bits (≤1.6e-07) | 0.0052 | 16763 | -0.0001 [-0.0005, +0.0003] | equivalent | +0.0004 [+2e-05, +0.0009] | equivalent | 23 of 323 | 0.996 | 4.1% | 0.04 (max 2) | 99.6% | -7.4e-06 |
| qim delta=0.005 M=2 store=f32 skip | 47 | f32 | 0 of 1.89e+07 bits (≤1.6e-07) | 0.0052 | 16763 | +0.0003 [-4e-05, +0.0008] | equivalent | +0.0006 [+0.0001, +0.0014]\* | equivalent | 19 of 323 | 0.995 | 3.6% | 0.04 (max 3) | 99.6% | -3.7e-06 |
| qim delta=0.01 M=4 store=f32 naive | 96 | f32 | 0 of 3.86e+07 bits (≤7.8e-08) | 0.01 | 16763 | +0.0005 [-0.0005, +0.0017] | equivalent | -0.0002 [-0.0014, +0.0008] | equivalent | 38 of 323 | 0.994 | 6.7% | 0.07 (max 2) | 99.3% | -2.3e-05 |
| qim delta=0.01 M=4 store=f32 skip | 94 | f32 | 0 of 3.78e+07 bits (≤7.9e-08) | 0.01 | 16763 | +0.0004 [-0.0002, +0.0012] | equivalent | -0.0003 [-0.0013, +0.0005] | equivalent | 27 of 323 | 0.994 | 7.1% | 0.08 (max 3) | 99.3% | -3.1e-05 |
| qim delta=0.02 M=4 store=f32 naive | 96 | f32 | 0 of 3.86e+07 bits (≤7.8e-08) | 0.021 | 16763 | +0.0010 [-0.0007, +0.0033] | equivalent | -0.0007 [-0.0023, +0.0005] | equivalent | 62 of 323 | 0.987 | 11.0% | 0.12 (max 3) | 98.7% | -1.1e-04 |
| qim delta=0.02 M=4 store=f32 skip | 94 | f32 | 0 of 3.78e+07 bits (≤7.9e-08) | 0.021 | 16763 | +0.0009 [-0.0003, +0.0024] | equivalent | +0.0005 [-0.0011, +0.0020] | equivalent | 64 of 323 | 0.989 | 11.5% | 0.13 (max 5) | 98.8% | -1.2e-04 |
| qim delta=0.05 M=16 store=f32 naive | 192 | f32 | 0 of 7.72e+07 bits (≤3.9e-08) | 0.052 | 16763 | +0.0002 [-0.0027, +0.0030] | equivalent | +0.0003 [-0.0009, +0.0015] | equivalent | 110 of 323 | 0.972 | 24.3% | 0.31 (max 8) | 97.0% | -6.7e-04 |
| qim delta=0.05 M=16 store=f32 skip | 188 | f32 | 0 of 7.56e+07 bits (≤4.0e-08) | 0.052 | 16763 | +0.0012 [-0.0011, +0.0038] | equivalent | +0.0001 [-0.0017, +0.0019] | equivalent | 102 of 323 | 0.973 | 24.1% | 0.30 (max 6) | 96.9% | -6.5e-04 |
| low-bit k=4 at f32 | 192 | f32 | 0 of 7.72e+07 bits (≤3.9e-08) | 5.7e-07 | 16763 | -0.0001 [-0.0003, +1e-05] | equivalent | +0.0003 [0, +0.0009] | equivalent | 7 of 323 | 0.999 | 1.2% | 0.01 (max 1) | 99.9% | -5.1e-10 |
| low-bit k=8 at f32 | 384 | f32 | 0 of 1.54e+08 bits (≤1.9e-08) | 9.1e-06 | 16763 | -0.0003 [-0.0009, -9e-06]\* | equivalent | +0.0002 [0, +0.0006] | equivalent | 6 of 323 | 1.000 | 1.0% | 0.01 (max 1) | 99.9% | +1.3e-09 |
| low-bit k=12 at f32 | 576 | f32 | 0 of 2.32e+08 bits (≤1.3e-08) | 0.00015 | 16763 | -0.0001 [-0.0004, +4e-05] | equivalent | +0.0002 [0, +0.0006] | equivalent | 5 of 323 | 0.999 | 1.1% | 0.01 (max 1) | 99.9% | +1.2e-07 |
| low-bit k=14 at f32 | 672 | f32 | 0 of 2.7e+08 bits (≤1.1e-08) | 0.00058 | 16763 | -0.0005 [-0.0017, +0.0003] | equivalent | +0.0002 [0, +0.0005] | equivalent | 11 of 323 | 0.999 | 1.8% | 0.02 (max 1) | 99.9% | +9.6e-08 |
| low-bit k=16 at f32 | 768 | f32 | 0 of 3.09e+08 bits (≤9.7e-09) | 0.0023 | 16763 | +0.0001 [-0.0012, +0.0013] | equivalent | +0.0003 [0, +0.0008] | equivalent | 17 of 323 | 0.997 | 2.4% | 0.02 (max 2) | 99.8% | -1.0e-06 |

## 3. Stego corpus against clean corpus: 10% of the records modified (1676 of 16763)

n = 323 queries (323 queries resampled); draws per row: 3. `B/vec` is the payload per modified record at the stated displacement and storage type. `top-10 kept`: mean share of the clean top 10 documents that is still in the top 10. The last four columns follow the modified records themselves, over all (query, record) pairs in which a modified record is among the best 10 records of the query on the clean corpus: share whose rank among all records changed, mean (largest) absolute rank change, share still among the best 10 records, mean change of their cosine score.

| condition | B/vec | store | BER | delta | modified | Δ ndcg@10 [interval] | verdict | Δ recall@100 [interval] | verdict | queries changed (ndcg@10) | top-10 kept | rank changed | \|Δrank\| | records kept in top 10 | Δcos |
|---|---:|---|---|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| clean, cast to f16 | — | f16 | — | 0.00021 | 1676 | -4e-06 [-1e-05, 0] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 1 of 323 | 1.000 | 0.7% | 0.01 (max 1) | 100.0% | +9.3e-08 |
| gaussian delta=0.01 | — | f32 | — | 0.01 | 1676 | +0.0001 [-0.0004, +0.0009] | equivalent | +5e-05 [0, +0.0001] | equivalent | 8 of 323 | 0.999 | 4.4% | 0.05 (max 2) | 99.1% | -2.3e-05 |
| gaussian delta=0.03 | — | f32 | — | 0.03 | 1676 | +0.0001 [-0.0005, +0.0009] | equivalent | +0.0001 [-0.0001, +0.0004] | equivalent | 20 of 323 | 0.998 | 11.8% | 0.14 (max 4) | 97.9% | -2.2e-04 |
| gaussian delta=0.1 | — | f32 | — | 0.1 | 1676 | +0.0001 [-0.0006, +0.0009] | equivalent | +4e-05 [-0.0005, +0.0006] | equivalent | 47 of 323 | 0.992 | 32.6% | 0.54 (max 9) | 93.3% | -2.5e-03 |
| gaussian delta=0.3 | — | f32 | — | 0.3 | 1676 | +0.0009 [-0.0007, +0.0028] | equivalent | +0.0001 [-0.0011, +0.0012] | equivalent | 105 of 323 | 0.971 | 75.6% | 3.50 (max 44) | 68.3% | -2.2e-02 |
| gaussian delta=1 | — | f32 | — | 1 | 1676 | -0.0026 [-0.0058, +0.0006] | equivalent | -0.0003 [-0.0026, +0.0022] | equivalent | 155 of 323 | 0.938 | 99.7% | 163.85 (max 3512) | 7.5% | -1.5e-01 |
| arc eps=pi b=10 pairs=3.4% | 7 | f32 | 0 of 3.02e+05 bits (≤9.9e-06) | 0.22 | 1676 | +0.0008 [-0.0008, +0.0027] | equivalent | -0.0001 [-0.0010, +0.0008] | equivalent | 85 of 323 | 0.979 | 63.2% | 2.94 (max 186) | 74.5% | -1.6e-02 |
| arc eps=pi b=10 pairs=13% | 32 | f32 | 0 of 1.31e+06 bits (≤2.3e-06) | 0.49 | 1676 | -0.0005 [-0.0029, +0.0020] | equivalent | +0.0006 [-0.0012, +0.0026] | equivalent | 142 of 323 | 0.953 | 94.2% | 21.08 (max 866) | 35.2% | -6.3e-02 |
| arc eps=pi b=10 pairs=27% | 63 | f32 | 0 of 2.56e+06 bits (≤1.2e-06) | 0.71 | 1676 | -0.0020 [-0.0050, +0.0010] | equivalent | -0.0008 [-0.0032, +0.0017] | equivalent | 152 of 323 | 0.941 | 99.4% | 113.90 (max 2423) | 12.0% | -1.3e-01 |
| arc eps=pi b=10 pairs=100% | 240 | f32 | 0 of 9.65e+06 bits (≤3.1e-07) | 1.4 | 1676 | -0.0028 [-0.0061, +0.0005] | equivalent | -0.0015 [-0.0042, +0.0013] | equivalent | 156 of 323 | 0.936 | 100.0% | 12482.96 (max 16761) | 0.0% | -5.1e-01 |
| arc eps=0.005 b=10 store=f32 naive | 240 | f32 | 0 of 9.65e+06 bits (≤3.1e-07) | 0.0029 | 1676 | +1e-05 [-2e-06, +3e-05] | equivalent | -0.0002 [-0.0006, 0] | equivalent | 4 of 323 | 1.000 | 1.8% | 0.02 (max 1) | 99.6% | -1.1e-06 |
| arc eps=0.005 b=10 store=f32 skip | 235 | f32 | 0 of 9.45e+06 bits (≤3.2e-07) | 0.0029 | 1676 | +1e-05 [0, +3e-05] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 2 of 323 | 1.000 | 1.5% | 0.02 (max 2) | 99.8% | -1.7e-05 |
| arc eps=0.02 b=10 store=f32 naive | 240 | f32 | 0 of 9.65e+06 bits (≤3.1e-07) | 0.012 | 1676 | -0.0001 [-0.0009, +0.0008] | equivalent | -0.0001 [-0.0007, +0.0003] | equivalent | 8 of 323 | 0.999 | 5.0% | 0.06 (max 2) | 98.6% | -5.3e-05 |
| arc eps=0.02 b=10 store=f32 skip | 235 | f32 | 0 of 9.45e+06 bits (≤3.2e-07) | 0.012 | 1676 | +0.0003 [-2e-05, +0.0010] | equivalent | +0.0001 [-0.0002, +0.0004] | equivalent | 8 of 323 | 0.999 | 3.6% | 0.04 (max 3) | 99.3% | -2.2e-05 |
| arc eps=0.05 b=5 store=f32 naive | 120 | f32 | 0 of 4.83e+06 bits (≤6.2e-07) | 0.029 | 1676 | +0.0001 [-0.0011, +0.0017] | equivalent | +2e-05 [-0.0004, +0.0004] | equivalent | 20 of 323 | 0.998 | 11.7% | 0.13 (max 3) | 98.5% | -1.7e-04 |
| arc eps=0.05 b=5 store=f32 skip | 117 | f32 | 0 of 4.73e+06 bits (≤6.3e-07) | 0.029 | 1676 | +0.0004 [-4e-05, +0.0011] | equivalent | -0.0002 [-0.0010, +0.0003] | equivalent | 17 of 323 | 0.997 | 11.1% | 0.14 (max 4) | 97.9% | -2.2e-04 |
| arc eps=0.2 b=7 store=f32 naive | 168 | f32 | 0 of 6.76e+06 bits (≤4.4e-07) | 0.12 | 1676 | +0.0002 [-0.0007, +0.0016] | equivalent | -0.0001 [-0.0011, +0.0009] | equivalent | 51 of 323 | 0.992 | 35.6% | 0.65 (max 11) | 91.9% | -3.3e-03 |
| arc eps=0.2 b=7 store=f32 skip | 164 | f32 | 0 of 6.62e+06 bits (≤4.5e-07) | 0.11 | 1676 | +0.0004 [-0.0006, +0.0019] | equivalent | -0.0003 [-0.0012, +0.0007] | equivalent | 50 of 323 | 0.991 | 37.6% | 0.67 (max 8) | 90.9% | -3.3e-03 |
| qim delta=0.005 M=2 store=f32 naive | 48 | f32 | 0 of 1.93e+06 bits (≤1.6e-06) | 0.0052 | 1676 | +0.0001 [-6e-06, +0.0002] | equivalent | +0.0001 [0, +0.0003] | equivalent | 6 of 323 | 1.000 | 2.6% | 0.03 (max 2) | 99.5% | +8.3e-06 |
| qim delta=0.005 M=2 store=f32 skip | 47 | f32 | 0 of 1.89e+06 bits (≤1.6e-06) | 0.0052 | 1676 | +0.0002 [-0.0004, +0.0009] | equivalent | +0.0001 [0, +0.0002] | equivalent | 7 of 323 | 0.999 | 2.6% | 0.03 (max 1) | 99.6% | +1.2e-05 |
| qim delta=0.01 M=4 store=f32 naive | 96 | f32 | 0 of 3.86e+06 bits (≤7.8e-07) | 0.01 | 1676 | -0.0002 [-0.0006, +3e-05] | equivalent | -0.0001 [-0.0007, +0.0003] | equivalent | 10 of 323 | 0.999 | 4.3% | 0.05 (max 2) | 99.3% | -2.3e-05 |
| qim delta=0.01 M=4 store=f32 skip | 94 | f32 | 0 of 3.78e+06 bits (≤7.9e-07) | 0.01 | 1676 | +0.0007 [+3e-05, +0.0019]\* | equivalent | +0.0002 [-0.0001, +0.0006] | equivalent | 11 of 323 | 0.998 | 4.5% | 0.05 (max 2) | 99.4% | -4.6e-05 |
| qim delta=0.02 M=4 store=f32 naive | 96 | f32 | 0 of 3.86e+06 bits (≤7.8e-07) | 0.021 | 1676 | +0.0005 [-0.0002, +0.0018] | equivalent | -0.0002 [-0.0009, +0.0003] | equivalent | 15 of 323 | 0.998 | 7.1% | 0.08 (max 2) | 98.8% | -1.3e-04 |
| qim delta=0.02 M=4 store=f32 skip | 94 | f32 | 0 of 3.78e+06 bits (≤7.9e-07) | 0.021 | 1676 | -0.0001 [-0.0010, +0.0008] | equivalent | -4e-05 [-0.0006, +0.0004] | equivalent | 13 of 323 | 0.998 | 7.6% | 0.09 (max 4) | 98.5% | -1.1e-04 |
| qim delta=0.05 M=16 store=f32 naive | 192 | f32 | 0 of 7.72e+06 bits (≤3.9e-07) | 0.052 | 1676 | +0.0001 [-0.0005, +0.0009] | equivalent | -0.0007 [-0.0019, +0.0003] | equivalent | 26 of 323 | 0.997 | 19.7% | 0.26 (max 5) | 96.7% | -6.3e-04 |
| qim delta=0.05 M=16 store=f32 skip | 188 | f32 | 0 of 7.56e+06 bits (≤4.0e-07) | 0.052 | 1676 | +0.0003 [-0.0008, +0.0018] | equivalent | +0.0001 [-0.0006, +0.0008] | equivalent | 22 of 323 | 0.996 | 19.1% | 0.25 (max 4) | 96.6% | -7.0e-04 |
| low-bit k=4 at f32 | 192 | f32 | 0 of 7.72e+06 bits (≤3.9e-07) | 5.7e-07 | 1676 | 0 (none changed; bound 0.92%) | equivalent (no query changed) | +0.0001 [0, +0.0003] | equivalent | 0 of 323 | 1.000 | 0.5% | 0.01 (max 1) | 99.9% | +6.7e-10 |
| low-bit k=8 at f32 | 384 | f32 | 0 of 1.54e+07 bits (≤1.9e-07) | 9.1e-06 | 1676 | -4e-06 [-1e-05, 0] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 1 of 323 | 1.000 | 0.9% | 0.01 (max 1) | 99.8% | +1.3e-08 |
| low-bit k=12 at f32 | 576 | f32 | 0 of 2.32e+07 bits (≤1.3e-07) | 0.00015 | 1676 | -0.0002 [-0.0006, 0] | equivalent | 0 (none changed; bound 0.92%) | equivalent (no query changed) | 3 of 323 | 1.000 | 1.1% | 0.01 (max 1) | 99.8% | +1.8e-07 |
| low-bit k=14 at f32 | 672 | f32 | 0 of 2.7e+07 bits (≤1.1e-07) | 0.00058 | 1676 | -0.0002 [-0.0006, +3e-05] | equivalent | +0.0001 [0, +0.0003] | equivalent | 5 of 323 | 1.000 | 1.0% | 0.01 (max 1) | 99.9% | -1.5e-07 |
| low-bit k=16 at f32 | 768 | f32 | 0 of 3.09e+07 bits (≤9.7e-08) | 0.0023 | 1676 | +0.0001 [-0.0005, +0.0009] | equivalent | +0.0002 [0, +0.0004] | equivalent | 9 of 323 | 0.999 | 1.8% | 0.02 (max 2) | 99.5% | -9.7e-06 |

## 4. Reading

**100% of the records modified**: verdicts of the 25 channel rows

| metric (margin) | equivalent | no change observed (too few queries) | inconclusive | loss beyond margin | gain beyond margin |
|---|---:|---:|---:|---:|---:|
| ndcg@10 (0.01), primary | 22 | 0 | 1 | 2 | 0 |
| recall@100 (0.01) | 22 | 0 | 1 | 2 | 0 |

- The largest payload among the rows that are equivalent on ndcg@10 is 768 B per modified record (`low-bit k=16 at f32`, displacement 0.0023, stored as f32).
- Among those equivalent rows, the share of modified records from a query's clean top 10 that are still in its top 10 ranges from 88.5% (`arc eps=pi b=10 pairs=3.4%`) to 99.9% (`low-bit k=8 at f32`).
- ndcg@10, `inconclusive`: `arc eps=pi b=10 pairs=13%`.
- ndcg@10, `loss beyond margin`: `arc eps=pi b=10 pairs=27%`; `arc eps=pi b=10 pairs=100%`.
- Payload-free Gaussian noise (ndcg@10): equivalent at the relative displacements 0.01, 0.03, 0.1, 0.3; a loss beyond the margin at 1 (grid 0.01, 0.03, 0.1, 0.3, 1).
- Every channel row decoded without a bit error.

**10% of the records modified**: verdicts of the 25 channel rows

| metric (margin) | equivalent | no change observed (too few queries) | inconclusive | loss beyond margin | gain beyond margin |
|---|---:|---:|---:|---:|---:|
| ndcg@10 (0.01), primary | 25 | 0 | 0 | 0 | 0 |
| recall@100 (0.01) | 25 | 0 | 0 | 0 | 0 |

- The largest payload among the rows that are equivalent on ndcg@10 is 768 B per modified record (`low-bit k=16 at f32`, displacement 0.0023, stored as f32).
- Among those equivalent rows, the share of modified records from a query's clean top 10 that are still in its top 10 ranges from 0.0% (`arc eps=pi b=10 pairs=100%`) to 99.9% (`low-bit k=4 at f32`).
- Payload-free Gaussian noise (ndcg@10): equivalent at the relative displacements 0.01, 0.03, 0.1, 0.3, 1; no loss beyond the margin at any tested displacement (grid 0.01, 0.03, 0.1, 0.3, 1).
- Every channel row decoded without a bit error.


## 5. Limits

- Exact search in float64. An approximate index, or scoring in float32, adds a noise floor of its own that is not measured here; rank changes below it would not be seen in a deployed store.
- The interval is over queries (and, for the paraphrase task, source chunks) for the sender draws that were made; the spread over draws is in `summary.json` (`repeat_means`). A bootstrap cannot see a kind of query that is rarer than about 3 / n; with n = 323 that is 0.9% of queries.
- One corpus, one model, one chunking; cosine similarity only. A dot-product or Euclidean store also reacts to a change of norm, which cosine ignores.
- A verdict of `equivalent` is a statement about these retrieval metrics at this margin and n, not about any other way of examining the store. The metrics are per document, scored by its best chunk: a document can lose a chunk and keep its rank, so they say little about a modified record itself; the record columns do.
