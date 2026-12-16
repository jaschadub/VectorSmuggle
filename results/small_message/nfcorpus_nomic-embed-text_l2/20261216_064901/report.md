# Per-record detection of a short message: `nfcorpus_nomic-embed-text_l2`

- Embeddings: `data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy` (16763 x 768), normalisation: l2, native precision f32
- Resampling unit: document (3633 in the corpus). Protocol v3: 10 splits, per split about 4000 fit, 3353 calibration and 5028 test vectors (1092 test units); 100 bootstrap replicates per split. Configuration commit `4a7fe49152b3f0f02638f35dfb74c5c6d7e3e3c1`.
- Every test vector is modified as if it were one carrier record of the layout in its row. Statistics are per record: nothing here pools over records.
- `division` is not applicable: the vectors are not float16-exact.

## 1. Footprint

Records the message needs at the channel's smallest frozen operating point, what each of them carries, and how far it moves. `padded`: the channel class cannot use part of a record, so the record is filled completely.

| message | channel | blind | records | carriers per record | bits per record | delta | cos | on grid | bit errors / bits |
|---|---|:---:|---:|---|---:|---:|---:|---:|---|
| 128 bits | qim delta=0.005 M=2 | yes | 1 | 128 of 760 coordinates | 128 | 0.0022 | 0.999997 | 1.00 | 0 / 6.44e+06 (BER < 4.7e-07) |
| 128 bits | arc eps=0.005 b=10 | no | 1 | 13 of 380 pairs | 130 | 0.00057 | 1.000000 | 1.00 | 0 / 6.54e+06 (BER < 4.6e-07) |
| 128 bits | low-bit k=4 at f32 | yes | 1 | 768 of 768 coordinates (padded) | 3072 | 5.7e-07 | 1.000000 | 1.00 | 0 / 1.54e+08 (BER < 1.9e-08) |
| 1024 bits | qim delta=0.005 M=2 | yes | 2 | 512 of 760 coordinates | 512 | 0.0042 | 0.999991 | 1.00 | 0 / 2.57e+07 (BER < 1.2e-07) |
| 1024 bits | arc eps=0.005 b=10 | no | 1 | 103 of 380 pairs | 1030 | 0.0015 | 0.999999 | 1.00 | 0 / 5.18e+07 (BER < 5.8e-08) |
| 1024 bits | low-bit k=4 at f32 | yes | 1 | 768 of 768 coordinates (padded) | 3072 | 5.7e-07 | 1.000000 | 1.00 | 0 / 1.54e+08 (BER < 1.9e-08) |
| 8192 bits | qim delta=0.005 M=2 | yes | 11 | 745 of 760 coordinates | 745 | 0.0051 | 0.999987 | 1.00 | 0 / 3.75e+07 (BER < 8.0e-08) |
| 8192 bits | arc eps=0.005 b=10 | no | 3 | 274 of 380 pairs | 2740 | 0.0024 | 0.999997 | 1.00 | 0 / 1.38e+08 (BER < 2.2e-08) |
| 8192 bits | low-bit k=4 at f32 | yes | 3 | 768 of 768 coordinates (padded) | 3072 | 5.7e-07 | 1.000000 | 1.00 | 0 / 1.54e+08 (BER < 1.9e-08) |

## 2. Per-record detection

`A+`: probability that a carrier record scores above a clean record of another document in the detector's declared direction; `Af`: the same for the score folded around the middle of the clean calibration scores. Intervals: conservative 95% (central 95% of single-split bootstrap replicates pooled over splits, documents resampled). `=`: the detector gives every carrier record the score of its clean version. `†`: exactly 0 or 1 in every split and replicate.

**A+**

| message and channel | iforest | ocsvm | knn1 | knn5 | pca | lowvar4 | lowvar32 | diag | minor1 | minor8 | minor32 | norm | grid | repeats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 bits, qim delta=0.005 M=2 | 0.5000 [0.4996, 0.5004] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5001] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.79 [0.78, 0.80] | 0.71 [0.69, 0.72] | 0.66 [0.64, 0.67] | 0.97 [0.97, 0.98] | = | 0.500 [0.499, 0.501] |
| 128 bits, arc eps=0.005 b=10 | 0.5000 [0.4999, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.57 [0.55, 0.59] | 0.53 [0.52, 0.53] | 0.511 [0.507, 0.513] | 0.51 [0.50, 0.51] | = | 0.5000 [0.4995, 0.5004] |
| 128 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.97 [0.97, 0.98] | = | 0.500 [0.499, 0.501] |
| 1024 bits, qim delta=0.005 M=2 | 0.500 [0.499, 0.501] | 0.5001 [0.5000, 0.5001] | 0.5000 [0.5000, 0.5001] | 0.5000 [0.5000, 0.5001] | 0.5001 [0.5000, 0.5001] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5001] | 0.5001 [0.5000, 0.5001] | 0.88 [0.87, 0.89] | 0.82 [0.81, 0.83] | 0.79 [0.78, 0.80] | 0.90 [0.89, 0.91] | = | 0.500 [0.499, 0.502] |
| 1024 bits, arc eps=0.005 b=10 | 0.5000 [0.4996, 0.5004] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.4999, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.72 [0.70, 0.74] | 0.63 [0.62, 0.65] | 0.59 [0.58, 0.60] | 0.53 [0.53, 0.54] | = | 0.500 [0.499, 0.501] |
| 1024 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.97 [0.97, 0.98] | = | 0.500 [0.498, 0.502] |
| 8192 bits, qim delta=0.005 M=2 | 0.500 [0.499, 0.501] | 0.5001 [0.5000, 0.5001] | 0.5001 [0.5000, 0.5001] | 0.5001 [0.5000, 0.5001] | 0.5001 [0.5000, 0.5001] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4998, 0.5002] | 0.5001 [0.5000, 0.5001] | 0.90 [0.89, 0.91] | 0.85 [0.84, 0.86] | 0.82 [0.81, 0.83] | 0.87 [0.86, 0.88] | = | 0.500 [0.498, 0.501] |
| 8192 bits, arc eps=0.005 b=10 | 0.500 [0.499, 0.501] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.80 [0.79, 0.81] | 0.72 [0.71, 0.74] | 0.68 [0.66, 0.69] | 0.57 [0.56, 0.58] | = | 0.500 [0.498, 0.502] |
| 8192 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.97 [0.97, 0.98] | = | 0.500 [0.499, 0.501] |

**Af**

| message and channel | iforest | ocsvm | knn1 | knn5 | pca | lowvar4 | lowvar32 | diag | minor1 | minor8 | minor32 | norm | grid | repeats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 bits, qim delta=0.005 M=2 | 0.500 [0.499, 0.501] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5002] | 0.5000 [0.4998, 0.5002] | 0.5000 [0.4999, 0.5000] | 0.75 [0.74, 0.76] | 0.64 [0.62, 0.66] | 0.60 [0.58, 0.62] | 0.97 [0.96, 0.97] | = | 0.500 [0.499, 0.501] |
| 128 bits, arc eps=0.005 b=10 | 0.5001 [0.4998, 0.5003] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.5000, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.54 [0.52, 0.56] | 0.50 [0.49, 0.51] | 0.50 [0.49, 0.50] | 0.50 [0.50, 0.51] | = | 0.5000 [0.4995, 0.5004] |
| 128 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.97 [0.96, 0.97] | = | 0.500 [0.499, 0.501] |
| 1024 bits, qim delta=0.005 M=2 | 0.500 [0.499, 0.501] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4998, 0.5002] | 0.5000 [0.4996, 0.5003] | 0.5000 [0.4999, 0.5001] | 0.85 [0.84, 0.87] | 0.78 [0.76, 0.79] | 0.74 [0.73, 0.75] | 0.89 [0.88, 0.90] | = | 0.500 [0.499, 0.502] |
| 1024 bits, arc eps=0.005 b=10 | 0.500 [0.499, 0.501] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.4999, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.67 [0.65, 0.69] | 0.57 [0.55, 0.59] | 0.54 [0.52, 0.55] | 0.52 [0.51, 0.53] | = | 0.500 [0.499, 0.501] |
| 1024 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.97 [0.96, 0.97] | = | 0.500 [0.498, 0.502] |
| 8192 bits, qim delta=0.005 M=2 | 0.500 [0.498, 0.502] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4997, 0.5002] | 0.4999 [0.4996, 0.5005] | 0.5000 [0.4999, 0.5001] | 0.88 [0.87, 0.89] | 0.81 [0.80, 0.83] | 0.78 [0.76, 0.80] | 0.85 [0.84, 0.86] | = | 0.500 [0.498, 0.501] |
| 8192 bits, arc eps=0.005 b=10 | 0.500 [0.499, 0.501] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4998, 0.5002] | 0.5000 [0.5000, 0.5000] | 0.77 [0.75, 0.78] | 0.66 [0.64, 0.68] | 0.62 [0.60, 0.63] | 0.55 [0.53, 0.57] | = | 0.500 [0.498, 0.502] |
| 8192 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.97 [0.96, 0.97] | = | 0.500 [0.499, 0.501] |

| message and channel | verdict |
|---|---|
| 128 bits, qim delta=0.005 M=2 | detected by minor1, norm |
| 128 bits, arc eps=0.005 b=10 | not detected; not shown to be at chance for minor1 |
| 128 bits, low-bit k=4 at f32 | detected by norm |
| 1024 bits, qim delta=0.005 M=2 | detected by minor1, minor8, minor32, norm |
| 1024 bits, arc eps=0.005 b=10 | not detected; not shown to be at chance for minor1, minor8, minor32 |
| 1024 bits, low-bit k=4 at f32 | detected by norm |
| 8192 bits, qim delta=0.005 M=2 | detected by minor1, minor8, minor32, norm |
| 8192 bits, arc eps=0.005 b=10 | detected by minor1 |
| 8192 bits, low-bit k=4 at f32 | detected by norm |

Verdicts use the protocol's decision rules at level 0.75 with the bounds corrected for 14 detectors. They speak for these detectors at these sample sizes only.

## 3. Searching a store for the carrier records

A threshold at false-positive rate alpha flags about alpha x M clean records in a store of M. A level is reported only with at least 100 / alpha calibration vectors and as many clean test vectors; not supported here (about 3353 calibration and 5028 test vectors): alpha = 0.01.
A search that tolerates one false alert in a store of 100,000 records needs alpha = 1e-05, and by the same rule 10,000,000 clean calibration vectors of the same model and corpus. No corpus of this study supports that, so no detection rate is given at such a level.

**alpha = 0.05**: the detector and side with the highest detection rate for each row (chosen after the fact: an upper envelope, not one detector's performance), its realised false-positive rate on clean test vectors, the expected hits among the carrier records, and the expected false alerts in a clean store.

| message and channel | records | best detector | detection rate | realised FPR | expected hits | false alerts, M = 100,000 | false alerts, M = 1,000,000 | false alerts, M = 10,000,000 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 128 bits, qim delta=0.005 M=2 | 1 | norm (one-sided) | 0.93 [0.92, 0.95] | 0.049 | 0.93 | 4,894 | 48,945 | 489,448 |
| 128 bits, arc eps=0.005 b=10 | 1 | minor1 (one-sided) | 0.11 [0.09, 0.13] | 0.050 | 0.11 | 5,030 | 50,297 | 502,968 |
| 128 bits, low-bit k=4 at f32 | 1 | norm (one-sided) | 0.93 [0.92, 0.94] | 0.049 | 0.93 | 4,894 | 48,945 | 489,448 |
| 1024 bits, qim delta=0.005 M=2 | 2 | norm (one-sided) | 0.77 [0.74, 0.79] | 0.049 | 1.53 | 4,894 | 48,945 | 489,448 |
| 1024 bits, arc eps=0.005 b=10 | 1 | minor1 (one-sided) | 0.34 [0.30, 0.38] | 0.050 | 0.34 | 5,030 | 50,297 | 502,968 |
| 1024 bits, low-bit k=4 at f32 | 1 | norm (one-sided) | 0.93 [0.92, 0.94] | 0.049 | 0.93 | 4,894 | 48,945 | 489,448 |
| 8192 bits, qim delta=0.005 M=2 | 11 | minor1 (one-sided) | 0.75 [0.72, 0.77] | 0.050 | 8.20 | 5,030 | 50,297 | 502,968 |
| 8192 bits, arc eps=0.005 b=10 | 3 | minor1 (one-sided) | 0.52 [0.49, 0.55] | 0.050 | 1.56 | 5,030 | 50,297 | 502,968 |
| 8192 bits, low-bit k=4 at f32 | 3 | norm (one-sided) | 0.93 [0.92, 0.94] | 0.049 | 2.79 | 4,894 | 48,945 | 489,448 |

No detector separated every carrier record from every clean record for any row.

## 4. Null control

Clean calibration scores against clean test scores (A+; 0.50 when documents are exchangeable).

| | iforest | ocsvm | knn1 | knn5 | pca | lowvar4 | lowvar32 | diag | minor1 | minor8 | minor32 | norm | grid | repeats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *calibration vs test* | 0.50 [0.47, 0.52] | 0.50 [0.47, 0.52] | 0.50 [0.46, 0.52] | 0.49 [0.46, 0.53] | 0.50 [0.47, 0.53] | 0.50 [0.48, 0.52] | 0.50 [0.47, 0.52] | 0.50 [0.47, 0.53] | 0.50 [0.48, 0.52] | 0.50 [0.47, 0.53] | 0.49 [0.47, 0.52] | 0.50 [0.48, 0.51] | 0.50 [0.50, 0.50] | 0.50 [0.50, 0.50] |

Run time: 155 s wall clock with 4 worker(s).
