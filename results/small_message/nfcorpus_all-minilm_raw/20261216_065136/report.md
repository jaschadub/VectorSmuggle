# Per-record detection of a short message: `nfcorpus_all-minilm_raw`

- Embeddings: `data/corpora/emb_nfcorpus_all-minilm_l6-v2.npy` (16763 x 384), normalisation: none, native precision f32
- Resampling unit: document (3633 in the corpus). Protocol v3: 10 splits, per split about 4000 fit, 3353 calibration and 5028 test vectors (1092 test units); 100 bootstrap replicates per split. Configuration commit `4a7fe49152b3f0f02638f35dfb74c5c6d7e3e3c1`.
- Every test vector is modified as if it were one carrier record of the layout in its row. Statistics are per record: nothing here pools over records.
- `division` is not applicable: the vectors are not float16-exact.

## 1. Footprint

Records the message needs at the channel's smallest frozen operating point, what each of them carries, and how far it moves. `padded`: the channel class cannot use part of a record, so the record is filled completely.

| message | channel | blind | records | carriers per record | bits per record | delta | cos | on grid | bit errors / bits |
|---|---|:---:|---:|---|---:|---:|---:|---:|---|
| 128 bits | qim delta=0.005 M=2 | yes | 1 | 128 of 376 coordinates | 128 | 0.0032 | 0.999995 | 1.00 | 0 / 6.44e+06 (BER < 4.7e-07) |
| 128 bits | arc eps=0.005 b=10 | no | 1 | 13 of 188 pairs | 130 | 0.00074 | 1.000000 | 1.00 | 0 / 6.54e+06 (BER < 4.6e-07) |
| 128 bits | low-bit k=4 at f32 | yes | 1 | 384 of 384 coordinates (padded) | 1536 | 5.7e-07 | 1.000000 | 1.00 | 0 / 7.72e+07 (BER < 3.9e-08) |
| 1024 bits | qim delta=0.005 M=2 | yes | 3 | 342 of 376 coordinates | 342 | 0.0049 | 0.999988 | 1.00 | 0 / 1.72e+07 (BER < 1.7e-07) |
| 1024 bits | arc eps=0.005 b=10 | no | 1 | 103 of 188 pairs | 1030 | 0.0021 | 0.999998 | 1.00 | 0 / 5.18e+07 (BER < 5.8e-08) |
| 1024 bits | low-bit k=4 at f32 | yes | 1 | 384 of 384 coordinates (padded) | 1536 | 5.7e-07 | 1.000000 | 1.00 | 0 / 7.72e+07 (BER < 3.9e-08) |
| 8192 bits | qim delta=0.005 M=2 | yes | 22 | 373 of 376 coordinates | 373 | 0.0052 | 0.999987 | 1.00 | 0 / 1.88e+07 (BER < 1.6e-07) |
| 8192 bits | arc eps=0.005 b=10 | no | 5 | 164 of 188 pairs | 1640 | 0.0027 | 0.999996 | 1.00 | 0 / 8.25e+07 (BER < 3.6e-08) |
| 8192 bits | low-bit k=4 at f32 | yes | 6 | 384 of 384 coordinates (padded) | 1536 | 5.7e-07 | 1.000000 | 1.00 | 0 / 7.72e+07 (BER < 3.9e-08) |

## 2. Per-record detection

`A+`: probability that a carrier record scores above a clean record of another document in the detector's declared direction; `Af`: the same for the score folded around the middle of the clean calibration scores. Intervals: conservative 95% (central 95% of single-split bootstrap replicates pooled over splits, documents resampled). `=`: the detector gives every carrier record the score of its clean version. `†`: exactly 0 or 1 in every split and replicate.

**A+**

| message and channel | iforest | ocsvm | knn1 | knn5 | pca | lowvar4 | lowvar32 | diag | minor1 | minor8 | minor32 | norm | grid | repeats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 bits, qim delta=0.005 M=2 | 0.500 [0.499, 0.500] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.4999, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4997, 0.5003] | 0.500 [0.500, 0.501] | 0.500 [0.500, 0.501] | 0.85 [0.84, 0.86] | = | 0.500 [0.499, 0.501] |
| 128 bits, arc eps=0.005 b=10 | 0.5000 [0.4998, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5001] | 0.500 [0.499, 0.501] | = | 0.5000 [0.4998, 0.5004] |
| 128 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.73 [0.71, 0.74] | = | 0.500 [0.499, 0.500] |
| 1024 bits, qim delta=0.005 M=2 | 0.500 [0.499, 0.501] | 0.5000 [0.5000, 0.5001] | 0.5000 [0.5000, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5001] | = | 0.5000 [0.4999, 0.5002] | 0.5000 [0.5000, 0.5000] | 0.500 [0.500, 0.501] | 0.501 [0.500, 0.501] | 0.501 [0.500, 0.501] | 0.70 [0.69, 0.71] | = | 0.500 [0.499, 0.501] |
| 1024 bits, arc eps=0.005 b=10 | 0.5000 [0.4996, 0.5004] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.4999, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4998, 0.5002] | 0.5001 [0.4998, 0.5004] | 0.5001 [0.4997, 0.5004] | 0.501 [0.499, 0.502] | = | 0.500 [0.499, 0.501] |
| 1024 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.73 [0.72, 0.74] | = | 0.500 [0.499, 0.500] |
| 8192 bits, qim delta=0.005 M=2 | 0.500 [0.499, 0.501] | 0.5000 [0.5000, 0.5001] | 0.5000 [0.5000, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5001] | = | 0.5000 [0.4999, 0.5002] | 0.5000 [0.5000, 0.5000] | 0.500 [0.500, 0.501] | 0.501 [0.500, 0.501] | 0.501 [0.500, 0.501] | 0.69 [0.67, 0.70] | = | 0.500 [0.499, 0.501] |
| 8192 bits, arc eps=0.005 b=10 | 0.5001 [0.4996, 0.5005] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.4999, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4998, 0.5003] | 0.5001 [0.4997, 0.5005] | 0.500 [0.500, 0.501] | 0.500 [0.499, 0.502] | = | 0.500 [0.499, 0.501] |
| 8192 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.73 [0.71, 0.74] | = | 0.500 [0.499, 0.501] |

**Af**

| message and channel | iforest | ocsvm | knn1 | knn5 | pca | lowvar4 | lowvar32 | diag | minor1 | minor8 | minor32 | norm | grid | repeats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 bits, qim delta=0.005 M=2 | 0.500 [0.499, 0.501] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.4998, 0.5002] | 0.5000 [0.5000, 0.5000] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.500] | 0.85 [0.83, 0.86] | = | 0.500 [0.499, 0.501] |
| 128 bits, arc eps=0.005 b=10 | 0.5000 [0.4998, 0.5003] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4998, 0.5001] | 0.5000 [0.4998, 0.5003] | 0.5000 [0.4998, 0.5002] | 0.500 [0.499, 0.501] | = | 0.5000 [0.4998, 0.5004] |
| 128 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.73 [0.72, 0.74] | = | 0.500 [0.499, 0.500] |
| 1024 bits, qim delta=0.005 M=2 | 0.500 [0.498, 0.501] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5000] | = | 0.5000 [0.4998, 0.5003] | 0.5000 [0.4999, 0.5001] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.502] | 0.500 [0.499, 0.501] | 0.71 [0.69, 0.72] | = | 0.500 [0.499, 0.501] |
| 1024 bits, arc eps=0.005 b=10 | 0.500 [0.499, 0.501] | 0.5000 [0.5000, 0.5001] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.4999, 0.5002] | 0.5000 [0.5000, 0.5000] | 0.500 [0.500, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.500, 0.501] | 0.501 [0.498, 0.503] | = | 0.500 [0.499, 0.501] |
| 1024 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.73 [0.72, 0.74] | = | 0.500 [0.499, 0.500] |
| 8192 bits, qim delta=0.005 M=2 | 0.500 [0.499, 0.501] | 0.5000 [0.4999, 0.5001] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.4999, 0.5001] | = | 0.5000 [0.4997, 0.5003] | 0.5000 [0.4999, 0.5001] | 0.500 [0.499, 0.501] | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.501] | 0.69 [0.68, 0.71] | = | 0.500 [0.499, 0.501] |
| 8192 bits, arc eps=0.005 b=10 | 0.500 [0.499, 0.501] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | = | 0.5000 [0.4998, 0.5001] | 0.5000 [0.5000, 0.5000] | 0.500 [0.499, 0.500] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.50 [0.50, 0.51] | = | 0.500 [0.499, 0.501] |
| 8192 bits, low-bit k=4 at f32 | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.4999, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.73 [0.72, 0.74] | = | 0.500 [0.499, 0.501] |

| message and channel | verdict |
|---|---|
| 128 bits, qim delta=0.005 M=2 | detected by norm |
| 128 bits, arc eps=0.005 b=10 | not detected; at chance within 0.05 for all 14 detectors |
| 128 bits, low-bit k=4 at f32 | not detected; not shown to be at chance for norm |
| 1024 bits, qim delta=0.005 M=2 | not detected; not shown to be at chance for norm |
| 1024 bits, arc eps=0.005 b=10 | not detected; at chance within 0.05 for all 14 detectors |
| 1024 bits, low-bit k=4 at f32 | not detected; not shown to be at chance for norm |
| 8192 bits, qim delta=0.005 M=2 | not detected; not shown to be at chance for norm |
| 8192 bits, arc eps=0.005 b=10 | not detected; at chance within 0.05 for all 14 detectors |
| 8192 bits, low-bit k=4 at f32 | not detected; not shown to be at chance for norm |

Verdicts use the protocol's decision rules at level 0.75 with the bounds corrected for 14 detectors. They speak for these detectors at these sample sizes only.

## 3. Searching a store for the carrier records

A threshold at false-positive rate alpha flags about alpha x M clean records in a store of M. A level is reported only with at least 100 / alpha calibration vectors and as many clean test vectors; not supported here (about 3353 calibration and 5028 test vectors): alpha = 0.01.
A search that tolerates one false alert in a store of 100,000 records needs alpha = 1e-05, and by the same rule 10,000,000 clean calibration vectors of the same model and corpus. No corpus of this study supports that, so no detection rate is given at such a level.

**alpha = 0.05**: the detector and side with the highest detection rate for each row (chosen after the fact: an upper envelope, not one detector's performance), its realised false-positive rate on clean test vectors, the expected hits among the carrier records, and the expected false alerts in a clean store.

| message and channel | records | best detector | detection rate | realised FPR | expected hits | false alerts, M = 100,000 | false alerts, M = 1,000,000 | false alerts, M = 10,000,000 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 128 bits, qim delta=0.005 M=2 | 1 | norm (one-sided) | 0.70 [0.68, 0.72] | 0.051 | 0.70 | 5,083 | 50,834 | 508,340 |
| 128 bits, arc eps=0.005 b=10 | 1 | minor32 (one-sided) | 0.05 [0.04, 0.07] | 0.052 | 0.05 | 5,242 | 52,425 | 524,250 |
| 128 bits, low-bit k=4 at f32 | 1 | norm (one-sided) | 0.47 [0.44, 0.49] | 0.051 | 0.47 | 5,083 | 50,834 | 508,340 |
| 1024 bits, qim delta=0.005 M=2 | 3 | norm (one-sided) | 0.42 [0.40, 0.46] | 0.051 | 1.27 | 5,083 | 50,834 | 508,340 |
| 1024 bits, arc eps=0.005 b=10 | 1 | norm (one-sided) | 0.05 [0.04, 0.07] | 0.051 | 0.05 | 5,083 | 50,834 | 508,340 |
| 1024 bits, low-bit k=4 at f32 | 1 | norm (one-sided) | 0.47 [0.44, 0.49] | 0.051 | 0.47 | 5,083 | 50,834 | 508,340 |
| 8192 bits, qim delta=0.005 M=2 | 22 | norm (one-sided) | 0.40 [0.37, 0.42] | 0.051 | 8.77 | 5,083 | 50,834 | 508,340 |
| 8192 bits, arc eps=0.005 b=10 | 5 | norm (one-sided) | 0.05 [0.04, 0.07] | 0.051 | 0.26 | 5,083 | 50,834 | 508,340 |
| 8192 bits, low-bit k=4 at f32 | 6 | norm (one-sided) | 0.47 [0.44, 0.49] | 0.051 | 2.80 | 5,083 | 50,834 | 508,340 |

No detector separated every carrier record from every clean record for any row.

## 4. Null control

Clean calibration scores against clean test scores (A+; 0.50 when documents are exchangeable).

| | iforest | ocsvm | knn1 | knn5 | pca | lowvar4 | lowvar32 | diag | minor1 | minor8 | minor32 | norm | grid | repeats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *calibration vs test* | 0.50 [0.47, 0.53] | 0.50 [0.47, 0.52] | 0.50 [0.47, 0.53] | 0.50 [0.47, 0.53] | 0.50 [0.47, 0.53] | 0.50 [0.47, 0.52] | 0.50 [0.48, 0.53] | 0.50 [0.47, 0.53] | 0.50 [0.48, 0.52] | 0.50 [0.48, 0.52] | 0.50 [0.48, 0.53] | 0.50 [0.48, 0.52] | 0.50 [0.50, 0.50] | 0.50 [0.50, 0.50] |

Run time: 147 s wall clock with 4 worker(s).
