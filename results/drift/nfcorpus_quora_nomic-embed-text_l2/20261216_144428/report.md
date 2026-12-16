# Benign drift: `nfcorpus_quora_nomic-embed-text_l2`

- Question: how often do detectors fitted and calibrated on clean vectors flag *clean* vectors of documents, topics or a corpus they were not calibrated on? No vector in a drift row is modified.
- Normalisation: l2, stored as f32. Modified vectors (context rows only) are stored as f32.
- Protocol v3: 10 splits per fit configuration, fit / calibration / reference = 50% / 20% / 30% of the records left after the drift set is put aside (for `nfcorpus` about 4000 / 2933 / 4399 vectors); 100 bootstrap replicates per split. Configuration commit `bdb5b00611d19cdeb2a275c6c138b9e57a4978b1`.
- Rungs. `documents`: random documents holding 0.125 of the records are put aside (the baseline; nothing drifts). `topics`: one topic cluster is put aside, each in turn (k-means with k = 8, seed 0, 10 restarts, on the L2-normalised mean direction of every unit; fewer clusters when a corpus has fewer than 3 units per cluster). `long`, `short`: the detectors are fitted and calibrated on chunks of at least 150 characters and score the long and the short chunks of the `documents` hold-out (`long` is the control). `corpus`: the whole other corpus under the same model; it changes domain, register and chunk length at once, so it is an upper bound on the cost of drift and not its typical value.
- `A+`: probability that a drifted (or modified) vector scores above a clean reference vector in the detector's declared direction. `Af`: the same for the score folded around the middle of the clean calibration scores. 0.5 means no difference for both.
- Intervals: 95%, from the pooled split x document bootstrap of the protocol; the units of the reference fold, of the calibration fold and of the drift set are redrawn in every replicate. With fewer than 30 units no interval and no decision is given, and the spread over splits is shown instead.
- `division` is not applicable: the vectors are not float16-exact.

## 0. Corpora

| corpus | file | vectors | dim | units | native precision | norm | chunk length (median characters) | short chunks |
|---|---|---:|---:|---|---|---:|---:|---:|
| `nfcorpus` | `data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy` | 16763 | 768 | 3633 x document | f32 | 1 ± 1.69e-09 | 503 | 24.1% |
| `quora` | `data/corpora/emb_quora_nomic-embed-text_latest.npy` | 10002 | 768 | 8394 x near-duplicate cluster (single linkage, cosine >= 0.9) | f32 | 1 ± 1.70e-09 | 52 | 98.5% |

- Topic clusters of `nfcorpus`: records per cluster 2700, 2636, 2605, 2151, 1928, 1725, 1592, 1426; units per cluster 585, 540, 536, 483, 424, 400, 362, 303.
- Topic clusters of `quora`: records per cluster 1746, 1692, 1190, 1142, 1131, 1094, 1068, 939; units per cluster 1516, 1463, 932, 970, 958, 963, 841, 751.

## 1. Detectors fitted and calibrated on `nfcorpus`

### 1.1 Sizes

Means over splits. The reference fold is the clean in-distribution set every drift set and every modification is compared with.

| rung | splits | fit | calibration (units) | reference (units) | drifted clean vectors (units) | re-calibration / test |
|---|---:|---:|---:|---:|---:|---:|
| documents | 10 | 4000 | 2933 (635) | 4399 (953) | 2097 (455) | 1050 / 1047 |
| topics/1 | 10 | 4000 | 2812 (610) | 4219 (911) | 2700 (585) | 1351 / 1349 |
| topics/2 | 10 | 4000 | 2825 (617) | 4237 (929) | 2636 (540) | 1320 / 1316 |
| topics/3 | 10 | 4000 | 2832 (618) | 4248 (931) | 2605 (536) | 1305 / 1300 |
| topics/4 | 10 | 4000 | 2921 (632) | 4384 (941) | 2151 (483) | 1079 / 1072 |
| topics/5 | 10 | 4000 | 2966 (638) | 4450 (963) | 1928 (424) | 966 / 962 |
| topics/6 | 10 | 4000 | 3007 (644) | 4512 (974) | 1725 (400) | 867 / 858 |
| topics/7 | 10 | 4000 | 3034 (655) | 4551 (978) | 1592 (362) | 798 / 794 |
| topics/8 | 10 | 4000 | 3067 (666) | 4601 (997) | 1426 (303) | 714 / 712 |
| long | 10 | 4000 | 2226 (636) | 3339 (946) | 1594 (455) | 798 / 796 |
| short | 10 | 4000 | 2226 (636) | 3339 (946) | 503 (420) | 252 / 251 |
| corpus | 10 | 4000 | 2933 (635) | 4399 (953) | 10002 (8394) | 5001 / 5001 |

### 1.2 Realised false-positive rate on clean drifted vectors

Share of clean vectors beyond the conformal threshold of the calibration fold: rate (flagged / scored, summed over the splits; a drifted vector is scored once per split) [95% interval from the pooled split x document bootstrap, threshold recomputed in every replicate], or (smallest–largest split) where a set has too few units for an interval. `n/s`: fewer than 100 / alpha vectors in the calibration fold or in the scored set (sizes in 1.1); for the topic clusters the number of clusters that support the level is given. The reference column is the same rate on the in-distribution reference fold of the `documents` fits.

**alpha = 0.05, one-sided threshold**

| detector | reference (in distribution) | new documents | held-out topic cluster: median (range) over 8 | long chunks of new documents (fitted on long chunks) | short chunks of new documents (fitted on long chunks) | other corpus `quora` |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 5.0% (2219/43992) [3.6%, 6.7%] | 5.1% (1073/20972) [3.6%, 7.4%] | 4.7% (2.4%–19.2%); 4 of 8 clusters | n/s | n/s | 94.2% (94202/100020) [92.3%, 95.8%] |
| ocsvm | 5.1% (2225/43992) [2.9%, 6.7%] | 5.1% (1071/20972) [3.5%, 6.9%] | 5.7% (2.4%–23.4%); 4 of 8 clusters | n/s | n/s | 98.5% (98568/100020) [97.9%, 99.0%] |
| knn1 | 4.9% (2150/43992) [3.0%, 7.0%] | 4.9% (1027/20972) [3.0%, 7.2%] | 7.9% (2.4%–25.3%); 4 of 8 clusters | n/s | n/s | 98.1% (98122/100020) [97.4%, 98.6%] |
| knn5 | 4.9% (2152/43992) [2.9%, 6.9%] | 4.9% (1019/20972) [2.9%, 7.0%] | 6.9% (1.9%–27.7%); 4 of 8 clusters | n/s | n/s | 98.7% (98685/100020) [98.0%, 99.1%] |
| pca | 5.0% (2192/43992) [3.1%, 6.9%] | 4.9% (1020/20972) [3.4%, 6.9%] | 5.9% (2.0%–24.2%); 4 of 8 clusters | n/s | n/s | 99.0% (99055/100020) [98.6%, 99.4%] |
| lowvar4 | 4.7% (2085/43992) [3.2%, 6.5%] | 4.7% (990/20972) [3.2%, 6.6%] | 5.3% (3.2%–7.9%); 4 of 8 clusters | n/s | n/s | 18.3% (18268/100020) [14.9%, 21.5%] |
| lowvar32 | 4.9% (2165/43992) [3.7%, 6.4%] | 4.7% (986/20972) [3.4%, 6.1%] | 6.3% (3.4%–10.6%); 4 of 8 clusters | n/s | n/s | 41.1% (41094/100020) [36.5%, 46.2%] |
| diag | 5.0% (2183/43992) [3.4%, 6.8%] | 5.0% (1058/20972) [3.4%, 7.1%] | 3.8% (1.0%–23.9%); 4 of 8 clusters | n/s | n/s | 98.6% (98612/100020) [98.1%, 99.1%] |
| minor1 | 5.0% (2210/43992) [3.7%, 6.6%] | 5.3% (1111/20972) [3.7%, 6.9%] | 6.0% (4.4%–10.8%); 4 of 8 clusters | n/s | n/s | 35.9% (35873/100020) [30.5%, 50.3%] |
| minor8 | 5.0% (2178/43992) [3.6%, 6.5%] | 5.0% (1041/20972) [3.2%, 6.7%] | 5.5% (3.5%–12.9%); 4 of 8 clusters | n/s | n/s | 70.3% (70323/100020) [65.1%, 76.1%] |
| minor32 | 4.9% (2147/43992) [3.5%, 6.7%] | 4.8% (1006/20972) [3.1%, 6.9%] | 5.3% (2.5%–16.2%); 4 of 8 clusters | n/s | n/s | 89.7% (89701/100020) [87.1%, 92.1%] |
| norm | 5.0% (2221/43992) [3.7%, 6.2%] | 4.9% (1028/20972) [3.5%, 6.5%] | 5.1% (4.9%–5.8%); 4 of 8 clusters | n/s | n/s | 4.9% (4935/100020) [3.8%, 5.9%] |
| grid | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/20972) [0.0%, 0.0%] | 0.0% (0.0%–0.0%); 4 of 8 clusters | n/s | n/s | 0.0% (0/100020) [0.0%, 0.0%] |
| repeats | 0.4% (174/43992) [0.2%, 0.6%] | 0.4% (79/20972) [0.0%, 0.7%] | 0.4% (0.3%–0.5%); 4 of 8 clusters | n/s | n/s | 0.5% (480/100020) [0.4%, 0.6%] |

**alpha = 0.05, two-sided threshold**

| detector | reference (in distribution) | new documents | held-out topic cluster: median (range) over 8 | long chunks of new documents (fitted on long chunks) | short chunks of new documents (fitted on long chunks) | other corpus `quora` |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 4.9% (2158/43992) [3.5%, 6.5%] | 5.0% (1055/20972) [3.4%, 7.0%] | 4.0% (3.7%–11.6%); 4 of 8 clusters | n/s | n/s | 89.3% (89313/100020) [84.1%, 92.4%] |
| ocsvm | 5.1% (2243/43992) [3.7%, 6.8%] | 4.9% (1025/20972) [3.1%, 7.0%] | 4.5% (2.7%–14.8%); 4 of 8 clusters | n/s | n/s | 97.3% (97306/100020) [96.2%, 98.1%] |
| knn1 | 5.1% (2263/43992) [3.3%, 7.7%] | 5.3% (1106/20972) [3.0%, 8.0%] | 4.0% (1.2%–15.2%); 4 of 8 clusters | n/s | n/s | 96.8% (96810/100020) [95.8%, 97.6%] |
| knn5 | 5.1% (2261/43992) [3.6%, 7.4%] | 5.1% (1061/20972) [3.1%, 8.0%] | 3.2% (1.1%–17.6%); 4 of 8 clusters | n/s | n/s | 97.5% (97568/100020) [96.6%, 98.3%] |
| pca | 5.3% (2328/43992) [3.4%, 7.5%] | 5.1% (1071/20972) [3.2%, 7.3%] | 3.5% (1.5%–14.6%); 4 of 8 clusters | n/s | n/s | 98.1% (98162/100020) [97.4%, 98.7%] |
| lowvar4 | 4.9% (2157/43992) [3.3%, 6.6%] | 4.7% (983/20972) [3.1%, 6.9%] | 4.9% (4.4%–6.2%); 4 of 8 clusters | n/s | n/s | 13.1% (13150/100020) [10.3%, 15.9%] |
| lowvar32 | 5.2% (2281/43992) [3.5%, 6.9%] | 4.8% (1004/20972) [3.2%, 6.6%] | 5.3% (4.3%–6.8%); 4 of 8 clusters | n/s | n/s | 29.4% (29368/100020) [24.0%, 34.9%] |
| diag | 5.1% (2230/43992) [3.6%, 7.0%] | 4.7% (977/20972) [3.0%, 6.9%] | 3.4% (2.3%–14.3%); 4 of 8 clusters | n/s | n/s | 97.5% (97508/100020) [96.5%, 98.1%] |
| minor1 | 4.8% (2126/43992) [3.7%, 6.1%] | 4.9% (1032/20972) [3.5%, 6.6%] | 5.2% (4.6%–8.6%); 4 of 8 clusters | n/s | n/s | 29.7% (29712/100020) [24.1%, 42.2%] |
| minor8 | 5.1% (2224/43992) [3.5%, 6.7%] | 4.8% (1007/20972) [3.4%, 6.6%] | 4.5% (3.7%–8.0%); 4 of 8 clusters | n/s | n/s | 59.2% (59193/100020) [52.4%, 67.6%] |
| minor32 | 5.0% (2191/43992) [3.8%, 6.2%] | 5.0% (1046/20972) [3.6%, 6.7%] | 3.9% (3.0%–9.9%); 4 of 8 clusters | n/s | n/s | 82.1% (82115/100020) [77.1%, 86.0%] |
| norm | 5.1% (2252/43992) [3.6%, 6.8%] | 5.0% (1054/20972) [3.6%, 6.5%] | 5.0% (4.2%–5.6%); 4 of 8 clusters | n/s | n/s | 5.0% (4968/100020) [3.9%, 6.2%] |
| grid | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/20972) [0.0%, 0.0%] | 0.0% (0.0%–0.0%); 4 of 8 clusters | n/s | n/s | 0.0% (0/100020) [0.0%, 0.0%] |
| repeats | 0.4% (174/43992) [0.2%, 0.6%] | 0.4% (79/20972) [0.0%, 0.7%] | 0.4% (0.3%–0.5%); 4 of 8 clusters | n/s | n/s | 0.5% (480/100020) [0.4%, 0.6%] |

**alpha = 0.01**: not supported for any rung (needs 10000 calibration vectors and as many drifted ones; the calibration fold has about 2933).

### 1.3 Score shift: clean drifted vectors against the clean reference fold

0.5: the detector does not tell the drifted clean vectors from the reference ones. `A+` above 0.5: drifted clean vectors score as more anomalous. `=`: the detector gives every vector of both sets the same score. `†`: every pair is ordered the same way in every replicate. The first column is the protocol's null control (calibration fold against reference fold), which shows how much documents of one population differ from each other.

**A+**

| detector | calibration vs reference | new documents | held-out topic cluster: median (range) over 8 | long chunks of new documents (fitted on long chunks) | short chunks of new documents (fitted on long chunks) | other corpus `quora` |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 0.499 [0.471, 0.523] | 0.506 [0.476, 0.536] | 0.572 (0.348–0.731) | 0.504 [0.471, 0.535] | 0.726 [0.690, 0.756] | 0.988 [0.984, 0.991] |
| ocsvm | 0.499 [0.476, 0.525] | 0.506 [0.474, 0.533] | 0.537 (0.377–0.756) | 0.509 [0.477, 0.544] | 0.822 [0.787, 0.849] | 0.996 [0.995, 0.997] |
| knn1 | 0.492 [0.456, 0.529] | 0.499 [0.465, 0.534] | 0.692 (0.517–0.804) | 0.496 [0.458, 0.532] | 0.623 [0.578, 0.663] | 0.996 [0.995, 0.997] |
| knn5 | 0.494 [0.459, 0.528] | 0.495 [0.459, 0.530] | 0.708 (0.469–0.829) | 0.495 [0.457, 0.530] | 0.671 [0.633, 0.708] | 0.997 [0.996, 0.998] |
| pca | 0.496 [0.466, 0.525] | 0.499 [0.469, 0.531] | 0.655 (0.367–0.769) | 0.502 [0.466, 0.533] | 0.798 [0.765, 0.828] | 0.998 [0.997, 0.998] |
| lowvar4 | 0.495 [0.463, 0.526] | 0.499 [0.470, 0.532] | 0.518 (0.459–0.563) | 0.491 [0.459, 0.524] | 0.546 [0.507, 0.582] | 0.665 [0.645, 0.693] |
| lowvar32 | 0.500 [0.463, 0.525] | 0.496 [0.467, 0.521] | 0.547 (0.454–0.614) | 0.497 [0.467, 0.528] | 0.606 [0.568, 0.644] | 0.851 [0.837, 0.866] |
| diag | 0.498 [0.464, 0.527] | 0.504 [0.471, 0.538] | 0.589 (0.343–0.780) | 0.506 [0.469, 0.544] | 0.773 [0.739, 0.805] | 0.997 [0.996, 0.998] |
| minor1 | 0.501 [0.482, 0.520] | 0.501 [0.479, 0.522] | 0.521 (0.475–0.566) | 0.501 [0.473, 0.528] | 0.748 [0.708, 0.779] | 0.730 [0.699, 0.787] |
| minor8 | 0.499 [0.477, 0.520] | 0.502 [0.474, 0.529] | 0.568 (0.458–0.648) | 0.503 [0.480, 0.526] | 0.747 [0.720, 0.777] | 0.932 [0.922, 0.949] |
| minor32 | 0.497 [0.474, 0.522] | 0.501 [0.474, 0.534] | 0.591 (0.442–0.702) | 0.499 [0.472, 0.526] | 0.765 [0.740, 0.792] | 0.980 [0.976, 0.983] |
| norm | 0.499 [0.477, 0.517] | 0.499 [0.479, 0.520] | 0.498 (0.486–0.515) | 0.499 [0.477, 0.521] | 0.491 [0.458, 0.521] | 0.503 [0.489, 0.516] |
| grid | 0.500 [0.500, 0.500] | = | 0.500 (0.500–0.500) | = | = | = |
| repeats | 0.500 [0.498, 0.502] | 0.500 [0.498, 0.502] | 0.500 (0.499–0.501) | 0.500 [0.497, 0.502] | 0.500 [0.497, 0.504] | 0.500 [0.499, 0.502] |

**Af**

| detector | new documents | held-out topic cluster: median (range) over 8 | long chunks of new documents (fitted on long chunks) | short chunks of new documents (fitted on long chunks) | other corpus `quora` |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.476, 0.526] | 0.494 (0.474–0.593) | 0.502 [0.475, 0.530] | 0.596 [0.556, 0.645] | 0.976 [0.969, 0.982] |
| ocsvm | 0.494 [0.468, 0.519] | 0.509 (0.474–0.628) | 0.500 [0.469, 0.526] | 0.713 [0.666, 0.759] | 0.993 [0.991, 0.995] |
| knn1 | 0.495 [0.462, 0.522] | 0.569 (0.390–0.701) | 0.496 [0.466, 0.523] | 0.570 [0.526, 0.614] | 0.992 [0.989, 0.994] |
| knn5 | 0.499 [0.468, 0.530] | 0.565 (0.384–0.700) | 0.501 [0.474, 0.530] | 0.594 [0.549, 0.640] | 0.994 [0.991, 0.996] |
| pca | 0.498 [0.474, 0.521] | 0.508 (0.435–0.632) | 0.504 [0.477, 0.533] | 0.694 [0.644, 0.736] | 0.996 [0.994, 0.997] |
| lowvar4 | 0.497 [0.473, 0.526] | 0.500 (0.487–0.521) | 0.495 [0.469, 0.520] | 0.505 [0.467, 0.546] | 0.582 [0.560, 0.598] |
| lowvar32 | 0.499 [0.479, 0.520] | 0.501 (0.488–0.521) | 0.500 [0.477, 0.524] | 0.521 [0.486, 0.555] | 0.742 [0.719, 0.762] |
| diag | 0.496 [0.471, 0.520] | 0.489 (0.453–0.639) | 0.503 [0.480, 0.528] | 0.637 [0.592, 0.684] | 0.994 [0.992, 0.996] |
| minor1 | 0.505 [0.482, 0.527] | 0.509 (0.485–0.541) | 0.502 [0.477, 0.526] | 0.695 [0.659, 0.727] | 0.686 [0.659, 0.752] |
| minor8 | 0.498 [0.480, 0.515] | 0.499 (0.486–0.550) | 0.499 [0.479, 0.521] | 0.647 [0.606, 0.685] | 0.879 [0.862, 0.902] |
| minor32 | 0.500 [0.483, 0.519] | 0.493 (0.470–0.564) | 0.508 [0.485, 0.530] | 0.645 [0.604, 0.681] | 0.961 [0.952, 0.967] |
| norm | 0.499 [0.480, 0.519] | 0.499 (0.490–0.516) | 0.502 [0.478, 0.525] | 0.489 [0.457, 0.519] | 0.501 [0.489, 0.513] |
| grid | = | 0.500 (0.500–0.500) | = | = | = |
| repeats | 0.500 [0.498, 0.502] | 0.500 (0.499–0.501) | 0.500 [0.497, 0.502] | 0.500 [0.497, 0.504] | 0.500 [0.499, 0.502] |

**The protocol's decision rules applied to the drift alone** (`separated at 0.75`: the rule that calls a modification detected holds for clean drifted vectors; `within 0.05 of 0.5`: both 95% intervals lie inside that margin; `undecided`: neither; clusters with too few units for intervals are not counted)

| detector | new documents | held-out topic cluster: number of clusters | long chunks of new documents (fitted on long chunks) | short chunks of new documents (fitted on long chunks) | other corpus `quora` |
|---|---:|---:|---:|---:|---:|
| iforest | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| ocsvm | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 2 of 8 | within 0.05 of 0.5 | separated at 0.75 (plus) | separated at 0.75 (plus) |
| knn1 | within 0.05 of 0.5 | separated at 0.75: 2 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| knn5 | within 0.05 of 0.5 | separated at 0.75: 2 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| pca | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | separated at 0.75 (plus) | separated at 0.75 (plus) |
| lowvar4 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 2 of 8 | within 0.05 of 0.5 | undecided | undecided |
| lowvar32 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 2 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| diag | within 0.05 of 0.5 | separated at 0.75: 1 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| minor1 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 5 of 8 | within 0.05 of 0.5 | undecided | undecided |
| minor8 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 2 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| minor32 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 1 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| norm | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | within 0.05 of 0.5 | within 0.05 of 0.5 | within 0.05 of 0.5 |
| grid | = | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | = | = | = |
| repeats | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | within 0.05 of 0.5 | within 0.05 of 0.5 | within 0.05 of 0.5 |

### 1.4 Topic clusters one by one

Each cluster is held out in turn; the detectors see none of its documents. Cells of the first table: A+ of the cluster's clean vectors against the reference fold.

| cluster | `iforest` | `ocsvm` | `knn1` | `knn5` | `pca` | `lowvar4` | `lowvar32` | `diag` | `minor1` | `minor8` | `minor32` | `norm` | `grid` | `repeats` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| topics/1 (2700 vectors, 585 units) | 0.473 [0.439, 0.505] | 0.481 [0.452, 0.514] | 0.572 [0.545, 0.600] | 0.534 [0.509, 0.560] | 0.468 [0.446, 0.492] | 0.508 [0.465, 0.543] | 0.481 [0.456, 0.504] | 0.423 [0.399, 0.449] | 0.516 [0.498, 0.536] | 0.496 [0.473, 0.518] | 0.499 [0.479, 0.521] | 0.515 [0.499, 0.531] | = | 0.499 [0.498, 0.501] |
| topics/2 (2636 vectors, 540 units) | 0.731 [0.696, 0.768] | 0.756 [0.732, 0.779] | 0.780 [0.756, 0.805] | 0.800 [0.773, 0.824] | 0.769 [0.745, 0.788] | 0.551 [0.525, 0.581] | 0.614 [0.585, 0.640] | 0.780 [0.758, 0.799] | 0.566 [0.547, 0.590] | 0.648 [0.626, 0.670] | 0.702 [0.677, 0.723] | 0.498 [0.482, 0.514] | = | 0.500 [0.498, 0.501] |
| topics/3 (2605 vectors, 536 units) | 0.451 [0.408, 0.500] | 0.485 [0.438, 0.518] | 0.580 [0.549, 0.611] | 0.538 [0.502, 0.572] | 0.492 [0.461, 0.518] | 0.459 [0.434, 0.500] | 0.506 [0.481, 0.533] | 0.419 [0.391, 0.445] | 0.482 [0.460, 0.500] | 0.481 [0.456, 0.507] | 0.467 [0.437, 0.492] | 0.506 [0.489, 0.522] | = | 0.501 [0.498, 0.502] |
| topics/4 (2151 vectors, 483 units) | 0.564 [0.533, 0.615] | 0.555 [0.528, 0.584] | 0.691 [0.660, 0.724] | 0.706 [0.676, 0.737] | 0.647 [0.619, 0.675] | 0.507 [0.483, 0.533] | 0.560 [0.532, 0.584] | 0.590 [0.561, 0.621] | 0.525 [0.504, 0.547] | 0.556 [0.530, 0.579] | 0.573 [0.543, 0.599] | 0.502 [0.486, 0.519] | = | 0.500 [0.498, 0.501] |
| topics/5 (1928 vectors, 424 units) | 0.579 [0.543, 0.615] | 0.518 [0.492, 0.548] | 0.752 [0.715, 0.783] | 0.770 [0.741, 0.796] | 0.689 [0.665, 0.713] | 0.563 [0.537, 0.585] | 0.543 [0.519, 0.566] | 0.587 [0.562, 0.611] | 0.515 [0.493, 0.537] | 0.579 [0.556, 0.613] | 0.608 [0.586, 0.631] | 0.493 [0.475, 0.510] | = | 0.501 [0.499, 0.503] |
| topics/6 (1725 vectors, 400 units) | 0.690 [0.653, 0.729] | 0.653 [0.625, 0.681] | 0.804 [0.778, 0.830] | 0.829 [0.807, 0.856] | 0.764 [0.740, 0.795] | 0.539 [0.511, 0.568] | 0.576 [0.555, 0.598] | 0.729 [0.706, 0.753] | 0.532 [0.510, 0.557] | 0.639 [0.613, 0.668] | 0.684 [0.658, 0.709] | 0.491 [0.472, 0.508] | = | 0.500 [0.498, 0.502] |
| topics/7 (1592 vectors, 362 units) | 0.615 [0.566, 0.668] | 0.594 [0.562, 0.627] | 0.693 [0.655, 0.729] | 0.711 [0.678, 0.741] | 0.664 [0.635, 0.691] | 0.528 [0.500, 0.558] | 0.552 [0.526, 0.579] | 0.641 [0.614, 0.667] | 0.538 [0.510, 0.566] | 0.580 [0.556, 0.605] | 0.613 [0.589, 0.636] | 0.498 [0.481, 0.514] | = | 0.499 [0.497, 0.501] |
| topics/8 (1426 vectors, 303 units) | 0.348 [0.298, 0.389] | 0.377 [0.339, 0.407] | 0.517 [0.480, 0.554] | 0.469 [0.433, 0.509] | 0.367 [0.334, 0.401] | 0.461 [0.419, 0.504] | 0.454 [0.424, 0.487] | 0.343 [0.313, 0.371] | 0.475 [0.452, 0.498] | 0.458 [0.422, 0.494] | 0.442 [0.417, 0.465] | 0.486 [0.469, 0.504] | = | 0.500 [0.498, 0.502] |

Realised false-positive rate at alpha = 0.05, one-sided threshold:

| cluster | `iforest` | `ocsvm` | `knn1` | `knn5` | `pca` | `lowvar4` | `lowvar32` | `diag` | `minor1` | `minor8` | `minor32` | `norm` | `grid` | `repeats` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| topics/1 | 3.4% (906/27000) [1.9%, 5.7%] | 4.1% (1097/27000) [2.5%, 5.8%] | 4.2% (1124/27000) [2.5%, 6.1%] | 3.5% (945/27000) [2.2%, 5.2%] | 4.0% (1070/27000) [2.4%, 5.6%] | 4.9% (1327/27000) [2.7%, 7.2%] | 3.4% (930/27000) [2.3%, 4.8%] | 2.2% (594/27000) [1.3%, 3.3%] | 5.5% (1475/27000) [3.8%, 7.3%] | 4.9% (1315/27000) [3.2%, 6.9%] | 4.6% (1233/27000) [3.2%, 6.1%] | 4.9% (1326/27000) [3.9%, 6.3%] | 0.0% (0/27000) [0.0%, 0.0%] | 0.3% (80/27000) [0.1%, 0.5%] |
| topics/2 | 19.2% (5061/26360) [14.0%, 25.3%] | 23.4% (6161/26360) [19.2%, 28.4%] | 25.3% (6659/26360) [20.0%, 31.2%] | 27.7% (7306/26360) [22.5%, 33.5%] | 24.2% (6391/26360) [18.8%, 29.3%] | 7.9% (2086/26360) [5.4%, 10.3%] | 10.6% (2805/26360) [7.8%, 13.4%] | 23.9% (6301/26360) [18.4%, 29.1%] | 10.8% (2840/26360) [8.5%, 13.1%] | 12.9% (3407/26360) [10.1%, 16.4%] | 16.2% (4281/26360) [13.3%, 20.0%] | 5.8% (1518/26360) [4.4%, 7.1%] | 0.0% (0/26360) [0.0%, 0.0%] | 0.3% (90/26360) [0.1%, 0.6%] |
| topics/3 | 2.4% (638/26050) [1.2%, 3.9%] | 2.4% (634/26050) [1.3%, 3.7%] | 2.4% (637/26050) [1.2%, 4.2%] | 1.9% (485/26050) [1.0%, 3.2%] | 2.0% (517/26050) [1.1%, 3.1%] | 3.2% (824/26050) [1.9%, 6.3%] | 4.8% (1242/26050) [3.4%, 6.1%] | 1.0% (251/26050) [0.5%, 1.6%] | 4.4% (1141/26050) [3.0%, 6.3%] | 3.5% (913/26050) [2.2%, 5.1%] | 2.5% (643/26050) [1.4%, 4.0%] | 4.9% (1266/26050) [3.4%, 6.4%] | 0.0% (0/26050) [0.0%, 0.0%] | 0.5% (130/26050) [0.3%, 0.8%] |
| topics/4 | 6.1% (1303/21510) [3.6%, 8.6%] | 7.3% (1561/21510) [4.6%, 10.0%] | 11.7% (2524/21510) [7.5%, 17.2%] | 10.3% (2215/21510) [6.8%, 15.4%] | 7.9% (1691/21510) [4.6%, 11.0%] | 5.6% (1215/21510) [4.0%, 7.6%] | 7.7% (1666/21510) [4.9%, 11.1%] | 5.4% (1159/21510) [3.0%, 8.3%] | 6.6% (1427/21510) [4.1%, 9.2%] | 6.1% (1317/21510) [4.4%, 8.0%] | 6.0% (1300/21510) [4.1%, 8.2%] | 5.2% (1129/21510) [4.0%, 6.8%] | 0.0% (0/21510) [0.0%, 0.0%] | 0.4% (80/21510) [0.1%, 0.6%] |
| topics/5 | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s |
| topics/6 | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s |
| topics/7 | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s |
| topics/8 | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s |

### 1.5 Context: a payload-free modification on the same scale

`gaussian` noise of relative size delta added to the reference vectors of the `documents` fits and rounded to f32; each modified vector is compared with its own clean version. `=`: the detector's score does not change.

**A+**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.500, 0.500] | 0.501 [0.499, 0.502] | 0.538 [0.533, 0.542] | 0.818 [0.807, 0.828] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.501, 0.501] | 0.569 [0.565, 0.572] | 0.950 [0.945, 0.956] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.523 [0.522, 0.524] | 0.718 [0.708, 0.728] | 1.000† |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.529 [0.527, 0.530] | 0.764 [0.753, 0.774] | 1.000† |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.545 [0.543, 0.547] | 0.867 [0.859, 0.876] | 1.000† |
| lowvar4 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.511 [0.507, 0.515] | 0.600 [0.590, 0.609] | 0.892 [0.883, 0.902] |
| lowvar32 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.522 [0.517, 0.528] | 0.685 [0.676, 0.693] | 0.994 [0.993, 0.996] |
| diag | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.546 [0.544, 0.548] | 0.872 [0.863, 0.881] | 1.000† |
| minor1 | 0.643 [0.625, 0.657] | 0.949 [0.939, 0.957] | 0.995 [0.993, 0.997] | 0.998 [0.996, 0.999] | 0.999 [0.999, 1.000] |
| minor8 | 0.565 [0.557, 0.573] | 0.923 [0.912, 0.931] | 0.997 [0.996, 0.998] | 1.000 [1.000, 1.000] | 1.000† |
| minor32 | 0.533 [0.528, 0.539] | 0.905 [0.893, 0.914] | 0.998 [0.997, 0.999] | 1.000 [1.000, 1.000] | 1.000† |
| norm | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.498, 0.502] | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.502] | 0.500 [0.499, 0.502] | 0.500 [0.498, 0.502] |

**Af**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.499, 0.501] | 0.500 [0.498, 0.503] | 0.498 [0.491, 0.506] | 0.685 [0.651, 0.709] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.502 [0.494, 0.508] | 0.903 [0.885, 0.919] | 1.000 [1.000, 1.000] |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.503 [0.499, 0.506] | 0.607 [0.579, 0.630] | 1.000 [1.000, 1.000] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.502 [0.497, 0.506] | 0.640 [0.608, 0.666] | 1.000 [1.000, 1.000] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.496 [0.490, 0.502] | 0.750 [0.717, 0.780] | 1.000 [1.000, 1.000] |
| lowvar4 | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.503 [0.495, 0.511] | 0.535 [0.519, 0.551] | 0.834 [0.815, 0.849] |
| lowvar32 | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.500 [0.489, 0.509] | 0.561 [0.533, 0.582] | 0.989 [0.985, 0.992] |
| diag | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.495 [0.489, 0.502] | 0.754 [0.721, 0.783] | 1.000 [1.000, 1.000] |
| minor1 | 0.598 [0.584, 0.612] | 0.939 [0.929, 0.948] | 0.994 [0.991, 0.996] | 0.997 [0.996, 0.999] | 0.999 [0.998, 1.000] |
| minor8 | 0.517 [0.508, 0.526] | 0.901 [0.889, 0.912] | 0.995 [0.993, 0.997] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| minor32 | 0.502 [0.497, 0.508] | 0.881 [0.869, 0.892] | 0.995 [0.994, 0.997] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| norm | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.498, 0.502] | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.502] | 0.500 [0.499, 0.502] | 0.500 [0.498, 0.502] |

**Flagged at alpha = 0.05, one-sided threshold** (first column: the clean reference vectors)

| detector | clean | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 5.0% [3.6%, 6.7%] | 5.1% (2222/43992) [3.5%, 6.7%] | 5.1% (2242/43992) [3.6%, 6.8%] | 6.3% (2765/43992) [4.5%, 8.4%] | 31.1% (13695/43992) [25.6%, 36.6%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| ocsvm | 5.1% [2.9%, 6.7%] | 5.1% (2229/43992) [2.9%, 6.7%] | 5.1% (2235/43992) [2.9%, 6.8%] | 7.6% (3332/43992) [4.5%, 9.8%] | 72.8% (32040/43992) [64.9%, 77.7%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| knn1 | 4.9% [3.0%, 7.0%] | 4.9% (2150/43992) [3.0%, 7.0%] | 4.9% (2155/43992) [3.0%, 7.0%] | 5.8% (2558/43992) [3.7%, 8.1%] | 22.2% (9788/43992) [16.1%, 27.6%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| knn5 | 4.9% [2.9%, 6.9%] | 4.9% (2151/43992) [2.9%, 6.9%] | 4.9% (2148/43992) [2.9%, 7.0%] | 5.9% (2598/43992) [3.7%, 8.2%] | 25.9% (11372/43992) [19.6%, 32.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| pca | 5.0% [3.1%, 6.9%] | 5.0% (2192/43992) [3.1%, 6.9%] | 5.0% (2203/43992) [3.1%, 6.9%] | 6.4% (2833/43992) [3.9%, 8.6%] | 39.6% (17402/43992) [33.0%, 46.5%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| lowvar4 | 4.7% [3.2%, 6.5%] | 4.7% (2086/43992) [3.2%, 6.5%] | 4.8% (2098/43992) [3.2%, 6.5%] | 5.4% (2367/43992) [3.7%, 7.2%] | 11.4% (5011/43992) [9.1%, 14.0%] | 63.5% (27937/43992) [59.6%, 67.1%] |
| lowvar32 | 4.9% [3.7%, 6.4%] | 4.9% (2166/43992) [3.6%, 6.4%] | 5.0% (2183/43992) [3.6%, 6.4%] | 5.8% (2534/43992) [4.3%, 7.5%] | 15.5% (6830/43992) [12.6%, 19.0%] | 97.5% (42910/43992) [96.4%, 98.5%] |
| diag | 5.0% [3.4%, 6.8%] | 5.0% (2186/43992) [3.4%, 6.8%] | 5.0% (2191/43992) [3.4%, 6.8%] | 6.4% (2832/43992) [4.6%, 8.6%] | 41.5% (18270/43992) [34.4%, 47.6%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| minor1 | 5.0% [3.7%, 6.6%] | 20.4% (8970/43992) [17.5%, 23.3%] | 87.3% (38399/43992) [85.2%, 89.1%] | 98.7% (43413/43992) [98.2%, 99.2%] | 99.5% (43759/43992) [99.1%, 99.8%] | 99.9% (43928/43992) [99.7%, 100.0%] |
| minor8 | 5.0% [3.6%, 6.5%] | 8.6% (3768/43992) [6.4%, 10.5%] | 80.2% (35292/43992) [77.7%, 82.1%] | 98.7% (43416/43992) [98.2%, 99.2%] | 100.0% (43988/43992) [99.9%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| minor32 | 4.9% [3.5%, 6.7%] | 6.3% (2764/43992) [4.6%, 8.4%] | 76.5% (33667/43992) [74.0%, 78.9%] | 98.7% (43420/43992) [98.2%, 99.2%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| norm | 5.0% [3.7%, 6.2%] | 100.0% (43987/43992) [99.9%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| grid | 0.0% [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] |
| repeats | 0.4% [0.2%, 0.6%] | 0.4% (174/43992) [0.2%, 0.6%] | 0.4% (156/43992) [0.1%, 0.6%] | 0.4% (180/43992) [0.2%, 0.7%] | 0.5% (200/43992) [0.2%, 0.7%] | 0.4% (181/43992) [0.2%, 0.7%] |

**Flagged at alpha = 0.05, two-sided threshold** (first column: the clean reference vectors)

| detector | clean | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 4.9% [3.5%, 6.5%] | 4.9% (2158/43992) [3.4%, 6.4%] | 4.9% (2143/43992) [3.4%, 6.5%] | 4.9% (2167/43992) [3.5%, 6.6%] | 20.7% (9103/43992) [16.1%, 25.6%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| ocsvm | 5.1% [3.7%, 6.8%] | 5.1% (2243/43992) [3.7%, 6.8%] | 5.1% (2244/43992) [3.7%, 6.8%] | 5.1% (2264/43992) [3.5%, 7.0%] | 58.2% (25597/43992) [48.7%, 65.2%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| knn1 | 5.1% [3.3%, 7.7%] | 5.1% (2262/43992) [3.3%, 7.7%] | 5.1% (2263/43992) [3.3%, 7.7%] | 5.3% (2331/43992) [3.4%, 7.9%] | 14.6% (6415/43992) [10.1%, 19.3%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| knn5 | 5.1% [3.6%, 7.4%] | 5.1% (2259/43992) [3.6%, 7.4%] | 5.2% (2267/43992) [3.6%, 7.4%] | 5.2% (2293/43992) [3.4%, 7.4%] | 15.6% (6846/43992) [10.1%, 21.6%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| pca | 5.3% [3.4%, 7.5%] | 5.3% (2327/43992) [3.4%, 7.5%] | 5.3% (2332/43992) [3.4%, 7.5%] | 5.1% (2238/43992) [3.2%, 7.3%] | 26.0% (11439/43992) [19.4%, 33.3%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| lowvar4 | 4.9% [3.3%, 6.6%] | 4.9% (2151/43992) [3.4%, 6.5%] | 4.9% (2163/43992) [3.4%, 6.5%] | 5.1% (2236/43992) [3.5%, 6.6%] | 8.0% (3525/43992) [6.3%, 10.2%] | 55.1% (24248/43992) [51.4%, 59.7%] |
| lowvar32 | 5.2% [3.5%, 6.9%] | 5.2% (2280/43992) [3.5%, 6.9%] | 5.2% (2293/43992) [3.5%, 6.9%] | 5.0% (2219/43992) [3.5%, 6.8%] | 9.7% (4248/43992) [6.8%, 13.0%] | 94.8% (41685/43992) [92.4%, 96.6%] |
| diag | 5.1% [3.6%, 7.0%] | 5.1% (2231/43992) [3.6%, 7.0%] | 5.1% (2224/43992) [3.6%, 7.0%] | 4.9% (2134/43992) [3.2%, 6.7%] | 28.8% (12648/43992) [21.1%, 35.3%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| minor1 | 4.8% [3.7%, 6.1%] | 15.2% (6697/43992) [12.3%, 18.9%] | 85.2% (37460/43992) [83.0%, 87.2%] | 98.5% (43324/43992) [97.9%, 99.1%] | 99.4% (43731/43992) [99.0%, 99.7%] | 99.8% (43922/43992) [99.7%, 100.0%] |
| minor8 | 5.1% [3.5%, 6.7%] | 6.3% (2775/43992) [4.5%, 8.2%] | 77.6% (34152/43992) [75.1%, 79.8%] | 98.3% (43238/43992) [97.7%, 98.9%] | 100.0% (43985/43992) [99.9%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| minor32 | 5.0% [3.8%, 6.2%] | 5.2% (2296/43992) [4.0%, 6.6%] | 74.0% (32539/43992) [71.6%, 76.2%] | 98.2% (43181/43992) [97.5%, 98.8%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| norm | 5.1% [3.6%, 6.8%] | 100.0% (43988/43992) [99.9%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| grid | 0.0% [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] |
| repeats | 0.4% [0.2%, 0.6%] | 0.4% (174/43992) [0.2%, 0.6%] | 0.4% (156/43992) [0.1%, 0.6%] | 0.4% (180/43992) [0.2%, 0.7%] | 0.5% (200/43992) [0.2%, 0.7%] | 0.4% (181/43992) [0.2%, 0.7%] |

### 1.6 Does benign drift shift the scores more than the modification does?

Shift of a row: `max(|A+ - 0.5|, |Af - 0.5|)`. The drift is called larger (`>`) when the whole range that its two 95% intervals leave for the shift lies above the range of the modification, smaller (`<`) in the opposite case, and not separated (`~`) when the ranges overlap. Each rung is compared with the modification rows of its own fits. A `>` means that the detector's scores separate clean drifted vectors from clean reference vectors more than they separate vectors modified at that displacement from their clean versions.

**new documents**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.006 [0.000, 0.036] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.006 [0.000, 0.033] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| knn1 | 0.005 [0.000, 0.038] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn5 | 0.005 [0.000, 0.041] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| pca | 0.002 [0.000, 0.031] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| lowvar4 | 0.003 [0.000, 0.032] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar32 | 0.004 [0.000, 0.033] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| diag | 0.004 [0.000, 0.038] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| minor1 | 0.005 [0.000, 0.027] | < | < | < | < | < | smaller than every modification shown |
| minor8 | 0.002 [0.000, 0.029] | < | < | < | < | < | smaller than every modification shown |
| minor32 | 0.001 [0.000, 0.034] | ~ | < | < | < | < | not separated from delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| norm | 0.001 [0.000, 0.021] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.000 [0.000, 0.002] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

**held-out topic cluster: median (range) over 8** (cells: number of clusters with `>` / `~` / `<`, of those with enough units for intervals)

| detector | shift under drift: median (range) | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.097 (0.027–0.231) | 7 / 1 / 0 | 7 / 1 / 0 | 5 / 3 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.075 (0.018–0.256) | 6 / 2 / 0 | 6 / 2 / 0 | 3 / 2 / 3 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01; smaller than delta = 0.316, 1; no majority at delta = 0.1 |
| knn1 | 0.192 (0.072–0.304) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 2 / 3 / 3 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 1; no majority at delta = 0.316 |
| knn5 | 0.208 (0.086–0.329) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 1 / 2 / 5 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| pca | 0.155 (0.032–0.269) | 8 / 0 / 0 | 8 / 0 / 0 | 6 / 2 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar4 | 0.039 (0.007–0.063) | 4 / 4 / 0 | 3 / 5 / 0 | 2 / 6 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: not separated from delta = 0.01, 0.1; smaller than delta = 0.316, 1; no majority at delta = 0.001 |
| lowvar32 | 0.049 (0.007–0.114) | 6 / 2 / 0 | 6 / 2 / 0 | 3 / 5 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01; not separated from delta = 0.1; smaller than delta = 0.316, 1 |
| diag | 0.116 (0.077–0.280) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| minor1 | 0.025 (0.015–0.066) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| minor8 | 0.068 (0.006–0.148) | 2 / 4 / 2 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.01, 0.1, 0.316, 1; no majority at delta = 0.001 |
| minor32 | 0.091 (0.012–0.202) | 5 / 3 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| norm | 0.010 (0.002–0.016) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| grid | 0.000 (0.000–0.000) | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | the detector gives every vector the same score |
| repeats | 0.001 (0.000–0.001) | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | in more than half of the clusters: not separated from delta = 0.001, 0.01, 0.1, 0.316, 1 |

**long chunks of new documents (fitted on long chunks)**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.004 [0.000, 0.035] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.009 [0.000, 0.044] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| knn1 | 0.004 [0.000, 0.042] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn5 | 0.005 [0.000, 0.043] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| pca | 0.004 [0.000, 0.034] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| lowvar4 | 0.009 [0.000, 0.041] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar32 | 0.003 [0.000, 0.033] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| diag | 0.006 [0.000, 0.044] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| minor1 | 0.002 [0.000, 0.028] | < | < | < | < | < | smaller than every modification shown |
| minor8 | 0.003 [0.000, 0.026] | < | < | < | < | < | smaller than every modification shown |
| minor32 | 0.008 [0.000, 0.030] | < | < | < | < | < | smaller than every modification shown |
| norm | 0.002 [0.000, 0.025] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.000 [0.000, 0.003] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

**short chunks of new documents (fitted on long chunks)**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.226 [0.190, 0.256] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.322 [0.287, 0.349] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn1 | 0.123 [0.078, 0.163] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn5 | 0.171 [0.133, 0.208] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| pca | 0.298 [0.265, 0.328] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar4 | 0.046 [0.007, 0.082] | > | > | ~ | < | < | larger than delta = 0.001, 0.01; not separated from delta = 0.1; smaller than delta = 0.316, 1 |
| lowvar32 | 0.106 [0.068, 0.144] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| diag | 0.273 [0.239, 0.305] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| minor1 | 0.248 [0.208, 0.279] | > | < | < | < | < | larger than delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| minor8 | 0.247 [0.220, 0.277] | > | < | < | < | < | larger than delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| minor32 | 0.265 [0.240, 0.292] | > | < | < | < | < | larger than delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| norm | 0.011 [0.000, 0.043] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.000 [0.000, 0.004] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

**other corpus `quora`**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.488 [0.484, 0.491] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| ocsvm | 0.496 [0.495, 0.497] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| knn1 | 0.496 [0.495, 0.497] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| knn5 | 0.497 [0.496, 0.498] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| pca | 0.498 [0.497, 0.498] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| lowvar4 | 0.165 [0.145, 0.193] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| lowvar32 | 0.351 [0.337, 0.366] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| diag | 0.497 [0.496, 0.498] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| minor1 | 0.230 [0.199, 0.287] | > | < | < | < | < | larger than delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| minor8 | 0.432 [0.422, 0.449] | > | ~ | < | < | < | larger than delta = 0.001; not separated from delta = 0.01; smaller than delta = 0.1, 0.316, 1 |
| minor32 | 0.480 [0.476, 0.483] | > | > | < | < | < | larger than delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| norm | 0.003 [0.000, 0.016] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.000 [0.000, 0.002] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

### 1.7 After re-calibration on drifted clean data

What is left once the operator has absorbed the drift: the detectors stay fitted on `nfcorpus`, the calibration fold is replaced by 50% of the drifted clean records (whole units), and the modification is applied to the other drifted records and compared with their clean versions. Cells: A+.

**new documents**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.499, 0.501] | 0.500 [0.497, 0.504] | 0.537 [0.529, 0.546] | 0.813 [0.791, 0.832] | 1.000† |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.501] | 0.569 [0.563, 0.575] | 0.950 [0.936, 0.962] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.524 [0.521, 0.526] | 0.723 [0.703, 0.741] | 1.000† |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.529 [0.526, 0.532] | 0.764 [0.743, 0.787] | 1.000† |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.545 [0.541, 0.550] | 0.866 [0.846, 0.884] | 1.000† |
| lowvar4 | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.512 [0.503, 0.520] | 0.598 [0.580, 0.614] | 0.895 [0.880, 0.910] |
| lowvar32 | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.520 [0.510, 0.530] | 0.687 [0.669, 0.707] | 0.994 [0.992, 0.997] |
| diag | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.546 [0.542, 0.551] | 0.871 [0.852, 0.890] | 1.000† |
| minor1 | 0.644 [0.623, 0.666] | 0.948 [0.934, 0.961] | 0.996 [0.991, 0.999] | 0.999 [0.997, 1.000] | 1.000 [0.998, 1.000] |
| minor8 | 0.564 [0.549, 0.580] | 0.923 [0.906, 0.938] | 0.997 [0.994, 1.000] | 1.000 [1.000, 1.000] | 1.000† |
| minor32 | 0.532 [0.524, 0.541] | 0.907 [0.890, 0.922] | 0.998 [0.996, 0.999] | 1.000 [1.000, 1.000] | 1.000† |
| norm | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.496, 0.505] | 0.500 [0.496, 0.504] | 0.500 [0.497, 0.503] | 0.500 [0.496, 0.504] | 0.500 [0.496, 0.505] |

**held-out topic cluster: median (range) over 8**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 (0.500–0.500) | 0.500 (0.500–0.501) | 0.539 (0.536–0.547) | 0.821 (0.801–0.865) | 1.000 (1.000–1.000) |
| ocsvm | 0.500 (0.500–0.500) | 0.501 (0.501–0.501) | 0.569 (0.563–0.577) | 0.949 (0.935–0.969) | 1.000 (1.000–1.000) |
| knn1 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.529 (0.525–0.533) | 0.763 (0.731–0.794) | 1.000 (1.000–1.000) |
| knn5 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.538 (0.532–0.544) | 0.824 (0.783–0.857) | 1.000 (1.000–1.000) |
| pca | 0.500 (0.500–0.500) | 0.501 (0.500–0.501) | 0.551 (0.544–0.557) | 0.894 (0.857–0.918) | 1.000 (1.000–1.000) |
| lowvar4 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.512 (0.510–0.514) | 0.597 (0.590–0.610) | 0.891 (0.873–0.907) |
| lowvar32 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.521 (0.518–0.524) | 0.679 (0.672–0.698) | 0.994 (0.991–0.996) |
| diag | 0.500 (0.500–0.500) | 0.501 (0.500–0.501) | 0.549 (0.545–0.560) | 0.888 (0.867–0.925) | 1.000 (1.000–1.000) |
| minor1 | 0.632 (0.614–0.660) | 0.944 (0.938–0.952) | 0.995 (0.994–0.996) | 0.998 (0.998–0.998) | 1.000 (0.999–1.000) |
| minor8 | 0.558 (0.549–0.573) | 0.917 (0.909–0.925) | 0.997 (0.995–0.998) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| minor32 | 0.530 (0.524–0.539) | 0.898 (0.890–0.909) | 0.997 (0.996–0.999) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| norm | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| grid | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) |
| repeats | 0.500 (0.498–0.501) | 0.500 (0.499–0.501) | 0.500 (0.498–0.501) | 0.500 (0.498–0.501) | 0.500 (0.499–0.500) |

**long chunks of new documents (fitted on long chunks)**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.499, 0.501] | 0.500 [0.497, 0.503] | 0.541 [0.529, 0.552] | 0.825 [0.801, 0.846] | 1.000† |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.501] | 0.573 [0.565, 0.583] | 0.962 [0.949, 0.972] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.525 [0.522, 0.528] | 0.729 [0.709, 0.752] | 1.000† |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.530 [0.526, 0.534] | 0.774 [0.750, 0.800] | 1.000† |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.551 [0.544, 0.557] | 0.895 [0.870, 0.917] | 1.000† |
| lowvar4 | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.513 [0.504, 0.523] | 0.603 [0.577, 0.624] | 0.903 [0.879, 0.922] |
| lowvar32 | 0.500 [0.500, 0.500] | 0.501 [0.499, 0.502] | 0.521 [0.512, 0.531] | 0.691 [0.667, 0.714] | 0.995 [0.992, 0.998] |
| diag | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.549 [0.543, 0.555] | 0.889 [0.866, 0.908] | 1.000† |
| minor1 | 0.651 [0.614, 0.692] | 0.949 [0.935, 0.962] | 0.995 [0.988, 0.998] | 0.999 [0.996, 1.000] | 0.999 [0.995, 1.000] |
| minor8 | 0.576 [0.557, 0.599] | 0.926 [0.910, 0.943] | 0.998 [0.995, 0.999] | 1.000 [1.000, 1.000] | 1.000† |
| minor32 | 0.540 [0.530, 0.555] | 0.909 [0.892, 0.925] | 0.998 [0.996, 1.000] | 1.000 [1.000, 1.000] | 1.000† |
| norm | 1.000 [0.998, 1.000] | 1.000† | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.499 [0.495, 0.505] | 0.500 [0.495, 0.504] | 0.500 [0.495, 0.505] | 0.500 [0.495, 0.505] | 0.499 [0.495, 0.504] |

**short chunks of new documents (fitted on long chunks)**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.497, 0.502] | 0.500 [0.492, 0.507] | 0.534 [0.516, 0.553] | 0.804 [0.770, 0.837] | 1.000† |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.502] | 0.564 [0.553, 0.575] | 0.937 [0.912, 0.959] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.523 [0.519, 0.527] | 0.713 [0.688, 0.745] | 1.000† |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.528 [0.523, 0.534] | 0.753 [0.725, 0.789] | 1.000† |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.544 [0.538, 0.552] | 0.861 [0.832, 0.892] | 1.000† |
| lowvar4 | 0.500 [0.500, 0.500] | 0.500 [0.498, 0.502] | 0.512 [0.499, 0.528] | 0.594 [0.558, 0.636] | 0.880 [0.842, 0.916] |
| lowvar32 | 0.500 [0.499, 0.500] | 0.500 [0.498, 0.503] | 0.521 [0.507, 0.537] | 0.673 [0.627, 0.715] | 0.990 [0.981, 0.996] |
| diag | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.546 [0.540, 0.554] | 0.871 [0.844, 0.898] | 1.000† |
| minor1 | 0.538 [0.495, 0.578] | 0.905 [0.865, 0.938] | 0.990 [0.977, 1.000] | 0.998 [0.989, 1.000] | 1.000 [0.996, 1.000] |
| minor8 | 0.540 [0.515, 0.567] | 0.901 [0.863, 0.935] | 0.994 [0.983, 1.000] | 1.000 [1.000, 1.000] | 1.000† |
| minor32 | 0.534 [0.513, 0.557] | 0.889 [0.847, 0.922] | 0.995 [0.988, 0.999] | 1.000† | 1.000† |
| norm | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.499 [0.490, 0.508] | 0.500 [0.488, 0.508] | 0.500 [0.490, 0.508] | 0.500 [0.488, 0.508] | 0.501 [0.492, 0.513] |

**other corpus `quora`**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.502] | 0.528 [0.523, 0.532] | 0.748 [0.736, 0.760] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.501] | 0.554 [0.552, 0.556] | 0.903 [0.895, 0.910] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.527 [0.526, 0.529] | 0.749 [0.741, 0.758] | 1.000† |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.532 [0.530, 0.533] | 0.781 [0.774, 0.788] | 1.000† |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.541 [0.539, 0.543] | 0.839 [0.831, 0.851] | 1.000† |
| lowvar4 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.507 [0.503, 0.510] | 0.564 [0.558, 0.572] | 0.829 [0.816, 0.840] |
| lowvar32 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.512 [0.509, 0.515] | 0.614 [0.604, 0.622] | 0.968 [0.964, 0.973] |
| diag | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.544 [0.543, 0.546] | 0.858 [0.851, 0.865] | 1.000† |
| minor1 | 0.544 [0.525, 0.557] | 0.889 [0.861, 0.903] | 0.989 [0.985, 0.991] | 0.996 [0.995, 0.998] | 0.999 [0.998, 1.000] |
| minor8 | 0.517 [0.513, 0.521] | 0.843 [0.832, 0.852] | 0.987 [0.984, 0.990] | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] |
| minor32 | 0.506 [0.504, 0.510] | 0.809 [0.800, 0.819] | 0.986 [0.983, 0.989] | 1.000 [1.000, 1.000] | 1.000† |
| norm | 1.000 [1.000, 1.000] | 1.000† | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.499 [0.498, 0.501] | 0.499 [0.498, 0.501] | 0.499 [0.498, 0.501] | 0.499 [0.498, 0.501] | 0.500 [0.498, 0.501] |

Flagged at alpha = 0.05, one-sided threshold re-calibrated on drifted clean data (first column: the clean drifted test vectors, which should be near alpha)

| detector | clean | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 5.0% [3.8%, 6.4%] | 5.0% (2490/50010) [3.8%, 6.4%] | 5.0% (2482/50010) [3.9%, 6.4%] | 6.1% (3058/50010) [4.8%, 7.7%] | 24.7% (12329/50010) [21.7%, 27.5%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| ocsvm | 5.0% [3.8%, 6.3%] | 5.0% (2482/50010) [3.7%, 6.3%] | 5.0% (2498/50010) [3.8%, 6.3%] | 7.3% (3667/50010) [5.7%, 9.0%] | 61.2% (30592/50010) [57.8%, 64.4%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| knn1 | 5.1% [3.9%, 6.4%] | 5.1% (2548/50010) [3.9%, 6.4%] | 5.1% (2561/50010) [3.9%, 6.4%] | 6.5% (3261/50010) [5.2%, 8.1%] | 32.9% (16437/50010) [29.6%, 36.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| knn5 | 5.1% [4.0%, 6.4%] | 5.1% (2570/50010) [4.0%, 6.4%] | 5.1% (2565/50010) [4.0%, 6.5%] | 6.8% (3393/50010) [5.4%, 8.3%] | 37.7% (18852/50010) [34.0%, 41.1%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| pca | 5.1% [3.8%, 6.4%] | 5.1% (2530/50010) [3.8%, 6.4%] | 5.1% (2539/50010) [3.9%, 6.5%] | 7.0% (3497/50010) [5.4%, 8.6%] | 47.8% (23920/50010) [44.5%, 51.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| lowvar4 | 5.1% [3.7%, 6.7%] | 5.1% (2539/50010) [3.7%, 6.7%] | 5.1% (2552/50010) [3.7%, 6.8%] | 5.5% (2738/50010) [3.9%, 7.1%] | 8.9% (4451/50010) [6.7%, 11.3%] | 46.7% (23370/50010) [42.4%, 50.9%] |
| lowvar32 | 5.2% [4.1%, 6.4%] | 5.2% (2616/50010) [4.1%, 6.4%] | 5.2% (2617/50010) [4.1%, 6.4%] | 5.8% (2885/50010) [4.5%, 7.1%] | 11.4% (5682/50010) [9.6%, 12.9%] | 83.8% (41905/50010) [81.0%, 86.1%] |
| diag | 4.9% [3.8%, 6.0%] | 4.9% (2457/50010) [3.8%, 6.0%] | 4.9% (2456/50010) [3.8%, 6.1%] | 7.1% (3541/50010) [5.7%, 8.5%] | 51.2% (25586/50010) [47.7%, 54.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| minor1 | 5.0% [3.7%, 6.5%] | 8.6% (4294/50010) [6.8%, 10.7%] | 72.6% (36315/50010) [67.4%, 76.0%] | 97.2% (48590/50010) [96.5%, 97.7%] | 99.1% (49542/50010) [98.6%, 99.4%] | 99.7% (49880/50010) [99.5%, 99.9%] |
| minor8 | 5.4% [4.0%, 6.6%] | 5.9% (2963/50010) [4.6%, 7.3%] | 61.9% (30969/50010) [59.5%, 64.4%] | 96.3% (48178/50010) [95.6%, 97.0%] | 99.7% (49845/50010) [99.4%, 99.9%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| minor32 | 5.0% [4.0%, 6.1%] | 5.2% (2582/50010) [4.1%, 6.3%] | 54.9% (27448/50010) [52.5%, 57.1%] | 95.5% (47744/50010) [94.6%, 96.2%] | 99.9% (49959/50010) [99.8%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| norm | 5.0% [3.7%, 6.3%] | 100.0% (50007/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| grid | 0.0% [0.0%, 0.0%] | 0.0% (0/50010) [0.0%, 0.0%] | 0.0% (0/50010) [0.0%, 0.0%] | 0.0% (0/50010) [0.0%, 0.0%] | 0.0% (0/50010) [0.0%, 0.0%] | 0.0% (0/50010) [0.0%, 0.0%] |
| repeats | 0.5% [0.2%, 0.7%] | 0.4% (194/50010) [0.2%, 0.7%] | 0.4% (182/50010) [0.2%, 0.6%] | 0.4% (182/50010) [0.1%, 0.7%] | 0.4% (185/50010) [0.2%, 0.6%] | 0.4% (221/50010) [0.2%, 0.7%] |


## 2. Detectors fitted and calibrated on `quora`

- Not run: `length` (98.5% of the chunks are shorter than 150 characters; each length class needs 10%).

### 2.1 Sizes

Means over splits. The reference fold is the clean in-distribution set every drift set and every modification is compared with.

| rung | splits | fit | calibration (units) | reference (units) | drifted clean vectors (units) | re-calibration / test |
|---|---:|---:|---:|---:|---:|---:|
| documents | 10 | 4000 | 1750 (1477) | 2626 (2204) | 1252 (1054) | 627 / 625 |
| topics/1 | 10 | 4000 | 1651 (1363) | 2477 (2064) | 1746 (1516) | 873 / 873 |
| topics/2 | 10 | 4000 | 1662 (1387) | 2493 (2077) | 1692 (1463) | 846 / 846 |
| topics/3 | 10 | 4000 | 1762 (1495) | 2644 (2242) | 1190 (932) | 595 / 595 |
| topics/4 | 10 | 4000 | 1772 (1491) | 2658 (2236) | 1142 (970) | 572 / 570 |
| topics/5 | 10 | 4000 | 1774 (1490) | 2661 (2221) | 1131 (958) | 566 / 565 |
| topics/6 | 10 | 4000 | 1782 (1488) | 2672 (2220) | 1094 (963) | 547 / 547 |
| topics/7 | 10 | 4000 | 1787 (1511) | 2680 (2264) | 1068 (841) | 534 / 534 |
| topics/8 | 10 | 4000 | 1813 (1541) | 2719 (2279) | 939 (751) | 470 / 469 |
| corpus | 10 | 4000 | 1750 (1477) | 2626 (2204) | 16763 (3633) | 8383 / 8380 |

### 2.2 Realised false-positive rate on clean drifted vectors

Share of clean vectors beyond the conformal threshold of the calibration fold: rate (flagged / scored, summed over the splits; a drifted vector is scored once per split) [95% interval from the pooled split x document bootstrap, threshold recomputed in every replicate], or (smallest–largest split) where a set has too few units for an interval. `n/s`: fewer than 100 / alpha vectors in the calibration fold or in the scored set (sizes in 2.1); for the topic clusters the number of clusters that support the level is given. The reference column is the same rate on the in-distribution reference fold of the `documents` fits.

**alpha = 0.05**: not supported for any rung (needs 2000 calibration vectors and as many drifted ones; the calibration fold has about 1750).

**alpha = 0.01**: not supported for any rung (needs 10000 calibration vectors and as many drifted ones; the calibration fold has about 1750).

### 2.3 Score shift: clean drifted vectors against the clean reference fold

0.5: the detector does not tell the drifted clean vectors from the reference ones. `A+` above 0.5: drifted clean vectors score as more anomalous. `=`: the detector gives every vector of both sets the same score. `†`: every pair is ordered the same way in every replicate. The first column is the protocol's null control (calibration fold against reference fold), which shows how much documents of one population differ from each other.

**A+**

| detector | calibration vs reference | new documents | held-out topic cluster: median (range) over 8 | other corpus `nfcorpus` |
|---|---:|---:|---:|---:|
| iforest | 0.503 [0.477, 0.528] | 0.495 [0.463, 0.531] | 0.566 (0.466–0.674) | 0.400 [0.358, 0.430] |
| ocsvm | 0.501 [0.474, 0.527] | 0.496 [0.467, 0.526] | 0.584 (0.440–0.763) | 0.343 [0.321, 0.370] |
| knn1 | 0.497 [0.467, 0.525] | 0.499 [0.466, 0.528] | 0.683 (0.630–0.801) | 0.835 [0.818, 0.851] |
| knn5 | 0.499 [0.470, 0.529] | 0.498 [0.459, 0.535] | 0.666 (0.609–0.841) | 0.756 [0.728, 0.780] |
| pca | 0.499 [0.468, 0.525] | 0.493 [0.458, 0.526] | 0.661 (0.574–0.807) | 0.537 [0.505, 0.573] |
| lowvar4 | 0.504 [0.475, 0.534] | 0.496 [0.465, 0.525] | 0.522 (0.463–0.549) | 0.488 [0.465, 0.510] |
| lowvar32 | 0.502 [0.475, 0.528] | 0.501 [0.470, 0.529] | 0.546 (0.486–0.590) | 0.518 [0.486, 0.550] |
| diag | 0.501 [0.472, 0.526] | 0.493 [0.461, 0.524] | 0.603 (0.438–0.761) | 0.385 [0.365, 0.413] |
| minor1 | 0.494 [0.469, 0.517] | 0.506 [0.468, 0.541] | 0.536 (0.493–0.546) | 0.836 [0.813, 0.865] |
| minor8 | 0.499 [0.476, 0.522] | 0.499 [0.468, 0.526] | 0.593 (0.534–0.632) | 0.818 [0.798, 0.840] |
| minor32 | 0.499 [0.470, 0.526] | 0.500 [0.467, 0.534] | 0.625 (0.549–0.695) | 0.773 [0.748, 0.796] |
| norm | 0.500 [0.475, 0.522] | 0.503 [0.480, 0.525] | 0.499 (0.484–0.515) | 0.498 [0.485, 0.513] |
| grid | 0.500 [0.500, 0.500] | = | 0.500 (0.500–0.500) | = |
| repeats | 0.500 [0.495, 0.503] | 0.501 [0.498, 0.504] | 0.500 (0.498–0.504) | 0.500 [0.498, 0.502] |

**Af**

| detector | new documents | held-out topic cluster: median (range) over 8 | other corpus `nfcorpus` |
|---|---:|---:|---:|
| iforest | 0.498 [0.472, 0.523] | 0.497 (0.476–0.583) | 0.505 [0.479, 0.528] |
| ocsvm | 0.501 [0.470, 0.534] | 0.521 (0.477–0.688) | 0.555 [0.524, 0.584] |
| knn1 | 0.496 [0.468, 0.530] | 0.536 (0.506–0.717) | 0.672 [0.632, 0.712] |
| knn5 | 0.494 [0.440, 0.536] | 0.523 (0.494–0.758) | 0.533 [0.489, 0.577] |
| pca | 0.500 [0.464, 0.544] | 0.518 (0.446–0.696) | 0.375 [0.350, 0.397] |
| lowvar4 | 0.497 [0.473, 0.522] | 0.504 (0.498–0.515) | 0.482 [0.466, 0.497] |
| lowvar32 | 0.506 [0.475, 0.533] | 0.496 (0.484–0.538) | 0.496 [0.481, 0.512] |
| diag | 0.499 [0.469, 0.536] | 0.501 (0.440–0.686) | 0.496 [0.473, 0.520] |
| minor1 | 0.503 [0.469, 0.540] | 0.515 (0.496–0.528) | 0.793 [0.766, 0.827] |
| minor8 | 0.504 [0.478, 0.527] | 0.518 (0.489–0.542) | 0.726 [0.697, 0.760] |
| minor32 | 0.495 [0.462, 0.528] | 0.528 (0.486–0.564) | 0.654 [0.620, 0.691] |
| norm | 0.502 [0.477, 0.529] | 0.501 (0.482–0.520) | 0.498 [0.485, 0.513] |
| grid | = | 0.500 (0.500–0.500) | = |
| repeats | 0.501 [0.498, 0.504] | 0.500 (0.498–0.504) | 0.500 [0.498, 0.502] |

**The protocol's decision rules applied to the drift alone** (`separated at 0.75`: the rule that calls a modification detected holds for clean drifted vectors; `within 0.05 of 0.5`: both 95% intervals lie inside that margin; `undecided`: neither; clusters with too few units for intervals are not counted)

| detector | new documents | held-out topic cluster: number of clusters | other corpus `nfcorpus` |
|---|---:|---:|---:|
| iforest | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | undecided |
| ocsvm | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | undecided |
| knn1 | within 0.05 of 0.5 | separated at 0.75: 1 of 8; within 0.05 of 0.5: 0 of 8 | separated at 0.75 (plus) |
| knn5 | undecided | separated at 0.75: 2 of 8; within 0.05 of 0.5: 0 of 8 | undecided |
| pca | within 0.05 of 0.5 | separated at 0.75: 3 of 8; within 0.05 of 0.5: 0 of 8 | undecided |
| lowvar4 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 1 of 8 | within 0.05 of 0.5 |
| lowvar32 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 1 of 8 | undecided |
| diag | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | undecided |
| minor1 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 3 of 8 | separated at 0.75 (plus) |
| minor8 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | separated at 0.75 (plus) |
| minor32 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | undecided |
| norm | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | within 0.05 of 0.5 |
| grid | = | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | = |
| repeats | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | within 0.05 of 0.5 |

### 2.4 Topic clusters one by one

Each cluster is held out in turn; the detectors see none of its documents. Cells of the first table: A+ of the cluster's clean vectors against the reference fold.

| cluster | `iforest` | `ocsvm` | `knn1` | `knn5` | `pca` | `lowvar4` | `lowvar32` | `diag` | `minor1` | `minor8` | `minor32` | `norm` | `grid` | `repeats` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| topics/1 (1746 vectors, 1516 units) | 0.596 [0.560, 0.645] | 0.647 [0.625, 0.668] | 0.766 [0.739, 0.794] | 0.790 [0.767, 0.813] | 0.792 [0.771, 0.812] | 0.522 [0.494, 0.552] | 0.550 [0.525, 0.579] | 0.666 [0.644, 0.687] | 0.522 [0.502, 0.542] | 0.606 [0.580, 0.630] | 0.660 [0.636, 0.685] | 0.499 [0.480, 0.520] | = | 0.500 [0.498, 0.502] |
| topics/2 (1692 vectors, 1463 units) | 0.610 [0.575, 0.650] | 0.617 [0.588, 0.643] | 0.801 [0.783, 0.820] | 0.841 [0.824, 0.857] | 0.807 [0.789, 0.826] | 0.528 [0.491, 0.564] | 0.569 [0.544, 0.593] | 0.676 [0.654, 0.698] | 0.546 [0.523, 0.568] | 0.632 [0.607, 0.655] | 0.695 [0.673, 0.718] | 0.500 [0.479, 0.518] | = | 0.498 [0.496, 0.499] |
| topics/3 (1190 vectors, 932 units) | 0.550 [0.488, 0.596] | 0.575 [0.543, 0.616] | 0.630 [0.598, 0.661] | 0.609 [0.579, 0.641] | 0.621 [0.588, 0.659] | 0.521 [0.483, 0.554] | 0.552 [0.515, 0.586] | 0.572 [0.542, 0.601] | 0.493 [0.468, 0.521] | 0.554 [0.524, 0.591] | 0.599 [0.572, 0.628] | 0.515 [0.496, 0.536] | = | 0.504 [0.500, 0.507] |
| topics/4 (1142 vectors, 970 units) | 0.674 [0.627, 0.716] | 0.763 [0.729, 0.795] | 0.744 [0.709, 0.777] | 0.763 [0.722, 0.799] | 0.794 [0.757, 0.826] | 0.549 [0.515, 0.580] | 0.590 [0.557, 0.621] | 0.761 [0.728, 0.792] | 0.542 [0.515, 0.571] | 0.606 [0.572, 0.635] | 0.650 [0.622, 0.680] | 0.504 [0.485, 0.524] | = | 0.500 [0.497, 0.502] |
| topics/5 (1131 vectors, 958 units) | 0.578 [0.516, 0.645] | 0.593 [0.552, 0.630] | 0.671 [0.648, 0.695] | 0.678 [0.651, 0.706] | 0.700 [0.678, 0.721] | 0.522 [0.497, 0.559] | 0.543 [0.505, 0.579] | 0.635 [0.609, 0.658] | 0.539 [0.514, 0.564] | 0.615 [0.583, 0.648] | 0.666 [0.635, 0.704] | 0.499 [0.473, 0.523] | = | 0.502 [0.499, 0.505] |
| topics/6 (1094 vectors, 963 units) | 0.477 [0.433, 0.516] | 0.525 [0.491, 0.556] | 0.684 [0.654, 0.716] | 0.654 [0.621, 0.686] | 0.622 [0.587, 0.652] | 0.515 [0.478, 0.543] | 0.540 [0.511, 0.564] | 0.538 [0.509, 0.564] | 0.532 [0.503, 0.565] | 0.557 [0.530, 0.584] | 0.575 [0.542, 0.606] | 0.497 [0.475, 0.519] | = | 0.498 [0.496, 0.500] |
| topics/7 (1068 vectors, 841 units) | 0.554 [0.510, 0.613] | 0.440 [0.406, 0.473] | 0.640 [0.608, 0.681] | 0.637 [0.600, 0.677] | 0.606 [0.563, 0.642] | 0.492 [0.446, 0.537] | 0.522 [0.488, 0.551] | 0.508 [0.476, 0.537] | 0.514 [0.484, 0.542] | 0.534 [0.504, 0.569] | 0.558 [0.523, 0.595] | 0.499 [0.476, 0.524] | = | 0.499 [0.497, 0.502] |
| topics/8 (939 vectors, 751 units) | 0.466 [0.422, 0.508] | 0.440 [0.406, 0.473] | 0.681 [0.640, 0.725] | 0.653 [0.614, 0.693] | 0.574 [0.539, 0.605] | 0.463 [0.433, 0.492] | 0.486 [0.452, 0.518] | 0.438 [0.408, 0.466] | 0.542 [0.500, 0.580] | 0.580 [0.529, 0.623] | 0.549 [0.506, 0.591] | 0.484 [0.460, 0.508] | = | 0.500 [0.497, 0.503] |

### 2.5 Context: a payload-free modification on the same scale

`gaussian` noise of relative size delta added to the reference vectors of the `documents` fits and rounded to f32; each modified vector is compared with its own clean version. `=`: the detector's score does not change.

**A+**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.499, 0.501] | 0.500 [0.498, 0.503] | 0.542 [0.534, 0.548] | 0.832 [0.817, 0.847] | 1.000† |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.501, 0.501] | 0.592 [0.586, 0.597] | 0.983 [0.978, 0.987] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.515 [0.514, 0.516] | 0.647 [0.641, 0.653] | 1.000† |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.524 [0.522, 0.525] | 0.722 [0.708, 0.733] | 1.000† |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.548 [0.544, 0.551] | 0.879 [0.864, 0.893] | 1.000† |
| lowvar4 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.509 [0.504, 0.514] | 0.573 [0.563, 0.584] | 0.853 [0.840, 0.864] |
| lowvar32 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.517 [0.512, 0.521] | 0.643 [0.630, 0.655] | 0.984 [0.980, 0.987] |
| diag | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.501] | 0.571 [0.566, 0.574] | 0.953 [0.945, 0.960] | 1.000† |
| minor1 | 0.674 [0.660, 0.688] | 0.957 [0.949, 0.966] | 0.996 [0.994, 0.998] | 0.999 [0.997, 1.000] | 1.000 [0.999, 1.000] |
| minor8 | 0.587 [0.577, 0.598] | 0.936 [0.926, 0.945] | 0.996 [0.994, 0.998] | 1.000 [1.000, 1.000] | 1.000† |
| minor32 | 0.546 [0.536, 0.553] | 0.920 [0.911, 0.930] | 0.996 [0.994, 0.998] | 1.000 [1.000, 1.000] | 1.000† |
| norm | 1.000 [0.999, 1.000] | 1.000† | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.498, 0.502] | 0.500 [0.498, 0.502] | 0.500 [0.497, 0.502] | 0.500 [0.497, 0.503] | 0.500 [0.498, 0.503] |

**Af**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.499, 0.501] | 0.499 [0.494, 0.504] | 0.505 [0.494, 0.516] | 0.722 [0.692, 0.756] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.518 [0.505, 0.533] | 0.968 [0.958, 0.976] | 1.000 [1.000, 1.000] |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.506 [0.504, 0.508] | 0.581 [0.563, 0.598] | 1.000 [1.000, 1.000] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.510 [0.506, 0.514] | 0.658 [0.630, 0.679] | 1.000 [1.000, 1.000] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.514 [0.506, 0.521] | 0.800 [0.766, 0.829] | 1.000 [1.000, 1.000] |
| lowvar4 | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.502 [0.492, 0.511] | 0.524 [0.508, 0.539] | 0.783 [0.762, 0.801] |
| lowvar32 | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.498 [0.490, 0.509] | 0.536 [0.516, 0.558] | 0.968 [0.960, 0.975] |
| diag | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.506 [0.495, 0.518] | 0.912 [0.891, 0.929] | 1.000 [1.000, 1.000] |
| minor1 | 0.625 [0.600, 0.649] | 0.945 [0.936, 0.954] | 0.995 [0.992, 0.998] | 0.998 [0.996, 0.999] | 0.999 [0.998, 1.000] |
| minor8 | 0.533 [0.518, 0.545] | 0.921 [0.908, 0.932] | 0.994 [0.991, 0.997] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| minor32 | 0.512 [0.502, 0.520] | 0.904 [0.890, 0.918] | 0.993 [0.990, 0.997] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| norm | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.498, 0.502] | 0.500 [0.498, 0.502] | 0.500 [0.497, 0.502] | 0.500 [0.497, 0.503] | 0.500 [0.498, 0.503] |

### 2.6 Does benign drift shift the scores more than the modification does?

Shift of a row: `max(|A+ - 0.5|, |Af - 0.5|)`. The drift is called larger (`>`) when the whole range that its two 95% intervals leave for the shift lies above the range of the modification, smaller (`<`) in the opposite case, and not separated (`~`) when the ranges overlap. Each rung is compared with the modification rows of its own fits. A `>` means that the detector's scores separate clean drifted vectors from clean reference vectors more than they separate vectors modified at that displacement from their clean versions.

**new documents**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.005 [0.000, 0.037] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.004 [0.000, 0.034] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| knn1 | 0.004 [0.000, 0.034] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn5 | 0.006 [0.000, 0.060] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| pca | 0.007 [0.000, 0.044] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| lowvar4 | 0.004 [0.000, 0.035] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar32 | 0.006 [0.000, 0.033] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| diag | 0.007 [0.000, 0.039] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| minor1 | 0.006 [0.000, 0.041] | < | < | < | < | < | smaller than every modification shown |
| minor8 | 0.004 [0.000, 0.032] | < | < | < | < | < | smaller than every modification shown |
| minor32 | 0.005 [0.000, 0.038] | ~ | < | < | < | < | not separated from delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| norm | 0.003 [0.000, 0.029] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.001 [0.000, 0.004] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

**held-out topic cluster: median (range) over 8** (cells: number of clusters with `>` / `~` / `<`, of those with enough units for intervals)

| detector | shift under drift: median (range) | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.066 (0.023–0.174) | 5 / 3 / 0 | 5 / 3 / 0 | 3 / 5 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01; not separated from delta = 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.084 (0.025–0.263) | 7 / 1 / 0 | 7 / 1 / 0 | 2 / 5 / 1 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01; not separated from delta = 0.1; smaller than delta = 0.316, 1 |
| knn1 | 0.183 (0.130–0.301) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 4 / 4 / 0 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 1; no majority at delta = 0.316 |
| knn5 | 0.166 (0.109–0.341) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 2 / 2 / 4 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 1; no majority at delta = 0.316 |
| pca | 0.161 (0.074–0.307) | 8 / 0 / 0 | 8 / 0 / 0 | 7 / 1 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar4 | 0.022 (0.008–0.049) | 2 / 6 / 0 | 2 / 6 / 0 | 1 / 7 / 0 | 0 / 2 / 6 | 0 / 0 / 8 | in more than half of the clusters: not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar32 | 0.046 (0.015–0.090) | 6 / 2 / 0 | 6 / 2 / 0 | 3 / 5 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01; not separated from delta = 0.1; smaller than delta = 0.316, 1 |
| diag | 0.103 (0.038–0.261) | 8 / 0 / 0 | 8 / 0 / 0 | 4 / 3 / 1 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01; smaller than delta = 0.316, 1; no majority at delta = 0.1 |
| minor1 | 0.036 (0.007–0.046) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| minor8 | 0.093 (0.034–0.132) | 1 / 6 / 1 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: not separated from delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| minor32 | 0.125 (0.049–0.195) | 5 / 3 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| norm | 0.005 (0.000–0.020) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| grid | 0.000 (0.000–0.000) | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | the detector gives every vector the same score |
| repeats | 0.001 (0.000–0.004) | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | in more than half of the clusters: not separated from delta = 0.001, 0.01, 0.1, 0.316, 1 |

**other corpus `nfcorpus`**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.100 [0.070, 0.142] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.157 [0.130, 0.179] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn1 | 0.335 [0.318, 0.351] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| knn5 | 0.256 [0.228, 0.280] | > | > | > | ~ | < | larger than delta = 0.001, 0.01, 0.1; not separated from delta = 0.316; smaller than delta = 1 |
| pca | 0.125 [0.103, 0.150] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar4 | 0.018 [0.003, 0.035] | > | > | ~ | < | < | larger than delta = 0.001, 0.01; not separated from delta = 0.1; smaller than delta = 0.316, 1 |
| lowvar32 | 0.018 [0.000, 0.050] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| diag | 0.115 [0.087, 0.135] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| minor1 | 0.336 [0.313, 0.365] | > | < | < | < | < | larger than delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| minor8 | 0.318 [0.298, 0.340] | > | < | < | < | < | larger than delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| minor32 | 0.273 [0.248, 0.296] | > | < | < | < | < | larger than delta = 0.001; smaller than delta = 0.01, 0.1, 0.316, 1 |
| norm | 0.002 [0.000, 0.015] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.000 [0.000, 0.002] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

### 2.7 After re-calibration on drifted clean data

What is left once the operator has absorbed the drift: the detectors stay fitted on `quora`, the calibration fold is replaced by 50% of the drifted clean records (whole units), and the modification is applied to the other drifted records and compared with their clean versions. Cells: A+.

**new documents**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.499, 0.502] | 0.500 [0.496, 0.504] | 0.542 [0.528, 0.558] | 0.833 [0.810, 0.855] | 1.000† |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.502] | 0.592 [0.583, 0.602] | 0.983 [0.974, 0.990] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.516 [0.513, 0.519] | 0.649 [0.631, 0.671] | 1.000† |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.524 [0.519, 0.529] | 0.727 [0.683, 0.765] | 1.000† |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.548 [0.539, 0.554] | 0.880 [0.841, 0.903] | 1.000† |
| lowvar4 | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.508 [0.500, 0.518] | 0.570 [0.548, 0.595] | 0.853 [0.823, 0.880] |
| lowvar32 | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.502] | 0.515 [0.506, 0.524] | 0.641 [0.615, 0.668] | 0.982 [0.973, 0.990] |
| diag | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.501] | 0.571 [0.562, 0.580] | 0.953 [0.940, 0.966] | 1.000† |
| minor1 | 0.665 [0.606, 0.702] | 0.957 [0.940, 0.973] | 0.996 [0.990, 1.000] | 0.999 [0.994, 1.000] | 1.000 [0.997, 1.000] |
| minor8 | 0.591 [0.571, 0.611] | 0.935 [0.916, 0.953] | 0.997 [0.993, 0.999] | 1.000 [1.000, 1.000] | 1.000† |
| minor32 | 0.549 [0.532, 0.568] | 0.920 [0.901, 0.936] | 0.997 [0.993, 0.999] | 1.000 [1.000, 1.000] | 1.000† |
| norm | 1.000 [0.997, 1.000] | 1.000† | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.495, 0.505] | 0.499 [0.494, 0.503] | 0.499 [0.494, 0.503] | 0.499 [0.493, 0.505] | 0.499 [0.493, 0.505] |

**held-out topic cluster: median (range) over 8**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 (0.500–0.500) | 0.500 (0.500–0.501) | 0.540 (0.535–0.545) | 0.833 (0.802–0.857) | 1.000 (1.000–1.000) |
| ocsvm | 0.500 (0.500–0.500) | 0.501 (0.501–0.501) | 0.591 (0.566–0.600) | 0.984 (0.947–0.989) | 1.000 (1.000–1.000) |
| knn1 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.521 (0.518–0.523) | 0.695 (0.668–0.711) | 1.000 (1.000–1.000) |
| knn5 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.533 (0.527–0.540) | 0.791 (0.742–0.824) | 1.000 (1.000–1.000) |
| pca | 0.500 (0.500–0.500) | 0.501 (0.500–0.501) | 0.560 (0.545–0.561) | 0.923 (0.865–0.933) | 1.000 (1.000–1.000) |
| lowvar4 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.507 (0.505–0.509) | 0.571 (0.566–0.579) | 0.848 (0.833–0.869) |
| lowvar32 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.516 (0.512–0.516) | 0.637 (0.625–0.649) | 0.982 (0.976–0.987) |
| diag | 0.500 (0.500–0.500) | 0.501 (0.501–0.501) | 0.575 (0.554–0.584) | 0.963 (0.910–0.973) | 1.000 (1.000–1.000) |
| minor1 | 0.659 (0.641–0.673) | 0.952 (0.949–0.957) | 0.996 (0.995–0.996) | 0.998 (0.997–0.999) | 1.000 (0.999–1.000) |
| minor8 | 0.575 (0.570–0.586) | 0.929 (0.923–0.934) | 0.996 (0.995–0.997) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| minor32 | 0.537 (0.534–0.550) | 0.911 (0.907–0.918) | 0.996 (0.994–0.996) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| norm | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| grid | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) |
| repeats | 0.500 (0.497–0.501) | 0.500 (0.497–0.501) | 0.500 (0.496–0.502) | 0.500 (0.497–0.502) | 0.500 (0.496–0.501) |

**other corpus `nfcorpus`**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.500, 0.500] | 0.501 [0.499, 0.502] | 0.543 [0.539, 0.549] | 0.847 [0.837, 0.855] | 1.000† |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.501, 0.501] | 0.593 [0.590, 0.597] | 0.986 [0.983, 0.988] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.539 [0.536, 0.540] | 0.828 [0.814, 0.837] | 1.000† |
| knn5 | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.501] | 0.554 [0.551, 0.557] | 0.906 [0.895, 0.918] | 1.000† |
| pca | 0.500 [0.500, 0.500] | 0.501 [0.501, 0.501] | 0.572 [0.570, 0.575] | 0.959 [0.955, 0.964] | 1.000† |
| lowvar4 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.508 [0.506, 0.511] | 0.576 [0.568, 0.584] | 0.860 [0.848, 0.868] |
| lowvar32 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.516 [0.514, 0.519] | 0.644 [0.636, 0.652] | 0.984 [0.981, 0.987] |
| diag | 0.500 [0.500, 0.500] | 0.501 [0.501, 0.501] | 0.580 [0.578, 0.583] | 0.972 [0.970, 0.975] | 1.000† |
| minor1 | 0.522 [0.514, 0.530] | 0.859 [0.844, 0.871] | 0.986 [0.982, 0.989] | 0.995 [0.994, 0.997] | 0.999 [0.997, 0.999] |
| minor8 | 0.526 [0.518, 0.531] | 0.860 [0.846, 0.871] | 0.988 [0.985, 0.991] | 0.999 [0.999, 1.000] | 1.000 [1.000, 1.000] |
| minor32 | 0.527 [0.519, 0.532] | 0.859 [0.846, 0.869] | 0.990 [0.987, 0.992] | 1.000 [1.000, 1.000] | 1.000† |
| norm | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] |

Flagged at alpha = 0.05, one-sided threshold re-calibrated on drifted clean data (first column: the clean drifted test vectors, which should be near alpha)

| detector | clean | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 4.8% [4.0%, 5.8%] | 4.8% (4050/83796) [4.0%, 5.7%] | 4.9% (4080/83796) [4.0%, 5.7%] | 6.6% (5527/83796) [5.4%, 7.7%] | 42.0% (35156/83796) [38.9%, 45.3%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| ocsvm | 4.9% [4.0%, 5.8%] | 4.9% (4092/83796) [4.0%, 5.9%] | 4.9% (4118/83796) [4.0%, 5.9%] | 9.3% (7807/83796) [8.1%, 10.6%] | 92.5% (77510/83796) [91.0%, 94.1%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| knn1 | 5.0% [3.9%, 6.1%] | 5.0% (4162/83796) [3.9%, 6.1%] | 5.0% (4159/83796) [3.9%, 6.1%] | 7.1% (5938/83796) [5.8%, 8.5%] | 46.9% (39279/83796) [43.0%, 51.4%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| knn5 | 4.9% [4.0%, 5.9%] | 4.9% (4119/83796) [4.0%, 5.9%] | 4.9% (4130/83796) [4.0%, 5.9%] | 7.4% (6188/83796) [6.0%, 8.8%] | 62.6% (52468/83796) [59.3%, 66.0%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| pca | 4.9% [3.8%, 5.9%] | 4.9% (4098/83796) [3.8%, 5.9%] | 4.9% (4126/83796) [3.9%, 5.9%] | 7.9% (6644/83796) [6.5%, 9.2%] | 78.5% (65784/83796) [75.3%, 81.4%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| lowvar4 | 4.9% [3.8%, 6.6%] | 4.9% (4109/83796) [3.8%, 6.6%] | 4.9% (4122/83796) [3.8%, 6.6%] | 5.4% (4502/83796) [4.3%, 7.1%] | 10.1% (8493/83796) [8.5%, 12.4%] | 56.0% (46918/83796) [52.7%, 59.4%] |
| lowvar32 | 5.1% [4.2%, 6.1%] | 5.1% (4242/83796) [4.2%, 6.1%] | 5.1% (4250/83796) [4.1%, 6.1%] | 5.6% (4671/83796) [4.6%, 6.8%] | 12.8% (10749/83796) [10.9%, 15.2%] | 91.7% (76858/83796) [89.7%, 93.8%] |
| diag | 5.0% [4.1%, 6.0%] | 5.0% (4225/83796) [4.1%, 6.0%] | 5.1% (4264/83796) [4.2%, 6.1%] | 8.5% (7150/83796) [7.4%, 9.7%] | 85.4% (71577/83796) [83.4%, 87.2%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| minor1 | 5.2% [4.2%, 6.2%] | 9.0% (7513/83796) [7.8%, 10.3%] | 69.8% (58480/83796) [67.8%, 71.6%] | 96.9% (81170/83796) [96.2%, 97.5%] | 99.0% (82967/83796) [98.7%, 99.3%] | 99.7% (83536/83796) [99.5%, 99.8%] |
| minor8 | 5.2% [4.2%, 6.1%] | 8.9% (7484/83796) [7.8%, 10.2%] | 69.8% (58454/83796) [67.8%, 71.6%] | 96.9% (81187/83796) [96.2%, 97.5%] | 99.6% (83421/83796) [99.3%, 99.8%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| minor32 | 5.2% [4.2%, 6.2%] | 8.9% (7484/83796) [7.8%, 10.2%] | 69.7% (58425/83796) [67.7%, 71.5%] | 96.9% (81195/83796) [96.3%, 97.5%] | 99.9% (83695/83796) [99.8%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| norm | 5.1% [4.1%, 6.0%] | 100.0% (83792/83796) [100.0%, 100.0%] | 100.0% (83795/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| grid | 0.0% [0.0%, 0.0%] | 0.0% (0/83796) [0.0%, 0.0%] | 0.0% (0/83796) [0.0%, 0.0%] | 0.0% (0/83796) [0.0%, 0.0%] | 0.0% (0/83796) [0.0%, 0.0%] | 0.0% (0/83796) [0.0%, 0.0%] |
| repeats | 0.4% [0.3%, 0.6%] | 0.4% (371/83796) [0.3%, 0.6%] | 0.4% (338/83796) [0.2%, 0.6%] | 0.4% (313/83796) [0.2%, 0.5%] | 0.4% (351/83796) [0.3%, 0.6%] | 0.4% (319/83796) [0.2%, 0.6%] |


Run time: 1505 s wall clock with 4 worker(s); 190 fits, 31.5 s per fit on one core (mean).
