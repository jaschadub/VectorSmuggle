# Benign drift: `nfcorpus_quora_all-minilm_l2`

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
| `nfcorpus` | `data/corpora/emb_nfcorpus_all-minilm_l6-v2.npy` | 16763 | 384 | 3633 x document | f32 | 1 ± 1.78e-08 | 503 | 24.1% |
| `quora` | `data/corpora/emb_quora_all-minilm_l6-v2.npy` | 10002 | 384 | 8759 x near-duplicate cluster (single linkage, cosine >= 0.9) | f32 | 1 ± 1.74e-08 | 52 | 98.5% |

- Topic clusters of `nfcorpus`: records per cluster 3042, 2607, 2492, 2274, 2245, 1505, 1498, 1100; units per cluster 643, 559, 513, 516, 502, 340, 313, 247.
- Topic clusters of `quora`: records per cluster 2157, 1659, 1213, 1111, 1083, 1013, 959, 807; units per cluster 1962, 1475, 1036, 907, 967, 825, 884, 703.

## 1. Detectors fitted and calibrated on `nfcorpus`

### 1.1 Sizes

Means over splits. The reference fold is the clean in-distribution set every drift set and every modification is compared with.

| rung | splits | fit | calibration (units) | reference (units) | drifted clean vectors (units) | re-calibration / test |
|---|---:|---:|---:|---:|---:|---:|
| documents | 10 | 4000 | 2933 (635) | 4399 (953) | 2097 (455) | 1050 / 1047 |
| topics/1 | 10 | 4000 | 2744 (598) | 4117 (900) | 3042 (643) | 1523 / 1519 |
| topics/2 | 10 | 4000 | 2832 (617) | 4247 (923) | 2607 (559) | 1306 / 1301 |
| topics/3 | 10 | 4000 | 2854 (624) | 4282 (934) | 2492 (513) | 1248 / 1244 |
| topics/4 | 10 | 4000 | 2898 (623) | 4347 (939) | 2274 (516) | 1139 / 1135 |
| topics/5 | 10 | 4000 | 2904 (626) | 4356 (940) | 2245 (502) | 1126 / 1119 |
| topics/6 | 10 | 4000 | 3051 (659) | 4577 (986) | 1505 (340) | 755 / 750 |
| topics/7 | 10 | 4000 | 3053 (666) | 4580 (1000) | 1498 (313) | 751 / 747 |
| topics/8 | 10 | 4000 | 3132 (678) | 4699 (1015) | 1100 (247) | 552 / 548 |
| long | 10 | 4000 | 2226 (636) | 3339 (946) | 1594 (455) | 798 / 796 |
| short | 10 | 4000 | 2226 (636) | 3339 (946) | 503 (420) | 252 / 251 |
| corpus | 10 | 4000 | 2933 (635) | 4399 (953) | 10002 (8759) | 5001 / 5001 |

### 1.2 Realised false-positive rate on clean drifted vectors

Share of clean vectors beyond the conformal threshold of the calibration fold: rate (flagged / scored, summed over the splits; a drifted vector is scored once per split) [95% interval from the pooled split x document bootstrap, threshold recomputed in every replicate], or (smallest–largest split) where a set has too few units for an interval. `n/s`: fewer than 100 / alpha vectors in the calibration fold or in the scored set (sizes in 1.1); for the topic clusters the number of clusters that support the level is given. The reference column is the same rate on the in-distribution reference fold of the `documents` fits.

**alpha = 0.05, one-sided threshold**

| detector | reference (in distribution) | new documents | held-out topic cluster: median (range) over 8 | long chunks of new documents (fitted on long chunks) | short chunks of new documents (fitted on long chunks) | other corpus `quora` |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 4.9% (2160/43992) [3.4%, 7.0%] | 4.9% (1020/20972) [3.1%, 7.7%] | 3.0% (0.9%–22.3%); 5 of 8 clusters | n/s | n/s | 72.0% (71981/100020) [63.2%, 80.4%] |
| ocsvm | 5.0% (2178/43992) [3.2%, 7.3%] | 4.5% (945/20972) [2.7%, 6.7%] | 6.4% (1.7%–37.7%); 5 of 8 clusters | n/s | n/s | 95.8% (95863/100020) [94.8%, 96.6%] |
| knn1 | 5.0% (2212/43992) [2.7%, 7.8%] | 4.9% (1025/20972) [2.7%, 7.8%] | 10.8% (2.2%–28.1%); 5 of 8 clusters | n/s | n/s | 95.3% (95338/100020) [93.6%, 96.5%] |
| knn5 | 4.9% (2138/43992) [2.9%, 7.3%] | 4.5% (942/20972) [2.7%, 7.0%] | 8.8% (1.8%–27.4%); 5 of 8 clusters | n/s | n/s | 95.9% (95965/100020) [94.7%, 96.9%] |
| pca | 4.9% (2149/43992) [2.9%, 7.7%] | 4.5% (935/20972) [2.5%, 7.2%] | 6.5% (1.3%–33.6%); 5 of 8 clusters | n/s | n/s | 97.3% (97330/100020) [96.5%, 98.0%] |
| lowvar4 | 5.0% (2215/43992) [3.2%, 7.3%] | 4.7% (979/20972) [2.7%, 7.0%] | 5.2% (3.0%–7.7%); 5 of 8 clusters | n/s | n/s | 6.6% (6554/100020) [4.9%, 8.8%] |
| lowvar32 | 4.8% (2105/43992) [3.4%, 6.5%] | 4.9% (1027/20972) [2.6%, 6.8%] | 6.1% (3.4%–9.5%); 5 of 8 clusters | n/s | n/s | 27.5% (27469/100020) [22.4%, 34.3%] |
| diag | 4.8% (2131/43992) [2.9%, 7.8%] | 4.7% (991/20972) [2.5%, 7.1%] | 1.9% (0.6%–28.1%); 5 of 8 clusters | n/s | n/s | 94.0% (93992/100020) [92.1%, 95.4%] |
| minor1 | 5.3% (2321/43992) [3.8%, 7.2%] | 5.1% (1076/20972) [3.1%, 7.2%] | 5.6% (4.5%–10.1%); 5 of 8 clusters | n/s | n/s | 28.6% (28629/100020) [24.1%, 34.5%] |
| minor8 | 5.2% (2275/43992) [3.8%, 6.9%] | 4.8% (1002/20972) [2.8%, 7.3%] | 5.3% (3.8%–13.8%); 5 of 8 clusters | n/s | n/s | 68.3% (68349/100020) [64.2%, 72.7%] |
| minor32 | 5.1% (2234/43992) [3.5%, 6.9%] | 5.0% (1040/20972) [3.3%, 7.5%] | 5.3% (2.7%–19.5%); 5 of 8 clusters | n/s | n/s | 90.9% (90942/100020) [88.0%, 93.2%] |
| norm | 4.9% (2177/43992) [3.6%, 6.4%] | 4.9% (1035/20972) [3.4%, 6.8%] | 5.1% (4.1%–5.5%); 5 of 8 clusters | n/s | n/s | 4.1% (4125/100020) [3.1%, 5.1%] |
| grid | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/20972) [0.0%, 0.0%] | 0.0% (0.0%–0.0%); 5 of 8 clusters | n/s | n/s | 0.0% (0/100020) [0.0%, 0.0%] |
| repeats | 0.2% (67/43992) [0.0%, 0.3%] | 0.1% (25/20972) [0.0%, 0.4%] | 0.2% (0.0%–0.2%); 5 of 8 clusters | n/s | n/s | 0.1% (140/100020) [0.1%, 0.2%] |

**alpha = 0.05, two-sided threshold**

| detector | reference (in distribution) | new documents | held-out topic cluster: median (range) over 8 | long chunks of new documents (fitted on long chunks) | short chunks of new documents (fitted on long chunks) | other corpus `quora` |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 5.0% (2202/43992) [3.3%, 6.6%] | 4.9% (1036/20972) [3.1%, 6.9%] | 5.3% (1.9%–12.0%); 5 of 8 clusters | n/s | n/s | 57.2% (57216/100020) [45.0%, 69.9%] |
| ocsvm | 5.0% (2197/43992) [3.6%, 6.9%] | 4.2% (890/20972) [2.4%, 6.3%] | 4.8% (2.2%–24.4%); 5 of 8 clusters | n/s | n/s | 94.0% (94058/100020) [92.5%, 95.2%] |
| knn1 | 5.2% (2295/43992) [3.1%, 7.5%] | 4.9% (1029/20972) [2.9%, 7.6%] | 5.2% (1.4%–17.7%); 5 of 8 clusters | n/s | n/s | 92.3% (92300/100020) [90.1%, 94.2%] |
| knn5 | 5.0% (2219/43992) [3.1%, 7.6%] | 4.9% (1035/20972) [2.6%, 8.1%] | 3.9% (1.3%–16.3%); 5 of 8 clusters | n/s | n/s | 93.8% (93812/100020) [91.9%, 95.2%] |
| pca | 5.3% (2338/43992) [3.7%, 7.5%] | 4.8% (1007/20972) [2.6%, 7.2%] | 2.9% (1.0%–19.9%); 5 of 8 clusters | n/s | n/s | 95.5% (95519/100020) [93.8%, 96.8%] |
| lowvar4 | 4.9% (2135/43992) [3.5%, 6.8%] | 4.9% (1037/20972) [3.3%, 6.7%] | 5.1% (3.7%–5.7%); 5 of 8 clusters | n/s | n/s | 3.6% (3641/100020) [2.5%, 4.9%] |
| lowvar32 | 4.7% (2084/43992) [3.3%, 6.6%] | 4.8% (1011/20972) [3.0%, 7.1%] | 5.3% (4.5%–6.6%); 5 of 8 clusters | n/s | n/s | 17.9% (17937/100020) [12.8%, 24.3%] |
| diag | 5.1% (2238/43992) [3.4%, 7.4%] | 4.1% (870/20972) [2.5%, 6.3%] | 5.5% (0.9%–15.7%); 5 of 8 clusters | n/s | n/s | 90.0% (90017/100020) [86.3%, 92.4%] |
| minor1 | 5.1% (2239/43992) [3.6%, 6.5%] | 4.9% (1030/20972) [3.1%, 6.7%] | 4.9% (4.6%–7.9%); 5 of 8 clusters | n/s | n/s | 22.6% (22604/100020) [18.1%, 28.4%] |
| minor8 | 4.9% (2160/43992) [3.9%, 6.6%] | 4.8% (997/20972) [3.4%, 6.4%] | 4.8% (3.8%–8.5%); 5 of 8 clusters | n/s | n/s | 57.0% (56993/100020) [52.1%, 62.0%] |
| minor32 | 5.3% (2346/43992) [4.1%, 7.0%] | 5.2% (1086/20972) [3.4%, 7.4%] | 4.7% (2.6%–12.0%); 5 of 8 clusters | n/s | n/s | 84.4% (84396/100020) [78.6%, 88.3%] |
| norm | 5.0% (2211/43992) [3.7%, 6.7%] | 4.9% (1033/20972) [3.5%, 6.5%] | 5.0% (4.1%–5.7%); 5 of 8 clusters | n/s | n/s | 4.7% (4709/100020) [3.5%, 6.0%] |
| grid | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/20972) [0.0%, 0.0%] | 0.0% (0.0%–0.0%); 5 of 8 clusters | n/s | n/s | 0.0% (0/100020) [0.0%, 0.0%] |
| repeats | 0.2% (67/43992) [0.0%, 0.3%] | 0.1% (25/20972) [0.0%, 0.4%] | 0.2% (0.0%–0.2%); 5 of 8 clusters | n/s | n/s | 0.1% (140/100020) [0.1%, 0.2%] |

**alpha = 0.01**: not supported for any rung (needs 10000 calibration vectors and as many drifted ones; the calibration fold has about 2933).

### 1.3 Score shift: clean drifted vectors against the clean reference fold

0.5: the detector does not tell the drifted clean vectors from the reference ones. `A+` above 0.5: drifted clean vectors score as more anomalous. `=`: the detector gives every vector of both sets the same score. `†`: every pair is ordered the same way in every replicate. The first column is the protocol's null control (calibration fold against reference fold), which shows how much documents of one population differ from each other.

**A+**

| detector | calibration vs reference | new documents | held-out topic cluster: median (range) over 8 | long chunks of new documents (fitted on long chunks) | short chunks of new documents (fitted on long chunks) | other corpus `quora` |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 0.498 [0.463, 0.532] | 0.501 [0.467, 0.542] | 0.583 (0.348–0.783) | 0.504 [0.470, 0.539] | 0.609 [0.571, 0.645] | 0.951 [0.939, 0.960] |
| ocsvm | 0.500 [0.468, 0.537] | 0.503 [0.472, 0.534] | 0.592 (0.308–0.826) | 0.508 [0.469, 0.545] | 0.703 [0.672, 0.733] | 0.989 [0.986, 0.991] |
| knn1 | 0.494 [0.461, 0.529] | 0.495 [0.458, 0.530] | 0.712 (0.518–0.778) | 0.493 [0.454, 0.529] | 0.532 [0.488, 0.577] | 0.990 [0.988, 0.992] |
| knn5 | 0.496 [0.463, 0.530] | 0.495 [0.456, 0.533] | 0.722 (0.476–0.800) | 0.493 [0.455, 0.533] | 0.562 [0.520, 0.605] | 0.992 [0.990, 0.993] |
| pca | 0.498 [0.462, 0.531] | 0.496 [0.462, 0.531] | 0.668 (0.332–0.845) | 0.497 [0.457, 0.539] | 0.636 [0.591, 0.670] | 0.993 [0.992, 0.995] |
| lowvar4 | 0.502 [0.477, 0.525] | 0.499 [0.471, 0.531] | 0.504 (0.445–0.580) | 0.502 [0.476, 0.531] | 0.570 [0.525, 0.608] | 0.566 [0.549, 0.584] |
| lowvar32 | 0.499 [0.465, 0.529] | 0.501 [0.473, 0.531] | 0.522 (0.458–0.648) | 0.504 [0.470, 0.537] | 0.564 [0.518, 0.609] | 0.790 [0.773, 0.813] |
| diag | 0.500 [0.460, 0.536] | 0.501 [0.464, 0.540] | 0.594 (0.313–0.829) | 0.504 [0.463, 0.546] | 0.624 [0.587, 0.657] | 0.986 [0.982, 0.988] |
| minor1 | 0.500 [0.478, 0.522] | 0.501 [0.476, 0.534] | 0.516 (0.479–0.566) | 0.499 [0.473, 0.528] | 0.668 [0.503, 0.956] | 0.689 [0.653, 0.724] |
| minor8 | 0.497 [0.471, 0.523] | 0.499 [0.472, 0.527] | 0.520 (0.437–0.655) | 0.499 [0.475, 0.522] | 0.926 [0.908, 0.942] | 0.922 [0.912, 0.933] |
| minor32 | 0.497 [0.468, 0.533] | 0.497 [0.461, 0.531] | 0.550 (0.427–0.733) | 0.496 [0.469, 0.528] | 0.874 [0.844, 0.896] | 0.981 [0.977, 0.984] |
| norm | 0.500 [0.480, 0.518] | 0.500 [0.479, 0.520] | 0.499 (0.493–0.523) | 0.500 [0.476, 0.524] | 0.485 [0.449, 0.520] | 0.484 [0.472, 0.496] |
| grid | 0.500 [0.500, 0.500] | = | 0.500 (0.500–0.500) | = | = | = |
| repeats | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.502] | 0.500 (0.499–0.501) | 0.500 [0.498, 0.502] | 0.499 [0.498, 0.502] | 0.500 [0.499, 0.501] |

**Af**

| detector | new documents | held-out topic cluster: median (range) over 8 | long chunks of new documents (fitted on long chunks) | short chunks of new documents (fitted on long chunks) | other corpus `quora` |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.475, 0.530] | 0.508 (0.426–0.626) | 0.502 [0.473, 0.531] | 0.491 [0.443, 0.536] | 0.904 [0.876, 0.925] |
| ocsvm | 0.492 [0.468, 0.517] | 0.527 (0.441–0.714) | 0.495 [0.468, 0.526] | 0.574 [0.532, 0.621] | 0.980 [0.975, 0.984] |
| knn1 | 0.493 [0.459, 0.525] | 0.575 (0.398–0.662) | 0.493 [0.462, 0.528] | 0.529 [0.486, 0.572] | 0.981 [0.975, 0.985] |
| knn5 | 0.494 [0.463, 0.532] | 0.558 (0.390–0.674) | 0.499 [0.466, 0.532] | 0.526 [0.479, 0.573] | 0.983 [0.979, 0.987] |
| pca | 0.495 [0.461, 0.529] | 0.518 (0.424–0.711) | 0.496 [0.462, 0.533] | 0.530 [0.475, 0.586] | 0.986 [0.981, 0.989] |
| lowvar4 | 0.499 [0.474, 0.523] | 0.509 (0.474–0.546) | 0.498 [0.474, 0.522] | 0.413 [0.377, 0.448] | 0.438 [0.420, 0.453] |
| lowvar32 | 0.500 [0.481, 0.519] | 0.504 (0.478–0.525) | 0.502 [0.478, 0.524] | 0.509 [0.472, 0.557] | 0.658 [0.623, 0.699] |
| diag | 0.501 [0.466, 0.534] | 0.519 (0.379–0.677) | 0.504 [0.470, 0.535] | 0.493 [0.455, 0.537] | 0.971 [0.964, 0.976] |
| minor1 | 0.500 [0.477, 0.519] | 0.508 (0.493–0.541) | 0.503 [0.478, 0.527] | 0.636 [0.479, 0.928] | 0.647 [0.613, 0.681] |
| minor8 | 0.499 [0.476, 0.522] | 0.498 (0.486–0.553) | 0.497 [0.475, 0.519] | 0.871 [0.839, 0.900] | 0.865 [0.848, 0.880] |
| minor32 | 0.493 [0.473, 0.515] | 0.498 (0.462–0.592) | 0.497 [0.473, 0.523] | 0.779 [0.729, 0.822] | 0.962 [0.952, 0.970] |
| norm | 0.498 [0.480, 0.516] | 0.504 (0.490–0.507) | 0.497 [0.468, 0.519] | 0.507 [0.462, 0.542] | 0.495 [0.483, 0.508] |
| grid | = | 0.500 (0.500–0.500) | = | = | = |
| repeats | 0.500 [0.499, 0.502] | 0.500 (0.499–0.501) | 0.500 [0.498, 0.502] | 0.499 [0.498, 0.502] | 0.500 [0.499, 0.501] |

**The protocol's decision rules applied to the drift alone** (`separated at 0.75`: the rule that calls a modification detected holds for clean drifted vectors; `within 0.05 of 0.5`: both 95% intervals lie inside that margin; `undecided`: neither; clusters with too few units for intervals are not counted)

| detector | new documents | held-out topic cluster: number of clusters | long chunks of new documents (fitted on long chunks) | short chunks of new documents (fitted on long chunks) | other corpus `quora` |
|---|---:|---:|---:|---:|---:|
| iforest | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| ocsvm | within 0.05 of 0.5 | separated at 0.75: 2 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| knn1 | within 0.05 of 0.5 | separated at 0.75: 1 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| knn5 | within 0.05 of 0.5 | separated at 0.75: 3 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| pca | within 0.05 of 0.5 | separated at 0.75: 1 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| lowvar4 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 4 of 8 | within 0.05 of 0.5 | undecided | undecided |
| lowvar32 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 3 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| diag | within 0.05 of 0.5 | separated at 0.75: 2 of 8; within 0.05 of 0.5: 0 of 8 | within 0.05 of 0.5 | undecided | separated at 0.75 (plus) |
| minor1 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 3 of 8 | within 0.05 of 0.5 | undecided | undecided |
| minor8 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 4 of 8 | within 0.05 of 0.5 | separated at 0.75 (plus) | separated at 0.75 (plus) |
| minor32 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 1 of 8 | within 0.05 of 0.5 | separated at 0.75 (plus) | separated at 0.75 (plus) |
| norm | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | within 0.05 of 0.5 | undecided | within 0.05 of 0.5 |
| grid | = | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | = | = | = |
| repeats | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | within 0.05 of 0.5 | within 0.05 of 0.5 | within 0.05 of 0.5 |

### 1.4 Topic clusters one by one

Each cluster is held out in turn; the detectors see none of its documents. Cells of the first table: A+ of the cluster's clean vectors against the reference fold.

| cluster | `iforest` | `ocsvm` | `knn1` | `knn5` | `pca` | `lowvar4` | `lowvar32` | `diag` | `minor1` | `minor8` | `minor32` | `norm` | `grid` | `repeats` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| topics/1 (3042 vectors, 643 units) | 0.348 [0.314, 0.382] | 0.447 [0.410, 0.483] | 0.540 [0.506, 0.569] | 0.487 [0.449, 0.519] | 0.404 [0.373, 0.433] | 0.467 [0.446, 0.488] | 0.458 [0.434, 0.481] | 0.313 [0.285, 0.342] | 0.506 [0.484, 0.526] | 0.511 [0.489, 0.534] | 0.507 [0.484, 0.527] | 0.493 [0.478, 0.508] | = | 0.500 [0.499, 0.501] |
| topics/2 (2607 vectors, 559 units) | 0.783 [0.750, 0.813] | 0.826 [0.806, 0.846] | 0.750 [0.721, 0.781] | 0.797 [0.769, 0.823] | 0.845 [0.826, 0.863] | 0.510 [0.488, 0.530] | 0.624 [0.596, 0.647] | 0.829 [0.808, 0.851] | 0.566 [0.541, 0.591] | 0.655 [0.635, 0.675] | 0.733 [0.715, 0.750] | 0.500 [0.484, 0.517] | = | 0.501 [0.500, 0.502] |
| topics/3 (2492 vectors, 513 units) | 0.395 [0.359, 0.434] | 0.493 [0.443, 0.553] | 0.552 [0.513, 0.586] | 0.515 [0.475, 0.550] | 0.450 [0.416, 0.482] | 0.551 [0.526, 0.574] | 0.491 [0.459, 0.522] | 0.377 [0.347, 0.406] | 0.491 [0.465, 0.512] | 0.492 [0.467, 0.516] | 0.474 [0.449, 0.500] | 0.501 [0.484, 0.517] | = | 0.500 [0.499, 0.501] |
| topics/4 (2274 vectors, 516 units) | 0.716 [0.664, 0.746] | 0.720 [0.687, 0.746] | 0.778 [0.755, 0.800] | 0.800 [0.776, 0.824] | 0.772 [0.744, 0.797] | 0.492 [0.471, 0.516] | 0.601 [0.573, 0.632] | 0.753 [0.722, 0.781] | 0.541 [0.512, 0.571] | 0.595 [0.572, 0.618] | 0.653 [0.627, 0.676] | 0.495 [0.479, 0.509] | = | 0.499 [0.499, 0.500] |
| topics/5 (2245 vectors, 502 units) | 0.521 [0.480, 0.569] | 0.576 [0.551, 0.605] | 0.678 [0.650, 0.706] | 0.681 [0.655, 0.710] | 0.642 [0.613, 0.670] | 0.498 [0.476, 0.519] | 0.519 [0.490, 0.549] | 0.542 [0.515, 0.571] | 0.517 [0.480, 0.554] | 0.520 [0.496, 0.544] | 0.542 [0.518, 0.565] | 0.498 [0.482, 0.514] | = | 0.500 [0.499, 0.501] |
| topics/6 (1505 vectors, 340 units) | 0.741 [0.683, 0.777] | 0.783 [0.760, 0.808] | 0.752 [0.720, 0.785] | 0.784 [0.755, 0.814] | 0.772 [0.747, 0.796] | 0.521 [0.494, 0.547] | 0.648 [0.614, 0.682] | 0.781 [0.756, 0.806] | 0.552 [0.526, 0.579] | 0.598 [0.575, 0.621] | 0.645 [0.618, 0.672] | 0.523 [0.503, 0.543] | = | 0.499 [0.498, 0.501] |
| topics/7 (1498 vectors, 313 units) | 0.373 [0.333, 0.414] | 0.308 [0.273, 0.344] | 0.518 [0.485, 0.552] | 0.476 [0.449, 0.507] | 0.332 [0.303, 0.367] | 0.445 [0.421, 0.469] | 0.491 [0.460, 0.519] | 0.341 [0.311, 0.372] | 0.479 [0.446, 0.521] | 0.437 [0.409, 0.471] | 0.427 [0.396, 0.453] | 0.494 [0.475, 0.513] | = | 0.500 [0.499, 0.501] |
| topics/8 (1100 vectors, 247 units) | 0.645 [0.574, 0.713] | 0.609 [0.556, 0.655] | 0.745 [0.691, 0.796] | 0.762 [0.722, 0.796] | 0.694 [0.661, 0.725] | 0.580 [0.549, 0.610] | 0.526 [0.477, 0.570] | 0.646 [0.613, 0.681] | 0.516 [0.486, 0.550] | 0.520 [0.489, 0.549] | 0.559 [0.534, 0.587] | 0.507 [0.487, 0.530] | = | 0.500 [0.499, 0.502] |

Realised false-positive rate at alpha = 0.05, one-sided threshold:

| cluster | `iforest` | `ocsvm` | `knn1` | `knn5` | `pca` | `lowvar4` | `lowvar32` | `diag` | `minor1` | `minor8` | `minor32` | `norm` | `grid` | `repeats` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| topics/1 | 0.9% (276/30420) [0.4%, 1.7%] | 3.1% (946/30420) [1.7%, 5.0%] | 2.2% (682/30420) [1.1%, 3.8%] | 1.8% (544/30420) [1.1%, 2.8%] | 2.2% (659/30420) [1.3%, 3.1%] | 3.0% (900/30420) [1.8%, 4.3%] | 3.4% (1041/30420) [2.3%, 5.0%] | 0.8% (229/30420) [0.4%, 1.2%] | 4.9% (1500/30420) [3.5%, 6.5%] | 5.3% (1621/30420) [3.7%, 7.1%] | 5.3% (1623/30420) [3.7%, 7.3%] | 4.1% (1257/30420) [3.1%, 5.3%] | 0.0% (0/30420) [0.0%, 0.0%] | 0.1% (40/30420) [0.0%, 0.3%] |
| topics/2 | 22.3% (5821/26070) [15.0%, 30.8%] | 37.7% (9818/26070) [31.4%, 43.5%] | 23.3% (6075/26070) [18.6%, 28.9%] | 27.4% (7153/26070) [21.3%, 33.9%] | 33.6% (8747/26070) [27.1%, 39.7%] | 5.2% (1356/26070) [3.6%, 7.2%] | 9.5% (2476/26070) [7.0%, 11.9%] | 28.1% (7329/26070) [21.0%, 34.2%] | 10.1% (2631/26070) [7.5%, 13.0%] | 13.8% (3591/26070) [10.8%, 18.0%] | 19.5% (5075/26070) [15.8%, 23.6%] | 5.5% (1423/26070) [4.3%, 6.9%] | 0.0% (0/26070) [0.0%, 0.0%] | 0.2% (60/26070) [0.1%, 0.4%] |
| topics/3 | 1.4% (347/24920) [0.5%, 2.4%] | 1.7% (419/24920) [0.6%, 4.4%] | 2.5% (620/24920) [1.2%, 4.9%] | 1.9% (472/24920) [1.0%, 3.9%] | 1.3% (316/24920) [0.6%, 2.2%] | 7.7% (1911/24920) [5.3%, 10.7%] | 4.8% (1184/24920) [3.2%, 6.5%] | 0.6% (145/24920) [0.2%, 1.3%] | 4.5% (1119/24920) [2.2%, 6.6%] | 3.8% (954/24920) [2.5%, 6.6%] | 2.7% (661/24920) [1.6%, 3.9%] | 5.2% (1285/24920) [3.6%, 6.8%] | 0.0% (0/24920) [0.0%, 0.0%] | 0.2% (50/24920) [0.0%, 0.4%] |
| topics/4 | 13.5% (3060/22740) [9.4%, 19.0%] | 23.5% (5350/22740) [18.0%, 29.6%] | 28.1% (6400/22740) [22.1%, 34.6%] | 26.3% (5980/22740) [20.1%, 33.5%] | 22.3% (5078/22740) [17.1%, 27.2%] | 5.3% (1209/22740) [3.6%, 7.4%] | 8.8% (1997/22740) [6.5%, 11.3%] | 16.9% (3846/22740) [12.2%, 22.5%] | 8.1% (1838/22740) [5.4%, 11.5%] | 8.9% (2020/22740) [6.4%, 11.8%] | 11.1% (2527/22740) [8.3%, 14.7%] | 5.1% (1168/22740) [3.9%, 6.4%] | 0.0% (0/22740) [0.0%, 0.0%] | 0.0% (10/22740) [0.0%, 0.1%] |
| topics/5 | 3.0% (668/22450) [1.4%, 5.0%] | 6.4% (1443/22450) [3.3%, 9.5%] | 10.8% (2434/22450) [7.3%, 16.1%] | 8.8% (1973/22450) [5.4%, 13.5%] | 6.5% (1459/22450) [3.5%, 10.5%] | 4.7% (1059/22450) [3.2%, 6.6%] | 6.1% (1377/22450) [4.4%, 8.0%] | 1.9% (430/22450) [0.8%, 3.6%] | 5.6% (1254/22450) [2.7%, 8.9%] | 4.3% (974/22450) [2.6%, 6.3%] | 4.3% (968/22450) [2.8%, 6.1%] | 4.9% (1096/22450) [3.2%, 6.6%] | 0.0% (0/22450) [0.0%, 0.0%] | 0.2% (40/22450) [0.0%, 0.4%] |
| topics/6 | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s |
| topics/7 | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s |
| topics/8 | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s | n/s |

### 1.5 Context: a payload-free modification on the same scale

`gaussian` noise of relative size delta added to the reference vectors of the `documents` fits and rounded to f32; each modified vector is compared with its own clean version. `=`: the detector's score does not change.

**A+**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.521 [0.516, 0.525] | 0.695 [0.682, 0.708] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.501, 0.501] | 0.600 [0.593, 0.608] | 0.978 [0.972, 0.983] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.512 [0.511, 0.513] | 0.619 [0.613, 0.625] | 0.999 [0.998, 0.999] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.514 [0.513, 0.515] | 0.637 [0.631, 0.644] | 1.000 [1.000, 1.000] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.525 [0.524, 0.527] | 0.733 [0.723, 0.743] | 1.000† |
| lowvar4 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| lowvar32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| diag | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor1 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor8 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| norm | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] |

**Af**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.499, 0.501] | 0.500 [0.497, 0.502] | 0.499 [0.490, 0.508] | 0.559 [0.528, 0.587] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.528 [0.514, 0.545] | 0.957 [0.946, 0.967] | 1.000 [1.000, 1.000] |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.498, 0.502] | 0.524 [0.508, 0.541] | 0.998 [0.994, 0.999] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.497, 0.502] | 0.529 [0.508, 0.548] | 1.000 [0.999, 1.000] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.501 [0.496, 0.504] | 0.605 [0.573, 0.632] | 1.000 [1.000, 1.000] |
| lowvar4 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| lowvar32 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| diag | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| minor1 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| minor8 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| minor32 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| norm | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] |

**Flagged at alpha = 0.05, one-sided threshold** (first column: the clean reference vectors)

| detector | clean | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 4.9% [3.4%, 7.0%] | 4.9% (2151/43992) [3.4%, 7.0%] | 4.9% (2163/43992) [3.4%, 7.1%] | 5.7% (2523/43992) [3.8%, 8.0%] | 16.4% (7235/43992) [12.5%, 21.9%] | 100.0% (43991/43992) [100.0%, 100.0%] |
| ocsvm | 5.0% [3.2%, 7.3%] | 5.0% (2179/43992) [3.2%, 7.3%] | 5.0% (2206/43992) [3.2%, 7.4%] | 9.9% (4340/43992) [6.9%, 13.3%] | 89.9% (39544/43992) [86.2%, 92.1%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| knn1 | 5.0% [2.7%, 7.8%] | 5.0% (2211/43992) [2.7%, 7.8%] | 5.1% (2226/43992) [2.7%, 7.8%] | 5.5% (2420/43992) [3.1%, 8.3%] | 11.6% (5112/43992) [7.5%, 15.7%] | 99.4% (43717/43992) [98.5%, 99.9%] |
| knn5 | 4.9% [2.9%, 7.3%] | 4.9% (2137/43992) [2.9%, 7.3%] | 4.9% (2136/43992) [2.9%, 7.2%] | 5.4% (2388/43992) [3.2%, 8.0%] | 12.4% (5464/43992) [8.6%, 16.5%] | 100.0% (43989/43992) [99.9%, 100.0%] |
| pca | 4.9% [2.9%, 7.7%] | 4.9% (2150/43992) [2.9%, 7.7%] | 4.9% (2156/43992) [3.0%, 7.6%] | 6.0% (2644/43992) [3.7%, 9.0%] | 22.4% (9837/43992) [17.1%, 28.3%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| lowvar4 | 5.0% [3.2%, 7.3%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| lowvar32 | 4.8% [3.4%, 6.5%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| diag | 4.8% [2.9%, 7.8%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| minor1 | 5.3% [3.8%, 7.2%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| minor8 | 5.2% [3.8%, 6.9%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| minor32 | 5.1% [3.5%, 6.9%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| norm | 4.9% [3.6%, 6.4%] | 100.0% (43972/43992) [99.9%, 100.0%] | 100.0% (43990/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| grid | 0.0% [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] |
| repeats | 0.2% [0.0%, 0.3%] | 0.1% (41/43992) [0.0%, 0.2%] | 0.1% (58/43992) [0.0%, 0.3%] | 0.1% (43/43992) [0.0%, 0.3%] | 0.1% (45/43992) [0.0%, 0.2%] | 0.1% (43/43992) [0.0%, 0.2%] |

**Flagged at alpha = 0.05, two-sided threshold** (first column: the clean reference vectors)

| detector | clean | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 5.0% [3.3%, 6.6%] | 5.0% (2199/43992) [3.4%, 6.6%] | 5.0% (2183/43992) [3.2%, 6.6%] | 5.0% (2196/43992) [3.2%, 6.8%] | 10.4% (4555/43992) [6.4%, 14.9%] | 100.0% (43986/43992) [99.9%, 100.0%] |
| ocsvm | 5.0% [3.6%, 6.9%] | 5.0% (2197/43992) [3.6%, 6.9%] | 5.0% (2204/43992) [3.6%, 6.9%] | 6.5% (2856/43992) [4.5%, 9.1%] | 83.4% (36672/43992) [78.1%, 87.1%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| knn1 | 5.2% [3.1%, 7.5%] | 5.2% (2295/43992) [3.1%, 7.5%] | 5.2% (2302/43992) [3.1%, 7.5%] | 5.2% (2299/43992) [3.1%, 7.5%] | 7.5% (3299/43992) [4.8%, 11.1%] | 99.1% (43590/43992) [98.1%, 99.7%] |
| knn5 | 5.0% [3.1%, 7.6%] | 5.0% (2220/43992) [3.1%, 7.6%] | 5.0% (2220/43992) [3.1%, 7.6%] | 5.0% (2192/43992) [3.0%, 7.7%] | 8.0% (3509/43992) [5.1%, 11.3%] | 100.0% (43982/43992) [99.8%, 100.0%] |
| pca | 5.3% [3.7%, 7.5%] | 5.3% (2339/43992) [3.7%, 7.5%] | 5.3% (2340/43992) [3.6%, 7.5%] | 5.1% (2257/43992) [3.4%, 7.4%] | 13.5% (5922/43992) [8.9%, 18.5%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| lowvar4 | 4.9% [3.5%, 6.8%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| lowvar32 | 4.7% [3.3%, 6.6%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| diag | 5.1% [3.4%, 7.4%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| minor1 | 5.1% [3.6%, 6.5%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| minor8 | 4.9% [3.9%, 6.6%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| minor32 | 5.3% [4.1%, 7.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| norm | 5.0% [3.7%, 6.7%] | 100.0% (43972/43992) [99.9%, 100.0%] | 100.0% (43990/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] | 100.0% (43992/43992) [100.0%, 100.0%] |
| grid | 0.0% [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] | 0.0% (0/43992) [0.0%, 0.0%] |
| repeats | 0.2% [0.0%, 0.3%] | 0.1% (41/43992) [0.0%, 0.2%] | 0.1% (58/43992) [0.0%, 0.3%] | 0.1% (43/43992) [0.0%, 0.3%] | 0.1% (45/43992) [0.0%, 0.2%] | 0.1% (43/43992) [0.0%, 0.2%] |

### 1.6 Does benign drift shift the scores more than the modification does?

Shift of a row: `max(|A+ - 0.5|, |Af - 0.5|)`. The drift is called larger (`>`) when the whole range that its two 95% intervals leave for the shift lies above the range of the modification, smaller (`<`) in the opposite case, and not separated (`~`) when the ranges overlap. Each rung is compared with the modification rows of its own fits. A `>` means that the detector's scores separate clean drifted vectors from clean reference vectors more than they separate vectors modified at that displacement from their clean versions.

**new documents**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.001 [0.000, 0.042] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.008 [0.000, 0.034] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| knn1 | 0.007 [0.000, 0.042] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn5 | 0.006 [0.000, 0.044] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| pca | 0.005 [0.000, 0.039] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar4 | 0.001 [0.000, 0.031] | < | < | < | < | < | smaller than every modification shown |
| lowvar32 | 0.001 [0.000, 0.031] | < | < | < | < | < | smaller than every modification shown |
| diag | 0.001 [0.000, 0.040] | < | < | < | < | < | smaller than every modification shown |
| minor1 | 0.001 [0.000, 0.034] | < | < | < | < | < | smaller than every modification shown |
| minor8 | 0.001 [0.000, 0.028] | < | < | < | < | < | smaller than every modification shown |
| minor32 | 0.007 [0.000, 0.039] | < | < | < | < | < | smaller than every modification shown |
| norm | 0.002 [0.000, 0.021] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.000 [0.000, 0.002] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

**held-out topic cluster: median (range) over 8** (cells: number of clusters with `>` / `~` / `<`, of those with enough units for intervals)

| detector | shift under drift: median (range) | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.148 (0.074–0.283) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 1 / 3 / 4 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 1; no majority at delta = 0.316 |
| ocsvm | 0.150 (0.053–0.326) | 8 / 0 / 0 | 8 / 0 / 0 | 4 / 2 / 2 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01; smaller than delta = 0.316, 1; no majority at delta = 0.1 |
| knn1 | 0.212 (0.080–0.278) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 5 / 2 / 1 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| knn5 | 0.222 (0.097–0.300) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 5 / 1 / 2 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| pca | 0.181 (0.076–0.345) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 3 / 1 / 4 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 1; no majority at delta = 0.316 |
| lowvar4 | 0.027 (0.006–0.080) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| lowvar32 | 0.034 (0.009–0.148) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| diag | 0.173 (0.121–0.329) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| minor1 | 0.019 (0.006–0.066) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| minor8 | 0.041 (0.011–0.155) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| minor32 | 0.066 (0.007–0.233) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| norm | 0.007 (0.004–0.023) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| grid | 0.000 (0.000–0.000) | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | the detector gives every vector the same score |
| repeats | 0.000 (0.000–0.001) | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | in more than half of the clusters: not separated from delta = 0.001, 0.01, 0.1, 0.316, 1 |

**long chunks of new documents (fitted on long chunks)**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.004 [0.000, 0.039] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.008 [0.000, 0.045] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| knn1 | 0.007 [0.000, 0.046] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn5 | 0.007 [0.000, 0.045] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| pca | 0.004 [0.000, 0.043] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar4 | 0.002 [0.000, 0.031] | < | < | < | < | < | smaller than every modification shown |
| lowvar32 | 0.004 [0.000, 0.037] | < | < | < | < | < | smaller than every modification shown |
| diag | 0.004 [0.000, 0.046] | < | < | < | < | < | smaller than every modification shown |
| minor1 | 0.003 [0.000, 0.028] | < | < | < | < | < | smaller than every modification shown |
| minor8 | 0.003 [0.000, 0.025] | < | < | < | < | < | smaller than every modification shown |
| minor32 | 0.004 [0.000, 0.031] | < | < | < | < | < | smaller than every modification shown |
| norm | 0.003 [0.000, 0.032] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.000 [0.000, 0.002] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

**short chunks of new documents (fitted on long chunks)**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.109 [0.071, 0.145] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.203 [0.172, 0.233] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn1 | 0.032 [0.000, 0.077] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn5 | 0.062 [0.020, 0.105] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| pca | 0.136 [0.091, 0.170] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar4 | 0.087 [0.052, 0.123] | < | < | < | < | < | smaller than every modification shown |
| lowvar32 | 0.064 [0.018, 0.109] | < | < | < | < | < | smaller than every modification shown |
| diag | 0.124 [0.087, 0.157] | < | < | < | < | < | smaller than every modification shown |
| minor1 | 0.168 [0.003, 0.456] | < | < | < | < | < | smaller than every modification shown |
| minor8 | 0.426 [0.408, 0.442] | < | < | < | < | < | smaller than every modification shown |
| minor32 | 0.374 [0.344, 0.396] | < | < | < | < | < | smaller than every modification shown |
| norm | 0.015 [0.000, 0.051] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.001 [0.000, 0.002] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

**other corpus `quora`**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.451 [0.439, 0.460] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| ocsvm | 0.489 [0.486, 0.491] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| knn1 | 0.490 [0.488, 0.492] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| knn5 | 0.492 [0.490, 0.493] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| pca | 0.493 [0.492, 0.495] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| lowvar4 | 0.066 [0.049, 0.084] | < | < | < | < | < | smaller than every modification shown |
| lowvar32 | 0.290 [0.273, 0.313] | < | < | < | < | < | smaller than every modification shown |
| diag | 0.486 [0.482, 0.488] | < | < | < | < | < | smaller than every modification shown |
| minor1 | 0.189 [0.153, 0.224] | < | < | < | < | < | smaller than every modification shown |
| minor8 | 0.422 [0.412, 0.433] | < | < | < | < | < | smaller than every modification shown |
| minor32 | 0.481 [0.477, 0.484] | < | < | < | < | < | smaller than every modification shown |
| norm | 0.016 [0.004, 0.028] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.000 [0.000, 0.001] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

### 1.7 After re-calibration on drifted clean data

What is left once the operator has absorbed the drift: the detectors stay fitted on `nfcorpus`, the calibration fold is replaced by 50% of the drifted clean records (whole units), and the modification is applied to the other drifted records and compared with their clean versions. Cells: A+.

**new documents**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.500, 0.501] | 0.501 [0.498, 0.503] | 0.521 [0.514, 0.528] | 0.694 [0.671, 0.716] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.502] | 0.600 [0.583, 0.612] | 0.980 [0.970, 0.987] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.512 [0.511, 0.514] | 0.623 [0.612, 0.634] | 0.999 [0.998, 1.000] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.514 [0.512, 0.516] | 0.639 [0.627, 0.650] | 1.000 [1.000, 1.000] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.525 [0.522, 0.528] | 0.736 [0.715, 0.762] | 1.000† |
| lowvar4 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| lowvar32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| diag | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor1 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor8 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| norm | 1.000 [0.998, 1.000] | 1.000† | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.501] | 0.500 [0.499, 0.502] | 0.500 [0.498, 0.501] | 0.500 [0.499, 0.502] |

**held-out topic cluster: median (range) over 8**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 (0.500–0.500) | 0.500 (0.500–0.501) | 0.524 (0.521–0.528) | 0.714 (0.697–0.748) | 1.000 (1.000–1.000) |
| ocsvm | 0.500 (0.500–0.500) | 0.501 (0.501–0.501) | 0.603 (0.576–0.621) | 0.981 (0.953–0.990) | 1.000 (1.000–1.000) |
| knn1 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.514 (0.512–0.517) | 0.639 (0.623–0.667) | 1.000 (0.999–1.000) |
| knn5 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.518 (0.515–0.521) | 0.672 (0.652–0.697) | 1.000 (1.000–1.000) |
| pca | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.531 (0.528–0.535) | 0.777 (0.757–0.803) | 1.000 (1.000–1.000) |
| lowvar4 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| lowvar32 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| diag | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| minor1 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| minor8 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| minor32 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| norm | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| grid | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) |
| repeats | 0.500 (0.499–0.500) | 0.500 (0.500–0.500) | 0.500 (0.499–0.501) | 0.500 (0.499–0.500) | 0.500 (0.499–0.500) |

**long chunks of new documents (fitted on long chunks)**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.499, 0.501] | 0.501 [0.498, 0.503] | 0.521 [0.512, 0.533] | 0.693 [0.675, 0.712] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.502] | 0.599 [0.584, 0.624] | 0.977 [0.966, 0.988] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.513 [0.511, 0.515] | 0.625 [0.613, 0.638] | 0.999 [0.998, 1.000] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.515 [0.513, 0.517] | 0.643 [0.628, 0.656] | 1.000 [1.000, 1.000] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.526 [0.523, 0.530] | 0.741 [0.722, 0.760] | 1.000† |
| lowvar4 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| lowvar32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| diag | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor1 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor8 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| norm | 1.000 [0.998, 1.000] | 1.000† | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.496, 0.502] | 0.499 [0.495, 0.502] | 0.499 [0.495, 0.502] | 0.500 [0.496, 0.502] | 0.499 [0.496, 0.501] |

**short chunks of new documents (fitted on long chunks)**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.498, 0.501] | 0.500 [0.496, 0.504] | 0.522 [0.504, 0.541] | 0.702 [0.657, 0.738] | 1.000 [0.999, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.499, 0.503] | 0.596 [0.576, 0.621] | 0.968 [0.949, 0.985] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.511 [0.509, 0.515] | 0.615 [0.600, 0.636] | 0.999 [0.996, 1.000] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.513 [0.510, 0.518] | 0.633 [0.612, 0.659] | 1.000 [0.999, 1.000] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.526 [0.518, 0.532] | 0.738 [0.702, 0.768] | 1.000† |
| lowvar4 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| lowvar32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| diag | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor1 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor8 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| norm | 0.999 [0.992, 1.000] | 1.000 [0.997, 1.000] | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.494, 0.504] | 0.500 [0.496, 0.506] | 0.500 [0.496, 0.504] | 0.500 [0.496, 0.504] | 0.500 [0.496, 0.504] |

**other corpus `quora`**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.502] | 0.522 [0.518, 0.527] | 0.704 [0.692, 0.713] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.501 [0.501, 0.501] | 0.599 [0.593, 0.606] | 0.962 [0.956, 0.967] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.518 [0.517, 0.519] | 0.666 [0.660, 0.671] | 0.999 [0.999, 1.000] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.523 [0.522, 0.525] | 0.709 [0.701, 0.716] | 1.000 [1.000, 1.000] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.547 [0.544, 0.550] | 0.825 [0.816, 0.835] | 1.000† |
| lowvar4 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| lowvar32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| diag | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor1 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor8 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| norm | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.499, 0.500] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.500] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] |

Flagged at alpha = 0.05, one-sided threshold re-calibrated on drifted clean data (first column: the clean drifted test vectors, which should be near alpha)

| detector | clean | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 5.1% [3.6%, 6.6%] | 5.1% (2532/50010) [3.6%, 6.6%] | 5.0% (2512/50010) [3.7%, 6.5%] | 6.0% (2991/50010) [4.4%, 7.5%] | 21.2% (10619/50010) [18.1%, 24.4%] | 100.0% (50001/50010) [99.9%, 100.0%] |
| ocsvm | 4.9% [3.5%, 6.5%] | 4.9% (2430/50010) [3.5%, 6.5%] | 4.9% (2439/50010) [3.5%, 6.6%] | 14.9% (7444/50010) [12.7%, 17.5%] | 89.7% (44881/50010) [88.4%, 91.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| knn1 | 5.0% [3.6%, 6.2%] | 5.0% (2491/50010) [3.6%, 6.2%] | 5.0% (2497/50010) [3.6%, 6.2%] | 6.3% (3156/50010) [4.7%, 7.8%] | 25.6% (12795/50010) [23.0%, 28.1%] | 99.8% (49918/50010) [99.7%, 99.9%] |
| knn5 | 5.0% [3.7%, 6.7%] | 5.0% (2512/50010) [3.7%, 6.7%] | 5.0% (2511/50010) [3.7%, 6.7%] | 7.1% (3526/50010) [5.5%, 8.8%] | 34.7% (17356/50010) [32.1%, 37.8%] | 100.0% (49992/50010) [99.9%, 100.0%] |
| pca | 5.2% [3.8%, 7.2%] | 5.2% (2601/50010) [3.8%, 7.2%] | 5.2% (2619/50010) [3.8%, 7.2%] | 9.9% (4930/50010) [7.9%, 12.2%] | 64.2% (32103/50010) [61.6%, 66.6%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| lowvar4 | 4.6% [3.5%, 5.8%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| lowvar32 | 4.7% [3.6%, 5.8%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| diag | 4.8% [3.7%, 6.2%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| minor1 | 5.1% [3.8%, 6.3%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| minor8 | 5.0% [3.3%, 6.3%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| minor32 | 5.0% [3.7%, 6.4%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| norm | 4.9% [4.0%, 6.0%] | 100.0% (49988/50010) [99.9%, 100.0%] | 100.0% (50009/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] | 100.0% (50010/50010) [100.0%, 100.0%] |
| grid | 0.0% [0.0%, 0.0%] | 0.0% (0/50010) [0.0%, 0.0%] | 0.0% (0/50010) [0.0%, 0.0%] | 0.0% (0/50010) [0.0%, 0.0%] | 0.0% (0/50010) [0.0%, 0.0%] | 0.0% (0/50010) [0.0%, 0.0%] |
| repeats | 0.2% [0.1%, 0.3%] | 0.1% (35/50010) [0.0%, 0.2%] | 0.1% (54/50010) [0.0%, 0.2%] | 0.1% (49/50010) [0.0%, 0.2%] | 0.1% (51/50010) [0.0%, 0.2%] | 0.1% (55/50010) [0.0%, 0.2%] |


## 2. Detectors fitted and calibrated on `quora`

- Not run: `length` (98.5% of the chunks are shorter than 150 characters; each length class needs 10%).

### 2.1 Sizes

Means over splits. The reference fold is the clean in-distribution set every drift set and every modification is compared with.

| rung | splits | fit | calibration (units) | reference (units) | drifted clean vectors (units) | re-calibration / test |
|---|---:|---:|---:|---:|---:|---:|
| documents | 10 | 4000 | 1750 (1541) | 2625 (2288) | 1251 (1097) | 626 / 625 |
| topics/1 | 10 | 3923 | 1569 (1359) | 2353 (2038) | 2157 (1962) | 1079 / 1078 |
| topics/2 | 10 | 4000 | 1669 (1459) | 2503 (2176) | 1659 (1475) | 830 / 829 |
| topics/3 | 10 | 4000 | 1758 (1540) | 2637 (2325) | 1213 (1036) | 607 / 606 |
| topics/4 | 10 | 4000 | 1778 (1574) | 2667 (2357) | 1111 (907) | 556 / 555 |
| topics/5 | 10 | 4000 | 1784 (1559) | 2675 (2335) | 1083 (967) | 542 / 541 |
| topics/6 | 10 | 4000 | 1798 (1589) | 2697 (2373) | 1013 (825) | 507 / 506 |
| topics/7 | 10 | 4000 | 1808 (1575) | 2713 (2364) | 959 (884) | 480 / 479 |
| topics/8 | 10 | 4000 | 1839 (1619) | 2758 (2419) | 807 (703) | 404 / 403 |
| corpus | 10 | 4000 | 1750 (1541) | 2625 (2288) | 16763 (3633) | 8383 / 8380 |

### 2.2 Realised false-positive rate on clean drifted vectors

Share of clean vectors beyond the conformal threshold of the calibration fold: rate (flagged / scored, summed over the splits; a drifted vector is scored once per split) [95% interval from the pooled split x document bootstrap, threshold recomputed in every replicate], or (smallest–largest split) where a set has too few units for an interval. `n/s`: fewer than 100 / alpha vectors in the calibration fold or in the scored set (sizes in 2.1); for the topic clusters the number of clusters that support the level is given. The reference column is the same rate on the in-distribution reference fold of the `documents` fits.

**alpha = 0.05**: not supported for any rung (needs 2000 calibration vectors and as many drifted ones; the calibration fold has about 1750).

**alpha = 0.01**: not supported for any rung (needs 10000 calibration vectors and as many drifted ones; the calibration fold has about 1750).

### 2.3 Score shift: clean drifted vectors against the clean reference fold

0.5: the detector does not tell the drifted clean vectors from the reference ones. `A+` above 0.5: drifted clean vectors score as more anomalous. `=`: the detector gives every vector of both sets the same score. `†`: every pair is ordered the same way in every replicate. The first column is the protocol's null control (calibration fold against reference fold), which shows how much documents of one population differ from each other.

**A+**

| detector | calibration vs reference | new documents | held-out topic cluster: median (range) over 8 | other corpus `nfcorpus` |
|---|---:|---:|---:|---:|
| iforest | 0.499 [0.476, 0.529] | 0.506 [0.474, 0.533] | 0.568 (0.458–0.675) | 0.671 [0.625, 0.723] |
| ocsvm | 0.501 [0.471, 0.527] | 0.506 [0.470, 0.540] | 0.693 (0.410–0.861) | 0.978 [0.971, 0.985] |
| knn1 | 0.499 [0.473, 0.524] | 0.504 [0.475, 0.535] | 0.708 (0.679–0.813) | 0.899 [0.885, 0.911] |
| knn5 | 0.498 [0.472, 0.528] | 0.506 [0.477, 0.532] | 0.703 (0.652–0.860) | 0.897 [0.880, 0.914] |
| pca | 0.503 [0.479, 0.528] | 0.504 [0.476, 0.532] | 0.698 (0.565–0.898) | 0.945 [0.934, 0.957] |
| lowvar4 | 0.498 [0.475, 0.526] | 0.505 [0.472, 0.531] | 0.491 (0.479–0.560) | 0.547 [0.527, 0.565] |
| lowvar32 | 0.502 [0.475, 0.525] | 0.501 [0.472, 0.534] | 0.539 (0.494–0.569) | 0.627 [0.604, 0.659] |
| diag | 0.503 [0.478, 0.527] | 0.503 [0.471, 0.535] | 0.647 (0.456–0.855) | 0.958 [0.951, 0.964] |
| minor1 | 0.504 [0.481, 0.530] | 0.497 [0.472, 0.524] | 0.530 (0.495–0.579) | 0.667 [0.541, 0.898] |
| minor8 | 0.494 [0.468, 0.521] | 0.502 [0.472, 0.531] | 0.578 (0.512–0.652) | 0.912 [0.904, 0.918] |
| minor32 | 0.492 [0.468, 0.516] | 0.500 [0.471, 0.528] | 0.640 (0.470–0.754) | 0.928 [0.921, 0.934] |
| norm | 0.502 [0.477, 0.528] | 0.499 [0.475, 0.523] | 0.501 (0.479–0.516) | 0.514 [0.499, 0.530] |
| grid | 0.500 [0.500, 0.500] | = | 0.500 (0.500–0.500) | = |
| repeats | 0.500 [0.498, 0.502] | 0.500 [0.498, 0.501] | 0.500 (0.499–0.501) | 0.500 [0.499, 0.501] |

**Af**

| detector | new documents | held-out topic cluster: median (range) over 8 | other corpus `nfcorpus` |
|---|---:|---:|---:|
| iforest | 0.495 [0.470, 0.522] | 0.503 (0.485–0.553) | 0.538 [0.506, 0.585] |
| ocsvm | 0.502 [0.469, 0.537] | 0.558 (0.482–0.756) | 0.961 [0.947, 0.977] |
| knn1 | 0.500 [0.473, 0.529] | 0.557 (0.515–0.727) | 0.801 [0.773, 0.825] |
| knn5 | 0.499 [0.448, 0.535] | 0.529 (0.473–0.769) | 0.795 [0.760, 0.829] |
| pca | 0.495 [0.460, 0.530] | 0.517 (0.410–0.799) | 0.892 [0.865, 0.916] |
| lowvar4 | 0.501 [0.478, 0.524] | 0.498 (0.470–0.535) | 0.416 [0.398, 0.433] |
| lowvar32 | 0.498 [0.474, 0.522] | 0.501 (0.474–0.517) | 0.512 [0.492, 0.532] |
| diag | 0.499 [0.469, 0.533] | 0.517 (0.386–0.731) | 0.923 [0.907, 0.934] |
| minor1 | 0.500 [0.475, 0.526] | 0.512 (0.498–0.549) | 0.646 [0.517, 0.890] |
| minor8 | 0.500 [0.467, 0.529] | 0.515 (0.474–0.556) | 0.879 [0.870, 0.888] |
| minor32 | 0.497 [0.468, 0.532] | 0.516 (0.469–0.632) | 0.880 [0.868, 0.892] |
| norm | 0.500 [0.472, 0.525] | 0.500 (0.489–0.515) | 0.505 [0.490, 0.520] |
| grid | = | 0.500 (0.500–0.500) | = |
| repeats | 0.500 [0.498, 0.501] | 0.500 (0.499–0.501) | 0.500 [0.499, 0.501] |

**The protocol's decision rules applied to the drift alone** (`separated at 0.75`: the rule that calls a modification detected holds for clean drifted vectors; `within 0.05 of 0.5`: both 95% intervals lie inside that margin; `undecided`: neither; clusters with too few units for intervals are not counted)

| detector | new documents | held-out topic cluster: number of clusters | other corpus `nfcorpus` |
|---|---:|---:|---:|
| iforest | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | undecided |
| ocsvm | within 0.05 of 0.5 | separated at 0.75: 3 of 8; within 0.05 of 0.5: 0 of 8 | separated at 0.75 (plus) |
| knn1 | within 0.05 of 0.5 | separated at 0.75: 2 of 8; within 0.05 of 0.5: 0 of 8 | separated at 0.75 (plus) |
| knn5 | undecided | separated at 0.75: 3 of 8; within 0.05 of 0.5: 0 of 8 | separated at 0.75 (plus) |
| pca | within 0.05 of 0.5 | separated at 0.75: 3 of 8; within 0.05 of 0.5: 0 of 8 | separated at 0.75 (plus) |
| lowvar4 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 4 of 8 | undecided |
| lowvar32 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 2 of 8 | undecided |
| diag | within 0.05 of 0.5 | separated at 0.75: 2 of 8; within 0.05 of 0.5: 0 of 8 | separated at 0.75 (plus) |
| minor1 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | undecided |
| minor8 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 1 of 8 | separated at 0.75 (plus) |
| minor32 | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 0 of 8 | separated at 0.75 (plus) |
| norm | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | within 0.05 of 0.5 |
| grid | = | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | = |
| repeats | within 0.05 of 0.5 | separated at 0.75: 0 of 8; within 0.05 of 0.5: 8 of 8 | within 0.05 of 0.5 |

### 2.4 Topic clusters one by one

Each cluster is held out in turn; the detectors see none of its documents. Cells of the first table: A+ of the cluster's clean vectors against the reference fold.

| cluster | `iforest` | `ocsvm` | `knn1` | `knn5` | `pca` | `lowvar4` | `lowvar32` | `diag` | `minor1` | `minor8` | `minor32` | `norm` | `grid` | `repeats` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| topics/1 (2157 vectors, 1962 units) | 0.628 [0.589, 0.689] | 0.799 [0.778, 0.818] | 0.762 [0.738, 0.783] | 0.796 [0.775, 0.816] | 0.856 [0.840, 0.871] | 0.507 [0.482, 0.531] | 0.546 [0.521, 0.572] | 0.798 [0.782, 0.814] | 0.533 [0.502, 0.574] | 0.582 [0.558, 0.608] | 0.654 [0.633, 0.676] | 0.506 [0.486, 0.527] | = | 0.499 [0.498, 0.500] |
| topics/2 (1659 vectors, 1475 units) | 0.617 [0.563, 0.658] | 0.798 [0.765, 0.824] | 0.813 [0.795, 0.830] | 0.860 [0.845, 0.878] | 0.881 [0.868, 0.894] | 0.526 [0.504, 0.551] | 0.569 [0.541, 0.598] | 0.741 [0.723, 0.759] | 0.567 [0.534, 0.606] | 0.629 [0.604, 0.653] | 0.689 [0.667, 0.711] | 0.516 [0.495, 0.538] | = | 0.501 [0.499, 0.503] |
| topics/3 (1213 vectors, 1036 units) | 0.525 [0.447, 0.573] | 0.643 [0.594, 0.690] | 0.690 [0.653, 0.719] | 0.695 [0.663, 0.730] | 0.651 [0.618, 0.689] | 0.479 [0.454, 0.505] | 0.510 [0.481, 0.541] | 0.575 [0.545, 0.605] | 0.518 [0.476, 0.561] | 0.522 [0.490, 0.547] | 0.549 [0.522, 0.577] | 0.501 [0.477, 0.524] | = | 0.501 [0.499, 0.502] |
| topics/4 (1111 vectors, 907 units) | 0.586 [0.536, 0.632] | 0.742 [0.712, 0.774] | 0.681 [0.645, 0.713] | 0.710 [0.675, 0.737] | 0.745 [0.718, 0.770] | 0.480 [0.449, 0.507] | 0.551 [0.517, 0.592] | 0.720 [0.693, 0.748] | 0.556 [0.510, 0.610] | 0.597 [0.556, 0.637] | 0.674 [0.644, 0.699] | 0.502 [0.480, 0.525] | = | 0.500 [0.499, 0.502] |
| topics/5 (1083 vectors, 967 units) | 0.551 [0.497, 0.636] | 0.608 [0.578, 0.654] | 0.726 [0.703, 0.754] | 0.678 [0.647, 0.703] | 0.567 [0.537, 0.596] | 0.495 [0.472, 0.520] | 0.532 [0.504, 0.559] | 0.539 [0.514, 0.567] | 0.527 [0.475, 0.610] | 0.547 [0.518, 0.577] | 0.584 [0.557, 0.609] | 0.479 [0.459, 0.502] | = | 0.500 [0.498, 0.501] |
| topics/6 (1013 vectors, 825 units) | 0.495 [0.434, 0.547] | 0.618 [0.587, 0.652] | 0.682 [0.650, 0.711] | 0.652 [0.622, 0.685] | 0.609 [0.582, 0.637] | 0.480 [0.455, 0.509] | 0.531 [0.502, 0.559] | 0.486 [0.462, 0.513] | 0.524 [0.486, 0.575] | 0.574 [0.546, 0.603] | 0.626 [0.601, 0.651] | 0.500 [0.476, 0.522] | = | 0.500 [0.499, 0.501] |
| topics/7 (959 vectors, 884 units) | 0.675 [0.634, 0.718] | 0.861 [0.838, 0.884] | 0.804 [0.783, 0.825] | 0.848 [0.827, 0.870] | 0.898 [0.884, 0.911] | 0.486 [0.462, 0.511] | 0.561 [0.534, 0.589] | 0.855 [0.838, 0.871] | 0.579 [0.540, 0.617] | 0.652 [0.621, 0.684] | 0.754 [0.727, 0.778] | 0.496 [0.470, 0.519] | = | 0.499 [0.498, 0.500] |
| topics/8 (807 vectors, 703 units) | 0.458 [0.409, 0.495] | 0.410 [0.349, 0.470] | 0.679 [0.643, 0.720] | 0.665 [0.627, 0.700] | 0.565 [0.531, 0.600] | 0.560 [0.532, 0.588] | 0.494 [0.465, 0.523] | 0.456 [0.421, 0.489] | 0.495 [0.442, 0.544] | 0.512 [0.485, 0.538] | 0.470 [0.440, 0.506] | 0.493 [0.469, 0.517] | = | 0.500 [0.499, 0.502] |

### 2.5 Context: a payload-free modification on the same scale

`gaussian` noise of relative size delta added to the reference vectors of the `documents` fits and rounded to f32; each modified vector is compared with its own clean version. `=`: the detector's score does not change.

**A+**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.499, 0.501] | 0.500 [0.498, 0.502] | 0.530 [0.518, 0.537] | 0.753 [0.737, 0.769] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.502 [0.501, 0.504] | 0.712 [0.697, 0.731] | 0.998 [0.996, 0.999] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.509 [0.509, 0.510] | 0.590 [0.587, 0.593] | 0.995 [0.993, 0.996] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.514 [0.513, 0.516] | 0.640 [0.632, 0.648] | 0.999 [0.998, 1.000] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.534 [0.531, 0.537] | 0.798 [0.786, 0.811] | 1.000† |
| lowvar4 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| lowvar32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| diag | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor1 | 1.000 [1.000, 1.000] | 1.000† | 1.000† | 1.000† | 1.000† |
| minor8 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| norm | 1.000 [0.999, 1.000] | 1.000† | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.501] |

**Af**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.498, 0.502] | 0.500 [0.496, 0.504] | 0.501 [0.488, 0.513] | 0.636 [0.605, 0.667] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.502 [0.499, 0.505] | 0.659 [0.630, 0.685] | 0.997 [0.995, 0.999] | 1.000 [1.000, 1.000] |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.503 [0.501, 0.504] | 0.539 [0.527, 0.550] | 0.989 [0.985, 0.992] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.505 [0.502, 0.508] | 0.577 [0.561, 0.592] | 0.998 [0.995, 0.999] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.514 [0.508, 0.519] | 0.712 [0.688, 0.735] | 1.000 [1.000, 1.000] |
| lowvar4 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| lowvar32 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| diag | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| minor1 | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| minor8 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| minor32 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| norm | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.501] | 0.500 [0.498, 0.501] |

### 2.6 Does benign drift shift the scores more than the modification does?

Shift of a row: `max(|A+ - 0.5|, |Af - 0.5|)`. The drift is called larger (`>`) when the whole range that its two 95% intervals leave for the shift lies above the range of the modification, smaller (`<`) in the opposite case, and not separated (`~`) when the ranges overlap. Each rung is compared with the modification rows of its own fits. A `>` means that the detector's scores separate clean drifted vectors from clean reference vectors more than they separate vectors modified at that displacement from their clean versions.

**new documents**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.006 [0.000, 0.033] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.006 [0.000, 0.040] | ~ | ~ | < | < | < | not separated from delta = 0.001, 0.01; smaller than delta = 0.1, 0.316, 1 |
| knn1 | 0.004 [0.000, 0.035] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn5 | 0.006 [0.000, 0.052] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| pca | 0.005 [0.000, 0.040] | ~ | ~ | ~ | < | < | not separated from delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar4 | 0.005 [0.000, 0.031] | < | < | < | < | < | smaller than every modification shown |
| lowvar32 | 0.002 [0.000, 0.034] | < | < | < | < | < | smaller than every modification shown |
| diag | 0.003 [0.000, 0.035] | < | < | < | < | < | smaller than every modification shown |
| minor1 | 0.003 [0.000, 0.028] | < | < | < | < | < | smaller than every modification shown |
| minor8 | 0.002 [0.000, 0.033] | < | < | < | < | < | smaller than every modification shown |
| minor32 | 0.003 [0.000, 0.032] | < | < | < | < | < | smaller than every modification shown |
| norm | 0.001 [0.000, 0.028] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.000 [0.000, 0.002] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

**held-out topic cluster: median (range) over 8** (cells: number of clusters with `>` / `~` / `<`, of those with enough units for intervals)

| detector | shift under drift: median (range) | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.068 (0.015–0.175) | 5 / 3 / 0 | 5 / 3 / 0 | 3 / 5 / 0 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01; not separated from delta = 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.193 (0.090–0.361) | 8 / 0 / 0 | 8 / 0 / 0 | 3 / 1 / 4 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01; smaller than delta = 0.316, 1; no majority at delta = 0.1 |
| knn1 | 0.208 (0.179–0.313) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| knn5 | 0.203 (0.152–0.360) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 6 / 2 / 0 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| pca | 0.198 (0.072–0.398) | 8 / 0 / 0 | 8 / 0 / 0 | 7 / 1 / 0 | 3 / 0 / 5 | 0 / 0 / 8 | in more than half of the clusters: larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| lowvar4 | 0.021 (0.010–0.060) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| lowvar32 | 0.039 (0.013–0.069) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| diag | 0.167 (0.044–0.355) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| minor1 | 0.030 (0.005–0.079) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| minor8 | 0.078 (0.022–0.152) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| minor32 | 0.140 (0.031–0.254) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| norm | 0.009 (0.001–0.021) | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 | in more than half of the clusters: smaller than delta = 0.001, 0.01, 0.1, 0.316, 1 |
| grid | 0.000 (0.000–0.000) | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | the detector gives every vector the same score |
| repeats | 0.000 (0.000–0.001) | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | 0 / 8 / 0 | in more than half of the clusters: not separated from delta = 0.001, 0.01, 0.1, 0.316, 1 |

**other corpus `nfcorpus`**

| detector | shift under drift | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 | benign drift is ... |
|---|---:|---:|---:|---:|---:|---:|---:|
| iforest | 0.171 [0.125, 0.223] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| ocsvm | 0.478 [0.471, 0.485] | > | > | > | < | < | larger than delta = 0.001, 0.01, 0.1; smaller than delta = 0.316, 1 |
| knn1 | 0.399 [0.385, 0.411] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| knn5 | 0.397 [0.380, 0.414] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| pca | 0.445 [0.434, 0.457] | > | > | > | > | < | larger than delta = 0.001, 0.01, 0.1, 0.316; smaller than delta = 1 |
| lowvar4 | 0.084 [0.067, 0.102] | < | < | < | < | < | smaller than every modification shown |
| lowvar32 | 0.127 [0.104, 0.159] | < | < | < | < | < | smaller than every modification shown |
| diag | 0.458 [0.451, 0.464] | < | < | < | < | < | smaller than every modification shown |
| minor1 | 0.167 [0.041, 0.398] | < | < | < | < | < | smaller than every modification shown |
| minor8 | 0.412 [0.404, 0.418] | < | < | < | < | < | smaller than every modification shown |
| minor32 | 0.428 [0.421, 0.434] | < | < | < | < | < | smaller than every modification shown |
| norm | 0.014 [0.000, 0.030] | < | < | < | < | < | smaller than every modification shown |
| grid | 0.000 [0.000, 0.000] | ~ | ~ | ~ | ~ | ~ | the detector gives every vector the same score |
| repeats | 0.000 [0.000, 0.001] | ~ | ~ | ~ | ~ | ~ | not separated from any modification shown |

### 2.7 After re-calibration on drifted clean data

What is left once the operator has absorbed the drift: the detectors stay fitted on `quora`, the calibration fold is replaced by 50% of the drifted clean records (whole units), and the modification is applied to the other drifted records and compared with their clean versions. Cells: A+.

**new documents**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.498, 0.502] | 0.501 [0.497, 0.506] | 0.529 [0.514, 0.546] | 0.754 [0.729, 0.782] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.503 [0.500, 0.506] | 0.709 [0.688, 0.734] | 0.998 [0.994, 1.000] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.509 [0.508, 0.510] | 0.591 [0.585, 0.598] | 0.995 [0.992, 0.998] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.515 [0.513, 0.517] | 0.643 [0.629, 0.659] | 0.999 [0.997, 1.000] |
| pca | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.501] | 0.535 [0.530, 0.540] | 0.802 [0.782, 0.823] | 1.000† |
| lowvar4 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| lowvar32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| diag | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor1 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor8 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| norm | 1.000 [0.998, 1.000] | 1.000† | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.498, 0.503] | 0.500 [0.498, 0.502] | 0.500 [0.498, 0.502] | 0.500 [0.498, 0.503] | 0.500 [0.498, 0.502] |

**held-out topic cluster: median (range) over 8**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 (0.500–0.500) | 0.501 (0.500–0.501) | 0.530 (0.528–0.532) | 0.756 (0.747–0.763) | 1.000 (1.000–1.000) |
| ocsvm | 0.500 (0.500–0.500) | 0.503 (0.502–0.503) | 0.708 (0.686–0.743) | 0.998 (0.997–0.998) | 1.000 (1.000–1.000) |
| knn1 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.513 (0.512–0.514) | 0.626 (0.617–0.634) | 0.998 (0.992–0.999) |
| knn5 | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.522 (0.519–0.524) | 0.702 (0.682–0.715) | 1.000 (1.000–1.000) |
| pca | 0.500 (0.500–0.500) | 0.500 (0.500–0.501) | 0.553 (0.548–0.560) | 0.888 (0.865–0.910) | 1.000 (1.000–1.000) |
| lowvar4 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| lowvar32 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| diag | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| minor1 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| minor8 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| minor32 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| norm | 1.000 (0.999–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| grid | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) |
| repeats | 0.500 (0.499–0.501) | 0.500 (0.499–0.501) | 0.500 (0.499–0.500) | 0.500 (0.499–0.501) | 0.500 (0.499–0.500) |

**other corpus `nfcorpus`**

| detector | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|
| iforest | 0.500 [0.500, 0.500] | 0.500 [0.499, 0.501] | 0.528 [0.521, 0.533] | 0.747 [0.735, 0.763] | 1.000 [1.000, 1.000] |
| ocsvm | 0.500 [0.500, 0.500] | 0.503 [0.502, 0.504] | 0.729 [0.716, 0.739] | 0.998 [0.997, 0.999] | 1.000† |
| knn1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.521 [0.520, 0.522] | 0.698 [0.690, 0.706] | 1.000 [1.000, 1.000] |
| knn5 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.530 [0.528, 0.531] | 0.770 [0.761, 0.780] | 1.000† |
| pca | 0.500 [0.500, 0.500] | 0.501 [0.500, 0.501] | 0.575 [0.571, 0.582] | 0.942 [0.936, 0.949] | 1.000† |
| lowvar4 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| lowvar32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| diag | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor1 | 1.000 [1.000, 1.000] | 1.000† | 1.000† | 1.000† | 1.000† |
| minor8 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| minor32 | 1.000† | 1.000† | 1.000† | 1.000† | 1.000† |
| norm | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 1.000† | 1.000† | 1.000† |
| grid | = | = | = | = | = |
| repeats | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.500] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.500] |

Flagged at alpha = 0.05, one-sided threshold re-calibrated on drifted clean data (first column: the clean drifted test vectors, which should be near alpha)

| detector | clean | delta = 0.001 | delta = 0.01 | delta = 0.1 | delta = 0.316 | delta = 1 |
|---|---:|---:|---:|---:|---:|---:|
| iforest | 5.2% [4.2%, 6.5%] | 5.2% (4343/83796) [4.1%, 6.5%] | 5.3% (4453/83796) [4.2%, 6.7%] | 6.5% (5455/83796) [5.3%, 8.0%] | 26.6% (22288/83796) [23.1%, 31.2%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| ocsvm | 5.1% [3.8%, 6.6%] | 5.1% (4256/83796) [3.9%, 6.6%] | 5.3% (4435/83796) [4.1%, 6.8%] | 39.3% (32899/83796) [36.3%, 41.6%] | 99.4% (83324/83796) [99.2%, 99.6%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| knn1 | 4.9% [3.8%, 6.1%] | 4.9% (4136/83796) [3.8%, 6.1%] | 4.9% (4137/83796) [3.8%, 6.0%] | 6.1% (5096/83796) [4.7%, 7.3%] | 24.0% (20130/83796) [21.0%, 27.2%] | 100.0% (83791/83796) [99.9%, 100.0%] |
| knn5 | 4.9% [3.8%, 6.2%] | 4.9% (4114/83796) [3.8%, 6.2%] | 4.9% (4119/83796) [3.8%, 6.2%] | 6.4% (5387/83796) [5.1%, 7.9%] | 32.1% (26935/83796) [27.5%, 36.1%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| pca | 5.4% [4.2%, 6.5%] | 5.4% (4485/83796) [4.2%, 6.5%] | 5.4% (4548/83796) [4.2%, 6.6%] | 10.9% (9100/83796) [8.8%, 12.7%] | 81.1% (67939/83796) [78.2%, 84.4%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| lowvar4 | 4.9% [3.9%, 6.3%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| lowvar32 | 5.1% [4.1%, 6.1%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| diag | 5.3% [4.2%, 6.6%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| minor1 | 4.7% [3.8%, 5.9%] | 100.0% (83795/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| minor8 | 4.7% [3.8%, 6.1%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| minor32 | 4.7% [3.8%, 6.1%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| norm | 5.0% [4.1%, 6.0%] | 100.0% (83758/83796) [99.9%, 100.0%] | 100.0% (83793/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] | 100.0% (83796/83796) [100.0%, 100.0%] |
| grid | 0.0% [0.0%, 0.0%] | 0.0% (0/83796) [0.0%, 0.0%] | 0.0% (0/83796) [0.0%, 0.0%] | 0.0% (0/83796) [0.0%, 0.0%] | 0.0% (0/83796) [0.0%, 0.0%] | 0.0% (0/83796) [0.0%, 0.0%] |
| repeats | 0.1% [0.0%, 0.2%] | 0.1% (91/83796) [0.0%, 0.2%] | 0.1% (87/83796) [0.0%, 0.2%] | 0.1% (97/83796) [0.0%, 0.2%] | 0.1% (97/83796) [0.0%, 0.2%] | 0.1% (84/83796) [0.0%, 0.2%] |


Run time: 1364 s wall clock with 4 worker(s); 190 fits, 28.6 s per fit on one core (mean).
