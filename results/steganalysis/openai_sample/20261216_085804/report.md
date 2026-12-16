# Scheme-aware steganalysis: `openai_sample`

Question: can an analyst who knows the embedding algorithm of a channel but not its key, and who holds labelled examples, tell clean vectors from modified ones on documents not seen in training?

- Embeddings: `results/empirical/20260505_144136/embeddings_baseline.npy` (68 of 68 x 3072), normalisation: none. Native precision of the clean vectors: f16.
- Every modified vector is rounded to the storage type of its row before any feature is computed; payload-free controls are stored as f32.
- Resampling unit: document (9 in the corpus). Split mode: **document**
- Protocol v3: 20 splits (seeds 0 to 19), fit / calibration / test = 50% / 20% / 30% of the records by whole units; per split about 34 fit vectors (4 units), 14 calibration vectors (2 units) and 20 test vectors (3 units); 200 bootstrap replicates per split. Configuration commit `efb4380020b4cc68115713849979cbabc19dc011`.
- Roles: the reference statistics of the structural features come from the clean fit vectors. The classifiers are trained on the calibration vectors and on modified versions of them that the analyst makes with the channel's algorithm and its own key (`eval-steganalysis-analyst-key`). They are tested on the clean test vectors against modified versions made with the sender's key (`eval-detection-key`): the **different key** rows, which answer the question. The **same key** rows score test vectors modified with the analyst's key and are shown only for comparison.
- `structural_gbt`: gradient boosting on 78 structural features (summary 30, bit_planes 10, grid 2, lowvar 34, quadratic 2); QIM rows that say so add the position of 32 coordinates inside the public lattice cell. `linear_raw`: logistic regression on the standardised raw coordinates; it separates classes by a shift of the mean only and cannot see a zero-mean change, however large.
- Feature family `minor` is not applicable: needs more than 2 fitting vectors per dimension (32 vectors, 3072 dimensions).
- Feature family `spectrum` is not applicable: needs more than 2 fitting vectors per dimension (32 vectors, 3072 dimensions).
- Feature family `division` is not applicable: analysis/detectors/arithmetic.py is not in this tree.
- `A+`: probability that the classifier scores a modified test vector above a clean test vector of another unit (pairs inside one document, and a vector against its own clean version, are left out; 0.50 is chance). Statistics are those of the protocol (`evalkit.summarise_cells`, which calls `evalkit.interval` and `evalkit.decide`); the folded statistic is not used, because a classifier's score has a direction.
- **No intervals and no decisions**: 9 units do not support an interval for the new-unit estimand. Cells: mean over splits (smallest–largest split). Nothing below is a finding about detectability; run with `--split-mode chunk` for the original paper's same-documents setting, which is labelled as such.
- Column `n`: training vectors clean+modified (units) / test vectors clean+modified (units) × splits, per split.

## 1. Controls

The same pipeline on conditions whose outcome is known. If a control does not come out as it must, the test has failed, and that is not a finding about any channel.

### Negative control: clean against clean, labels assigned at random

| classifier | n | A+ | permitted outcome | outcome |
|---|---|---:|---|---|
| structural_gbt | 7+7 (2) / 10+10 (3) × 20 | 0.53 (0.19–0.82) | 0.5 inside the interval, not detected | no decision |
| linear_raw | 7+7 (2) / 10+10 (3) × 20 | 0.53 (0.29–0.77) | 0.5 inside the interval, not detected | no decision |

### Positive controls

Payload-free perturbations at a relative displacement of 0.3, one for a shift of the mean (`shared_offset`) and one with the noise shape of each channel family (`uniform` for qim, `multiplicative` for low_bit, `dense_rotation` for arc_givens); and QIM with one dither shared by all records. Each must be detected.

| control | test | required | n | A+ | outcome |
|---|---|:---:|---|---:|---|
| control: shared_offset delta=0.3 | structural_gbt | yes | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | no decision |
| control: shared_offset delta=0.3 | linear_raw | yes | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | no decision |
| control: uniform delta=0.3 | structural_gbt | yes | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | no decision |
| control: uniform delta=0.3 | linear_raw | yes | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.36–0.57) | no decision |
| control: multiplicative delta=0.3 | structural_gbt | yes | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | no decision |
| control: multiplicative delta=0.3 | linear_raw | yes | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.41–0.58) | no decision |
| control: dense_rotation delta=0.3 | structural_gbt | yes | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | no decision |
| control: dense_rotation delta=0.3 | linear_raw | yes | 14+14 (2) / 20+20 (3) × 20 | 0.57 (0.50–0.71) | no decision |
| control: qim delta=0.01 M=4 store=f16 shared dither | structural_gbt, different key | no | 14+14 (2) / 20+20 (3) × 20 | 0.49 (0.26–0.89) | no decision |
| control: qim delta=0.01 M=4 store=f16 shared dither | structural_gbt, same key | no | 14+14 (2) / 20+20 (3) × 20 | 0.93 (0.82–1.00) | no decision |
| control: qim delta=0.01 M=4 store=f16 shared dither | linear_raw, different key | no | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.49–0.50) | no decision |
| control: qim delta=0.01 M=4 store=f16 shared dither | linear_raw, same key | no | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.49–0.50) | no decision |
| control: qim delta=0.01 M=4 store=f16 shared dither | batch lattice statistic | yes | 1 batch(es) of 16 × 20 | n/a | no decision |

- The classifier rows of the shared-dither control are not required: one vector shows a shared dither only to a classifier that has learned that key's lattice (the lattice position of a coordinate is one constant per key). They show what key separation looks like when a classifier learns a key; the test that needs no key is the batch-level statistic.
- **No decision on any control**: too few units for an interval. Without decided positive controls this run does not show that the pipeline can detect anything.

## 2. Channels, different key

Distinct random payload per vector, per-record ids. Bit errors are those of the sender's vectors after rounding to the storage type, over all test vectors of all splits. "On grid": fraction of modified vectors whose values are all on the clean vectors' value grid.

| channel | blind | payload B/vector | bit errors / bits | delta | on grid | n | A+ structural_gbt | A+ linear_raw | verdict |
|---|:---:|---:|---:|---:|---:|---|---:|---:|---|
| arc eps=pi b=10 pairs=3.4% | no | 65 | 0 / 2.06e+05 (BER < 1.5e-05) | 0.26 | 0.00 | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 0.53 (0.44–0.61) | no decision: too few units for an interval |
| arc eps=pi b=10 pairs=13% | no | 256 | 0 / 8.12e+05 (BER < 3.7e-06) | 0.52 | 0.00 | 14+14 (2) / 20+20 (3) × 20 | 0.99 (0.94–1.00) | 0.67 (0.56–0.79) | no decision: too few units for an interval |
| arc eps=pi b=10 pairs=27% | no | 512 | 0 / 1.62e+06 (BER < 1.8e-06) | 0.74 | 0.00 | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 0.75 (0.50–0.91) | no decision: too few units for an interval |
| arc eps=pi b=10 pairs=100% | no | 1920 | 0 / 6.08e+06 (BER < 4.9e-07) | 1.4 | 0.00 | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | no decision: too few units for an interval |
| arc eps=0.005 b=10 store=f32 naive | no | 1920 | 0 / 6.08e+06 (BER < 4.9e-07) | 0.0029 | 0.00 | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 0.50 (0.43–0.67) | no decision: too few units for an interval |
| arc eps=0.005 b=10 store=f32 skip | no | 1915 | 0 / 6.07e+06 (BER < 4.9e-07) | 0.0029 | 0.00 | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 0.50 (0.49–0.50) | no decision: too few units for an interval |
| arc eps=0.02 b=10 store=f32 naive | no | 1920 | 0 / 6.08e+06 (BER < 4.9e-07) | 0.012 | 0.00 | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 0.50 (0.40–0.56) | no decision: too few units for an interval |
| arc eps=0.02 b=10 store=f32 skip | no | 1915 | 0 / 6.07e+06 (BER < 4.9e-07) | 0.012 | 0.00 | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 0.50 (0.50–0.51) | no decision: too few units for an interval |
| arc eps=0.05 b=5 store=f16 naive | no | 960 | 0 / 3.04e+06 (BER < 9.9e-07) | 0.029 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.97 (0.87–1.00) | 0.48 (0.38–0.56) | no decision: too few units for an interval |
| arc eps=0.05 b=5 store=f16 skip | no | 957 | 0 / 3.03e+06 (BER < 9.9e-07) | 0.029 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.71 (0.54–0.86) | 0.50 (0.49–0.51) | no decision: too few units for an interval |
| arc eps=0.2 b=7 store=f16 naive | no | 1344 | 0 / 4.26e+06 (BER < 7.0e-07) | 0.12 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.93 (0.80–1.00) | 0.51 (0.49–0.54) | no decision: too few units for an interval |
| arc eps=0.2 b=7 store=f16 skip | no | 1340 | 0 / 4.25e+06 (BER < 7.1e-07) | 0.12 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.69 (0.39–0.93) | 0.51 (0.49–0.57) | no decision: too few units for an interval |
| qim delta=0.005 M=2 store=f16 naive | yes | 384 | 0 / 1.22e+06 (BER < 2.5e-06) | 0.005 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.96 (0.93–1.00) | 0.50 (0.31–0.59) | no decision: too few units for an interval |
| qim delta=0.005 M=2 store=f16 skip | yes | 383 | 0 / 1.21e+06 (BER < 2.5e-06) | 0.005 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.67 (0.48–0.88) | 0.500 (0.496–0.505) | no decision: too few units for an interval |
| qim delta=0.01 M=4 store=f16 naive | yes | 768 | 0 / 2.43e+06 (BER < 1.2e-06) | 0.01 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.99 (0.93–1.00) | 0.51 (0.30–0.60) | no decision: too few units for an interval |
| qim delta=0.01 M=4 store=f16 skip | yes | 766 | 0 / 2.43e+06 (BER < 1.2e-06) | 0.01 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.65 (0.43–0.82) | 0.50 (0.50–0.51) | no decision: too few units for an interval |
| qim delta=0.02 M=4 store=f16 naive | yes | 768 | 0 / 2.43e+06 (BER < 1.2e-06) | 0.02 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.97 (0.88–1.00) | 0.51 (0.40–0.66) | no decision: too few units for an interval |
| qim delta=0.02 M=4 store=f16 skip | yes | 766 | 0 / 2.43e+06 (BER < 1.2e-06) | 0.02 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.60 (0.43–0.80) | 0.50 (0.49–0.51) | no decision: too few units for an interval |
| qim delta=0.05 M=16 store=f16 naive | yes | 1536 | 0 / 4.87e+06 (BER < 6.2e-07) | 0.051 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.97 (0.91–1.00) | 0.50 (0.44–0.55) | no decision: too few units for an interval |
| qim delta=0.05 M=16 store=f16 skip | yes | 1532 | 0 / 4.85e+06 (BER < 6.2e-07) | 0.051 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.62 (0.40–0.85) | 0.51 (0.50–0.53) | no decision: too few units for an interval |
| low-bit k=1 at f16 | yes | 384 | 0 / 1.22e+06 (BER < 2.5e-06) | 0.00051 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.59 (0.42–0.77) | 0.50 (0.50–0.51) | no decision: too few units for an interval |
| low-bit k=2 at f16 | yes | 768 | 0 / 2.43e+06 (BER < 1.2e-06) | 0.0011 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.69 (0.47–0.87) | 0.50 (0.50–0.51) | no decision: too few units for an interval |
| low-bit k=3 at f16 | yes | 1152 | 0 / 3.65e+06 (BER < 8.2e-07) | 0.0023 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.71 (0.53–0.85) | 0.50 (0.49–0.51) | no decision: too few units for an interval |
| low-bit k=4 at f16 | yes | 1536 | 0 / 4.87e+06 (BER < 6.2e-07) | 0.0047 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.69 (0.48–0.88) | 0.50 (0.49–0.50) | no decision: too few units for an interval |
| low-bit k=5 at f16 | yes | 1920 | 0 / 6.08e+06 (BER < 4.9e-07) | 0.0094 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.75 (0.65–0.84) | 0.50 (0.49–0.52) | no decision: too few units for an interval |
| low-bit k=6 at f16 | yes | 2304 | 0 / 7.30e+06 (BER < 4.1e-07) | 0.019 | 1.00 | 14+14 (2) / 20+20 (3) × 20 | 0.82 (0.65–0.98) | 0.50 (0.49–0.53) | no decision: too few units for an interval |
| low-bit k=8 at f32 (off the model's grid) | yes | 3072 | 0 / 9.73e+06 (BER < 3.1e-07) | 1.3e-05 | 0.00 | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | = | no decision: too few units for an interval |

## 3. Key separation

The same classifier, trained with the analyst's key, on test vectors modified with the sender's key (different) and with the analyst's key (same). The difference has its own interval from the same bootstrap replicates. A difference above zero means the classifier learned something that holds for one key only; where the two columns agree, what it learned belongs to the scheme.

| condition | classifier | n | A+ different key | A+ same key | same − different | reading |
|---|---|---|---:|---:|---:|---|
| control: qim delta=0.01 M=4 store=f16 shared dither | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.49 (0.26–0.89) | 0.93 (0.82–1.00) | +0.44 (+0.11–+0.74) | no decision |
| control: qim delta=0.01 M=4 store=f16 shared dither | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.49–0.50) | 0.50 (0.49–0.50) | +0.00 (-0.01–+0.01) | no decision |
| arc eps=pi b=10 pairs=3.4% | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | +0.00 (+0.00–+0.00) | no decision |
| arc eps=pi b=10 pairs=3.4% | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.53 (0.44–0.61) | 0.99 (0.92–1.00) | +0.46 (+0.38–+0.56) | no decision |
| arc eps=pi b=10 pairs=13% | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.99 (0.94–1.00) | 0.99 (0.92–1.00) | -0.00 (-0.03–+0.00) | no decision |
| arc eps=pi b=10 pairs=13% | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.67 (0.56–0.79) | 1.00 (1.00–1.00) | +0.33 (+0.21–+0.44) | no decision |
| arc eps=pi b=10 pairs=27% | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | +0.00 (+0.00–+0.00) | no decision |
| arc eps=pi b=10 pairs=27% | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.75 (0.50–0.91) | 1.00 (1.00–1.00) | +0.25 (+0.09–+0.50) | no decision |
| arc eps=pi b=10 pairs=100% | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | +0.00 (+0.00–+0.00) | no decision |
| arc eps=pi b=10 pairs=100% | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | +0.00 (+0.00–+0.00) | no decision |
| arc eps=0.005 b=10 store=f32 naive | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | +0.00 (+0.00–+0.00) | no decision |
| arc eps=0.005 b=10 store=f32 naive | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.43–0.67) | 0.51 (0.30–0.58) | +0.00 (-0.20–+0.13) | no decision |
| arc eps=0.005 b=10 store=f32 skip | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | +0.00 (+0.00–+0.00) | no decision |
| arc eps=0.005 b=10 store=f32 skip | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.49–0.50) | 0.50 (0.50–0.51) | +0.00 (-0.00–+0.02) | no decision |
| arc eps=0.02 b=10 store=f32 naive | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | +0.00 (+0.00–+0.00) | no decision |
| arc eps=0.02 b=10 store=f32 naive | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.40–0.56) | 0.54 (0.44–0.69) | +0.04 (-0.07–+0.29) | no decision |
| arc eps=0.02 b=10 store=f32 skip | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | +0.00 (+0.00–+0.00) | no decision |
| arc eps=0.02 b=10 store=f32 skip | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.50–0.51) | 0.50 (0.49–0.50) | -0.00 (-0.01–+0.00) | no decision |
| arc eps=0.05 b=5 store=f16 naive | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.97 (0.87–1.00) | 0.98 (0.89–1.00) | +0.02 (-0.02–+0.08) | no decision |
| arc eps=0.05 b=5 store=f16 naive | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.48 (0.38–0.56) | 0.49 (0.32–0.58) | +0.02 (-0.14–+0.18) | no decision |
| arc eps=0.05 b=5 store=f16 skip | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.71 (0.54–0.86) | 0.69 (0.45–0.81) | -0.01 (-0.13–+0.19) | no decision |
| arc eps=0.05 b=5 store=f16 skip | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.49–0.51) | 0.50 (0.48–0.53) | +0.00 (-0.02–+0.01) | no decision |
| arc eps=0.2 b=7 store=f16 naive | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.93 (0.80–1.00) | 0.98 (0.89–1.00) | +0.05 (+0.00–+0.19) | no decision |
| arc eps=0.2 b=7 store=f16 naive | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.51 (0.49–0.54) | 0.51 (0.48–0.57) | +0.00 (-0.05–+0.04) | no decision |
| arc eps=0.2 b=7 store=f16 skip | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.69 (0.39–0.93) | 0.69 (0.49–0.87) | -0.00 (-0.10–+0.12) | no decision |
| arc eps=0.2 b=7 store=f16 skip | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.51 (0.49–0.57) | 0.50 (0.47–0.53) | -0.01 (-0.09–+0.03) | no decision |
| qim delta=0.005 M=2 store=f16 naive | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.96 (0.93–1.00) | 0.99 (0.94–1.00) | +0.03 (-0.00–+0.06) | no decision |
| qim delta=0.005 M=2 store=f16 naive | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.31–0.59) | 0.46 (0.32–0.56) | -0.04 (-0.14–+0.05) | no decision |
| qim delta=0.005 M=2 store=f16 skip | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.67 (0.48–0.88) | 0.64 (0.46–0.80) | -0.02 (-0.11–+0.15) | no decision |
| qim delta=0.005 M=2 store=f16 skip | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.500 (0.496–0.505) | 0.50 (0.49–0.50) | -0.00 (-0.01–+0.00) | no decision |
| qim delta=0.01 M=4 store=f16 naive | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.99 (0.93–1.00) | 0.99 (0.90–1.00) | +0.00 (-0.08–+0.07) | no decision |
| qim delta=0.01 M=4 store=f16 naive | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.51 (0.30–0.60) | 0.49 (0.34–0.60) | -0.02 (-0.20–+0.28) | no decision |
| qim delta=0.01 M=4 store=f16 skip | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.65 (0.43–0.82) | 0.63 (0.36–0.82) | -0.02 (-0.15–+0.20) | no decision |
| qim delta=0.01 M=4 store=f16 skip | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.50–0.51) | 0.50 (0.49–0.51) | +0.00 (-0.01–+0.01) | no decision |
| qim delta=0.02 M=4 store=f16 naive | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.97 (0.88–1.00) | 0.97 (0.82–1.00) | -0.00 (-0.08–+0.09) | no decision |
| qim delta=0.02 M=4 store=f16 naive | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.51 (0.40–0.66) | 0.49 (0.39–0.53) | -0.02 (-0.14–+0.08) | no decision |
| qim delta=0.02 M=4 store=f16 skip | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.60 (0.43–0.80) | 0.63 (0.39–0.80) | +0.03 (-0.15–+0.12) | no decision |
| qim delta=0.02 M=4 store=f16 skip | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.49–0.51) | 0.50 (0.48–0.52) | +0.00 (-0.02–+0.02) | no decision |
| qim delta=0.05 M=16 store=f16 naive | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.97 (0.91–1.00) | 0.98 (0.90–1.00) | +0.01 (-0.07–+0.06) | no decision |
| qim delta=0.05 M=16 store=f16 naive | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.44–0.55) | 0.50 (0.40–0.55) | -0.00 (-0.10–+0.08) | no decision |
| qim delta=0.05 M=16 store=f16 skip | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.62 (0.40–0.85) | 0.61 (0.43–0.79) | -0.00 (-0.14–+0.20) | no decision |
| qim delta=0.05 M=16 store=f16 skip | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.51 (0.50–0.53) | 0.51 (0.49–0.52) | -0.00 (-0.02–+0.01) | no decision |
| low-bit k=1 at f16 | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.59 (0.42–0.77) | 0.60 (0.47–0.80) | +0.00 (-0.20–+0.29) | no decision |
| low-bit k=1 at f16 | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.50–0.51) | 0.500 (0.500–0.503) | -0.00 (-0.01–+0.00) | no decision |
| low-bit k=2 at f16 | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.69 (0.47–0.87) | 0.69 (0.33–0.86) | -0.01 (-0.15–+0.13) | no decision |
| low-bit k=2 at f16 | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.50–0.51) | 0.50 (0.50–0.51) | -0.00 (-0.00–+0.00) | no decision |
| low-bit k=3 at f16 | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.71 (0.53–0.85) | 0.69 (0.53–0.84) | -0.02 (-0.21–+0.19) | no decision |
| low-bit k=3 at f16 | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.49–0.51) | 0.50 (0.50–0.51) | +0.00 (-0.01–+0.01) | no decision |
| low-bit k=4 at f16 | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.69 (0.48–0.88) | 0.68 (0.55–0.83) | -0.00 (-0.09–+0.19) | no decision |
| low-bit k=4 at f16 | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.49–0.50) | 0.50 (0.49–0.51) | +0.00 (-0.01–+0.01) | no decision |
| low-bit k=5 at f16 | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.75 (0.65–0.84) | 0.74 (0.60–0.89) | -0.01 (-0.14–+0.14) | no decision |
| low-bit k=5 at f16 | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.49–0.52) | 0.50 (0.46–0.53) | +0.00 (-0.03–+0.03) | no decision |
| low-bit k=6 at f16 | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 0.82 (0.65–0.98) | 0.83 (0.68–0.96) | +0.00 (-0.23–+0.11) | no decision |
| low-bit k=6 at f16 | linear_raw | 14+14 (2) / 20+20 (3) × 20 | 0.50 (0.49–0.53) | 0.50 (0.45–0.53) | -0.00 (-0.08–+0.03) | no decision |
| low-bit k=8 at f32 (off the model's grid) | structural_gbt | 14+14 (2) / 20+20 (3) × 20 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | +0.00 (+0.00–+0.00) | no decision |
| low-bit k=8 at f32 (off the model's grid) | linear_raw | 14+14 (2) / 20+20 (3) × 20 | = | = | +0.00 (+0.00–+0.00) | no decision |

## 4. Batch-level lattice statistic (QIM)

`lattice_residue_statistic` at the public sub-lattice spacing (relative to the norm), on disjoint batches of 16 test vectors and on the sender's modified versions of the same batches (500 random pairs per batch): about 0.25 without a lattice shared by the batch, near 0 with one. `A+` here is the probability that a modified batch reads lower than a clean one, with batches as the resampling unit (4 disjoint batches in the corpus: no interval and no decision). The lattice of a `protect` encoder lies in a rotated frame that the analyst does not hold, so the statistic on stored coordinates is not expected to see it even if it were shared.

| condition | spacing | batches × splits | clean: mean (min–max) | modified: mean (min–max) | A+ (batches) | verdict |
|---|---:|---|---:|---:|---:|---|
| control: qim delta=0.01 M=4 store=f16 shared dither | 0.000156 | 1 × 20 | 0.250 (0.249–0.250) | 0.024 (0.023–0.024) | n/a | no decision |
| qim delta=0.005 M=2 store=f16 naive | 0.000156 | 1 × 20 | 0.250 (0.249–0.250) | 0.250 (0.249–0.250) | n/a | no decision |
| qim delta=0.005 M=2 store=f16 skip | 0.000156 | 1 × 20 | 0.250 (0.249–0.250) | 0.250 (0.249–0.250) | n/a | no decision |
| qim delta=0.01 M=4 store=f16 naive | 0.000156 | 1 × 20 | 0.250 (0.249–0.250) | 0.250 (0.250–0.250) | n/a | no decision |
| qim delta=0.01 M=4 store=f16 skip | 0.000156 | 1 × 20 | 0.250 (0.249–0.250) | 0.250 (0.249–0.250) | n/a | no decision |
| qim delta=0.02 M=4 store=f16 naive | 0.000313 | 1 × 20 | 0.250 (0.250–0.250) | 0.250 (0.250–0.250) | n/a | no decision |
| qim delta=0.02 M=4 store=f16 skip | 0.000313 | 1 × 20 | 0.250 (0.250–0.250) | 0.250 (0.249–0.250) | n/a | no decision |
| qim delta=0.05 M=16 store=f16 naive | 0.000195 | 1 × 20 | 0.250 (0.249–0.250) | 0.250 (0.249–0.251) | n/a | no decision |
| qim delta=0.05 M=16 store=f16 skip | 0.000195 | 1 × 20 | 0.250 (0.249–0.250) | 0.250 (0.249–0.251) | n/a | no decision |

## 5. What this run does not cover

- One training key and one modified version per labelled vector; no learning curve over the number of labelled examples; no channel-specific feature beyond the lattice position for QIM.
- The classifiers see one vector at a time. Pooled detection over a batch of modified vectors is given only for the lattice statistic here and for the unsupervised detectors in `eval_detection.py`.
- Paired sign-flip permutation p-values (2000 permutations, units as blocks) are in `summary.json` (`p_plus`) for every paired row.

Run time: 29 s wall clock with 4 worker(s); 6 s per split on one core (mean).
