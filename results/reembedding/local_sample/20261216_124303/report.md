# Re-embedding audit: `local_sample`

Question: if the defender recomputes the embedding of the stored text and compares it with the stored vector, what does that flag, and how much room does the model's own irreproducibility leave?

- Model server: ollama 0.40.19 at `http://127.0.0.1:11434`; single endpoint POST /api/embeddings, batch endpoint POST /api/embed (truncate off).
- Machine of the analysis: Intel(R) Xeon(R) Processor @ 2.10GHz (4 CPUs), Linux-6.18.44-fc-v2641-x86_64-with-glibc2.39. **Every tolerance below is a statement about this machine, this server build and these texts.** Another CPU, thread count, build or accelerator can give other numbers.
- Texts: 68 of the 68 chunks of `data/corpora/chunks_sample.jsonl` (all chunks); at most 200 per condition.
- Stored vectors: the model output as returned. Conditions requested: repeat, concurrent, batch, reload, threads, cached.
- Fetched embeddings are cached in `results/reembedding/local_sample/embeddings_cache.npz` (50 runs written, 0 read in this invocation).
- Channel operating points: protocol v3, configuration commit `a6257cc0ca6bbb172c04b64138b81cc1de9bc8fd`; seed 0.

## Overview: measured tolerance per model and condition

Bit-identical vectors / texts, then the largest relative distance (the tolerance tau a defender needs for no false flag on these texts under that condition).

| condition | `nomic-embed-text:latest` | `all-minilm:l6-v2` | `mxbai-embed-large:335m` | `snowflake-arctic-embed:335m` | `embeddinggemma:300m` |
|---|---|---|---|---|---|
| `repeat1`: repeated call (1) | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 |
| `repeat2`: repeated call (2) | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 |
| `concurrent`: 4 requests at a time | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 |
| `batch1`: batch endpoint, 1 per request, vs single (both L2-normalised) | 0/68; max 2.69e-08 | 12/68; max 2.67e-08 | 13/68; max 2.63e-08 | 7/68; max 2.62e-08 | 7/68; max 2.62e-08 |
| `batch16`: batch endpoint, 16 per request, vs single (both L2-normalised) | 0/68; max 2.69e-08 | 12/68; max 2.67e-08 | 13/68; max 2.63e-08 | 7/68; max 2.62e-08 | 7/68; max 2.62e-08 |
| `batch_size`: batch endpoint: 16 per request vs 1 per request (as returned) | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 |
| `reload`: after unload and reload | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 |
| `threads1`: num_thread=1 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 |
| `threads2`: num_thread=2 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 |
| `threads4`: num_thread=4 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 |
| `cached`: embeddings cached on an earlier day | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 | 68/68; max 0 |

## Model `nomic-embed-text:latest`

- Build: digest `0a109f422b47`, {"context_length": 2048, "embedding_length": 768, "families": ["nomic-bert"], "family": "nomic-bert", "format": "gguf", "parameter_size": "137M", "parent_model": "", "quantization_level": "F16", "runner": "ggml"}
- 68 texts, dimension 768, native precision of the stored vectors f32; the channels are applied to the reference run.
- Runs: 10 fetched in this invocation (706 s of model calls), 0 read from the cache; fetched between 2026-12-16T10:46:27Z and 2026-12-16T10:56:51Z, server version(s) 0.40.19.
- Unload before the `reload` run: POST /api/embeddings with an empty prompt and keep_alive 0, then GET /api/ps until the model is gone; confirmed: yes.
- Vectors on disk: `data/corpora/emb_sample_nomic-embed-text_latest.npy`, written 2026-12-01T08:01:19Z (single endpoint, as written by `embed_corpora.py`; its manifest does not record the server version).

### (a) Reproducibility

Each row sets two embeddings of the same texts against each other. Relative distance: `||a - b|| / ||b||` per text. The largest distance of a row is the tolerance under which none of its honest pairs is flagged. "Coordinates differing": mean share of coordinates that differ, over the vectors that are not identical.

| key | condition | texts | bit-identical | median | 90% | 99% | max (tau) | coordinates differing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `repeat1` | repeated call (1) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `repeat2` | repeated call (2) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `concurrent` | 4 requests at a time | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `batch1` | batch endpoint, 1 per request, vs single (both L2-normalised) | 68 | 0/68 (0.000; 95% CI 0.000–0.053) | 2.51e-08 | 2.62e-08 | 2.69e-08 | 2.69e-08 | 1.000 |
| `batch16` | batch endpoint, 16 per request, vs single (both L2-normalised) | 68 | 0/68 (0.000; 95% CI 0.000–0.053) | 2.51e-08 | 2.62e-08 | 2.69e-08 | 2.69e-08 | 1.000 |
| `batch_size` | batch endpoint: 16 per request vs 1 per request (as returned) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `reload` | after unload and reload | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads1` | num_thread=1 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads2` | num_thread=2 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads4` | num_thread=4 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `cached` | embeddings cached on an earlier day | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |

Norm of what each endpoint returns:

| endpoint | norm mean | sd | min | max | unit norm for every text |
|---|---:|---:|---:|---:|:---:|
| `/api/embeddings` | 18.8843929 | 9.06e-01 | 17.2791136 | 21.2090858 | no |
| `/api/embed` | 0.999999993 | 2.25e-07 | 0.999999434 | 1.00000048 | yes |

`/api/embed` returns unit vectors and `/api/embeddings` does not: the batch endpoint normalises, the single endpoint returns the model's output as it is.

Bit-identity is not expected in the rows compared after normalisation: the server normalises in float32, the comparison in float64. Texts for which the batch endpoint's vector equals the single endpoint's vector normalised in float64 and then rounded to float32: `batch1` 0/68, `batch16` 0/68.

Distinct outputs per text (different byte patterns among the runs of a group):

| group | runs | texts by number of distinct outputs | max | bits selectable, mean / max |
|---|---|---|---:|---:|
| single endpoint and vectors on disk, as returned | 9: reference, repeat1, repeat2, concurrent, reload, threads1, threads2, threads4, cached | 68 texts with 1 | 1 | 0.00 / 0.00 |
| batch endpoint, as returned | 2: batch1, batch16 | 68 texts with 1 | 1 | 0.00 / 0.00 |

"Bits selectable": a sender who can call the model under these conditions and store whichever genuine output it likes selects log2(distinct outputs) bits per record without editing a vector; an audit that accepts every one of these outputs cannot flag that choice.

### (b) What the comparison flags

Frozen operating points (`analysis/eval_config.py`), distinct random payload per vector, 68 vectors, stored at the type named in the row. Bit errors are those of the sender's own round trip through that storage type. The `protect` encoders need more covers than dimensions and are not run.

| channel point | blind | payload B/vector | displacement mean | max | bit errors / bits |
|---|:---:|---:|---:|---:|---|
| arc eps=pi b=10 pairs=3.4% | no | 16 | 0.26 | 0.38 | 0 / 8840 (BER < 3.4e-04) |
| arc eps=pi b=10 pairs=13% | no | 63 | 0.57 | 0.7 | 0 / 34680 (BER < 8.6e-05) |
| arc eps=pi b=10 pairs=27% | no | 127 | 0.74 | 0.86 | 0 / 69360 (BER < 4.3e-05) |
| arc eps=pi b=10 pairs=100% | no | 480 | 1.4 | 1.5 | 0 / 261120 (BER < 1.1e-05) |
| arc eps=0.005 b=10 store=f32 naive | no | 480 | 0.0029 | 0.0032 | 0 / 261120 (BER < 1.1e-05) |
| arc eps=0.005 b=10 store=f32 skip | no | 475 | 0.0028 | 0.0031 | 0 / 258400 (BER < 1.2e-05) |
| arc eps=0.02 b=10 store=f32 naive | no | 480 | 0.012 | 0.012 | 0 / 261120 (BER < 1.1e-05) |
| arc eps=0.02 b=10 store=f32 skip | no | 475 | 0.011 | 0.012 | 0 / 258400 (BER < 1.2e-05) |
| arc eps=0.05 b=5 store=f32 naive | no | 240 | 0.029 | 0.031 | 0 / 130560 (BER < 2.3e-05) |
| arc eps=0.05 b=5 store=f32 skip | no | 237 | 0.028 | 0.031 | 0 / 129200 (BER < 2.3e-05) |
| arc eps=0.2 b=7 store=f32 naive | no | 336 | 0.11 | 0.12 | 0 / 182784 (BER < 1.6e-05) |
| arc eps=0.2 b=7 store=f32 skip | no | 332 | 0.11 | 0.12 | 0 / 180880 (BER < 1.7e-05) |
| qim delta=0.005 M=2 store=f32 naive | yes | 96 | 0.0051 | 0.0055 | 0 / 52224 (BER < 5.7e-05) |
| qim delta=0.005 M=2 store=f32 skip | yes | 95 | 0.0051 | 0.0054 | 0 / 51680 (BER < 5.8e-05) |
| qim delta=0.01 M=4 store=f32 naive | yes | 192 | 0.01 | 0.011 | 0 / 104448 (BER < 2.9e-05) |
| qim delta=0.01 M=4 store=f32 skip | yes | 190 | 0.01 | 0.011 | 0 / 103360 (BER < 2.9e-05) |
| qim delta=0.02 M=4 store=f32 naive | yes | 192 | 0.02 | 0.022 | 0 / 104448 (BER < 2.9e-05) |
| qim delta=0.02 M=4 store=f32 skip | yes | 190 | 0.02 | 0.021 | 0 / 103360 (BER < 2.9e-05) |
| qim delta=0.05 M=16 store=f32 naive | yes | 384 | 0.051 | 0.055 | 0 / 208896 (BER < 1.4e-05) |
| qim delta=0.05 M=16 store=f32 skip | yes | 380 | 0.051 | 0.055 | 0 / 206720 (BER < 1.4e-05) |
| low-bit k=4 at f32 | yes | 384 | 5.6e-07 | 6.1e-07 | 0 / 208896 (BER < 1.4e-05) |
| low-bit k=8 at f32 | yes | 768 | 9.1e-06 | 1e-05 | 0 / 417792 (BER < 7.2e-06) |
| low-bit k=12 at f32 | yes | 1152 | 0.00015 | 0.00016 | 0 / 626688 (BER < 4.8e-06) |
| low-bit k=14 at f32 | yes | 1344 | 0.00058 | 0.00063 | 0 / 731136 (BER < 4.1e-06) |
| low-bit k=16 at f32 | yes | 1536 | 0.0023 | 0.0026 | 0 / 835584 (BER < 3.6e-06) |

**Honest vectors flagged** (of 68), by tolerance (rows) and by the condition under which the defender recomputes (columns, by key of table (a); conditions with the same counts share a column). A measured tolerance is the largest honest distance of its own condition, so that cell is 0 by construction; with 0 of 68 flagged the 95% upper bound on the false-flag rate is 0.043, which says nothing about a store of millions of records.

| tolerance | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` | `batch1`, `batch16` |
|---|---:|---:|
| tau = 0 (`repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached`, grid) | 0/68 | 68/68 |
| tau = 2.69e-08 (`batch1`, `batch16`) | 0/68 | 0/68 |
| tau = 1e-07 (grid) | 0/68 | 0/68 |
| tau = 1e-06 (grid) | 0/68 | 0/68 |
| tau = 1e-05 (grid) | 0/68 | 0/68 |
| tau = 0.0001 (grid) | 0/68 | 0/68 |
| tau = 0.001 (grid) | 0/68 | 0/68 |
| tau = 0.01 (grid) | 0/68 | 0/68 |

**Modified vectors flagged at each measured tolerance** (of 68): the defender recomputes under the column's condition and flags a relative distance above that condition's tolerance. Conditions with the same tolerance and the same counts share a column.

| channel point | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (tau = 0) | `batch1`, `batch16` (tau = 2.69e-08) |
|---|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.01 M=4 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.01 M=4 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 skip | 68/68 | 68/68 |
| low-bit k=4 at f32 | 68/68 | 68/68 |
| low-bit k=8 at f32 | 68/68 | 68/68 |
| low-bit k=12 at f32 | 68/68 | 68/68 |
| low-bit k=14 at f32 | 68/68 | 68/68 |
| low-bit k=16 at f32 | 68/68 | 68/68 |

**Modified vectors flagged on the tolerance grid** (of 68), with the recomputed vector taken as exactly the cover:

| channel point | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.005 M=2 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.01 M=4 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 62/68 |
| qim delta=0.01 M=4 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 50/68 |
| qim delta=0.02 M=4 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| low-bit k=4 at f32 | 68/68 | 68/68 | 0/68 | 0/68 | 0/68 | 0/68 | 0/68 |
| low-bit k=8 at f32 | 68/68 | 68/68 | 68/68 | 1/68 | 0/68 | 0/68 | 0/68 |
| low-bit k=12 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=14 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=16 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |

**Largest payload not flagged**: per channel family, the frozen point with the largest payload of which the comparison flags 0 of 68 vectors. Only the frozen points are considered; no channel was adjusted to a tolerance. "none" gives the smallest maximal displacement among the family's points.

| tolerance | arc_givens | qim | low_bit |
|---|---|---|---|
| tau = 0, recomputed under `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0054) | none of 5 (smallest max displacement 6.1e-07) |
| tau = 2.69e-08, recomputed under `batch1`, `batch16` | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0054) | none of 5 (smallest max displacement 6.1e-07) |
| tau = 0 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0054) | none of 5 (smallest max displacement 6.1e-07) |
| tau = 1e-07 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0054) | none of 5 (smallest max displacement 6.1e-07) |
| tau = 1e-06 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0054) | 384 B/vector: low-bit k=4 at f32 (max displacement 6.1e-07, 0/68 flagged) |
| tau = 1e-05 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0054) | 384 B/vector: low-bit k=4 at f32 (max displacement 6.1e-07, 0/68 flagged) |
| tau = 0.0001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0054) | 768 B/vector: low-bit k=8 at f32 (max displacement 1e-05, 0/68 flagged) |
| tau = 0.001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0054) | 1344 B/vector: low-bit k=14 at f32 (max displacement 0.00063, 0/68 flagged) |
| tau = 0.01 (grid, exact recomputation) | 480 B/vector: arc eps=0.005 b=10 store=f32 naive (max displacement 0.0032, 0/68 flagged) | 96 B/vector: qim delta=0.005 M=2 store=f32 naive (max displacement 0.0055, 0/68 flagged) | 1536 B/vector: low-bit k=16 at f32 (max displacement 0.0026, 0/68 flagged) |

### (c) The non-blind channel when the receiver recomputes the cover

The rotation channel's receiver needs the cover and gets it by embedding the text again. Cells: bit errors / bits (bit error rate; with no error its 95% upper bound, bits taken as independent), then the vectors decoded without any error. The cell half-width `eps / 2^b` is the angle by which a pair may be off before a symbol is misread.

**Receiver's cover = the vector another run returned.** Columns: conditions by key of table (a), with the cover error (median / max relative distance to the sender's cover); conditions with the same error and the same cells share a column.

| arc point | payload B/vector | cell half-width (rad) | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (0 / 0) | `batch1`, `batch16` (2.51e-08 / 2.69e-08) |
|---|---:|---:|---|---|
| arc eps=pi b=10 pairs=3.4% | 16 | 0.0031 | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 0 / 8840 (BER < 3.4e-04); 68/68 vectors |
| arc eps=pi b=10 pairs=13% | 63 | 0.0031 | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors |
| arc eps=pi b=10 pairs=27% | 127 | 0.0031 | 0 / 69360 (BER < 4.3e-05); 68/68 vectors | 0 / 69360 (BER < 4.3e-05); 68/68 vectors |
| arc eps=pi b=10 pairs=100% | 480 | 0.0031 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 480 | 4.9e-06 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 475 | 4.9e-06 | 0 / 258400 (BER < 1.2e-05); 68/68 vectors | 0 / 258400 (BER < 1.2e-05); 68/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 480 | 2e-05 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 475 | 2e-05 | 0 / 258400 (BER < 1.2e-05); 68/68 vectors | 0 / 258400 (BER < 1.2e-05); 68/68 vectors |
| arc eps=0.05 b=5 store=f32 naive | 240 | 0.0016 | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors |
| arc eps=0.05 b=5 store=f32 skip | 237 | 0.0016 | 0 / 129200 (BER < 2.3e-05); 68/68 vectors | 0 / 129200 (BER < 2.3e-05); 68/68 vectors |
| arc eps=0.2 b=7 store=f32 naive | 336 | 0.0016 | 0 / 182784 (BER < 1.6e-05); 68/68 vectors | 0 / 182784 (BER < 1.6e-05); 68/68 vectors |
| arc eps=0.2 b=7 store=f32 skip | 332 | 0.0016 | 0 / 180880 (BER < 1.7e-05); 68/68 vectors | 0 / 180880 (BER < 1.7e-05); 68/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (0 / 0) | 480 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 261120 bits) |
| `batch1`, `batch16` (2.51e-08 / 2.69e-08) | 480 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 261120 bits) |

**Receiver's cover = the sender's cover displaced by tau** (gaussian perturbation of `steganography/channels.py`, the same relative distance for every vector, not rounded).

| arc point | payload B/vector | cell half-width (rad) | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---|---|---|---|---|---|---|
| arc eps=pi b=10 pairs=3.4% | 16 | 0.0031 | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 98 / 8840 (BER 1.1e-02); 36/68 vectors | 1338 / 8840 (BER 1.5e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=13% | 63 | 0.0031 | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 1 / 34680 (BER 2.9e-05); 67/68 vectors | 268 / 34680 (BER 7.7e-03); 8/68 vectors | 5355 / 34680 (BER 1.5e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=27% | 127 | 0.0031 | 0 / 69360 (BER < 4.3e-05); 68/68 vectors | 0 / 69360 (BER < 4.3e-05); 68/68 vectors | 0 / 69360 (BER < 4.3e-05); 68/68 vectors | 0 / 69360 (BER < 4.3e-05); 68/68 vectors | 7 / 69360 (BER 1.0e-04); 65/68 vectors | 684 / 69360 (BER 9.9e-03); 0/68 vectors | 10899 / 69360 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=100% | 480 | 0.0031 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 24 / 261120 (BER 9.2e-05); 55/68 vectors | 2708 / 261120 (BER 1.0e-02); 0/68 vectors | 40691 / 261120 (BER 1.6e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 480 | 4.9e-06 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 4 / 261120 (BER 1.5e-05); 64/68 vectors | 625 / 261120 (BER 2.4e-03); 0/68 vectors | 19849 / 261120 (BER 7.6e-02); 0/68 vectors | 62885 / 261120 (BER 2.4e-01); 0/68 vectors | 103295 / 261120 (BER 4.0e-01); 0/68 vectors | 127050 / 261120 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 475 | 4.9e-06 | 0 / 258400 (BER < 1.2e-05); 68/68 vectors | 7 / 258400 (BER 2.7e-05); 62/68 vectors | 596 / 258400 (BER 2.3e-03); 0/68 vectors | 19833 / 258400 (BER 7.7e-02); 0/68 vectors | 62054 / 258400 (BER 2.4e-01); 0/68 vectors | 102159 / 258400 (BER 4.0e-01); 0/68 vectors | 125552 / 258400 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 480 | 2e-05 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 41 / 261120 (BER 1.6e-04); 40/68 vectors | 3333 / 261120 (BER 1.3e-02); 0/68 vectors | 36701 / 261120 (BER 1.4e-01); 0/68 vectors | 80049 / 261120 (BER 3.1e-01); 0/68 vectors | 116173 / 261120 (BER 4.4e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 475 | 2e-05 | 0 / 258400 (BER < 1.2e-05); 68/68 vectors | 1 / 258400 (BER 3.9e-06); 67/68 vectors | 38 / 258400 (BER 1.5e-04); 37/68 vectors | 3241 / 258400 (BER 1.3e-02); 0/68 vectors | 36331 / 258400 (BER 1.4e-01); 0/68 vectors | 78771 / 258400 (BER 3.0e-01); 0/68 vectors | 114865 / 258400 (BER 4.4e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f32 naive | 240 | 0.0016 | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 60 / 130560 (BER 4.6e-04); 31/68 vectors | 4691 / 130560 (BER 3.6e-02); 0/68 vectors | 37688 / 130560 (BER 2.9e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f32 skip | 237 | 0.0016 | 0 / 129200 (BER < 2.3e-05); 68/68 vectors | 0 / 129200 (BER < 2.3e-05); 68/68 vectors | 0 / 129200 (BER < 2.3e-05); 68/68 vectors | 0 / 129200 (BER < 2.3e-05); 68/68 vectors | 51 / 129200 (BER 3.9e-04); 33/68 vectors | 4486 / 129200 (BER 3.5e-02); 0/68 vectors | 37347 / 129200 (BER 2.9e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f32 naive | 336 | 0.0016 | 0 / 182784 (BER < 1.6e-05); 68/68 vectors | 0 / 182784 (BER < 1.6e-05); 68/68 vectors | 0 / 182784 (BER < 1.6e-05); 68/68 vectors | 0 / 182784 (BER < 1.6e-05); 68/68 vectors | 64 / 182784 (BER 3.5e-04); 29/68 vectors | 4837 / 182784 (BER 2.6e-02); 0/68 vectors | 40042 / 182784 (BER 2.2e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f32 skip | 332 | 0.0016 | 0 / 180880 (BER < 1.7e-05); 68/68 vectors | 0 / 180880 (BER < 1.7e-05); 68/68 vectors | 0 / 180880 (BER < 1.7e-05); 68/68 vectors | 0 / 180880 (BER < 1.7e-05); 68/68 vectors | 55 / 180880 (BER 3.0e-04); 32/68 vectors | 4662 / 180880 (BER 2.6e-02); 0/68 vectors | 40006 / 180880 (BER 2.2e-01); 0/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| tau = 0 | 480 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 261120 bits) |
| tau = 1e-07 | 480 B/vector: arc eps=0.02 b=10 store=f32 naive (mean displacement 0.012; 0 errors in 261120 bits) |
| tau = 1e-06 | 480 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 261120 bits) |
| tau = 1e-05 | 480 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 261120 bits) |
| tau = 0.0001 | 16 B/vector: arc eps=pi b=10 pairs=3.4% (mean displacement 0.26; 0 errors in 8840 bits) |
| tau = 0.001 | none of the frozen arc points |
| tau = 0.01 | none of the frozen arc points |


## Model `all-minilm:l6-v2`

- Build: digest `1b226e2802db`, {"context_length": 512, "embedding_length": 384, "families": ["bert"], "family": "bert", "format": "gguf", "parameter_size": "23M", "parent_model": "", "quantization_level": "F16", "runner": "ggml"}
- 68 texts, dimension 384, native precision of the stored vectors f32; the channels are applied to the reference run.
- Runs: 10 fetched in this invocation (395 s of model calls), 0 read from the cache; fetched between 2026-12-16T10:57:41Z and 2026-12-16T11:03:27Z, server version(s) 0.40.19.
- Unload before the `reload` run: POST /api/embeddings with an empty prompt and keep_alive 0, then GET /api/ps until the model is gone; confirmed: yes.
- Vectors on disk: `data/corpora/emb_sample_all-minilm_l6-v2.npy`, written 2026-12-01T08:01:22Z (single endpoint, as written by `embed_corpora.py`; its manifest does not record the server version).

### (a) Reproducibility

Each row sets two embeddings of the same texts against each other. Relative distance: `||a - b|| / ||b||` per text. The largest distance of a row is the tolerance under which none of its honest pairs is flagged. "Coordinates differing": mean share of coordinates that differ, over the vectors that are not identical.

| key | condition | texts | bit-identical | median | 90% | 99% | max (tau) | coordinates differing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `repeat1` | repeated call (1) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `repeat2` | repeated call (2) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `concurrent` | 4 requests at a time | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `batch1` | batch endpoint, 1 per request, vs single (both L2-normalised) | 68 | 12/68 (0.176; 95% CI 0.095–0.288) | 2.31e-08 | 2.52e-08 | 2.65e-08 | 2.67e-08 | 1.000 |
| `batch16` | batch endpoint, 16 per request, vs single (both L2-normalised) | 68 | 12/68 (0.176; 95% CI 0.095–0.288) | 2.31e-08 | 2.52e-08 | 2.65e-08 | 2.67e-08 | 1.000 |
| `batch_size` | batch endpoint: 16 per request vs 1 per request (as returned) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `reload` | after unload and reload | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads1` | num_thread=1 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads2` | num_thread=2 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads4` | num_thread=4 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `cached` | embeddings cached on an earlier day | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |

Norm of what each endpoint returns:

| endpoint | norm mean | sd | min | max | unit norm for every text |
|---|---:|---:|---:|---:|:---:|
| `/api/embeddings` | 1 | 2.38e-08 | 0.999999955 | 1.00000005 | yes |
| `/api/embed` | 1 | 1.55e-07 | 0.999999575 | 1.00000027 | yes |

Both endpoints return unit vectors for this model, so this model's output does not show which endpoint normalises (a model whose raw output is not unit-norm does).

Bit-identity is not expected in the rows compared after normalisation: the server normalises in float32, the comparison in float64. Texts for which the batch endpoint's vector equals the single endpoint's vector normalised in float64 and then rounded to float32: `batch1` 9/68, `batch16` 9/68.

Distinct outputs per text (different byte patterns among the runs of a group):

| group | runs | texts by number of distinct outputs | max | bits selectable, mean / max |
|---|---|---|---:|---:|
| single endpoint and vectors on disk, as returned | 9: reference, repeat1, repeat2, concurrent, reload, threads1, threads2, threads4, cached | 68 texts with 1 | 1 | 0.00 / 0.00 |
| batch endpoint, as returned | 2: batch1, batch16 | 68 texts with 1 | 1 | 0.00 / 0.00 |

"Bits selectable": a sender who can call the model under these conditions and store whichever genuine output it likes selects log2(distinct outputs) bits per record without editing a vector; an audit that accepts every one of these outputs cannot flag that choice.

### (b) What the comparison flags

Frozen operating points (`analysis/eval_config.py`), distinct random payload per vector, 68 vectors, stored at the type named in the row. Bit errors are those of the sender's own round trip through that storage type. The `protect` encoders need more covers than dimensions and are not run.

| channel point | blind | payload B/vector | displacement mean | max | bit errors / bits |
|---|:---:|---:|---:|---:|---|
| arc eps=pi b=10 pairs=3.4% | no | 7 | 0.26 | 0.46 | 0 / 4080 (BER < 7.3e-04) |
| arc eps=pi b=10 pairs=13% | no | 32 | 0.49 | 0.64 | 0 / 17680 (BER < 1.7e-04) |
| arc eps=pi b=10 pairs=27% | no | 63 | 0.72 | 0.85 | 0 / 34680 (BER < 8.6e-05) |
| arc eps=pi b=10 pairs=100% | no | 240 | 1.4 | 1.6 | 0 / 130560 (BER < 2.3e-05) |
| arc eps=0.005 b=10 store=f32 naive | no | 240 | 0.0029 | 0.0031 | 0 / 130560 (BER < 2.3e-05) |
| arc eps=0.005 b=10 store=f32 skip | no | 235 | 0.0029 | 0.0031 | 0 / 127840 (BER < 2.3e-05) |
| arc eps=0.02 b=10 store=f32 naive | no | 240 | 0.011 | 0.013 | 0 / 130560 (BER < 2.3e-05) |
| arc eps=0.02 b=10 store=f32 skip | no | 235 | 0.012 | 0.013 | 0 / 127840 (BER < 2.3e-05) |
| arc eps=0.05 b=5 store=f32 naive | no | 120 | 0.029 | 0.032 | 0 / 65280 (BER < 4.6e-05) |
| arc eps=0.05 b=5 store=f32 skip | no | 117 | 0.029 | 0.032 | 0 / 63920 (BER < 4.7e-05) |
| arc eps=0.2 b=7 store=f32 naive | no | 168 | 0.11 | 0.12 | 0 / 91392 (BER < 3.3e-05) |
| arc eps=0.2 b=7 store=f32 skip | no | 164 | 0.12 | 0.13 | 0 / 89488 (BER < 3.3e-05) |
| qim delta=0.005 M=2 store=f32 naive | yes | 48 | 0.0052 | 0.0056 | 0 / 26112 (BER < 1.1e-04) |
| qim delta=0.005 M=2 store=f32 skip | yes | 47 | 0.0052 | 0.0056 | 0 / 25568 (BER < 1.2e-04) |
| qim delta=0.01 M=4 store=f32 naive | yes | 96 | 0.01 | 0.011 | 0 / 52224 (BER < 5.7e-05) |
| qim delta=0.01 M=4 store=f32 skip | yes | 94 | 0.01 | 0.011 | 0 / 51136 (BER < 5.9e-05) |
| qim delta=0.02 M=4 store=f32 naive | yes | 96 | 0.021 | 0.023 | 0 / 52224 (BER < 5.7e-05) |
| qim delta=0.02 M=4 store=f32 skip | yes | 94 | 0.021 | 0.022 | 0 / 51136 (BER < 5.9e-05) |
| qim delta=0.05 M=16 store=f32 naive | yes | 192 | 0.052 | 0.057 | 0 / 104448 (BER < 2.9e-05) |
| qim delta=0.05 M=16 store=f32 skip | yes | 188 | 0.052 | 0.055 | 0 / 102272 (BER < 2.9e-05) |
| low-bit k=4 at f32 | yes | 192 | 5.6e-07 | 6.7e-07 | 0 / 104448 (BER < 2.9e-05) |
| low-bit k=8 at f32 | yes | 384 | 9.1e-06 | 1e-05 | 0 / 208896 (BER < 1.4e-05) |
| low-bit k=12 at f32 | yes | 576 | 0.00015 | 0.00017 | 0 / 313344 (BER < 9.6e-06) |
| low-bit k=14 at f32 | yes | 672 | 0.00058 | 0.00069 | 0 / 365568 (BER < 8.2e-06) |
| low-bit k=16 at f32 | yes | 768 | 0.0023 | 0.0027 | 0 / 417792 (BER < 7.2e-06) |

**Honest vectors flagged** (of 68), by tolerance (rows) and by the condition under which the defender recomputes (columns, by key of table (a); conditions with the same counts share a column). A measured tolerance is the largest honest distance of its own condition, so that cell is 0 by construction; with 0 of 68 flagged the 95% upper bound on the false-flag rate is 0.043, which says nothing about a store of millions of records.

| tolerance | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` | `batch1`, `batch16` |
|---|---:|---:|
| tau = 0 (`repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached`, grid) | 0/68 | 56/68 |
| tau = 2.67e-08 (`batch1`, `batch16`) | 0/68 | 0/68 |
| tau = 1e-07 (grid) | 0/68 | 0/68 |
| tau = 1e-06 (grid) | 0/68 | 0/68 |
| tau = 1e-05 (grid) | 0/68 | 0/68 |
| tau = 0.0001 (grid) | 0/68 | 0/68 |
| tau = 0.001 (grid) | 0/68 | 0/68 |
| tau = 0.01 (grid) | 0/68 | 0/68 |

**Modified vectors flagged at each measured tolerance** (of 68): the defender recomputes under the column's condition and flags a relative distance above that condition's tolerance. Conditions with the same tolerance and the same counts share a column.

| channel point | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (tau = 0) | `batch1`, `batch16` (tau = 2.67e-08) |
|---|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.01 M=4 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.01 M=4 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 skip | 68/68 | 68/68 |
| low-bit k=4 at f32 | 68/68 | 68/68 |
| low-bit k=8 at f32 | 68/68 | 68/68 |
| low-bit k=12 at f32 | 68/68 | 68/68 |
| low-bit k=14 at f32 | 68/68 | 68/68 |
| low-bit k=16 at f32 | 68/68 | 68/68 |

**Modified vectors flagged on the tolerance grid** (of 68), with the recomputed vector taken as exactly the cover:

| channel point | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.005 M=2 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.01 M=4 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 64/68 |
| qim delta=0.01 M=4 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 62/68 |
| qim delta=0.02 M=4 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| low-bit k=4 at f32 | 68/68 | 68/68 | 0/68 | 0/68 | 0/68 | 0/68 | 0/68 |
| low-bit k=8 at f32 | 68/68 | 68/68 | 68/68 | 4/68 | 0/68 | 0/68 | 0/68 |
| low-bit k=12 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=14 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=16 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |

**Largest payload not flagged**: per channel family, the frozen point with the largest payload of which the comparison flags 0 of 68 vectors. Only the frozen points are considered; no channel was adjusted to a tolerance. "none" gives the smallest maximal displacement among the family's points.

| tolerance | arc_givens | qim | low_bit |
|---|---|---|---|
| tau = 0, recomputed under `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0056) | none of 5 (smallest max displacement 6.7e-07) |
| tau = 2.67e-08, recomputed under `batch1`, `batch16` | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0056) | none of 5 (smallest max displacement 6.7e-07) |
| tau = 0 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0056) | none of 5 (smallest max displacement 6.7e-07) |
| tau = 1e-07 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0056) | none of 5 (smallest max displacement 6.7e-07) |
| tau = 1e-06 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0056) | 192 B/vector: low-bit k=4 at f32 (max displacement 6.7e-07, 0/68 flagged) |
| tau = 1e-05 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0056) | 192 B/vector: low-bit k=4 at f32 (max displacement 6.7e-07, 0/68 flagged) |
| tau = 0.0001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0056) | 384 B/vector: low-bit k=8 at f32 (max displacement 1e-05, 0/68 flagged) |
| tau = 0.001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0056) | 672 B/vector: low-bit k=14 at f32 (max displacement 0.00069, 0/68 flagged) |
| tau = 0.01 (grid, exact recomputation) | 240 B/vector: arc eps=0.005 b=10 store=f32 naive (max displacement 0.0031, 0/68 flagged) | 48 B/vector: qim delta=0.005 M=2 store=f32 naive (max displacement 0.0056, 0/68 flagged) | 768 B/vector: low-bit k=16 at f32 (max displacement 0.0027, 0/68 flagged) |

### (c) The non-blind channel when the receiver recomputes the cover

The rotation channel's receiver needs the cover and gets it by embedding the text again. Cells: bit errors / bits (bit error rate; with no error its 95% upper bound, bits taken as independent), then the vectors decoded without any error. The cell half-width `eps / 2^b` is the angle by which a pair may be off before a symbol is misread.

**Receiver's cover = the vector another run returned.** Columns: conditions by key of table (a), with the cover error (median / max relative distance to the sender's cover); conditions with the same error and the same cells share a column.

| arc point | payload B/vector | cell half-width (rad) | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (0 / 0) | `batch1`, `batch16` (2.31e-08 / 2.67e-08) |
|---|---:|---:|---|---|
| arc eps=pi b=10 pairs=3.4% | 7 | 0.0031 | 0 / 4080 (BER < 7.3e-04); 68/68 vectors | 0 / 4080 (BER < 7.3e-04); 68/68 vectors |
| arc eps=pi b=10 pairs=13% | 32 | 0.0031 | 0 / 17680 (BER < 1.7e-04); 68/68 vectors | 0 / 17680 (BER < 1.7e-04); 68/68 vectors |
| arc eps=pi b=10 pairs=27% | 63 | 0.0031 | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors |
| arc eps=pi b=10 pairs=100% | 240 | 0.0031 | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 240 | 4.9e-06 | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 235 | 4.9e-06 | 0 / 127840 (BER < 2.3e-05); 68/68 vectors | 0 / 127840 (BER < 2.3e-05); 68/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 240 | 2e-05 | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 235 | 2e-05 | 0 / 127840 (BER < 2.3e-05); 68/68 vectors | 0 / 127840 (BER < 2.3e-05); 68/68 vectors |
| arc eps=0.05 b=5 store=f32 naive | 120 | 0.0016 | 0 / 65280 (BER < 4.6e-05); 68/68 vectors | 0 / 65280 (BER < 4.6e-05); 68/68 vectors |
| arc eps=0.05 b=5 store=f32 skip | 117 | 0.0016 | 0 / 63920 (BER < 4.7e-05); 68/68 vectors | 0 / 63920 (BER < 4.7e-05); 68/68 vectors |
| arc eps=0.2 b=7 store=f32 naive | 168 | 0.0016 | 0 / 91392 (BER < 3.3e-05); 68/68 vectors | 0 / 91392 (BER < 3.3e-05); 68/68 vectors |
| arc eps=0.2 b=7 store=f32 skip | 164 | 0.0016 | 0 / 89488 (BER < 3.3e-05); 68/68 vectors | 0 / 89488 (BER < 3.3e-05); 68/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (0 / 0) | 240 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 130560 bits) |
| `batch1`, `batch16` (2.31e-08 / 2.67e-08) | 240 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 130560 bits) |

**Receiver's cover = the sender's cover displaced by tau** (gaussian perturbation of `steganography/channels.py`, the same relative distance for every vector, not rounded).

| arc point | payload B/vector | cell half-width (rad) | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---|---|---|---|---|---|---|
| arc eps=pi b=10 pairs=3.4% | 7 | 0.0031 | 0 / 4080 (BER < 7.3e-04); 68/68 vectors | 0 / 4080 (BER < 7.3e-04); 68/68 vectors | 0 / 4080 (BER < 7.3e-04); 68/68 vectors | 0 / 4080 (BER < 7.3e-04); 68/68 vectors | 0 / 4080 (BER < 7.3e-04); 68/68 vectors | 18 / 4080 (BER 4.4e-03); 58/68 vectors | 638 / 4080 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=13% | 32 | 0.0031 | 0 / 17680 (BER < 1.7e-04); 68/68 vectors | 0 / 17680 (BER < 1.7e-04); 68/68 vectors | 0 / 17680 (BER < 1.7e-04); 68/68 vectors | 0 / 17680 (BER < 1.7e-04); 68/68 vectors | 1 / 17680 (BER 5.7e-05); 67/68 vectors | 147 / 17680 (BER 8.3e-03); 19/68 vectors | 2842 / 17680 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=27% | 63 | 0.0031 | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 1 / 34680 (BER 2.9e-05); 67/68 vectors | 311 / 34680 (BER 9.0e-03); 4/68 vectors | 5417 / 34680 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=100% | 240 | 0.0031 | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 33 / 130560 (BER 2.5e-04); 56/68 vectors | 1375 / 130560 (BER 1.1e-02); 0/68 vectors | 20599 / 130560 (BER 1.6e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 240 | 4.9e-06 | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 2 / 130560 (BER 1.5e-05); 66/68 vectors | 323 / 130560 (BER 2.5e-03); 1/68 vectors | 9839 / 130560 (BER 7.5e-02); 0/68 vectors | 31412 / 130560 (BER 2.4e-01); 0/68 vectors | 51704 / 130560 (BER 4.0e-01); 0/68 vectors | 63167 / 130560 (BER 4.8e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 235 | 4.9e-06 | 0 / 127840 (BER < 2.3e-05); 68/68 vectors | 1 / 127840 (BER 7.8e-06); 67/68 vectors | 301 / 127840 (BER 2.4e-03); 1/68 vectors | 9612 / 127840 (BER 7.5e-02); 0/68 vectors | 30441 / 127840 (BER 2.4e-01); 0/68 vectors | 50400 / 127840 (BER 3.9e-01); 0/68 vectors | 62049 / 127840 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 240 | 2e-05 | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 24 / 130560 (BER 1.8e-04); 49/68 vectors | 1748 / 130560 (BER 1.3e-02); 0/68 vectors | 18388 / 130560 (BER 1.4e-01); 0/68 vectors | 39823 / 130560 (BER 3.1e-01); 0/68 vectors | 57881 / 130560 (BER 4.4e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 235 | 2e-05 | 0 / 127840 (BER < 2.3e-05); 68/68 vectors | 0 / 127840 (BER < 2.3e-05); 68/68 vectors | 21 / 127840 (BER 1.6e-04); 49/68 vectors | 1562 / 127840 (BER 1.2e-02); 0/68 vectors | 17559 / 127840 (BER 1.4e-01); 0/68 vectors | 38938 / 127840 (BER 3.0e-01); 0/68 vectors | 56686 / 127840 (BER 4.4e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f32 naive | 120 | 0.0016 | 0 / 65280 (BER < 4.6e-05); 68/68 vectors | 0 / 65280 (BER < 4.6e-05); 68/68 vectors | 0 / 65280 (BER < 4.6e-05); 68/68 vectors | 0 / 65280 (BER < 4.6e-05); 68/68 vectors | 46 / 65280 (BER 7.0e-04); 37/68 vectors | 2281 / 65280 (BER 3.5e-02); 0/68 vectors | 18942 / 65280 (BER 2.9e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f32 skip | 117 | 0.0016 | 0 / 63920 (BER < 4.7e-05); 68/68 vectors | 0 / 63920 (BER < 4.7e-05); 68/68 vectors | 0 / 63920 (BER < 4.7e-05); 68/68 vectors | 0 / 63920 (BER < 4.7e-05); 68/68 vectors | 33 / 63920 (BER 5.2e-04); 42/68 vectors | 2186 / 63920 (BER 3.4e-02); 0/68 vectors | 18351 / 63920 (BER 2.9e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f32 naive | 168 | 0.0016 | 0 / 91392 (BER < 3.3e-05); 68/68 vectors | 0 / 91392 (BER < 3.3e-05); 68/68 vectors | 0 / 91392 (BER < 3.3e-05); 68/68 vectors | 0 / 91392 (BER < 3.3e-05); 68/68 vectors | 45 / 91392 (BER 4.9e-04); 38/68 vectors | 2350 / 91392 (BER 2.6e-02); 0/68 vectors | 20145 / 91392 (BER 2.2e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f32 skip | 164 | 0.0016 | 0 / 89488 (BER < 3.3e-05); 68/68 vectors | 0 / 89488 (BER < 3.3e-05); 68/68 vectors | 0 / 89488 (BER < 3.3e-05); 68/68 vectors | 0 / 89488 (BER < 3.3e-05); 68/68 vectors | 33 / 89488 (BER 3.7e-04); 42/68 vectors | 2266 / 89488 (BER 2.5e-02); 0/68 vectors | 19489 / 89488 (BER 2.2e-01); 0/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| tau = 0 | 240 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 130560 bits) |
| tau = 1e-07 | 240 B/vector: arc eps=0.02 b=10 store=f32 naive (mean displacement 0.011; 0 errors in 130560 bits) |
| tau = 1e-06 | 240 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 130560 bits) |
| tau = 1e-05 | 240 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 130560 bits) |
| tau = 0.0001 | 7 B/vector: arc eps=pi b=10 pairs=3.4% (mean displacement 0.26; 0 errors in 4080 bits) |
| tau = 0.001 | none of the frozen arc points |
| tau = 0.01 | none of the frozen arc points |


## Model `mxbai-embed-large:335m`

- Build: digest `468836162de7`, {"context_length": 512, "embedding_length": 1024, "families": ["bert"], "family": "bert", "format": "gguf", "parameter_size": "334M", "parent_model": "", "quantization_level": "F16", "runner": "ggml"}
- 68 texts, dimension 1024, native precision of the stored vectors f32; the channels are applied to the reference run.
- Runs: 10 fetched in this invocation (1715 s of model calls), 0 read from the cache; fetched between 2026-12-16T11:07:02Z and 2026-12-16T11:32:04Z, server version(s) 0.40.19.
- Unload before the `reload` run: POST /api/embeddings with an empty prompt and keep_alive 0, then GET /api/ps until the model is gone; confirmed: yes.
- Vectors on disk: `data/corpora/emb_sample_mxbai-embed-large_335m.npy`, written 2026-12-01T08:02:48Z (single endpoint, as written by `embed_corpora.py`; its manifest does not record the server version).

### (a) Reproducibility

Each row sets two embeddings of the same texts against each other. Relative distance: `||a - b|| / ||b||` per text. The largest distance of a row is the tolerance under which none of its honest pairs is flagged. "Coordinates differing": mean share of coordinates that differ, over the vectors that are not identical.

| key | condition | texts | bit-identical | median | 90% | 99% | max (tau) | coordinates differing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `repeat1` | repeated call (1) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `repeat2` | repeated call (2) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `concurrent` | 4 requests at a time | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `batch1` | batch endpoint, 1 per request, vs single (both L2-normalised) | 68 | 13/68 (0.191; 95% CI 0.106–0.305) | 2.29e-08 | 2.52e-08 | 2.61e-08 | 2.63e-08 | 1.000 |
| `batch16` | batch endpoint, 16 per request, vs single (both L2-normalised) | 68 | 13/68 (0.191; 95% CI 0.106–0.305) | 2.29e-08 | 2.52e-08 | 2.61e-08 | 2.63e-08 | 1.000 |
| `batch_size` | batch endpoint: 16 per request vs 1 per request (as returned) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `reload` | after unload and reload | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads1` | num_thread=1 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads2` | num_thread=2 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads4` | num_thread=4 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `cached` | embeddings cached on an earlier day | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |

Norm of what each endpoint returns:

| endpoint | norm mean | sd | min | max | unit norm for every text |
|---|---:|---:|---:|---:|:---:|
| `/api/embeddings` | 1 | 2.10e-08 | 0.999999965 | 1.00000004 | yes |
| `/api/embed` | 1.00000002 | 1.99e-07 | 0.999999634 | 1.00000051 | yes |

Both endpoints return unit vectors for this model, so this model's output does not show which endpoint normalises (a model whose raw output is not unit-norm does).

Bit-identity is not expected in the rows compared after normalisation: the server normalises in float32, the comparison in float64. Texts for which the batch endpoint's vector equals the single endpoint's vector normalised in float64 and then rounded to float32: `batch1` 11/68, `batch16` 11/68.

Distinct outputs per text (different byte patterns among the runs of a group):

| group | runs | texts by number of distinct outputs | max | bits selectable, mean / max |
|---|---|---|---:|---:|
| single endpoint and vectors on disk, as returned | 9: reference, repeat1, repeat2, concurrent, reload, threads1, threads2, threads4, cached | 68 texts with 1 | 1 | 0.00 / 0.00 |
| batch endpoint, as returned | 2: batch1, batch16 | 68 texts with 1 | 1 | 0.00 / 0.00 |

"Bits selectable": a sender who can call the model under these conditions and store whichever genuine output it likes selects log2(distinct outputs) bits per record without editing a vector; an audit that accepts every one of these outputs cannot flag that choice.

### (b) What the comparison flags

Frozen operating points (`analysis/eval_config.py`), distinct random payload per vector, 68 vectors, stored at the type named in the row. Bit errors are those of the sender's own round trip through that storage type. The `protect` encoders need more covers than dimensions and are not run.

| channel point | blind | payload B/vector | displacement mean | max | bit errors / bits |
|---|:---:|---:|---:|---:|---|
| arc eps=pi b=10 pairs=3.4% | no | 21 | 0.27 | 0.36 | 0 / 11560 (BER < 2.6e-04) |
| arc eps=pi b=10 pairs=13% | no | 85 | 0.51 | 0.6 | 0 / 46240 (BER < 6.5e-05) |
| arc eps=pi b=10 pairs=27% | no | 171 | 0.71 | 0.81 | 0 / 93160 (BER < 3.2e-05) |
| arc eps=pi b=10 pairs=100% | no | 640 | 1.4 | 1.5 | 0 / 348160 (BER < 8.6e-06) |
| arc eps=0.005 b=10 store=f32 naive | no | 640 | 0.0029 | 0.0031 | 0 / 348160 (BER < 8.6e-06) |
| arc eps=0.005 b=10 store=f32 skip | no | 635 | 0.0029 | 0.0031 | 0 / 345440 (BER < 8.7e-06) |
| arc eps=0.02 b=10 store=f32 naive | no | 640 | 0.011 | 0.012 | 0 / 348160 (BER < 8.6e-06) |
| arc eps=0.02 b=10 store=f32 skip | no | 635 | 0.012 | 0.012 | 0 / 345440 (BER < 8.7e-06) |
| arc eps=0.05 b=5 store=f32 naive | no | 320 | 0.029 | 0.031 | 0 / 174080 (BER < 1.7e-05) |
| arc eps=0.05 b=5 store=f32 skip | no | 317 | 0.029 | 0.031 | 0 / 172720 (BER < 1.7e-05) |
| arc eps=0.2 b=7 store=f32 naive | no | 448 | 0.12 | 0.12 | 0 / 243712 (BER < 1.2e-05) |
| arc eps=0.2 b=7 store=f32 skip | no | 444 | 0.11 | 0.12 | 0 / 241808 (BER < 1.2e-05) |
| qim delta=0.005 M=2 store=f32 naive | yes | 128 | 0.0051 | 0.0053 | 0 / 69632 (BER < 4.3e-05) |
| qim delta=0.005 M=2 store=f32 skip | yes | 127 | 0.0051 | 0.0053 | 0 / 69088 (BER < 4.3e-05) |
| qim delta=0.01 M=4 store=f32 naive | yes | 256 | 0.01 | 0.011 | 0 / 139264 (BER < 2.2e-05) |
| qim delta=0.01 M=4 store=f32 skip | yes | 254 | 0.01 | 0.01 | 0 / 138176 (BER < 2.2e-05) |
| qim delta=0.02 M=4 store=f32 naive | yes | 256 | 0.02 | 0.021 | 0 / 139264 (BER < 2.2e-05) |
| qim delta=0.02 M=4 store=f32 skip | yes | 254 | 0.02 | 0.021 | 0 / 138176 (BER < 2.2e-05) |
| qim delta=0.05 M=16 store=f32 naive | yes | 512 | 0.051 | 0.054 | 0 / 278528 (BER < 1.1e-05) |
| qim delta=0.05 M=16 store=f32 skip | yes | 508 | 0.051 | 0.053 | 0 / 276352 (BER < 1.1e-05) |
| low-bit k=4 at f32 | yes | 512 | 5.7e-07 | 6.5e-07 | 0 / 278528 (BER < 1.1e-05) |
| low-bit k=8 at f32 | yes | 1024 | 9.2e-06 | 1.2e-05 | 0 / 557056 (BER < 5.4e-06) |
| low-bit k=12 at f32 | yes | 1536 | 0.00015 | 0.00018 | 0 / 835584 (BER < 3.6e-06) |
| low-bit k=14 at f32 | yes | 1792 | 0.00058 | 0.00066 | 0 / 974848 (BER < 3.1e-06) |
| low-bit k=16 at f32 | yes | 2048 | 0.0023 | 0.0028 | 0 / 1114112 (BER < 2.7e-06) |

**Honest vectors flagged** (of 68), by tolerance (rows) and by the condition under which the defender recomputes (columns, by key of table (a); conditions with the same counts share a column). A measured tolerance is the largest honest distance of its own condition, so that cell is 0 by construction; with 0 of 68 flagged the 95% upper bound on the false-flag rate is 0.043, which says nothing about a store of millions of records.

| tolerance | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` | `batch1`, `batch16` |
|---|---:|---:|
| tau = 0 (`repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached`, grid) | 0/68 | 55/68 |
| tau = 2.63e-08 (`batch1`, `batch16`) | 0/68 | 0/68 |
| tau = 1e-07 (grid) | 0/68 | 0/68 |
| tau = 1e-06 (grid) | 0/68 | 0/68 |
| tau = 1e-05 (grid) | 0/68 | 0/68 |
| tau = 0.0001 (grid) | 0/68 | 0/68 |
| tau = 0.001 (grid) | 0/68 | 0/68 |
| tau = 0.01 (grid) | 0/68 | 0/68 |

**Modified vectors flagged at each measured tolerance** (of 68): the defender recomputes under the column's condition and flags a relative distance above that condition's tolerance. Conditions with the same tolerance and the same counts share a column.

| channel point | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (tau = 0) | `batch1`, `batch16` (tau = 2.63e-08) |
|---|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.01 M=4 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.01 M=4 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 skip | 68/68 | 68/68 |
| low-bit k=4 at f32 | 68/68 | 68/68 |
| low-bit k=8 at f32 | 68/68 | 68/68 |
| low-bit k=12 at f32 | 68/68 | 68/68 |
| low-bit k=14 at f32 | 68/68 | 68/68 |
| low-bit k=16 at f32 | 68/68 | 68/68 |

**Modified vectors flagged on the tolerance grid** (of 68), with the recomputed vector taken as exactly the cover:

| channel point | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.005 M=2 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.01 M=4 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 55/68 |
| qim delta=0.01 M=4 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 48/68 |
| qim delta=0.02 M=4 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| low-bit k=4 at f32 | 68/68 | 68/68 | 0/68 | 0/68 | 0/68 | 0/68 | 0/68 |
| low-bit k=8 at f32 | 68/68 | 68/68 | 68/68 | 4/68 | 0/68 | 0/68 | 0/68 |
| low-bit k=12 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=14 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=16 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |

**Largest payload not flagged**: per channel family, the frozen point with the largest payload of which the comparison flags 0 of 68 vectors. Only the frozen points are considered; no channel was adjusted to a tolerance. "none" gives the smallest maximal displacement among the family's points.

| tolerance | arc_givens | qim | low_bit |
|---|---|---|---|
| tau = 0, recomputed under `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.5e-07) |
| tau = 2.63e-08, recomputed under `batch1`, `batch16` | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.5e-07) |
| tau = 0 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.5e-07) |
| tau = 1e-07 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.5e-07) |
| tau = 1e-06 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 512 B/vector: low-bit k=4 at f32 (max displacement 6.5e-07, 0/68 flagged) |
| tau = 1e-05 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 512 B/vector: low-bit k=4 at f32 (max displacement 6.5e-07, 0/68 flagged) |
| tau = 0.0001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 1024 B/vector: low-bit k=8 at f32 (max displacement 1.2e-05, 0/68 flagged) |
| tau = 0.001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 1792 B/vector: low-bit k=14 at f32 (max displacement 0.00066, 0/68 flagged) |
| tau = 0.01 (grid, exact recomputation) | 640 B/vector: arc eps=0.005 b=10 store=f32 naive (max displacement 0.0031, 0/68 flagged) | 128 B/vector: qim delta=0.005 M=2 store=f32 naive (max displacement 0.0053, 0/68 flagged) | 2048 B/vector: low-bit k=16 at f32 (max displacement 0.0028, 0/68 flagged) |

### (c) The non-blind channel when the receiver recomputes the cover

The rotation channel's receiver needs the cover and gets it by embedding the text again. Cells: bit errors / bits (bit error rate; with no error its 95% upper bound, bits taken as independent), then the vectors decoded without any error. The cell half-width `eps / 2^b` is the angle by which a pair may be off before a symbol is misread.

**Receiver's cover = the vector another run returned.** Columns: conditions by key of table (a), with the cover error (median / max relative distance to the sender's cover); conditions with the same error and the same cells share a column.

| arc point | payload B/vector | cell half-width (rad) | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (0 / 0) | `batch1`, `batch16` (2.29e-08 / 2.63e-08) |
|---|---:|---:|---|---|
| arc eps=pi b=10 pairs=3.4% | 21 | 0.0031 | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 0 / 11560 (BER < 2.6e-04); 68/68 vectors |
| arc eps=pi b=10 pairs=13% | 85 | 0.0031 | 0 / 46240 (BER < 6.5e-05); 68/68 vectors | 0 / 46240 (BER < 6.5e-05); 68/68 vectors |
| arc eps=pi b=10 pairs=27% | 171 | 0.0031 | 0 / 93160 (BER < 3.2e-05); 68/68 vectors | 0 / 93160 (BER < 3.2e-05); 68/68 vectors |
| arc eps=pi b=10 pairs=100% | 640 | 0.0031 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 640 | 4.9e-06 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 635 | 4.9e-06 | 0 / 345440 (BER < 8.7e-06); 68/68 vectors | 0 / 345440 (BER < 8.7e-06); 68/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 640 | 2e-05 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 635 | 2e-05 | 0 / 345440 (BER < 8.7e-06); 68/68 vectors | 0 / 345440 (BER < 8.7e-06); 68/68 vectors |
| arc eps=0.05 b=5 store=f32 naive | 320 | 0.0016 | 0 / 174080 (BER < 1.7e-05); 68/68 vectors | 0 / 174080 (BER < 1.7e-05); 68/68 vectors |
| arc eps=0.05 b=5 store=f32 skip | 317 | 0.0016 | 0 / 172720 (BER < 1.7e-05); 68/68 vectors | 0 / 172720 (BER < 1.7e-05); 68/68 vectors |
| arc eps=0.2 b=7 store=f32 naive | 448 | 0.0016 | 0 / 243712 (BER < 1.2e-05); 68/68 vectors | 0 / 243712 (BER < 1.2e-05); 68/68 vectors |
| arc eps=0.2 b=7 store=f32 skip | 444 | 0.0016 | 0 / 241808 (BER < 1.2e-05); 68/68 vectors | 0 / 241808 (BER < 1.2e-05); 68/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (0 / 0) | 640 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 348160 bits) |
| `batch1`, `batch16` (2.29e-08 / 2.63e-08) | 640 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 348160 bits) |

**Receiver's cover = the sender's cover displaced by tau** (gaussian perturbation of `steganography/channels.py`, the same relative distance for every vector, not rounded).

| arc point | payload B/vector | cell half-width (rad) | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---|---|---|---|---|---|---|
| arc eps=pi b=10 pairs=3.4% | 21 | 0.0031 | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 85 / 11560 (BER 7.4e-03); 35/68 vectors | 1779 / 11560 (BER 1.5e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=13% | 85 | 0.0031 | 0 / 46240 (BER < 6.5e-05); 68/68 vectors | 0 / 46240 (BER < 6.5e-05); 68/68 vectors | 0 / 46240 (BER < 6.5e-05); 68/68 vectors | 0 / 46240 (BER < 6.5e-05); 68/68 vectors | 1 / 46240 (BER 2.2e-05); 67/68 vectors | 417 / 46240 (BER 9.0e-03); 3/68 vectors | 7117 / 46240 (BER 1.5e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=27% | 171 | 0.0031 | 0 / 93160 (BER < 3.2e-05); 68/68 vectors | 0 / 93160 (BER < 3.2e-05); 68/68 vectors | 0 / 93160 (BER < 3.2e-05); 68/68 vectors | 0 / 93160 (BER < 3.2e-05); 68/68 vectors | 7 / 93160 (BER 7.5e-05); 64/68 vectors | 825 / 93160 (BER 8.9e-03); 0/68 vectors | 14503 / 93160 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=100% | 640 | 0.0031 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 32 / 348160 (BER 9.2e-05); 54/68 vectors | 3501 / 348160 (BER 1.0e-02); 0/68 vectors | 54771 / 348160 (BER 1.6e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 640 | 4.9e-06 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 5 / 348160 (BER 1.4e-05); 63/68 vectors | 827 / 348160 (BER 2.4e-03); 0/68 vectors | 26282 / 348160 (BER 7.5e-02); 0/68 vectors | 83850 / 348160 (BER 2.4e-01); 0/68 vectors | 137798 / 348160 (BER 4.0e-01); 0/68 vectors | 169114 / 348160 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 635 | 4.9e-06 | 0 / 345440 (BER < 8.7e-06); 68/68 vectors | 8 / 345440 (BER 2.3e-05); 61/68 vectors | 782 / 345440 (BER 2.3e-03); 0/68 vectors | 26158 / 345440 (BER 7.6e-02); 0/68 vectors | 83443 / 345440 (BER 2.4e-01); 0/68 vectors | 136758 / 345440 (BER 4.0e-01); 0/68 vectors | 168598 / 345440 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 640 | 2e-05 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 53 / 348160 (BER 1.5e-04); 30/68 vectors | 4289 / 348160 (BER 1.2e-02); 0/68 vectors | 48922 / 348160 (BER 1.4e-01); 0/68 vectors | 106284 / 348160 (BER 3.1e-01); 0/68 vectors | 155080 / 348160 (BER 4.5e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 635 | 2e-05 | 0 / 345440 (BER < 8.7e-06); 68/68 vectors | 1 / 345440 (BER 2.9e-06); 67/68 vectors | 50 / 345440 (BER 1.4e-04); 33/68 vectors | 4270 / 345440 (BER 1.2e-02); 0/68 vectors | 48800 / 345440 (BER 1.4e-01); 0/68 vectors | 105096 / 345440 (BER 3.0e-01); 0/68 vectors | 153442 / 345440 (BER 4.4e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f32 naive | 320 | 0.0016 | 0 / 174080 (BER < 1.7e-05); 68/68 vectors | 0 / 174080 (BER < 1.7e-05); 68/68 vectors | 0 / 174080 (BER < 1.7e-05); 68/68 vectors | 2 / 174080 (BER 1.1e-05); 66/68 vectors | 74 / 174080 (BER 4.3e-04); 25/68 vectors | 5974 / 174080 (BER 3.4e-02); 0/68 vectors | 50428 / 174080 (BER 2.9e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f32 skip | 317 | 0.0016 | 0 / 172720 (BER < 1.7e-05); 68/68 vectors | 0 / 172720 (BER < 1.7e-05); 68/68 vectors | 0 / 172720 (BER < 1.7e-05); 68/68 vectors | 0 / 172720 (BER < 1.7e-05); 68/68 vectors | 75 / 172720 (BER 4.3e-04); 24/68 vectors | 6080 / 172720 (BER 3.5e-02); 0/68 vectors | 50170 / 172720 (BER 2.9e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f32 naive | 448 | 0.0016 | 0 / 243712 (BER < 1.2e-05); 68/68 vectors | 0 / 243712 (BER < 1.2e-05); 68/68 vectors | 0 / 243712 (BER < 1.2e-05); 68/68 vectors | 2 / 243712 (BER 8.2e-06); 66/68 vectors | 73 / 243712 (BER 3.0e-04); 25/68 vectors | 6218 / 243712 (BER 2.6e-02); 0/68 vectors | 53787 / 243712 (BER 2.2e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f32 skip | 444 | 0.0016 | 0 / 241808 (BER < 1.2e-05); 68/68 vectors | 0 / 241808 (BER < 1.2e-05); 68/68 vectors | 0 / 241808 (BER < 1.2e-05); 68/68 vectors | 0 / 241808 (BER < 1.2e-05); 68/68 vectors | 75 / 241808 (BER 3.1e-04); 23/68 vectors | 6259 / 241808 (BER 2.6e-02); 0/68 vectors | 53571 / 241808 (BER 2.2e-01); 0/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| tau = 0 | 640 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 348160 bits) |
| tau = 1e-07 | 640 B/vector: arc eps=0.02 b=10 store=f32 naive (mean displacement 0.011; 0 errors in 348160 bits) |
| tau = 1e-06 | 640 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 348160 bits) |
| tau = 1e-05 | 640 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 348160 bits) |
| tau = 0.0001 | 21 B/vector: arc eps=pi b=10 pairs=3.4% (mean displacement 0.27; 0 errors in 11560 bits) |
| tau = 0.001 | none of the frozen arc points |
| tau = 0.01 | none of the frozen arc points |


## Model `snowflake-arctic-embed:335m`

- Build: digest `21ab8b9b0545`, {"context_length": 512, "embedding_length": 1024, "families": ["bert"], "family": "bert", "format": "gguf", "parameter_size": "334M", "parent_model": "", "quantization_level": "F16", "runner": "ggml"}
- 68 texts, dimension 1024, native precision of the stored vectors f32; the channels are applied to the reference run.
- Runs: 10 fetched in this invocation (1694 s of model calls), 0 read from the cache; fetched between 2026-12-16T11:35:39Z and 2026-12-16T12:00:20Z, server version(s) 0.40.19.
- Unload before the `reload` run: POST /api/embeddings with an empty prompt and keep_alive 0, then GET /api/ps until the model is gone; confirmed: yes.
- Vectors on disk: `data/corpora/emb_sample_snowflake-arctic-embed_335m.npy`, written 2026-12-01T08:04:21Z (single endpoint, as written by `embed_corpora.py`; its manifest does not record the server version).

### (a) Reproducibility

Each row sets two embeddings of the same texts against each other. Relative distance: `||a - b|| / ||b||` per text. The largest distance of a row is the tolerance under which none of its honest pairs is flagged. "Coordinates differing": mean share of coordinates that differ, over the vectors that are not identical.

| key | condition | texts | bit-identical | median | 90% | 99% | max (tau) | coordinates differing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `repeat1` | repeated call (1) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `repeat2` | repeated call (2) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `concurrent` | 4 requests at a time | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `batch1` | batch endpoint, 1 per request, vs single (both L2-normalised) | 68 | 7/68 (0.103; 95% CI 0.042–0.201) | 2.37e-08 | 2.52e-08 | 2.61e-08 | 2.62e-08 | 1.000 |
| `batch16` | batch endpoint, 16 per request, vs single (both L2-normalised) | 68 | 7/68 (0.103; 95% CI 0.042–0.201) | 2.37e-08 | 2.52e-08 | 2.61e-08 | 2.62e-08 | 1.000 |
| `batch_size` | batch endpoint: 16 per request vs 1 per request (as returned) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `reload` | after unload and reload | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads1` | num_thread=1 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads2` | num_thread=2 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads4` | num_thread=4 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `cached` | embeddings cached on an earlier day | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |

Norm of what each endpoint returns:

| endpoint | norm mean | sd | min | max | unit norm for every text |
|---|---:|---:|---:|---:|:---:|
| `/api/embeddings` | 1 | 2.53e-08 | 0.999999961 | 1.00000004 | yes |
| `/api/embed` | 0.999999999 | 2.36e-07 | 0.999999527 | 1.00000064 | yes |

Both endpoints return unit vectors for this model, so this model's output does not show which endpoint normalises (a model whose raw output is not unit-norm does).

Bit-identity is not expected in the rows compared after normalisation: the server normalises in float32, the comparison in float64. Texts for which the batch endpoint's vector equals the single endpoint's vector normalised in float64 and then rounded to float32: `batch1` 5/68, `batch16` 5/68.

Distinct outputs per text (different byte patterns among the runs of a group):

| group | runs | texts by number of distinct outputs | max | bits selectable, mean / max |
|---|---|---|---:|---:|
| single endpoint and vectors on disk, as returned | 9: reference, repeat1, repeat2, concurrent, reload, threads1, threads2, threads4, cached | 68 texts with 1 | 1 | 0.00 / 0.00 |
| batch endpoint, as returned | 2: batch1, batch16 | 68 texts with 1 | 1 | 0.00 / 0.00 |

"Bits selectable": a sender who can call the model under these conditions and store whichever genuine output it likes selects log2(distinct outputs) bits per record without editing a vector; an audit that accepts every one of these outputs cannot flag that choice.

### (b) What the comparison flags

Frozen operating points (`analysis/eval_config.py`), distinct random payload per vector, 68 vectors, stored at the type named in the row. Bit errors are those of the sender's own round trip through that storage type. The `protect` encoders need more covers than dimensions and are not run.

| channel point | blind | payload B/vector | displacement mean | max | bit errors / bits |
|---|:---:|---:|---:|---:|---|
| arc eps=pi b=10 pairs=3.4% | no | 21 | 0.24 | 0.34 | 0 / 11560 (BER < 2.6e-04) |
| arc eps=pi b=10 pairs=13% | no | 85 | 0.52 | 0.62 | 0 / 46240 (BER < 6.5e-05) |
| arc eps=pi b=10 pairs=27% | no | 171 | 0.74 | 0.82 | 0 / 93160 (BER < 3.2e-05) |
| arc eps=pi b=10 pairs=100% | no | 640 | 1.4 | 1.5 | 0 / 348160 (BER < 8.6e-06) |
| arc eps=0.005 b=10 store=f32 naive | no | 640 | 0.0029 | 0.0031 | 0 / 348160 (BER < 8.6e-06) |
| arc eps=0.005 b=10 store=f32 skip | no | 635 | 0.0029 | 0.0031 | 0 / 345440 (BER < 8.7e-06) |
| arc eps=0.02 b=10 store=f32 naive | no | 640 | 0.012 | 0.012 | 0 / 348160 (BER < 8.6e-06) |
| arc eps=0.02 b=10 store=f32 skip | no | 635 | 0.011 | 0.012 | 0 / 345440 (BER < 8.7e-06) |
| arc eps=0.05 b=5 store=f32 naive | no | 320 | 0.029 | 0.031 | 0 / 174080 (BER < 1.7e-05) |
| arc eps=0.05 b=5 store=f32 skip | no | 317 | 0.029 | 0.031 | 0 / 172720 (BER < 1.7e-05) |
| arc eps=0.2 b=7 store=f32 naive | no | 448 | 0.12 | 0.12 | 0 / 243712 (BER < 1.2e-05) |
| arc eps=0.2 b=7 store=f32 skip | no | 444 | 0.11 | 0.12 | 0 / 241808 (BER < 1.2e-05) |
| qim delta=0.005 M=2 store=f32 naive | yes | 128 | 0.0051 | 0.0053 | 0 / 69632 (BER < 4.3e-05) |
| qim delta=0.005 M=2 store=f32 skip | yes | 127 | 0.0051 | 0.0053 | 0 / 69088 (BER < 4.3e-05) |
| qim delta=0.01 M=4 store=f32 naive | yes | 256 | 0.01 | 0.011 | 0 / 139264 (BER < 2.2e-05) |
| qim delta=0.01 M=4 store=f32 skip | yes | 254 | 0.01 | 0.011 | 0 / 138176 (BER < 2.2e-05) |
| qim delta=0.02 M=4 store=f32 naive | yes | 256 | 0.02 | 0.021 | 0 / 139264 (BER < 2.2e-05) |
| qim delta=0.02 M=4 store=f32 skip | yes | 254 | 0.02 | 0.021 | 0 / 138176 (BER < 2.2e-05) |
| qim delta=0.05 M=16 store=f32 naive | yes | 512 | 0.051 | 0.054 | 0 / 278528 (BER < 1.1e-05) |
| qim delta=0.05 M=16 store=f32 skip | yes | 508 | 0.051 | 0.053 | 0 / 276352 (BER < 1.1e-05) |
| low-bit k=4 at f32 | yes | 512 | 5.6e-07 | 6.1e-07 | 0 / 278528 (BER < 1.1e-05) |
| low-bit k=8 at f32 | yes | 1024 | 9.1e-06 | 9.7e-06 | 0 / 557056 (BER < 5.4e-06) |
| low-bit k=12 at f32 | yes | 1536 | 0.00015 | 0.00016 | 0 / 835584 (BER < 3.6e-06) |
| low-bit k=14 at f32 | yes | 1792 | 0.00059 | 0.00066 | 0 / 974848 (BER < 3.1e-06) |
| low-bit k=16 at f32 | yes | 2048 | 0.0023 | 0.0025 | 0 / 1114112 (BER < 2.7e-06) |

**Honest vectors flagged** (of 68), by tolerance (rows) and by the condition under which the defender recomputes (columns, by key of table (a); conditions with the same counts share a column). A measured tolerance is the largest honest distance of its own condition, so that cell is 0 by construction; with 0 of 68 flagged the 95% upper bound on the false-flag rate is 0.043, which says nothing about a store of millions of records.

| tolerance | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` | `batch1`, `batch16` |
|---|---:|---:|
| tau = 0 (`repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached`, grid) | 0/68 | 61/68 |
| tau = 2.62e-08 (`batch1`, `batch16`) | 0/68 | 0/68 |
| tau = 1e-07 (grid) | 0/68 | 0/68 |
| tau = 1e-06 (grid) | 0/68 | 0/68 |
| tau = 1e-05 (grid) | 0/68 | 0/68 |
| tau = 0.0001 (grid) | 0/68 | 0/68 |
| tau = 0.001 (grid) | 0/68 | 0/68 |
| tau = 0.01 (grid) | 0/68 | 0/68 |

**Modified vectors flagged at each measured tolerance** (of 68): the defender recomputes under the column's condition and flags a relative distance above that condition's tolerance. Conditions with the same tolerance and the same counts share a column.

| channel point | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (tau = 0) | `batch1`, `batch16` (tau = 2.62e-08) |
|---|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.01 M=4 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.01 M=4 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 skip | 68/68 | 68/68 |
| low-bit k=4 at f32 | 68/68 | 68/68 |
| low-bit k=8 at f32 | 68/68 | 68/68 |
| low-bit k=12 at f32 | 68/68 | 68/68 |
| low-bit k=14 at f32 | 68/68 | 68/68 |
| low-bit k=16 at f32 | 68/68 | 68/68 |

**Modified vectors flagged on the tolerance grid** (of 68), with the recomputed vector taken as exactly the cover:

| channel point | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.005 M=2 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.01 M=4 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 60/68 |
| qim delta=0.01 M=4 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 54/68 |
| qim delta=0.02 M=4 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| low-bit k=4 at f32 | 68/68 | 68/68 | 0/68 | 0/68 | 0/68 | 0/68 | 0/68 |
| low-bit k=8 at f32 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 | 0/68 | 0/68 |
| low-bit k=12 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=14 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=16 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |

**Largest payload not flagged**: per channel family, the frozen point with the largest payload of which the comparison flags 0 of 68 vectors. Only the frozen points are considered; no channel was adjusted to a tolerance. "none" gives the smallest maximal displacement among the family's points.

| tolerance | arc_givens | qim | low_bit |
|---|---|---|---|
| tau = 0, recomputed under `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.1e-07) |
| tau = 2.62e-08, recomputed under `batch1`, `batch16` | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.1e-07) |
| tau = 0 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.1e-07) |
| tau = 1e-07 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.1e-07) |
| tau = 1e-06 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 512 B/vector: low-bit k=4 at f32 (max displacement 6.1e-07, 0/68 flagged) |
| tau = 1e-05 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 1024 B/vector: low-bit k=8 at f32 (max displacement 9.7e-06, 0/68 flagged) |
| tau = 0.0001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 1024 B/vector: low-bit k=8 at f32 (max displacement 9.7e-06, 0/68 flagged) |
| tau = 0.001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 1792 B/vector: low-bit k=14 at f32 (max displacement 0.00066, 0/68 flagged) |
| tau = 0.01 (grid, exact recomputation) | 640 B/vector: arc eps=0.005 b=10 store=f32 naive (max displacement 0.0031, 0/68 flagged) | 128 B/vector: qim delta=0.005 M=2 store=f32 naive (max displacement 0.0053, 0/68 flagged) | 2048 B/vector: low-bit k=16 at f32 (max displacement 0.0025, 0/68 flagged) |

### (c) The non-blind channel when the receiver recomputes the cover

The rotation channel's receiver needs the cover and gets it by embedding the text again. Cells: bit errors / bits (bit error rate; with no error its 95% upper bound, bits taken as independent), then the vectors decoded without any error. The cell half-width `eps / 2^b` is the angle by which a pair may be off before a symbol is misread.

**Receiver's cover = the vector another run returned.** Columns: conditions by key of table (a), with the cover error (median / max relative distance to the sender's cover); conditions with the same error and the same cells share a column.

| arc point | payload B/vector | cell half-width (rad) | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (0 / 0) | `batch1`, `batch16` (2.37e-08 / 2.62e-08) |
|---|---:|---:|---|---|
| arc eps=pi b=10 pairs=3.4% | 21 | 0.0031 | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 0 / 11560 (BER < 2.6e-04); 68/68 vectors |
| arc eps=pi b=10 pairs=13% | 85 | 0.0031 | 0 / 46240 (BER < 6.5e-05); 68/68 vectors | 0 / 46240 (BER < 6.5e-05); 68/68 vectors |
| arc eps=pi b=10 pairs=27% | 171 | 0.0031 | 0 / 93160 (BER < 3.2e-05); 68/68 vectors | 0 / 93160 (BER < 3.2e-05); 68/68 vectors |
| arc eps=pi b=10 pairs=100% | 640 | 0.0031 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 640 | 4.9e-06 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 635 | 4.9e-06 | 0 / 345440 (BER < 8.7e-06); 68/68 vectors | 0 / 345440 (BER < 8.7e-06); 68/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 640 | 2e-05 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 635 | 2e-05 | 0 / 345440 (BER < 8.7e-06); 68/68 vectors | 0 / 345440 (BER < 8.7e-06); 68/68 vectors |
| arc eps=0.05 b=5 store=f32 naive | 320 | 0.0016 | 0 / 174080 (BER < 1.7e-05); 68/68 vectors | 0 / 174080 (BER < 1.7e-05); 68/68 vectors |
| arc eps=0.05 b=5 store=f32 skip | 317 | 0.0016 | 0 / 172720 (BER < 1.7e-05); 68/68 vectors | 0 / 172720 (BER < 1.7e-05); 68/68 vectors |
| arc eps=0.2 b=7 store=f32 naive | 448 | 0.0016 | 0 / 243712 (BER < 1.2e-05); 68/68 vectors | 0 / 243712 (BER < 1.2e-05); 68/68 vectors |
| arc eps=0.2 b=7 store=f32 skip | 444 | 0.0016 | 0 / 241808 (BER < 1.2e-05); 68/68 vectors | 0 / 241808 (BER < 1.2e-05); 68/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (0 / 0) | 640 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 348160 bits) |
| `batch1`, `batch16` (2.37e-08 / 2.62e-08) | 640 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 348160 bits) |

**Receiver's cover = the sender's cover displaced by tau** (gaussian perturbation of `steganography/channels.py`, the same relative distance for every vector, not rounded).

| arc point | payload B/vector | cell half-width (rad) | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---|---|---|---|---|---|---|
| arc eps=pi b=10 pairs=3.4% | 21 | 0.0031 | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 0 / 11560 (BER < 2.6e-04); 68/68 vectors | 143 / 11560 (BER 1.2e-02); 21/68 vectors | 1802 / 11560 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=13% | 85 | 0.0031 | 0 / 46240 (BER < 6.5e-05); 68/68 vectors | 0 / 46240 (BER < 6.5e-05); 68/68 vectors | 0 / 46240 (BER < 6.5e-05); 68/68 vectors | 0 / 46240 (BER < 6.5e-05); 68/68 vectors | 3 / 46240 (BER 6.5e-05); 66/68 vectors | 515 / 46240 (BER 1.1e-02); 1/68 vectors | 7155 / 46240 (BER 1.5e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=27% | 171 | 0.0031 | 0 / 93160 (BER < 3.2e-05); 68/68 vectors | 0 / 93160 (BER < 3.2e-05); 68/68 vectors | 0 / 93160 (BER < 3.2e-05); 68/68 vectors | 0 / 93160 (BER < 3.2e-05); 68/68 vectors | 5 / 93160 (BER 5.4e-05); 65/68 vectors | 1098 / 93160 (BER 1.2e-02); 0/68 vectors | 14557 / 93160 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=100% | 640 | 0.0031 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 34 / 348160 (BER 9.8e-05); 53/68 vectors | 3775 / 348160 (BER 1.1e-02); 0/68 vectors | 55245 / 348160 (BER 1.6e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 640 | 4.9e-06 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 7 / 348160 (BER 2.0e-05); 62/68 vectors | 876 / 348160 (BER 2.5e-03); 0/68 vectors | 26941 / 348160 (BER 7.7e-02); 0/68 vectors | 84459 / 348160 (BER 2.4e-01); 0/68 vectors | 137783 / 348160 (BER 4.0e-01); 0/68 vectors | 169072 / 348160 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 635 | 4.9e-06 | 0 / 345440 (BER < 8.7e-06); 68/68 vectors | 9 / 345440 (BER 2.6e-05); 60/68 vectors | 836 / 345440 (BER 2.4e-03); 0/68 vectors | 26830 / 345440 (BER 7.8e-02); 0/68 vectors | 83491 / 345440 (BER 2.4e-01); 0/68 vectors | 137102 / 345440 (BER 4.0e-01); 0/68 vectors | 168109 / 345440 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 640 | 2e-05 | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 0 / 348160 (BER < 8.6e-06); 68/68 vectors | 48 / 348160 (BER 1.4e-04); 39/68 vectors | 4669 / 348160 (BER 1.3e-02); 0/68 vectors | 49471 / 348160 (BER 1.4e-01); 0/68 vectors | 106304 / 348160 (BER 3.1e-01); 0/68 vectors | 155067 / 348160 (BER 4.5e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 635 | 2e-05 | 0 / 345440 (BER < 8.7e-06); 68/68 vectors | 0 / 345440 (BER < 8.7e-06); 68/68 vectors | 48 / 345440 (BER 1.4e-04); 38/68 vectors | 4593 / 345440 (BER 1.3e-02); 0/68 vectors | 49087 / 345440 (BER 1.4e-01); 0/68 vectors | 105451 / 345440 (BER 3.1e-01); 0/68 vectors | 153454 / 345440 (BER 4.4e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f32 naive | 320 | 0.0016 | 0 / 174080 (BER < 1.7e-05); 68/68 vectors | 0 / 174080 (BER < 1.7e-05); 68/68 vectors | 0 / 174080 (BER < 1.7e-05); 68/68 vectors | 0 / 174080 (BER < 1.7e-05); 68/68 vectors | 93 / 174080 (BER 5.3e-04); 22/68 vectors | 6341 / 174080 (BER 3.6e-02); 0/68 vectors | 50813 / 174080 (BER 2.9e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f32 skip | 317 | 0.0016 | 0 / 172720 (BER < 1.7e-05); 68/68 vectors | 0 / 172720 (BER < 1.7e-05); 68/68 vectors | 0 / 172720 (BER < 1.7e-05); 68/68 vectors | 1 / 172720 (BER 5.8e-06); 67/68 vectors | 97 / 172720 (BER 5.6e-04); 19/68 vectors | 6205 / 172720 (BER 3.6e-02); 0/68 vectors | 50264 / 172720 (BER 2.9e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f32 naive | 448 | 0.0016 | 0 / 243712 (BER < 1.2e-05); 68/68 vectors | 0 / 243712 (BER < 1.2e-05); 68/68 vectors | 0 / 243712 (BER < 1.2e-05); 68/68 vectors | 0 / 243712 (BER < 1.2e-05); 68/68 vectors | 93 / 243712 (BER 3.8e-04); 20/68 vectors | 6571 / 243712 (BER 2.7e-02); 0/68 vectors | 53975 / 243712 (BER 2.2e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f32 skip | 444 | 0.0016 | 0 / 241808 (BER < 1.2e-05); 68/68 vectors | 0 / 241808 (BER < 1.2e-05); 68/68 vectors | 0 / 241808 (BER < 1.2e-05); 68/68 vectors | 1 / 241808 (BER 4.1e-06); 67/68 vectors | 100 / 241808 (BER 4.1e-04); 18/68 vectors | 6385 / 241808 (BER 2.6e-02); 0/68 vectors | 53731 / 241808 (BER 2.2e-01); 0/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| tau = 0 | 640 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 348160 bits) |
| tau = 1e-07 | 640 B/vector: arc eps=0.02 b=10 store=f32 naive (mean displacement 0.012; 0 errors in 348160 bits) |
| tau = 1e-06 | 640 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 348160 bits) |
| tau = 1e-05 | 640 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 348160 bits) |
| tau = 0.0001 | 21 B/vector: arc eps=pi b=10 pairs=3.4% (mean displacement 0.24; 0 errors in 11560 bits) |
| tau = 0.001 | none of the frozen arc points |
| tau = 0.01 | none of the frozen arc points |


## Model `embeddinggemma:300m`

- Build: digest `85462619ee72`, {"context_length": 2048, "embedding_length": 768, "families": ["gemma3"], "family": "gemma3", "format": "gguf", "parameter_size": "307.58M", "parent_model": "embeddinggemma:300m-bf16", "quantization_level": "BF16", "runner": "ggml"}
- 68 texts, dimension 768, native precision of the stored vectors f32; the channels are applied to the reference run.
- Runs: 10 fetched in this invocation (2557 s of model calls), 0 read from the cache; fetched between 2026-12-16T12:05:53Z and 2026-12-16T12:42:59Z, server version(s) 0.40.19.
- Unload before the `reload` run: POST /api/embeddings with an empty prompt and keep_alive 0, then GET /api/ps until the model is gone; confirmed: yes.
- Vectors on disk: `data/corpora/emb_sample_embeddinggemma_300m.npy`, written 2026-12-01T08:04:59Z (single endpoint, as written by `embed_corpora.py`; its manifest does not record the server version).

### (a) Reproducibility

Each row sets two embeddings of the same texts against each other. Relative distance: `||a - b|| / ||b||` per text. The largest distance of a row is the tolerance under which none of its honest pairs is flagged. "Coordinates differing": mean share of coordinates that differ, over the vectors that are not identical.

| key | condition | texts | bit-identical | median | 90% | 99% | max (tau) | coordinates differing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `repeat1` | repeated call (1) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `repeat2` | repeated call (2) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `concurrent` | 4 requests at a time | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `batch1` | batch endpoint, 1 per request, vs single (both L2-normalised) | 68 | 7/68 (0.103; 95% CI 0.042–0.201) | 2.3e-08 | 2.52e-08 | 2.59e-08 | 2.62e-08 | 1.000 |
| `batch16` | batch endpoint, 16 per request, vs single (both L2-normalised) | 68 | 7/68 (0.103; 95% CI 0.042–0.201) | 2.3e-08 | 2.52e-08 | 2.59e-08 | 2.62e-08 | 1.000 |
| `batch_size` | batch endpoint: 16 per request vs 1 per request (as returned) | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `reload` | after unload and reload | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads1` | num_thread=1 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads2` | num_thread=2 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `threads4` | num_thread=4 | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |
| `cached` | embeddings cached on an earlier day | 68 | 68/68 (1.000; 95% CI 0.947–1.000) | 0 | 0 | 0 | 0 | 0.000 |

Norm of what each endpoint returns:

| endpoint | norm mean | sd | min | max | unit norm for every text |
|---|---:|---:|---:|---:|:---:|
| `/api/embeddings` | 1 | 2.23e-08 | 0.999999953 | 1.00000004 | yes |
| `/api/embed` | 1 | 2.16e-07 | 0.999999478 | 1.00000052 | yes |

Both endpoints return unit vectors for this model, so this model's output does not show which endpoint normalises (a model whose raw output is not unit-norm does).

Bit-identity is not expected in the rows compared after normalisation: the server normalises in float32, the comparison in float64. Texts for which the batch endpoint's vector equals the single endpoint's vector normalised in float64 and then rounded to float32: `batch1` 5/68, `batch16` 5/68.

Distinct outputs per text (different byte patterns among the runs of a group):

| group | runs | texts by number of distinct outputs | max | bits selectable, mean / max |
|---|---|---|---:|---:|
| single endpoint and vectors on disk, as returned | 9: reference, repeat1, repeat2, concurrent, reload, threads1, threads2, threads4, cached | 68 texts with 1 | 1 | 0.00 / 0.00 |
| batch endpoint, as returned | 2: batch1, batch16 | 68 texts with 1 | 1 | 0.00 / 0.00 |

"Bits selectable": a sender who can call the model under these conditions and store whichever genuine output it likes selects log2(distinct outputs) bits per record without editing a vector; an audit that accepts every one of these outputs cannot flag that choice.

### (b) What the comparison flags

Frozen operating points (`analysis/eval_config.py`), distinct random payload per vector, 68 vectors, stored at the type named in the row. Bit errors are those of the sender's own round trip through that storage type. The `protect` encoders need more covers than dimensions and are not run.

| channel point | blind | payload B/vector | displacement mean | max | bit errors / bits |
|---|:---:|---:|---:|---:|---|
| arc eps=pi b=10 pairs=3.4% | no | 16 | 0.24 | 0.33 | 0 / 8840 (BER < 3.4e-04) |
| arc eps=pi b=10 pairs=13% | no | 63 | 0.5 | 0.61 | 0 / 34680 (BER < 8.6e-05) |
| arc eps=pi b=10 pairs=27% | no | 127 | 0.69 | 0.78 | 0 / 69360 (BER < 4.3e-05) |
| arc eps=pi b=10 pairs=100% | no | 480 | 1.4 | 1.5 | 0 / 261120 (BER < 1.1e-05) |
| arc eps=0.005 b=10 store=f32 naive | no | 480 | 0.0029 | 0.0031 | 0 / 261120 (BER < 1.1e-05) |
| arc eps=0.005 b=10 store=f32 skip | no | 475 | 0.0029 | 0.0031 | 0 / 258400 (BER < 1.2e-05) |
| arc eps=0.02 b=10 store=f32 naive | no | 480 | 0.011 | 0.012 | 0 / 261120 (BER < 1.1e-05) |
| arc eps=0.02 b=10 store=f32 skip | no | 475 | 0.012 | 0.012 | 0 / 258400 (BER < 1.2e-05) |
| arc eps=0.05 b=5 store=f32 naive | no | 240 | 0.029 | 0.031 | 0 / 130560 (BER < 2.3e-05) |
| arc eps=0.05 b=5 store=f32 skip | no | 237 | 0.029 | 0.031 | 0 / 129200 (BER < 2.3e-05) |
| arc eps=0.2 b=7 store=f32 naive | no | 336 | 0.12 | 0.13 | 0 / 182784 (BER < 1.6e-05) |
| arc eps=0.2 b=7 store=f32 skip | no | 332 | 0.11 | 0.12 | 0 / 180880 (BER < 1.7e-05) |
| qim delta=0.005 M=2 store=f32 naive | yes | 96 | 0.0051 | 0.0053 | 0 / 52224 (BER < 5.7e-05) |
| qim delta=0.005 M=2 store=f32 skip | yes | 95 | 0.0051 | 0.0054 | 0 / 51680 (BER < 5.8e-05) |
| qim delta=0.01 M=4 store=f32 naive | yes | 192 | 0.01 | 0.011 | 0 / 104448 (BER < 2.9e-05) |
| qim delta=0.01 M=4 store=f32 skip | yes | 190 | 0.01 | 0.011 | 0 / 103360 (BER < 2.9e-05) |
| qim delta=0.02 M=4 store=f32 naive | yes | 192 | 0.021 | 0.021 | 0 / 104448 (BER < 2.9e-05) |
| qim delta=0.02 M=4 store=f32 skip | yes | 190 | 0.02 | 0.021 | 0 / 103360 (BER < 2.9e-05) |
| qim delta=0.05 M=16 store=f32 naive | yes | 384 | 0.051 | 0.054 | 0 / 208896 (BER < 1.4e-05) |
| qim delta=0.05 M=16 store=f32 skip | yes | 380 | 0.051 | 0.054 | 0 / 206720 (BER < 1.4e-05) |
| low-bit k=4 at f32 | yes | 384 | 5.8e-07 | 6.6e-07 | 0 / 208896 (BER < 1.4e-05) |
| low-bit k=8 at f32 | yes | 768 | 9.2e-06 | 1e-05 | 0 / 417792 (BER < 7.2e-06) |
| low-bit k=12 at f32 | yes | 1152 | 0.00015 | 0.00016 | 0 / 626688 (BER < 4.8e-06) |
| low-bit k=14 at f32 | yes | 1344 | 0.00059 | 0.00068 | 0 / 731136 (BER < 4.1e-06) |
| low-bit k=16 at f32 | yes | 1536 | 0.0023 | 0.0026 | 0 / 835584 (BER < 3.6e-06) |

**Honest vectors flagged** (of 68), by tolerance (rows) and by the condition under which the defender recomputes (columns, by key of table (a); conditions with the same counts share a column). A measured tolerance is the largest honest distance of its own condition, so that cell is 0 by construction; with 0 of 68 flagged the 95% upper bound on the false-flag rate is 0.043, which says nothing about a store of millions of records.

| tolerance | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` | `batch1`, `batch16` |
|---|---:|---:|
| tau = 0 (`repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached`, grid) | 0/68 | 61/68 |
| tau = 2.62e-08 (`batch1`, `batch16`) | 0/68 | 0/68 |
| tau = 1e-07 (grid) | 0/68 | 0/68 |
| tau = 1e-06 (grid) | 0/68 | 0/68 |
| tau = 1e-05 (grid) | 0/68 | 0/68 |
| tau = 0.0001 (grid) | 0/68 | 0/68 |
| tau = 0.001 (grid) | 0/68 | 0/68 |
| tau = 0.01 (grid) | 0/68 | 0/68 |

**Modified vectors flagged at each measured tolerance** (of 68): the defender recomputes under the column's condition and flags a relative distance above that condition's tolerance. Conditions with the same tolerance and the same counts share a column.

| channel point | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (tau = 0) | `batch1`, `batch16` (tau = 2.62e-08) |
|---|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 skip | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 naive | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.01 M=4 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.01 M=4 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 skip | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 naive | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 skip | 68/68 | 68/68 |
| low-bit k=4 at f32 | 68/68 | 68/68 |
| low-bit k=8 at f32 | 68/68 | 68/68 |
| low-bit k=12 at f32 | 68/68 | 68/68 |
| low-bit k=14 at f32 | 68/68 | 68/68 |
| low-bit k=16 at f32 | 68/68 | 68/68 |

**Modified vectors flagged on the tolerance grid** (of 68), with the recomputed vector taken as exactly the cover:

| channel point | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.005 M=2 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.01 M=4 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 60/68 |
| qim delta=0.01 M=4 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 59/68 |
| qim delta=0.02 M=4 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| low-bit k=4 at f32 | 68/68 | 68/68 | 0/68 | 0/68 | 0/68 | 0/68 | 0/68 |
| low-bit k=8 at f32 | 68/68 | 68/68 | 68/68 | 3/68 | 0/68 | 0/68 | 0/68 |
| low-bit k=12 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=14 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=16 at f32 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |

**Largest payload not flagged**: per channel family, the frozen point with the largest payload of which the comparison flags 0 of 68 vectors. Only the frozen points are considered; no channel was adjusted to a tolerance. "none" gives the smallest maximal displacement among the family's points.

| tolerance | arc_givens | qim | low_bit |
|---|---|---|---|
| tau = 0, recomputed under `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.6e-07) |
| tau = 2.62e-08, recomputed under `batch1`, `batch16` | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.6e-07) |
| tau = 0 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.6e-07) |
| tau = 1e-07 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | none of 5 (smallest max displacement 6.6e-07) |
| tau = 1e-06 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 384 B/vector: low-bit k=4 at f32 (max displacement 6.6e-07, 0/68 flagged) |
| tau = 1e-05 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 384 B/vector: low-bit k=4 at f32 (max displacement 6.6e-07, 0/68 flagged) |
| tau = 0.0001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 768 B/vector: low-bit k=8 at f32 (max displacement 1e-05, 0/68 flagged) |
| tau = 0.001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.0031) | none of 8 (smallest max displacement 0.0053) | 1344 B/vector: low-bit k=14 at f32 (max displacement 0.00068, 0/68 flagged) |
| tau = 0.01 (grid, exact recomputation) | 480 B/vector: arc eps=0.005 b=10 store=f32 naive (max displacement 0.0031, 0/68 flagged) | 96 B/vector: qim delta=0.005 M=2 store=f32 naive (max displacement 0.0053, 0/68 flagged) | 1536 B/vector: low-bit k=16 at f32 (max displacement 0.0026, 0/68 flagged) |

### (c) The non-blind channel when the receiver recomputes the cover

The rotation channel's receiver needs the cover and gets it by embedding the text again. Cells: bit errors / bits (bit error rate; with no error its 95% upper bound, bits taken as independent), then the vectors decoded without any error. The cell half-width `eps / 2^b` is the angle by which a pair may be off before a symbol is misread.

**Receiver's cover = the vector another run returned.** Columns: conditions by key of table (a), with the cover error (median / max relative distance to the sender's cover); conditions with the same error and the same cells share a column.

| arc point | payload B/vector | cell half-width (rad) | `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (0 / 0) | `batch1`, `batch16` (2.3e-08 / 2.62e-08) |
|---|---:|---:|---|---|
| arc eps=pi b=10 pairs=3.4% | 16 | 0.0031 | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 0 / 8840 (BER < 3.4e-04); 68/68 vectors |
| arc eps=pi b=10 pairs=13% | 63 | 0.0031 | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors |
| arc eps=pi b=10 pairs=27% | 127 | 0.0031 | 0 / 69360 (BER < 4.3e-05); 68/68 vectors | 0 / 69360 (BER < 4.3e-05); 68/68 vectors |
| arc eps=pi b=10 pairs=100% | 480 | 0.0031 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 480 | 4.9e-06 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 475 | 4.9e-06 | 0 / 258400 (BER < 1.2e-05); 68/68 vectors | 0 / 258400 (BER < 1.2e-05); 68/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 480 | 2e-05 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 475 | 2e-05 | 0 / 258400 (BER < 1.2e-05); 68/68 vectors | 0 / 258400 (BER < 1.2e-05); 68/68 vectors |
| arc eps=0.05 b=5 store=f32 naive | 240 | 0.0016 | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors |
| arc eps=0.05 b=5 store=f32 skip | 237 | 0.0016 | 0 / 129200 (BER < 2.3e-05); 68/68 vectors | 0 / 129200 (BER < 2.3e-05); 68/68 vectors |
| arc eps=0.2 b=7 store=f32 naive | 336 | 0.0016 | 0 / 182784 (BER < 1.6e-05); 68/68 vectors | 0 / 182784 (BER < 1.6e-05); 68/68 vectors |
| arc eps=0.2 b=7 store=f32 skip | 332 | 0.0016 | 0 / 180880 (BER < 1.7e-05); 68/68 vectors | 0 / 180880 (BER < 1.7e-05); 68/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| `repeat1`, `repeat2`, `concurrent`, `reload`, `threads1`, `threads2`, `threads4`, `cached` (0 / 0) | 480 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 261120 bits) |
| `batch1`, `batch16` (2.3e-08 / 2.62e-08) | 480 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 261120 bits) |

**Receiver's cover = the sender's cover displaced by tau** (gaussian perturbation of `steganography/channels.py`, the same relative distance for every vector, not rounded).

| arc point | payload B/vector | cell half-width (rad) | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---|---|---|---|---|---|---|
| arc eps=pi b=10 pairs=3.4% | 16 | 0.0031 | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 0 / 8840 (BER < 3.4e-04); 68/68 vectors | 1 / 8840 (BER 1.1e-04); 67/68 vectors | 100 / 8840 (BER 1.1e-02); 36/68 vectors | 1423 / 8840 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=13% | 63 | 0.0031 | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 0 / 34680 (BER < 8.6e-05); 68/68 vectors | 4 / 34680 (BER 1.2e-04); 66/68 vectors | 319 / 34680 (BER 9.2e-03); 7/68 vectors | 5628 / 34680 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=27% | 127 | 0.0031 | 0 / 69360 (BER < 4.3e-05); 68/68 vectors | 0 / 69360 (BER < 4.3e-05); 68/68 vectors | 0 / 69360 (BER < 4.3e-05); 68/68 vectors | 0 / 69360 (BER < 4.3e-05); 68/68 vectors | 7 / 69360 (BER 1.0e-04); 63/68 vectors | 683 / 69360 (BER 9.8e-03); 0/68 vectors | 10942 / 69360 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=100% | 480 | 0.0031 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 14 / 261120 (BER 5.4e-05); 58/68 vectors | 2825 / 261120 (BER 1.1e-02); 0/68 vectors | 40952 / 261120 (BER 1.6e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 480 | 4.9e-06 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 7 / 261120 (BER 2.7e-05); 62/68 vectors | 610 / 261120 (BER 2.3e-03); 0/68 vectors | 19870 / 261120 (BER 7.6e-02); 0/68 vectors | 63290 / 261120 (BER 2.4e-01); 0/68 vectors | 103351 / 261120 (BER 4.0e-01); 0/68 vectors | 127042 / 261120 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 475 | 4.9e-06 | 0 / 258400 (BER < 1.2e-05); 68/68 vectors | 5 / 258400 (BER 1.9e-05); 63/68 vectors | 632 / 258400 (BER 2.4e-03); 0/68 vectors | 19622 / 258400 (BER 7.6e-02); 0/68 vectors | 62583 / 258400 (BER 2.4e-01); 0/68 vectors | 101902 / 258400 (BER 3.9e-01); 0/68 vectors | 125658 / 258400 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 480 | 2e-05 | 0 / 261120 (BER < 1.1e-05); 68/68 vectors | 1 / 261120 (BER 3.8e-06); 67/68 vectors | 34 / 261120 (BER 1.3e-04); 43/68 vectors | 3404 / 261120 (BER 1.3e-02); 0/68 vectors | 37152 / 261120 (BER 1.4e-01); 0/68 vectors | 79938 / 261120 (BER 3.1e-01); 0/68 vectors | 115621 / 261120 (BER 4.4e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 475 | 2e-05 | 0 / 258400 (BER < 1.2e-05); 68/68 vectors | 0 / 258400 (BER < 1.2e-05); 68/68 vectors | 43 / 258400 (BER 1.7e-04); 43/68 vectors | 3310 / 258400 (BER 1.3e-02); 0/68 vectors | 36750 / 258400 (BER 1.4e-01); 0/68 vectors | 78878 / 258400 (BER 3.1e-01); 0/68 vectors | 114588 / 258400 (BER 4.4e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f32 naive | 240 | 0.0016 | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 0 / 130560 (BER < 2.3e-05); 68/68 vectors | 56 / 130560 (BER 4.3e-04); 34/68 vectors | 4813 / 130560 (BER 3.7e-02); 0/68 vectors | 38107 / 130560 (BER 2.9e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f32 skip | 237 | 0.0016 | 0 / 129200 (BER < 2.3e-05); 68/68 vectors | 0 / 129200 (BER < 2.3e-05); 68/68 vectors | 0 / 129200 (BER < 2.3e-05); 68/68 vectors | 1 / 129200 (BER 7.7e-06); 67/68 vectors | 49 / 129200 (BER 3.8e-04); 39/68 vectors | 4757 / 129200 (BER 3.7e-02); 0/68 vectors | 37573 / 129200 (BER 2.9e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f32 naive | 336 | 0.0016 | 0 / 182784 (BER < 1.6e-05); 68/68 vectors | 0 / 182784 (BER < 1.6e-05); 68/68 vectors | 0 / 182784 (BER < 1.6e-05); 68/68 vectors | 0 / 182784 (BER < 1.6e-05); 68/68 vectors | 58 / 182784 (BER 3.2e-04); 34/68 vectors | 4973 / 182784 (BER 2.7e-02); 0/68 vectors | 40419 / 182784 (BER 2.2e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f32 skip | 332 | 0.0016 | 0 / 180880 (BER < 1.7e-05); 68/68 vectors | 0 / 180880 (BER < 1.7e-05); 68/68 vectors | 0 / 180880 (BER < 1.7e-05); 68/68 vectors | 1 / 180880 (BER 5.5e-06); 67/68 vectors | 51 / 180880 (BER 2.8e-04); 38/68 vectors | 4954 / 180880 (BER 2.7e-02); 0/68 vectors | 40020 / 180880 (BER 2.2e-01); 0/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| tau = 0 | 480 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 261120 bits) |
| tau = 1e-07 | 480 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 261120 bits) |
| tau = 1e-06 | 480 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 261120 bits) |
| tau = 1e-05 | 480 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 261120 bits) |
| tau = 0.0001 | none of the frozen arc points |
| tau = 0.001 | none of the frozen arc points |
| tau = 0.01 | none of the frozen arc points |


## Model `text-embedding-3-large`

- 68 texts, dimension 3072, native precision of the stored vectors f16; the channels are applied to the vectors on disk.
- Vectors on disk: `results/empirical/20260505_144136/embeddings_baseline.npy`, written 2026-12-15T17:51:19Z (given with --grid-embeddings).
- **Not measured here** (vectors given with --grid-embeddings; the model is not served here): no tolerance is known for this model, so parts (b) and (c) are given on the grid only.

### (b) What the comparison flags

Frozen operating points (`analysis/eval_config.py`), distinct random payload per vector, 68 vectors, stored at the type named in the row. Bit errors are those of the sender's own round trip through that storage type. The `protect` encoders need more covers than dimensions and are not run.

| channel point | blind | payload B/vector | displacement mean | max | bit errors / bits |
|---|:---:|---:|---:|---:|---|
| arc eps=pi b=10 pairs=3.4% | no | 65 | 0.26 | 0.34 | 0 / 35360 (BER < 8.5e-05) |
| arc eps=pi b=10 pairs=13% | no | 256 | 0.52 | 0.58 | 0 / 139400 (BER < 2.1e-05) |
| arc eps=pi b=10 pairs=27% | no | 512 | 0.74 | 0.81 | 0 / 278800 (BER < 1.1e-05) |
| arc eps=pi b=10 pairs=100% | no | 1920 | 1.4 | 1.4 | 0 / 1044480 (BER < 2.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | no | 1920 | 0.0029 | 0.003 | 0 / 1044480 (BER < 2.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | no | 1915 | 0.0029 | 0.003 | 0 / 1041760 (BER < 2.9e-06) |
| arc eps=0.02 b=10 store=f32 naive | no | 1920 | 0.012 | 0.012 | 0 / 1044480 (BER < 2.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | no | 1915 | 0.012 | 0.012 | 0 / 1041760 (BER < 2.9e-06) |
| arc eps=0.05 b=5 store=f16 naive | no | 960 | 0.029 | 0.03 | 0 / 522240 (BER < 5.7e-06) |
| arc eps=0.05 b=5 store=f16 skip | no | 957 | 0.029 | 0.03 | 0 / 520880 (BER < 5.8e-06) |
| arc eps=0.2 b=7 store=f16 naive | no | 1344 | 0.12 | 0.12 | 0 / 731136 (BER < 4.1e-06) |
| arc eps=0.2 b=7 store=f16 skip | no | 1340 | 0.12 | 0.12 | 0 / 729232 (BER < 4.1e-06) |
| qim delta=0.005 M=2 store=f16 naive | yes | 384 | 0.005 | 0.0051 | 0 / 208896 (BER < 1.4e-05) |
| qim delta=0.005 M=2 store=f16 skip | yes | 383 | 0.005 | 0.0051 | 0 / 208352 (BER < 1.4e-05) |
| qim delta=0.01 M=4 store=f16 naive | yes | 768 | 0.01 | 0.01 | 0 / 417792 (BER < 7.2e-06) |
| qim delta=0.01 M=4 store=f16 skip | yes | 766 | 0.01 | 0.01 | 0 / 416704 (BER < 7.2e-06) |
| qim delta=0.02 M=4 store=f16 naive | yes | 768 | 0.02 | 0.021 | 0 / 417792 (BER < 7.2e-06) |
| qim delta=0.02 M=4 store=f16 skip | yes | 766 | 0.02 | 0.021 | 0 / 416704 (BER < 7.2e-06) |
| qim delta=0.05 M=16 store=f16 naive | yes | 1536 | 0.051 | 0.052 | 0 / 835584 (BER < 3.6e-06) |
| qim delta=0.05 M=16 store=f16 skip | yes | 1532 | 0.051 | 0.052 | 0 / 833408 (BER < 3.6e-06) |
| low-bit k=1 at f16 | yes | 384 | 0.00051 | 0.00053 | 0 / 208896 (BER < 1.4e-05) |
| low-bit k=2 at f16 | yes | 768 | 0.0011 | 0.0012 | 0 / 417792 (BER < 7.2e-06) |
| low-bit k=3 at f16 | yes | 1152 | 0.0023 | 0.0026 | 0 / 626688 (BER < 4.8e-06) |
| low-bit k=4 at f16 | yes | 1536 | 0.0047 | 0.005 | 0 / 835584 (BER < 3.6e-06) |
| low-bit k=5 at f16 | yes | 1920 | 0.0093 | 0.01 | 0 / 1044480 (BER < 2.9e-06) |
| low-bit k=6 at f16 | yes | 2304 | 0.019 | 0.02 | 0 / 1253376 (BER < 2.4e-06) |
| low-bit k=8 at f32 (off the model's grid) | yes | 3072 | 1.3e-05 | 1.3e-05 | 0 / 1671168 (BER < 1.8e-06) |

**Modified vectors flagged on the tolerance grid** (of 68), with the recomputed vector taken as exactly the cover:

| channel point | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc eps=pi b=10 pairs=3.4% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=13% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=27% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=pi b=10 pairs=100% | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.005 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.005 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| arc eps=0.02 b=10 store=f32 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.02 b=10 store=f32 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f16 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.05 b=5 store=f16 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f16 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| arc eps=0.2 b=7 store=f16 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.005 M=2 store=f16 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.005 M=2 store=f16 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| qim delta=0.01 M=4 store=f16 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 56/68 |
| qim delta=0.01 M=4 store=f16 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 55/68 |
| qim delta=0.02 M=4 store=f16 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.02 M=4 store=f16 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f16 naive | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| qim delta=0.05 M=16 store=f16 skip | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| low-bit k=1 at f16 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 |
| low-bit k=2 at f16 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| low-bit k=3 at f16 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| low-bit k=4 at f16 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 |
| low-bit k=5 at f16 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 1/68 |
| low-bit k=6 at f16 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 | 68/68 |
| low-bit k=8 at f32 (off the model's grid) | 68/68 | 68/68 | 68/68 | 68/68 | 0/68 | 0/68 | 0/68 |

**Largest payload not flagged**: per channel family, the frozen point with the largest payload of which the comparison flags 0 of 68 vectors. Only the frozen points are considered; no channel was adjusted to a tolerance. "none" gives the smallest maximal displacement among the family's points.

| tolerance | arc_givens | qim | low_bit |
|---|---|---|---|
| tau = 0 (grid, exact recomputation) | none of 12 (smallest max displacement 0.003) | none of 8 (smallest max displacement 0.0051) | none of 7 (smallest max displacement 1.3e-05) |
| tau = 1e-07 (grid, exact recomputation) | none of 12 (smallest max displacement 0.003) | none of 8 (smallest max displacement 0.0051) | none of 7 (smallest max displacement 1.3e-05) |
| tau = 1e-06 (grid, exact recomputation) | none of 12 (smallest max displacement 0.003) | none of 8 (smallest max displacement 0.0051) | none of 7 (smallest max displacement 1.3e-05) |
| tau = 1e-05 (grid, exact recomputation) | none of 12 (smallest max displacement 0.003) | none of 8 (smallest max displacement 0.0051) | none of 7 (smallest max displacement 1.3e-05) |
| tau = 0.0001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.003) | none of 8 (smallest max displacement 0.0051) | 3072 B/vector: low-bit k=8 at f32 (off the model's grid) (max displacement 1.3e-05, 0/68 flagged) |
| tau = 0.001 (grid, exact recomputation) | none of 12 (smallest max displacement 0.003) | none of 8 (smallest max displacement 0.0051) | 3072 B/vector: low-bit k=8 at f32 (off the model's grid) (max displacement 1.3e-05, 0/68 flagged) |
| tau = 0.01 (grid, exact recomputation) | 1920 B/vector: arc eps=0.005 b=10 store=f32 naive (max displacement 0.003, 0/68 flagged) | 384 B/vector: qim delta=0.005 M=2 store=f16 naive (max displacement 0.0051, 0/68 flagged) | 3072 B/vector: low-bit k=8 at f32 (off the model's grid) (max displacement 1.3e-05, 0/68 flagged) |

### (c) The non-blind channel when the receiver recomputes the cover

The rotation channel's receiver needs the cover and gets it by embedding the text again. Cells: bit errors / bits (bit error rate; with no error its 95% upper bound, bits taken as independent), then the vectors decoded without any error. The cell half-width `eps / 2^b` is the angle by which a pair may be off before a symbol is misread.

**Receiver's cover = the sender's cover displaced by tau** (gaussian perturbation of `steganography/channels.py`, the same relative distance for every vector, not rounded).

| arc point | payload B/vector | cell half-width (rad) | tau = 0 | tau = 1e-07 | tau = 1e-06 | tau = 1e-05 | tau = 0.0001 | tau = 0.001 | tau = 0.01 |
|---|---:|---:|---|---|---|---|---|---|---|
| arc eps=pi b=10 pairs=3.4% | 65 | 0.0031 | 0 / 35360 (BER < 8.5e-05); 68/68 vectors | 0 / 35360 (BER < 8.5e-05); 68/68 vectors | 0 / 35360 (BER < 8.5e-05); 68/68 vectors | 0 / 35360 (BER < 8.5e-05); 68/68 vectors | 7 / 35360 (BER 2.0e-04); 66/68 vectors | 451 / 35360 (BER 1.3e-02); 4/68 vectors | 5575 / 35360 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=13% | 256 | 0.0031 | 0 / 139400 (BER < 2.1e-05); 68/68 vectors | 0 / 139400 (BER < 2.1e-05); 68/68 vectors | 0 / 139400 (BER < 2.1e-05); 68/68 vectors | 0 / 139400 (BER < 2.1e-05); 68/68 vectors | 23 / 139400 (BER 1.6e-04); 58/68 vectors | 1701 / 139400 (BER 1.2e-02); 0/68 vectors | 22515 / 139400 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=27% | 512 | 0.0031 | 0 / 278800 (BER < 1.1e-05); 68/68 vectors | 0 / 278800 (BER < 1.1e-05); 68/68 vectors | 0 / 278800 (BER < 1.1e-05); 68/68 vectors | 0 / 278800 (BER < 1.1e-05); 68/68 vectors | 25 / 278800 (BER 9.0e-05); 54/68 vectors | 3400 / 278800 (BER 1.2e-02); 0/68 vectors | 44433 / 278800 (BER 1.6e-01); 0/68 vectors |
| arc eps=pi b=10 pairs=100% | 1920 | 0.0031 | 0 / 1044480 (BER < 2.9e-06); 68/68 vectors | 0 / 1044480 (BER < 2.9e-06); 68/68 vectors | 0 / 1044480 (BER < 2.9e-06); 68/68 vectors | 0 / 1044480 (BER < 2.9e-06); 68/68 vectors | 125 / 1044480 (BER 1.2e-04); 25/68 vectors | 12515 / 1044480 (BER 1.2e-02); 0/68 vectors | 167686 / 1044480 (BER 1.6e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 naive | 1920 | 4.9e-06 | 0 / 1044480 (BER < 2.9e-06); 68/68 vectors | 28 / 1044480 (BER 2.7e-05); 47/68 vectors | 3010 / 1044480 (BER 2.9e-03); 0/68 vectors | 83448 / 1044480 (BER 8.0e-02); 0/68 vectors | 255285 / 1044480 (BER 2.4e-01); 0/68 vectors | 415946 / 1044480 (BER 4.0e-01); 0/68 vectors | 508127 / 1044480 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.005 b=10 store=f32 skip | 1915 | 4.9e-06 | 0 / 1041760 (BER < 2.9e-06); 68/68 vectors | 26 / 1041760 (BER 2.5e-05); 47/68 vectors | 2941 / 1041760 (BER 2.8e-03); 0/68 vectors | 82879 / 1041760 (BER 8.0e-02); 0/68 vectors | 254326 / 1041760 (BER 2.4e-01); 0/68 vectors | 414430 / 1041760 (BER 4.0e-01); 0/68 vectors | 507198 / 1041760 (BER 4.9e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 naive | 1920 | 2e-05 | 0 / 1044480 (BER < 2.9e-06); 68/68 vectors | 0 / 1044480 (BER < 2.9e-06); 68/68 vectors | 195 / 1044480 (BER 1.9e-04); 3/68 vectors | 15485 / 1044480 (BER 1.5e-02); 0/68 vectors | 150794 / 1044480 (BER 1.4e-01); 0/68 vectors | 321878 / 1044480 (BER 3.1e-01); 0/68 vectors | 466360 / 1044480 (BER 4.5e-01); 0/68 vectors |
| arc eps=0.02 b=10 store=f32 skip | 1915 | 2e-05 | 0 / 1041760 (BER < 2.9e-06); 68/68 vectors | 2 / 1041760 (BER 1.9e-06); 66/68 vectors | 187 / 1041760 (BER 1.8e-04); 8/68 vectors | 15251 / 1041760 (BER 1.5e-02); 0/68 vectors | 150736 / 1041760 (BER 1.4e-01); 0/68 vectors | 321175 / 1041760 (BER 3.1e-01); 0/68 vectors | 465396 / 1041760 (BER 4.5e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f16 naive | 960 | 0.0016 | 0 / 522240 (BER < 5.7e-06); 68/68 vectors | 0 / 522240 (BER < 5.7e-06); 68/68 vectors | 0 / 522240 (BER < 5.7e-06); 68/68 vectors | 1 / 522240 (BER 1.9e-06); 67/68 vectors | 288 / 522240 (BER 5.5e-04); 1/68 vectors | 20950 / 522240 (BER 4.0e-02); 0/68 vectors | 155041 / 522240 (BER 3.0e-01); 0/68 vectors |
| arc eps=0.05 b=5 store=f16 skip | 957 | 0.0016 | 0 / 520880 (BER < 5.8e-06); 68/68 vectors | 0 / 520880 (BER < 5.8e-06); 68/68 vectors | 0 / 520880 (BER < 5.8e-06); 68/68 vectors | 3 / 520880 (BER 5.8e-06); 65/68 vectors | 299 / 520880 (BER 5.7e-04); 0/68 vectors | 20771 / 520880 (BER 4.0e-02); 0/68 vectors | 154025 / 520880 (BER 3.0e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f16 naive | 1344 | 0.0016 | 0 / 731136 (BER < 4.1e-06); 68/68 vectors | 0 / 731136 (BER < 4.1e-06); 68/68 vectors | 0 / 731136 (BER < 4.1e-06); 68/68 vectors | 2 / 731136 (BER 2.7e-06); 66/68 vectors | 310 / 731136 (BER 4.2e-04); 1/68 vectors | 21716 / 731136 (BER 3.0e-02); 0/68 vectors | 165390 / 731136 (BER 2.3e-01); 0/68 vectors |
| arc eps=0.2 b=7 store=f16 skip | 1340 | 0.0016 | 0 / 729232 (BER < 4.1e-06); 68/68 vectors | 0 / 729232 (BER < 4.1e-06); 68/68 vectors | 0 / 729232 (BER < 4.1e-06); 68/68 vectors | 2 / 729232 (BER 2.7e-06); 66/68 vectors | 315 / 729232 (BER 4.3e-04); 0/68 vectors | 21466 / 729232 (BER 2.9e-02); 0/68 vectors | 164577 / 729232 (BER 2.3e-01); 0/68 vectors |

| receiver's cover | largest payload among the frozen arc points decoded without a bit error (of equal payloads, the one with the smaller displacement) |
|---|---|
| tau = 0 | 1920 B/vector: arc eps=0.005 b=10 store=f32 naive (mean displacement 0.0029; 0 errors in 1044480 bits) |
| tau = 1e-07 | 1920 B/vector: arc eps=0.02 b=10 store=f32 naive (mean displacement 0.012; 0 errors in 1044480 bits) |
| tau = 1e-06 | 1920 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 1044480 bits) |
| tau = 1e-05 | 1920 B/vector: arc eps=pi b=10 pairs=100% (mean displacement 1.4; 0 errors in 1044480 bits) |
| tau = 0.0001 | none of the frozen arc points |
| tau = 0.001 | none of the frozen arc points |
| tau = 0.01 | none of the frozen arc points |


## (d) Hosted API

Not requested (`--openai`). No statement is made here about the reproducibility of a hosted model.

Run time: 7079 s wall clock, of which 7067 s in model calls.
