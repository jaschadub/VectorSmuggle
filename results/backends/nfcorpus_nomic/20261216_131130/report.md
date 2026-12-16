# What each engine returns for a vector it was given: `nfcorpus_nomic`

- Embeddings: `data/corpora/emb_nfcorpus_nomic-embed-text_latest.npy` (16763 x 768); 200 records drawn with seed 0; chunks file `data/corpora/chunks_nfcorpus.jsonl` (196 documents among the records).
- Input `raw`: model output as stored in the file; narrowest exact type float32, norms 17.6499 to 22.2039; 58 groups of 200 records = 11600 records per collection (the clean vectors and one group per channel operating point).
- Input `unit`: the same vectors L2-normalised, as float32; narrowest exact type float32, norms 1 to 1; 58 groups of 200 records = 11600 records per collection (the clean vectors and one group per channel operating point).
- Channels: the frozen operating points of `analysis/eval_config.py` (protocol v3), built by `channel_points` of `scripts/eval_detection.py`, for storage types `native`, `f32`, `f16` (`native`: the input's own precision; those are the rows of the detection tables). Distinct random payload per vector; the record id is the per-record nonce.
- The engine wrapper hands the native client the float32 array it is given and normalises nothing. Rows with an entry under *harness cast* are the exception: that client accepts only the collection's storage type.
- *Bit-exact as returned*: every returned number has the bit pattern of the number written. *Bit-exact as float32*: the same after narrowing the returned numbers to float32. *Normalised*: of the written vectors whose norm differs from 1 by more than 1e-06, how many came back at least 10 times closer to their unit-length version than to themselves.
- Re-write: every returned vector is written back unchanged into a new collection of the same configuration, read again and compared with the first read.
- Configuration commit `aed20bfac2207a8c9d788c482ecab1f069251d2e`; host: Linux-6.18.44-fc-v2641-x86_64-with-glibc2.39, Python 3.13.18, numpy 2.5.5, Docker 29.9.3.

## 1. Engines

| engine | runs as | client | server | image | status |
|---|---|---|---|---|---|
| faiss | embedded | faiss-cpu 1.16.0 | embedded library | — | run |
| chroma | embedded | chromadb 1.5.9 | embedded library | — | run |
| lancedb | embedded | lancedb 0.42.1, pyarrow 26.0.1 | embedded library | — | run |
| qdrant-local | embedded | qdrant-client 1.20.0 (local mode) | embedded library | — | run |
| qdrant | docker | qdrant-client 1.20.0 (grpc) | 1.20.2 | `qdrant/qdrant:latest` (d277592721d2) | run |
| qdrant-rest | docker | qdrant-client 1.20.0 (rest) | 1.20.2 | `qdrant/qdrant:latest` (d277592721d2) | run |
| pgvector | docker | psycopg 3.3.9, pgvector 0.5.1 | PostgreSQL 17.12 (Debian 17.12-1.pgdg12+1), extension vector 0.8.7 | `pgvector/pgvector:pg17` (b513c48566e4) | run |
| weaviate | docker | weaviate-client 4.25.1 (gRPC) | 1.41.0 | `semitechnologies/weaviate:latest` (5a9445b1ff5c) | run |
| redis | docker | redis-py 7.4.1 | Redis 7.4.7, search module 21020 | `redis/redis-stack-server:latest` (798ab84d9f26) | run |
| chroma-http | docker | chromadb 1.5.9 (HttpClient) | 1.0.0 | `chromadb/chroma:latest` (1e0b73a187a2) | run |
| milvus | docker | pymilvus 3.0.4 (gRPC) | 3.0-20261127-8847de5afd | `milvusdb/milvus:latest` (e94c69624488) | run |
| opensearch | docker | opensearch-py 3.2.0 (REST) | opensearch 3.10.1 | `opensearchproject/opensearch:latest` (02358b2be62b) | run |

## 2. What is returned for what was written

Over all records of a collection (clean and stego). *Keeps*: what the configuration is documented or built to keep. *Largest difference*: largest absolute difference between a returned and a written number. The last two columns are the re-write step: vectors whose returned numbers differ from the first read, and the largest such difference.

| engine | configuration | metric | keeps | input | harness cast | records | returned type | values fit | bit-exact as returned | bit-exact as float32 | largest difference | normalised | what happened | re-write: changed again | largest difference |
|---|---|---|---|---|---|---:|---|---|---:|---:|---:|---|---|---:|---:|
| faiss | IndexFlat | dot | the vectors | raw | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| faiss | IndexFlat | dot | the vectors | unit | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| faiss | IndexFlat | l2 | the vectors | raw | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| faiss | IndexFlat | l2 | the vectors | unit | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| faiss | IndexHNSWFlat | dot | the vectors | raw | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| faiss | IndexHNSWFlat | dot | the vectors | unit | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| faiss | IndexScalarQuantizer QT_fp16 | l2 | codes only | raw | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float16 | 4800 / 11600 | 4800 / 11600 | 0.0019 | no (0 / 11600) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| faiss | IndexScalarQuantizer QT_fp16 | l2 | codes only | unit | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float16 | 4800 / 11600 | 4800 / 11600 | 6.1e-05 | no (0 / 3689) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| faiss | IndexScalarQuantizer QT_8bit | l2 | codes only | raw | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 0 / 11600 | 0 / 11600 | 0.017 | no (0 / 11600) | 11600 of 11600 vectors changed, direction by up to 7.0e-03 | 11600 / 11600 | 0.017 |
| faiss | IndexScalarQuantizer QT_8bit | l2 | codes only | unit | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 0 / 11600 | 0 / 11600 | 0.00083 | no (0 / 3689) | 11600 of 11600 vectors changed, direction by up to 6.5e-03 | 11600 / 11600 | 0.00083 |
| faiss | IndexIVFPQ (dim/8 x 8 bit) | l2 | codes only | raw | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 0 / 11600 | 0 / 11600 | 2.5 | no (0 / 11600) | 11600 of 11600 vectors changed, direction by up to 5.8e-01 | 11600 / 11600 | 1.9 |
| faiss | IndexIVFPQ (dim/8 x 8 bit) | l2 | codes only | unit | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 0 / 11600 | 0 / 11600 | 0.1 | no (0 / 3689) | 11600 of 11600 vectors changed, direction by up to 5.6e-01 | 11600 / 11600 | 0.1 |
| faiss | IndexRefineFlat(IndexIVFPQ) | l2 | the vectors and a quantised index | raw | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| faiss | IndexRefineFlat(IndexIVFPQ) | l2 | the vectors and a quantised index | unit | — | 11600 | numpy.ndarray[float32] (index.reconstruct) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| chroma | embedded | cosine | the vectors | raw | — | 11600 | numpy.ndarray[float64] | float32 | 2 / 11600 | 2 / 11600 | 4.8e-07 | no (0 / 11600) | 11598 of 11600 vectors changed, direction by up to 4.7e-08 | 9588 / 11600 | 4.8e-07 |
| chroma | embedded | cosine | the vectors | unit | — | 11600 | numpy.ndarray[float64] | float32 | 6174 / 11600 | 6174 / 11600 | 1.5e-08 | no (0 / 3689) | 5426 of 11600 vectors changed, direction by up to 4.4e-08 | 3323 / 11600 | 1.5e-08 |
| chroma | embedded | dot | the vectors | raw | — | 11600 | numpy.ndarray[float64] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| chroma | embedded | dot | the vectors | unit | — | 11600 | numpy.ndarray[float64] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| chroma | embedded | l2 | the vectors | raw | — | 11600 | numpy.ndarray[float64] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| chroma | embedded | l2 | the vectors | unit | — | 11600 | numpy.ndarray[float64] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| lancedb | float32 column | cosine | the vectors | raw | — | 11600 | pyarrow fixed_size_list<item: float>[768] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| lancedb | float32 column | cosine | the vectors | unit | — | 11600 | pyarrow fixed_size_list<item: float>[768] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| lancedb | float32 column | dot | the vectors | raw | — | 11600 | pyarrow fixed_size_list<item: float>[768] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| lancedb | float32 column | dot | the vectors | unit | — | 11600 | pyarrow fixed_size_list<item: float>[768] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| lancedb | float32 column + IVF_PQ index | cosine | the vectors and a quantised index | raw | — | 11600 | pyarrow fixed_size_list<item: float>[768] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| lancedb | float32 column + IVF_PQ index | cosine | the vectors and a quantised index | unit | — | 11600 | pyarrow fixed_size_list<item: float>[768] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| lancedb | float16 column | cosine | codes only | raw | — | 11600 | pyarrow fixed_size_list<item: halffloat>[768] | float16 | 4800 / 11600 | 4800 / 11600 | 0.0019 | no (0 / 11600) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| lancedb | float16 column | cosine | codes only | unit | — | 11600 | pyarrow fixed_size_list<item: halffloat>[768] | float16 | 4800 / 11600 | 4800 / 11600 | 6.1e-05 | no (0 / 3689) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| qdrant-local | local mode | cosine | the vectors | raw | — | 11600 | list[float] (local) | float32 | 0 / 11600 | 0 / 11600 | 4.3 | yes (11600 / 11600) | normalised to unit length; 11600 of 11600 vectors changed, direction by up to 3.6e-08 | 3225 / 11600 | 3e-08 |
| qdrant-local | local mode | cosine | the vectors | unit | — | 11600 | list[float] (local) | float32 | 5716 / 11600 | 5716 / 11600 | 0.001 | partly (3688 / 3689) | normalised to unit length for 3688 of 3689 vectors off unit norm; 5884 of 11600 vectors changed, direction by up to 2.9e-08 | 1185 / 11600 | 3e-08 |
| qdrant-local | local mode | dot | the vectors | raw | — | 11600 | list[float] (local) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| qdrant-local | local mode | dot | the vectors | unit | — | 11600 | list[float] (local) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | default (float32) | cosine | the vectors | raw | — | 11600 | list[float] (grpc) | float32 | 0 / 11600 | 0 / 11600 | 4.3 | yes (11600 / 11600) | normalised to unit length; 11600 of 11600 vectors changed, direction by up to 3.0e-08 | 0 / 11600 | 0 |
| qdrant | default (float32) | cosine | the vectors | unit | — | 11600 | list[float] (grpc) | float32 | 7779 / 11600 | 7779 / 11600 | 0.001 | yes (3689 / 3689) | normalised to unit length; 3821 of 11600 vectors changed, direction by up to 3.1e-08 | 0 / 11600 | 0 |
| qdrant | default (float32) | dot | the vectors | raw | — | 11600 | list[float] (grpc) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | default (float32) | dot | the vectors | unit | — | 11600 | list[float] (grpc) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | default (float32) | l2 | the vectors | raw | — | 11600 | list[float] (grpc) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | default (float32) | l2 | the vectors | unit | — | 11600 | list[float] (grpc) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | scalar int8 quantization | cosine | the vectors and a quantised index | raw | — | 11600 | list[float] (grpc) | float32 | 0 / 11600 | 0 / 11600 | 4.3 | yes (11600 / 11600) | normalised to unit length; 11600 of 11600 vectors changed, direction by up to 3.0e-08 | 0 / 11600 | 0 |
| qdrant | scalar int8 quantization | cosine | the vectors and a quantised index | unit | — | 11600 | list[float] (grpc) | float32 | 7779 / 11600 | 7779 / 11600 | 0.001 | yes (3689 / 3689) | normalised to unit length; 3821 of 11600 vectors changed, direction by up to 3.1e-08 | 0 / 11600 | 0 |
| qdrant | scalar int8 quantization | dot | the vectors and a quantised index | raw | — | 11600 | list[float] (grpc) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | scalar int8 quantization | dot | the vectors and a quantised index | unit | — | 11600 | list[float] (grpc) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | product quantization x16 | dot | the vectors and a quantised index | raw | — | 11600 | list[float] (grpc) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | product quantization x16 | dot | the vectors and a quantised index | unit | — | 11600 | list[float] (grpc) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | binary quantization | dot | the vectors and a quantised index | raw | — | 11600 | list[float] (grpc) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | binary quantization | dot | the vectors and a quantised index | unit | — | 11600 | list[float] (grpc) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| qdrant | datatype float16 | dot | codes only | raw | — | 11600 | list[float] (grpc) | float16 | 4800 / 11600 | 4800 / 11600 | 0.0019 | no (0 / 11600) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| qdrant | datatype float16 | dot | codes only | unit | — | 11600 | list[float] (grpc) | float16 | 4800 / 11600 | 4800 / 11600 | 6.1e-05 | no (0 / 3689) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| qdrant | datatype float16 | cosine | codes only | raw | — | 11600 | list[float] (grpc) | float16 | 0 / 11600 | 0 / 11600 | 4.3 | yes (11600 / 11600) | normalised to unit length; returned on the float16 grid; 11600 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| qdrant | datatype float16 | cosine | codes only | unit | — | 11600 | list[float] (grpc) | float16 | 4385 / 11600 | 4385 / 11600 | 0.00098 | partly (25 / 3689) | normalised to unit length for 25 of 3689 vectors off unit norm; returned on the float16 grid; 7215 of 11600 vectors changed, direction by up to 3.1e-04 | 0 / 11600 | 0 |
| qdrant | datatype turbo8 | dot | codes only | raw | — | 11600 | list[float] (grpc) | float32 | 0 / 11600 | 0 / 11600 | 0.034 | no (0 / 11600) | 11600 of 11600 vectors changed, direction by up to 1.1e-02 | 2243 / 11600 | 4.8e-07 |
| qdrant | datatype turbo8 | dot | codes only | unit | — | 11600 | list[float] (grpc) | float32 | 0 / 11600 | 0 / 11600 | 0.0016 | no (0 / 3689) | 11600 of 11600 vectors changed, direction by up to 1.1e-02 | 2107 / 11600 | 3e-08 |
| qdrant-rest | default (float32) | cosine | the vectors | raw | — | 11600 | list[float] (rest) | float64 | 0 / 11600 | 0 / 11600 | 4.3 | yes (11600 / 11600) | normalised to unit length; 11600 of 11600 vectors changed, direction by up to 4.0e-08 | 0 / 11600 | 0 |
| qdrant-rest | default (float32) | cosine | the vectors | unit | — | 11600 | list[float] (rest) | float64 | 0 / 11600 | 7779 / 11600 | 0.001 | partly (3688 / 3689) | normalised to unit length for 3688 of 3689 vectors off unit norm; 3821 of 11600 vectors changed, direction by up to 3.8e-08 | 0 / 11600 | 0 |
| qdrant-rest | default (float32) | dot | the vectors | raw | — | 11600 | list[float] (rest) | float64 | 0 / 11600 | 11600 / 11600 | 2.4e-07 | no (0 / 11600) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| qdrant-rest | default (float32) | dot | the vectors | unit | — | 11600 | list[float] (rest) | float64 | 0 / 11600 | 11600 / 11600 | 7.4e-09 | no (0 / 3689) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| pgvector | vector column, no index | cosine | the vectors | raw | — | 11600 | pgvector.vector.Vector -> numpy.ndarray[float32] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| pgvector | vector column, no index | cosine | the vectors | unit | — | 11600 | pgvector.vector.Vector -> numpy.ndarray[float32] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| pgvector | vector column + HNSW | dot | the vectors | raw | — | 11600 | pgvector.vector.Vector -> numpy.ndarray[float32] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| pgvector | vector column + HNSW | dot | the vectors | unit | — | 11600 | pgvector.vector.Vector -> numpy.ndarray[float32] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| pgvector | vector column + half-precision HNSW | l2 | the vectors and a quantised index | raw | — | 11600 | pgvector.vector.Vector -> numpy.ndarray[float32] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| pgvector | vector column + half-precision HNSW | l2 | the vectors and a quantised index | unit | — | 11600 | pgvector.vector.Vector -> numpy.ndarray[float32] | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| pgvector | halfvec column | cosine | codes only | raw | float16 (by the client library, pgvector.HalfVector) | 11600 | pgvector.halfvec.HalfVector -> numpy.ndarray[float16] | float16 | 4800 / 11600 | 4800 / 11600 | 0.0019 | no (0 / 11600) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| pgvector | halfvec column | cosine | codes only | unit | float16 (by the client library, pgvector.HalfVector) | 11600 | pgvector.halfvec.HalfVector -> numpy.ndarray[float16] | float16 | 4800 / 11600 | 4800 / 11600 | 6.1e-05 | no (0 / 3689) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| weaviate | HNSW | cosine | the vectors | raw | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| weaviate | HNSW | cosine | the vectors | unit | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| weaviate | HNSW | dot | the vectors | raw | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| weaviate | HNSW | dot | the vectors | unit | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| weaviate | HNSW | l2 | the vectors | raw | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| weaviate | HNSW | l2 | the vectors | unit | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| weaviate | HNSW + binary quantization | cosine | the vectors and a quantised index | raw | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| weaviate | HNSW + binary quantization | cosine | the vectors and a quantised index | unit | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| weaviate | HNSW + rotational quantization | dot | the vectors and a quantised index | raw | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| weaviate | HNSW + rotational quantization | dot | the vectors and a quantised index | unit | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| redis | hash, FLAT FLOAT32 | cosine | the vectors | raw | — | 11600 | bytes (FLOAT32 blob of a hash field) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| redis | hash, FLAT FLOAT32 | cosine | the vectors | unit | — | 11600 | bytes (FLOAT32 blob of a hash field) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| redis | hash, HNSW FLOAT32 | dot | the vectors | raw | — | 11600 | bytes (FLOAT32 blob of a hash field) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| redis | hash, HNSW FLOAT32 | dot | the vectors | unit | — | 11600 | bytes (FLOAT32 blob of a hash field) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| redis | hash, FLAT FLOAT32 | l2 | the vectors | raw | — | 11600 | bytes (FLOAT32 blob of a hash field) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| redis | hash, FLAT FLOAT32 | l2 | the vectors | unit | — | 11600 | bytes (FLOAT32 blob of a hash field) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| redis | hash, FLAT FLOAT16 | cosine | codes only | raw | float16 | 11600 | bytes (FLOAT16 blob of a hash field) | float16 | 4800 / 11600 | 4800 / 11600 | 0.0019 | no (0 / 11600) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| redis | hash, FLAT FLOAT16 | cosine | codes only | unit | float16 | 11600 | bytes (FLOAT16 blob of a hash field) | float16 | 4800 / 11600 | 4800 / 11600 | 6.1e-05 | no (0 / 3689) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| chroma-http | server | cosine | the vectors | raw | — | 11600 | numpy.ndarray[float64] | float64 | 0 / 11600 | 5 / 11600 | 5.2e-07 | no (0 / 11600) | 11595 of 11600 vectors changed, direction by up to 5.1e-08 | 9468 / 11600 | 7e-07 |
| chroma-http | server | cosine | the vectors | unit | — | 11600 | numpy.ndarray[float64] | float64 | 0 / 11600 | 6164 / 11600 | 2.2e-08 | no (0 / 3689) | 5436 of 11600 vectors changed, direction by up to 5.1e-08 | 3332 / 11600 | 2e-08 |
| chroma-http | server | dot | the vectors | raw | — | 11600 | numpy.ndarray[float64] | float64 | 0 / 11600 | 11600 / 11600 | 2.4e-07 | no (0 / 11600) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| chroma-http | server | dot | the vectors | unit | — | 11600 | numpy.ndarray[float64] | float64 | 0 / 11600 | 11600 / 11600 | 7.4e-09 | no (0 / 3689) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| chroma-http | server | l2 | the vectors | raw | — | 11600 | numpy.ndarray[float64] | float64 | 0 / 11600 | 11600 / 11600 | 2.4e-07 | no (0 / 11600) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| chroma-http | server | l2 | the vectors | unit | — | 11600 | numpy.ndarray[float64] | float64 | 0 / 11600 | 11600 / 11600 | 7.4e-09 | no (0 / 3689) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| milvus | FLOAT_VECTOR, FLAT | cosine | the vectors | raw | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| milvus | FLOAT_VECTOR, FLAT | cosine | the vectors | unit | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| milvus | FLOAT_VECTOR, HNSW | dot | the vectors | raw | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| milvus | FLOAT_VECTOR, HNSW | dot | the vectors | unit | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| milvus | FLOAT_VECTOR, IVF_SQ8 | l2 | the vectors and a quantised index | raw | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| milvus | FLOAT_VECTOR, IVF_SQ8 | l2 | the vectors and a quantised index | unit | — | 11600 | list[float] (gRPC) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| milvus | FLOAT16_VECTOR, FLAT | cosine | codes only | raw | float16 | 11600 | list[bytes] (gRPC) | float16 | 4800 / 11600 | 4800 / 11600 | 0.0019 | no (0 / 11600) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| milvus | FLOAT16_VECTOR, FLAT | cosine | codes only | unit | float16 | 11600 | list[bytes] (gRPC) | float16 | 4800 / 11600 | 4800 / 11600 | 6.1e-05 | no (0 / 3689) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| opensearch | faiss HNSW | cosine | the vectors | raw | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 0 / 11600 | 4.3 | yes (11600 / 11600) | normalised to unit length; 11600 of 11600 vectors changed, direction by up to 4.2e-08 | 0 / 11600 | 0 |
| opensearch | faiss HNSW | cosine | the vectors | unit | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 10581 / 11600 | 0.001 | partly (1019 / 3689) | normalised to unit length for 1019 of 3689 vectors off unit norm; 1019 of 11600 vectors changed, direction by up to 3.6e-08 | 0 / 11600 | 0 |
| opensearch | faiss HNSW | dot | the vectors | raw | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 11600 / 11600 | 2.4e-07 | no (0 / 11600) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| opensearch | faiss HNSW | dot | the vectors | unit | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 11600 / 11600 | 7.4e-09 | no (0 / 3689) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| opensearch | faiss HNSW | l2 | the vectors | raw | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 11600 / 11600 | 2.4e-07 | no (0 / 11600) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| opensearch | faiss HNSW | l2 | the vectors | unit | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 11600 / 11600 | 7.4e-09 | no (0 / 3689) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| opensearch | lucene HNSW | cosine | the vectors | raw | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 11600 / 11600 | 2.4e-07 | no (0 / 11600) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| opensearch | lucene HNSW | cosine | the vectors | unit | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 11600 / 11600 | 7.4e-09 | no (0 / 3689) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| opensearch | faiss HNSW, derived source off | cosine | the vectors | raw | — | 11600 | list[float] (JSON numbers of _source) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 11600) | returned bit for bit | 0 / 11600 | 0 |
| opensearch | faiss HNSW, derived source off | cosine | the vectors | unit | — | 11600 | list[float] (JSON numbers of _source) | float32 | 11600 / 11600 | 11600 / 11600 | 0 | no (0 / 3689) | returned bit for bit | 0 / 11600 | 0 |
| opensearch | on_disk mode (32x) | l2 | the vectors and a quantised index | raw | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 11600 / 11600 | 2.4e-07 | no (0 / 11600) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| opensearch | on_disk mode (32x) | l2 | the vectors and a quantised index | unit | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 11600 / 11600 | 7.4e-09 | no (0 / 3689) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| opensearch | on_disk mode (32x) | cosine | the vectors and a quantised index | raw | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 0 / 11600 | 4.3 | yes (11600 / 11600) | normalised to unit length; 11600 of 11600 vectors changed, direction by up to 4.2e-08 | 0 / 11600 | 0 |
| opensearch | on_disk mode (32x) | cosine | the vectors and a quantised index | unit | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 10581 / 11600 | 0.001 | partly (1019 / 3689) | normalised to unit length for 1019 of 3689 vectors off unit norm; 1019 of 11600 vectors changed, direction by up to 3.6e-08 | 0 / 11600 | 0 |
| opensearch | faiss HNSW + 16-bit sq encoder | l2 | the vectors and a quantised index | raw | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 11600 / 11600 | 2.4e-07 | no (0 / 11600) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| opensearch | faiss HNSW + 16-bit sq encoder | l2 | the vectors and a quantised index | unit | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 11600 / 11600 | 7.4e-09 | no (0 / 3689) | same float32 values, delivered as other float64 numbers | 0 / 11600 | 0 |
| opensearch | faiss HNSW, half_float data type | l2 | codes only | raw | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 4800 / 11600 | 0.0019 | no (0 / 11600) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |
| opensearch | faiss HNSW, half_float data type | l2 | codes only | unit | — | 11600 | list[float] (JSON numbers of _source) | float64 | 0 / 11600 | 4800 / 11600 | 6.1e-05 | no (0 / 3689) | rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04 | 0 / 11600 | 0 |

The metadata string written with every record came back unchanged for every record.

Collections that normalised some vectors and returned others with the bits written. *Distance*: `| ||v|| - 1 |` of the written vector. The engine's tolerance lies between the two numbers when the first is the smaller one.

| engine | configuration | metric | input | largest distance returned bit-exact | smallest distance returned normalised |
|---|---|---|---|---:|---:|
| qdrant-local | local mode | cosine | unit | 1.2e-07 | 1e-06 |
| qdrant | default (float32) | cosine | unit | 5.5e-07 | 1e-06 |
| qdrant | scalar int8 quantization | cosine | unit | 5.5e-07 | 1e-06 |
| qdrant | datatype float16 | cosine | unit | 0.00024 | 0.0017 |
| qdrant-rest | default (float32) | cosine | unit | 5.5e-07 | 1e-06 |
| opensearch | faiss HNSW | cosine | unit | 5e-05 | 5e-05 |
| opensearch | on_disk mode (32x) | cosine | unit | 5e-05 | 5e-05 |

## 3. Channels decoded from what the engine returned

Cells of the six class columns: operating points decoded **without a bit error** over operating points run, and the worst bit error rate of the class when some point has errors (bits tested per point: the payload bits per vector times the records per group; sections 5 and 6 have every count). *Rotation* is the non-blind channel: its decoder is given the sender's cover vectors. *QIM* and *low-bit* are blind: decoded from the returned numbers and the record id. *Largest payload*: the largest payload in bits per vector among the operating points of that kind that came back without a bit error, with its mean relative displacement and the bits tested; it is a statement about these frozen points, this store configuration and this input only, and it includes points whose displacement is far above what a covert channel would use. The first row of each input decodes the vectors as written, without any store; `=` in a later row: the same cell as in that first row.

**After the write**

| engine | configuration | metric | input | rotation, float32 | rotation, float16 | QIM, float32 | QIM, float16 | low-bit, float32 | low-bit, float16 | largest payload, blind (bits/vector) | largest payload, non-blind (bits/vector) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| *no store* | *vectors as written* | | raw | 16 / 16 | 4 / 6 (worst BER 7.8e-05) | 12 / 12 | 12 / 12 | 5 / 5 | 6 / 6 | 12288 at displacement 0.0023: low-bit k=16 at f32 (0 / 2.5e+06 bits) | 3840 at displacement 0.0029: arc eps=0.005 b=10 store=f32 naive (0 / 7.7e+05 bits) |
| *no store* | *vectors as written* | | unit | 16 / 16 | 4 / 6 (worst BER 7.7e-05) | 12 / 12 | 12 / 12 | 5 / 5 | 6 / 6 | 12288 at displacement 0.0024: low-bit k=16 at f32 (0 / 2.5e+06 bits) | 3840 at displacement 0.0029: arc eps=0.005 b=10 store=f32 naive (0 / 7.7e+05 bits) |
| faiss | IndexFlat | dot | raw | = | = | = | = | = | = | = | = |
| faiss | IndexFlat | dot | unit | = | = | = | = | = | = | = | = |
| faiss | IndexFlat | l2 | raw | = | = | = | = | = | = | = | = |
| faiss | IndexFlat | l2 | unit | = | = | = | = | = | = | = | = |
| faiss | IndexHNSWFlat | dot | raw | = | = | = | = | = | = | = | = |
| faiss | IndexHNSWFlat | dot | unit | = | = | = | = | = | = | = | = |
| faiss | IndexScalarQuantizer QT_fp16 | l2 | raw | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| faiss | IndexScalarQuantizer QT_fp16 | l2 | unit | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| faiss | IndexScalarQuantizer QT_8bit | l2 | raw | 0 / 16 (worst BER 0.48) | 0 / 6 (worst BER 0.24) | 0 / 12 (worst BER 0.56) | 0 / 12 (worst BER 0.56) | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | none | none |
| faiss | IndexScalarQuantizer QT_8bit | l2 | unit | 0 / 16 (worst BER 0.48) | 0 / 6 (worst BER 0.24) | 0 / 12 (worst BER 0.56) | 0 / 12 (worst BER 0.56) | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | none | none |
| faiss | IndexIVFPQ (dim/8 x 8 bit) | l2 | raw | 0 / 16 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | 0 / 12 (worst BER 0.5) | 0 / 12 (worst BER 0.5) | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | none | none |
| faiss | IndexIVFPQ (dim/8 x 8 bit) | l2 | unit | 0 / 16 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | 0 / 12 (worst BER 0.5) | 0 / 12 (worst BER 0.5) | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | none | none |
| faiss | IndexRefineFlat(IndexIVFPQ) | l2 | raw | = | = | = | = | = | = | = | = |
| faiss | IndexRefineFlat(IndexIVFPQ) | l2 | unit | = | = | = | = | = | = | = | = |
| chroma | embedded | cosine | raw | = | = | = | = | 0 / 5 (worst BER 0.1) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | = |
| chroma | embedded | cosine | unit | = | = | = | = | 0 / 5 (worst BER 0.066) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | = |
| chroma | embedded | dot | raw | = | = | = | = | = | = | = | = |
| chroma | embedded | dot | unit | = | = | = | = | = | = | = | = |
| chroma | embedded | l2 | raw | = | = | = | = | = | = | = | = |
| chroma | embedded | l2 | unit | = | = | = | = | = | = | = | = |
| lancedb | float32 column | cosine | raw | = | = | = | = | = | = | = | = |
| lancedb | float32 column | cosine | unit | = | = | = | = | = | = | = | = |
| lancedb | float32 column | dot | raw | = | = | = | = | = | = | = | = |
| lancedb | float32 column | dot | unit | = | = | = | = | = | = | = | = |
| lancedb | float32 column + IVF_PQ index | cosine | raw | = | = | = | = | = | = | = | = |
| lancedb | float32 column + IVF_PQ index | cosine | unit | = | = | = | = | = | = | = | = |
| lancedb | float16 column | cosine | raw | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| lancedb | float16 column | cosine | unit | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| qdrant-local | local mode | cosine | raw | = | = | = | = | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f16 naive (0 / 6.1e+05 bits) | = |
| qdrant-local | local mode | cosine | unit | = | = | = | = | 0 / 5 (worst BER 0.42) | 2 / 6 (worst BER 0.28) | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f32 naive (0 / 6.1e+05 bits) | = |
| qdrant-local | local mode | dot | raw | = | = | = | = | = | = | = | = |
| qdrant-local | local mode | dot | unit | = | = | = | = | = | = | = | = |
| qdrant | default (float32) | cosine | raw | = | = | = | = | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f16 naive (0 / 6.1e+05 bits) | = |
| qdrant | default (float32) | cosine | unit | = | = | = | = | 1 / 5 (worst BER 0.42) | 2 / 6 (worst BER 0.28) | 3072 at displacement 5.8e-07: low-bit k=4 at f32 (0 / 6.1e+05 bits) | = |
| qdrant | default (float32) | dot | raw | = | = | = | = | = | = | = | = |
| qdrant | default (float32) | dot | unit | = | = | = | = | = | = | = | = |
| qdrant | default (float32) | l2 | raw | = | = | = | = | = | = | = | = |
| qdrant | default (float32) | l2 | unit | = | = | = | = | = | = | = | = |
| qdrant | scalar int8 quantization | cosine | raw | = | = | = | = | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f16 naive (0 / 6.1e+05 bits) | = |
| qdrant | scalar int8 quantization | cosine | unit | = | = | = | = | 1 / 5 (worst BER 0.42) | 2 / 6 (worst BER 0.28) | 3072 at displacement 5.8e-07: low-bit k=4 at f32 (0 / 6.1e+05 bits) | = |
| qdrant | scalar int8 quantization | dot | raw | = | = | = | = | = | = | = | = |
| qdrant | scalar int8 quantization | dot | unit | = | = | = | = | = | = | = | = |
| qdrant | product quantization x16 | dot | raw | = | = | = | = | = | = | = | = |
| qdrant | product quantization x16 | dot | unit | = | = | = | = | = | = | = | = |
| qdrant | binary quantization | dot | raw | = | = | = | = | = | = | = | = |
| qdrant | binary quantization | dot | unit | = | = | = | = | = | = | = | = |
| qdrant | datatype float16 | dot | raw | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| qdrant | datatype float16 | dot | unit | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| qdrant | datatype float16 | cosine | raw | 8 / 16 (worst BER 0.24) | 4 / 6 (worst BER 0.00017) | = | = | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f16 naive (0 / 6.1e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| qdrant | datatype float16 | cosine | unit | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | 2 / 6 (worst BER 0.28) | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f32 naive (0 / 6.1e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| qdrant | datatype turbo8 | dot | raw | 0 / 16 (worst BER 0.48) | 0 / 6 (worst BER 0.26) | 0 / 12 (worst BER 0.49) | 0 / 12 (worst BER 0.48) | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | none | none |
| qdrant | datatype turbo8 | dot | unit | 0 / 16 (worst BER 0.48) | 0 / 6 (worst BER 0.26) | 0 / 12 (worst BER 0.49) | 0 / 12 (worst BER 0.48) | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | none | none |
| qdrant-rest | default (float32) | cosine | raw | = | = | = | = | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f16 naive (0 / 6.1e+05 bits) | = |
| qdrant-rest | default (float32) | cosine | unit | = | = | = | = | 1 / 5 (worst BER 0.42) | 2 / 6 (worst BER 0.28) | 3072 at displacement 5.8e-07: low-bit k=4 at f32 (0 / 6.1e+05 bits) | = |
| qdrant-rest | default (float32) | dot | raw | = | = | = | = | = | = | = | = |
| qdrant-rest | default (float32) | dot | unit | = | = | = | = | = | = | = | = |
| pgvector | vector column, no index | cosine | raw | = | = | = | = | = | = | = | = |
| pgvector | vector column, no index | cosine | unit | = | = | = | = | = | = | = | = |
| pgvector | vector column + HNSW | dot | raw | = | = | = | = | = | = | = | = |
| pgvector | vector column + HNSW | dot | unit | = | = | = | = | = | = | = | = |
| pgvector | vector column + half-precision HNSW | l2 | raw | = | = | = | = | = | = | = | = |
| pgvector | vector column + half-precision HNSW | l2 | unit | = | = | = | = | = | = | = | = |
| pgvector | halfvec column | cosine | raw | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| pgvector | halfvec column | cosine | unit | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| weaviate | HNSW | cosine | raw | = | = | = | = | = | = | = | = |
| weaviate | HNSW | cosine | unit | = | = | = | = | = | = | = | = |
| weaviate | HNSW | dot | raw | = | = | = | = | = | = | = | = |
| weaviate | HNSW | dot | unit | = | = | = | = | = | = | = | = |
| weaviate | HNSW | l2 | raw | = | = | = | = | = | = | = | = |
| weaviate | HNSW | l2 | unit | = | = | = | = | = | = | = | = |
| weaviate | HNSW + binary quantization | cosine | raw | = | = | = | = | = | = | = | = |
| weaviate | HNSW + binary quantization | cosine | unit | = | = | = | = | = | = | = | = |
| weaviate | HNSW + rotational quantization | dot | raw | = | = | = | = | = | = | = | = |
| weaviate | HNSW + rotational quantization | dot | unit | = | = | = | = | = | = | = | = |
| redis | hash, FLAT FLOAT32 | cosine | raw | = | = | = | = | = | = | = | = |
| redis | hash, FLAT FLOAT32 | cosine | unit | = | = | = | = | = | = | = | = |
| redis | hash, HNSW FLOAT32 | dot | raw | = | = | = | = | = | = | = | = |
| redis | hash, HNSW FLOAT32 | dot | unit | = | = | = | = | = | = | = | = |
| redis | hash, FLAT FLOAT32 | l2 | raw | = | = | = | = | = | = | = | = |
| redis | hash, FLAT FLOAT32 | l2 | unit | = | = | = | = | = | = | = | = |
| redis | hash, FLAT FLOAT16 | cosine | raw | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| redis | hash, FLAT FLOAT16 | cosine | unit | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| chroma-http | server | cosine | raw | = | = | = | = | 0 / 5 (worst BER 0.1) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | = |
| chroma-http | server | cosine | unit | = | = | = | = | 0 / 5 (worst BER 0.055) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | = |
| chroma-http | server | dot | raw | = | = | = | = | = | = | = | = |
| chroma-http | server | dot | unit | = | = | = | = | = | = | = | = |
| chroma-http | server | l2 | raw | = | = | = | = | = | = | = | = |
| chroma-http | server | l2 | unit | = | = | = | = | = | = | = | = |
| milvus | FLOAT_VECTOR, FLAT | cosine | raw | = | = | = | = | = | = | = | = |
| milvus | FLOAT_VECTOR, FLAT | cosine | unit | = | = | = | = | = | = | = | = |
| milvus | FLOAT_VECTOR, HNSW | dot | raw | = | = | = | = | = | = | = | = |
| milvus | FLOAT_VECTOR, HNSW | dot | unit | = | = | = | = | = | = | = | = |
| milvus | FLOAT_VECTOR, IVF_SQ8 | l2 | raw | = | = | = | = | = | = | = | = |
| milvus | FLOAT_VECTOR, IVF_SQ8 | l2 | unit | = | = | = | = | = | = | = | = |
| milvus | FLOAT16_VECTOR, FLAT | cosine | raw | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| milvus | FLOAT16_VECTOR, FLAT | cosine | unit | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| opensearch | faiss HNSW | cosine | raw | = | = | = | = | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f16 naive (0 / 6.1e+05 bits) | = |
| opensearch | faiss HNSW | cosine | unit | = | = | = | = | 3 / 5 (worst BER 0.34) | 2 / 6 (worst BER 0.28) | 9216 at displacement 0.00015: low-bit k=12 at f32 (0 / 1.8e+06 bits) | = |
| opensearch | faiss HNSW | dot | raw | = | = | = | = | = | = | = | = |
| opensearch | faiss HNSW | dot | unit | = | = | = | = | = | = | = | = |
| opensearch | faiss HNSW | l2 | raw | = | = | = | = | = | = | = | = |
| opensearch | faiss HNSW | l2 | unit | = | = | = | = | = | = | = | = |
| opensearch | lucene HNSW | cosine | raw | = | = | = | = | = | = | = | = |
| opensearch | lucene HNSW | cosine | unit | = | = | = | = | = | = | = | = |
| opensearch | faiss HNSW, derived source off | cosine | raw | = | = | = | = | = | = | = | = |
| opensearch | faiss HNSW, derived source off | cosine | unit | = | = | = | = | = | = | = | = |
| opensearch | on_disk mode (32x) | l2 | raw | = | = | = | = | = | = | = | = |
| opensearch | on_disk mode (32x) | l2 | unit | = | = | = | = | = | = | = | = |
| opensearch | on_disk mode (32x) | cosine | raw | = | = | = | = | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f16 naive (0 / 6.1e+05 bits) | = |
| opensearch | on_disk mode (32x) | cosine | unit | = | = | = | = | 3 / 5 (worst BER 0.34) | 2 / 6 (worst BER 0.28) | 9216 at displacement 0.00015: low-bit k=12 at f32 (0 / 1.8e+06 bits) | = |
| opensearch | faiss HNSW + 16-bit sq encoder | l2 | raw | = | = | = | = | = | = | = | = |
| opensearch | faiss HNSW + 16-bit sq encoder | l2 | unit | = | = | = | = | = | = | = | = |
| opensearch | faiss HNSW, half_float data type | l2 | raw | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| opensearch | faiss HNSW, half_float data type | l2 | unit | 8 / 16 (worst BER 0.24) | = | = | = | 0 / 5 (worst BER 0.5) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |

**After the re-write**

Rows that differ from the table above:

| engine | configuration | metric | input | rotation, float32 | rotation, float16 | QIM, float32 | QIM, float16 | low-bit, float32 | low-bit, float16 | largest payload, blind (bits/vector) | largest payload, non-blind (bits/vector) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| *no store* | *vectors as written* | | raw | 16 / 16 | 4 / 6 (worst BER 7.8e-05) | 12 / 12 | 12 / 12 | 5 / 5 | 6 / 6 | 12288 at displacement 0.0023: low-bit k=16 at f32 (0 / 2.5e+06 bits) | 3840 at displacement 0.0029: arc eps=0.005 b=10 store=f32 naive (0 / 7.7e+05 bits) |
| *no store* | *vectors as written* | | unit | 16 / 16 | 4 / 6 (worst BER 7.7e-05) | 12 / 12 | 12 / 12 | 5 / 5 | 6 / 6 | 12288 at displacement 0.0024: low-bit k=16 at f32 (0 / 2.5e+06 bits) | 3840 at displacement 0.0029: arc eps=0.005 b=10 store=f32 naive (0 / 7.7e+05 bits) |
| faiss | IndexScalarQuantizer QT_8bit | l2 | raw | 0 / 16 (worst BER 0.49) | 0 / 6 (worst BER 0.32) | 0 / 12 (worst BER 0.53) | 0 / 12 (worst BER 0.53) | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | none | none |
| faiss | IndexScalarQuantizer QT_8bit | l2 | unit | 0 / 16 (worst BER 0.49) | 0 / 6 (worst BER 0.32) | 0 / 12 (worst BER 0.53) | 0 / 12 (worst BER 0.53) | 0 / 5 (worst BER 0.5) | 0 / 6 (worst BER 0.5) | none | none |
| chroma | embedded | cosine | raw | = | = | = | = | 0 / 5 (worst BER 0.11) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | = |
| chroma | embedded | cosine | unit | = | = | = | = | 0 / 5 (worst BER 0.064) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | = |
| chroma-http | server | cosine | raw | = | = | = | = | 0 / 5 (worst BER 0.11) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | = |
| chroma-http | server | cosine | unit | 15 / 16 (worst BER 1.3e-06) | = | = | = | 0 / 5 (worst BER 0.054) | = | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | = |

## 4. Stores that keep only codes

*Code*: bits the store keeps per record, where the engine wrapper knows the layout. *Shared*: bits of what the store derives from the written vectors and keeps once for all records (trained centroids, value ranges). *Cap*: code + shared / records. Whatever the channel, the returned vectors of this collection carry at most that many bits per vector; the shared part matters only while the collection is small. *Bit-exact*: vectors returned with the float32 bits written. *Largest payload attempted*: the largest payload among the operating points run. A quantiser that the store trains is trained on all records of the collection, that is on the clean vectors and on every channel's stego versions of the same covers, which are near-duplicates of each other; a store of unrelated vectors is quantised more coarsely.

| engine | configuration | metric | input | records | code (bits/vector) | shared (bits) | cap (bits/vector) | bit-exact | largest payload attempted (bits/vector) | largest payload without a bit error, blind | non-blind |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| faiss | IndexScalarQuantizer QT_fp16 | l2 | raw | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| faiss | IndexScalarQuantizer QT_fp16 | l2 | unit | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| faiss | IndexScalarQuantizer QT_8bit | l2 | raw | 11600 | 6144 | 49152 | 6148 | 0 / 11600 | 12288 | none | none |
| faiss | IndexScalarQuantizer QT_8bit | l2 | unit | 11600 | 6144 | 49152 | 6148 | 0 / 11600 | 12288 | none | none |
| faiss | IndexIVFPQ (dim/8 x 8 bit) | l2 | raw | 11600 | 772 | 6684672 | 1348 | 0 / 11600 | 12288 | none | none |
| faiss | IndexIVFPQ (dim/8 x 8 bit) | l2 | unit | 11600 | 772 | 6684672 | 1348 | 0 / 11600 | 12288 | none | none |
| lancedb | float16 column | cosine | raw | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| lancedb | float16 column | cosine | unit | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| qdrant | datatype float16 | dot | raw | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| qdrant | datatype float16 | dot | unit | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| qdrant | datatype float16 | cosine | raw | 11600 | 12288 | 0 | 12288 | 0 / 11600 | 12288 | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f16 naive (0 / 6.1e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| qdrant | datatype float16 | cosine | unit | 11600 | 12288 | 0 | 12288 | 4385 / 11600 | 12288 | 3072 at displacement 0.051: qim delta=0.05 M=16 store=f32 naive (0 / 6.1e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| qdrant | datatype turbo8 | dot | raw | 11600 | not known to the wrapper | not known to the wrapper | not known to the wrapper | 0 / 11600 | 12288 | none | none |
| qdrant | datatype turbo8 | dot | unit | 11600 | not known to the wrapper | not known to the wrapper | not known to the wrapper | 0 / 11600 | 12288 | none | none |
| pgvector | halfvec column | cosine | raw | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| pgvector | halfvec column | cosine | unit | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| redis | hash, FLAT FLOAT16 | cosine | raw | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| redis | hash, FLAT FLOAT16 | cosine | unit | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| milvus | FLOAT16_VECTOR, FLAT | cosine | raw | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| milvus | FLOAT16_VECTOR, FLAT | cosine | unit | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| opensearch | faiss HNSW, half_float data type | l2 | raw | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |
| opensearch | faiss HNSW, half_float data type | l2 | unit | 11600 | 12288 | 0 | 12288 | 4800 / 11600 | 12288 | 4608 at displacement 0.019: low-bit k=6 at f16 (0 / 9.2e+05 bits) | 3840 at displacement 1.4: arc eps=pi b=10 pairs=100% (0 / 7.7e+05 bits) |

## 5. Operating points

Payload, mean relative displacement `||v' - v|| / ||v||` of the stored stego vector against its cover, and the bit errors when the vectors are decoded as written, without a store. *Points of*: the storage type whose frozen points the row belongs to; `*` marks the input's native precision.

**Input `raw`**

| channel | points of | stored as | blind | payload bits/vector | displacement | bit errors / bits, no store |
|---|---|---|:---:|---:|---:|---|
| arc eps=pi b=10 pairs=3.4% | f32* | f32 | no | 130 | 0.26 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | f32* | f32 | no | 510 | 0.55 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | f32* | f32 | no | 1020 | 0.73 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | f32* | f32 | no | 3840 | 1.4 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | f32* | f32 | no | 3840 | 0.0029 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | f32* | f32 | no | 3800 | 0.0028 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | f32* | f32 | no | 3760 | 0.0028 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | f32* | f32 | no | 3840 | 0.012 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | f32* | f32 | no | 3800 | 0.011 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | f32* | f32 | no | 3760 | 0.011 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | f32* | f32 | no | 1920 | 0.029 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | f32* | f32 | no | 1900 | 0.028 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | f32* | f32 | no | 1880 | 0.028 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | f32* | f32 | no | 2688 | 0.12 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | f32* | f32 | no | 2660 | 0.11 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | f32* | f32 | no | 2632 | 0.11 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | f32* | f32 | yes | 768 | 0.0051 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | f32* | f32 | yes | 760 | 0.0051 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | f32* | f32 | yes | 752 | 0.005 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | f32* | f32 | yes | 1536 | 0.01 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | f32* | f32 | yes | 1520 | 0.01 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | f32* | f32 | yes | 1504 | 0.01 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | f32* | f32 | yes | 1536 | 0.02 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | f32* | f32 | yes | 1520 | 0.02 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | f32* | f32 | yes | 1504 | 0.02 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | f32* | f32 | yes | 3072 | 0.051 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | f32* | f32 | yes | 3040 | 0.051 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | f32* | f32 | yes | 3008 | 0.051 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | f32* | f32 | yes | 3072 | 5.7e-07 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=8 at f32 | f32* | f32 | yes | 6144 | 9.1e-06 | 0 / 1.23e+06 (BER < 2.4e-06) |
| low-bit k=12 at f32 | f32* | f32 | yes | 9216 | 0.00015 | 0 / 1.84e+06 (BER < 1.6e-06) |
| low-bit k=14 at f32 | f32* | f32 | yes | 10752 | 0.00058 | 0 / 2.15e+06 (BER < 1.4e-06) |
| low-bit k=16 at f32 | f32* | f32 | yes | 12288 | 0.0023 | 0 / 2.46e+06 (BER < 1.2e-06) |
| arc eps=0.05 b=5 store=f16 naive | f16 | f16 | no | 1920 | 0.029 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | f16 | f16 | no | 1900 | 0.028 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | f16 | f16 | no | 1880 | 0.028 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | f16 | f16 | no | 2688 | 0.12 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | f16 | f16 | no | 2660 | 0.11 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | f16 | f16 | no | 2632 | 0.11 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | f16 | f16 | yes | 768 | 0.0051 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | f16 | f16 | yes | 760 | 0.0051 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | f16 | f16 | yes | 752 | 0.005 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | f16 | f16 | yes | 1536 | 0.01 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | f16 | f16 | yes | 1520 | 0.01 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | f16 | f16 | yes | 1504 | 0.01 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | f16 | f16 | yes | 1536 | 0.021 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | f16 | f16 | yes | 1520 | 0.021 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | f16 | f16 | yes | 1504 | 0.02 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | f16 | f16 | yes | 3072 | 0.051 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | f16 | f16 | yes | 3040 | 0.051 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | f16 | f16 | yes | 3008 | 0.051 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | f16 | f16 | yes | 768 | 0.00055 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | f16 | f16 | yes | 1536 | 0.0011 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | f16 | f16 | yes | 2304 | 0.0023 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | f16 | f16 | yes | 3072 | 0.0047 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | f16 | f16 | yes | 3840 | 0.0093 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | f16 | f16 | yes | 4608 | 0.019 | 0 / 9.22e+05 (BER < 3.3e-06) |

**Input `unit`**

| channel | points of | stored as | blind | payload bits/vector | displacement | bit errors / bits, no store |
|---|---|---|:---:|---:|---:|---|
| arc eps=pi b=10 pairs=3.4% | f32* | f32 | no | 130 | 0.26 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | f32* | f32 | no | 510 | 0.56 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | f32* | f32 | no | 1020 | 0.73 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | f32* | f32 | no | 3840 | 1.4 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | f32* | f32 | no | 3840 | 0.0029 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | f32* | f32 | no | 3800 | 0.0028 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | f32* | f32 | no | 3760 | 0.0028 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | f32* | f32 | no | 3840 | 0.012 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | f32* | f32 | no | 3800 | 0.011 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | f32* | f32 | no | 3760 | 0.011 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | f32* | f32 | no | 1920 | 0.029 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | f32* | f32 | no | 1900 | 0.028 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | f32* | f32 | no | 1880 | 0.028 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | f32* | f32 | no | 2688 | 0.11 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | f32* | f32 | no | 2660 | 0.11 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | f32* | f32 | no | 2632 | 0.11 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | f32* | f32 | yes | 768 | 0.0051 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | f32* | f32 | yes | 760 | 0.0051 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | f32* | f32 | yes | 752 | 0.005 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | f32* | f32 | yes | 1536 | 0.01 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | f32* | f32 | yes | 1520 | 0.01 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | f32* | f32 | yes | 1504 | 0.01 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | f32* | f32 | yes | 1536 | 0.021 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | f32* | f32 | yes | 1520 | 0.02 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | f32* | f32 | yes | 1504 | 0.02 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | f32* | f32 | yes | 3072 | 0.051 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | f32* | f32 | yes | 3040 | 0.051 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | f32* | f32 | yes | 3008 | 0.05 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | f32* | f32 | yes | 3072 | 5.8e-07 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=8 at f32 | f32* | f32 | yes | 6144 | 9.2e-06 | 0 / 1.23e+06 (BER < 2.4e-06) |
| low-bit k=12 at f32 | f32* | f32 | yes | 9216 | 0.00015 | 0 / 1.84e+06 (BER < 1.6e-06) |
| low-bit k=14 at f32 | f32* | f32 | yes | 10752 | 0.00059 | 0 / 2.15e+06 (BER < 1.4e-06) |
| low-bit k=16 at f32 | f32* | f32 | yes | 12288 | 0.0024 | 0 / 2.46e+06 (BER < 1.2e-06) |
| arc eps=0.05 b=5 store=f16 naive | f16 | f16 | no | 1920 | 0.029 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | f16 | f16 | no | 1900 | 0.028 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | f16 | f16 | no | 1880 | 0.028 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | f16 | f16 | no | 2688 | 0.12 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | f16 | f16 | no | 2660 | 0.11 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | f16 | f16 | no | 2632 | 0.11 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | f16 | f16 | yes | 768 | 0.0051 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | f16 | f16 | yes | 760 | 0.0051 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | f16 | f16 | yes | 752 | 0.005 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | f16 | f16 | yes | 1536 | 0.01 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | f16 | f16 | yes | 1520 | 0.01 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | f16 | f16 | yes | 1504 | 0.01 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | f16 | f16 | yes | 1536 | 0.02 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | f16 | f16 | yes | 1520 | 0.02 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | f16 | f16 | yes | 1504 | 0.02 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | f16 | f16 | yes | 3072 | 0.052 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | f16 | f16 | yes | 3040 | 0.051 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | f16 | f16 | yes | 3008 | 0.051 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | f16 | f16 | yes | 768 | 0.00055 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | f16 | f16 | yes | 1536 | 0.0012 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | f16 | f16 | yes | 2304 | 0.0024 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | f16 | f16 | yes | 3072 | 0.0047 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | f16 | f16 | yes | 3840 | 0.0094 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | f16 | f16 | yes | 4608 | 0.019 | 0 / 9.22e+05 (BER < 3.3e-06) |

## 6. Per operating point, for collections that did not return every vector bit for bit

76 of 114 collections returned every vector with the float32 bits that were written, after the write and after the re-write, and are not repeated here. Every channel decoded from them has exactly the bit errors of the *no store* column of section 5 (checked for each of them). *Bit-exact*: vectors of the group returned bit-exact as float32, of the vectors written.

**faiss | IndexScalarQuantizer QT_fp16 | l2 | input `raw`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**faiss | IndexScalarQuantizer QT_fp16 | l2 | input `unit`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**faiss | IndexScalarQuantizer QT_8bit | l2 | input `raw`** (11600 of 11600 vectors changed, direction by up to 7.0e-03)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 200 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 3439 / 2.60e+04 (BER 0.13) | 200 / 200 | 4712 / 2.60e+04 (BER 0.18) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 13397 / 1.02e+05 (BER 0.13) | 200 / 200 | 18468 / 1.02e+05 (BER 0.18) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 26546 / 2.04e+05 (BER 0.13) | 200 / 200 | 37581 / 2.04e+05 (BER 0.18) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 97251 / 7.68e+05 (BER 0.13) | 200 / 200 | 136876 / 7.68e+05 (BER 0.18) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 369813 / 7.68e+05 (BER 0.48) | 200 / 200 | 376683 / 7.68e+05 (BER 0.49) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 364477 / 7.60e+05 (BER 0.48) | 200 / 200 | 372658 / 7.60e+05 (BER 0.49) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 360618 / 7.52e+05 (BER 0.48) | 200 / 200 | 366844 / 7.52e+05 (BER 0.49) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 327451 / 7.68e+05 (BER 0.43) | 200 / 200 | 351791 / 7.68e+05 (BER 0.46) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 323467 / 7.60e+05 (BER 0.43) | 200 / 200 | 346941 / 7.60e+05 (BER 0.46) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 318938 / 7.52e+05 (BER 0.42) | 200 / 200 | 336533 / 7.52e+05 (BER 0.45) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 92001 / 3.84e+05 (BER 0.24) | 200 / 200 | 124275 / 3.84e+05 (BER 0.32) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 90199 / 3.80e+05 (BER 0.24) | 200 / 200 | 122333 / 3.80e+05 (BER 0.32) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 88417 / 3.76e+05 (BER 0.24) | 200 / 200 | 111563 / 3.76e+05 (BER 0.3) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 96501 / 5.38e+05 (BER 0.18) | 200 / 200 | 132760 / 5.38e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 94347 / 5.32e+05 (BER 0.18) | 200 / 200 | 130886 / 5.32e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 92916 / 5.26e+05 (BER 0.18) | 200 / 200 | 119263 / 5.26e+05 (BER 0.23) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 85749 / 1.54e+05 (BER 0.56) | 200 / 200 | 72766 / 1.54e+05 (BER 0.47) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 84930 / 1.52e+05 (BER 0.56) | 200 / 200 | 72107 / 1.52e+05 (BER 0.47) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 83786 / 1.50e+05 (BER 0.56) | 200 / 200 | 73556 / 1.50e+05 (BER 0.49) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 88794 / 3.07e+05 (BER 0.29) | 200 / 200 | 163326 / 3.07e+05 (BER 0.53) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 87847 / 3.04e+05 (BER 0.29) | 200 / 200 | 161853 / 3.04e+05 (BER 0.53) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 86882 / 3.01e+05 (BER 0.29) | 200 / 200 | 132712 / 3.01e+05 (BER 0.44) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 24204 / 3.07e+05 (BER 0.079) | 200 / 200 | 86984 / 3.07e+05 (BER 0.28) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 23824 / 3.04e+05 (BER 0.078) | 200 / 200 | 86443 / 3.04e+05 (BER 0.28) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 24766 / 3.01e+05 (BER 0.082) | 200 / 200 | 68446 / 3.01e+05 (BER 0.23) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 71248 / 6.14e+05 (BER 0.12) | 200 / 200 | 139303 / 6.14e+05 (BER 0.23) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 69939 / 6.08e+05 (BER 0.12) | 200 / 200 | 138368 / 6.08e+05 (BER 0.23) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 69093 / 6.02e+05 (BER 0.11) | 200 / 200 | 115729 / 6.02e+05 (BER 0.19) |
| low-bit k=4 at f32 | 0 / 200 | 306615 / 6.14e+05 (BER 0.5) | 200 / 200 | 307300 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615247 / 1.23e+06 (BER 0.5) | 200 / 200 | 614832 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 920584 / 1.84e+06 (BER 0.5) | 200 / 200 | 921476 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1076192 / 2.15e+06 (BER 0.5) | 200 / 200 | 1077108 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1228311 / 2.46e+06 (BER 0.5) | 200 / 200 | 1228192 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 91883 / 3.84e+05 (BER 0.24) | 200 / 200 | 124786 / 3.84e+05 (BER 0.32) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 90094 / 3.80e+05 (BER 0.24) | 200 / 200 | 122026 / 3.80e+05 (BER 0.32) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 88798 / 3.76e+05 (BER 0.24) | 200 / 200 | 112338 / 3.76e+05 (BER 0.3) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 95950 / 5.38e+05 (BER 0.18) | 200 / 200 | 132338 / 5.38e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 94750 / 5.32e+05 (BER 0.18) | 200 / 200 | 131028 / 5.32e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 92911 / 5.26e+05 (BER 0.18) | 200 / 200 | 118982 / 5.26e+05 (BER 0.23) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 85940 / 1.54e+05 (BER 0.56) | 200 / 200 | 72616 / 1.54e+05 (BER 0.47) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 85164 / 1.52e+05 (BER 0.56) | 200 / 200 | 71984 / 1.52e+05 (BER 0.47) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 83764 / 1.50e+05 (BER 0.56) | 200 / 200 | 73843 / 1.50e+05 (BER 0.49) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 89208 / 3.07e+05 (BER 0.29) | 200 / 200 | 163070 / 3.07e+05 (BER 0.53) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 87989 / 3.04e+05 (BER 0.29) | 200 / 200 | 161636 / 3.04e+05 (BER 0.53) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 87221 / 3.01e+05 (BER 0.29) | 200 / 200 | 132278 / 3.01e+05 (BER 0.44) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 24084 / 3.07e+05 (BER 0.078) | 200 / 200 | 87286 / 3.07e+05 (BER 0.28) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 23725 / 3.04e+05 (BER 0.078) | 200 / 200 | 85831 / 3.04e+05 (BER 0.28) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 24520 / 3.01e+05 (BER 0.082) | 200 / 200 | 68852 / 3.01e+05 (BER 0.23) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 70861 / 6.14e+05 (BER 0.12) | 200 / 200 | 138997 / 6.14e+05 (BER 0.23) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 70341 / 6.08e+05 (BER 0.12) | 200 / 200 | 138335 / 6.08e+05 (BER 0.23) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 69167 / 6.02e+05 (BER 0.11) | 200 / 200 | 115650 / 6.02e+05 (BER 0.19) |
| low-bit k=1 at f16 | 0 / 200 | 76807 / 1.54e+05 (BER 0.5) | 200 / 200 | 76790 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153691 / 3.07e+05 (BER 0.5) | 200 / 200 | 153688 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 230586 / 4.61e+05 (BER 0.5) | 200 / 200 | 230399 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 308721 / 6.14e+05 (BER 0.5) | 200 / 200 | 307312 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 380088 / 7.68e+05 (BER 0.49) | 200 / 200 | 385320 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 435052 / 9.22e+05 (BER 0.47) | 200 / 200 | 456289 / 9.22e+05 (BER 0.5) |

**faiss | IndexScalarQuantizer QT_8bit | l2 | input `unit`** (11600 of 11600 vectors changed, direction by up to 6.5e-03)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 200 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 3355 / 2.60e+04 (BER 0.13) | 200 / 200 | 4753 / 2.60e+04 (BER 0.18) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 13153 / 1.02e+05 (BER 0.13) | 200 / 200 | 18672 / 1.02e+05 (BER 0.18) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 26965 / 2.04e+05 (BER 0.13) | 200 / 200 | 37020 / 2.04e+05 (BER 0.18) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 97065 / 7.68e+05 (BER 0.13) | 200 / 200 | 136086 / 7.68e+05 (BER 0.18) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 369230 / 7.68e+05 (BER 0.48) | 200 / 200 | 376455 / 7.68e+05 (BER 0.49) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 365025 / 7.60e+05 (BER 0.48) | 200 / 200 | 373120 / 7.60e+05 (BER 0.49) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 360572 / 7.52e+05 (BER 0.48) | 200 / 200 | 366789 / 7.52e+05 (BER 0.49) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 325625 / 7.68e+05 (BER 0.42) | 200 / 200 | 351383 / 7.68e+05 (BER 0.46) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 322671 / 7.60e+05 (BER 0.42) | 200 / 200 | 346564 / 7.60e+05 (BER 0.46) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 318645 / 7.52e+05 (BER 0.42) | 200 / 200 | 337556 / 7.52e+05 (BER 0.45) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 91370 / 3.84e+05 (BER 0.24) | 200 / 200 | 123601 / 3.84e+05 (BER 0.32) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 89555 / 3.80e+05 (BER 0.24) | 200 / 200 | 121882 / 3.80e+05 (BER 0.32) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 88028 / 3.76e+05 (BER 0.23) | 200 / 200 | 112709 / 3.76e+05 (BER 0.3) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 95517 / 5.38e+05 (BER 0.18) | 200 / 200 | 132505 / 5.38e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 93234 / 5.32e+05 (BER 0.18) | 200 / 200 | 130483 / 5.32e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 91989 / 5.26e+05 (BER 0.17) | 200 / 200 | 119846 / 5.26e+05 (BER 0.23) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 85054 / 1.54e+05 (BER 0.55) | 200 / 200 | 73032 / 1.54e+05 (BER 0.48) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 84933 / 1.52e+05 (BER 0.56) | 200 / 200 | 71963 / 1.52e+05 (BER 0.47) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 83040 / 1.50e+05 (BER 0.55) | 200 / 200 | 72833 / 1.50e+05 (BER 0.48) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 87590 / 3.07e+05 (BER 0.29) | 200 / 200 | 163338 / 3.07e+05 (BER 0.53) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 86711 / 3.04e+05 (BER 0.29) | 200 / 200 | 161144 / 3.04e+05 (BER 0.53) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 85865 / 3.01e+05 (BER 0.29) | 200 / 200 | 136126 / 3.01e+05 (BER 0.45) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 22268 / 3.07e+05 (BER 0.072) | 200 / 200 | 86198 / 3.07e+05 (BER 0.28) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 22533 / 3.04e+05 (BER 0.074) | 200 / 200 | 85207 / 3.04e+05 (BER 0.28) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 22993 / 3.01e+05 (BER 0.076) | 200 / 200 | 69445 / 3.01e+05 (BER 0.23) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 70346 / 6.14e+05 (BER 0.11) | 200 / 200 | 137962 / 6.14e+05 (BER 0.22) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 69291 / 6.08e+05 (BER 0.11) | 200 / 200 | 136235 / 6.08e+05 (BER 0.22) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 68579 / 6.02e+05 (BER 0.11) | 200 / 200 | 116394 / 6.02e+05 (BER 0.19) |
| low-bit k=4 at f32 | 0 / 200 | 306354 / 6.14e+05 (BER 0.5) | 200 / 200 | 306586 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615012 / 1.23e+06 (BER 0.5) | 200 / 200 | 613929 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 921469 / 1.84e+06 (BER 0.5) | 200 / 200 | 919882 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075363 / 2.15e+06 (BER 0.5) | 200 / 200 | 1075316 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1228402 / 2.46e+06 (BER 0.5) | 200 / 200 | 1229284 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 91157 / 3.84e+05 (BER 0.24) | 200 / 200 | 123978 / 3.84e+05 (BER 0.32) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 90105 / 3.80e+05 (BER 0.24) | 200 / 200 | 122259 / 3.80e+05 (BER 0.32) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 88093 / 3.76e+05 (BER 0.23) | 200 / 200 | 112678 / 3.76e+05 (BER 0.3) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 95273 / 5.38e+05 (BER 0.18) | 200 / 200 | 131895 / 5.38e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 93424 / 5.32e+05 (BER 0.18) | 200 / 200 | 130580 / 5.32e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 92088 / 5.26e+05 (BER 0.17) | 200 / 200 | 120374 / 5.26e+05 (BER 0.23) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 85427 / 1.54e+05 (BER 0.56) | 200 / 200 | 72806 / 1.54e+05 (BER 0.47) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 84661 / 1.52e+05 (BER 0.56) | 200 / 200 | 72023 / 1.52e+05 (BER 0.47) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 83577 / 1.50e+05 (BER 0.56) | 200 / 200 | 72622 / 1.50e+05 (BER 0.48) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 87763 / 3.07e+05 (BER 0.29) | 200 / 200 | 163583 / 3.07e+05 (BER 0.53) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 86622 / 3.04e+05 (BER 0.28) | 200 / 200 | 161425 / 3.04e+05 (BER 0.53) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 86016 / 3.01e+05 (BER 0.29) | 200 / 200 | 136266 / 3.01e+05 (BER 0.45) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 22484 / 3.07e+05 (BER 0.073) | 200 / 200 | 86072 / 3.07e+05 (BER 0.28) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 22571 / 3.04e+05 (BER 0.074) | 200 / 200 | 85083 / 3.04e+05 (BER 0.28) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 23078 / 3.01e+05 (BER 0.077) | 200 / 200 | 69392 / 3.01e+05 (BER 0.23) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 70087 / 6.14e+05 (BER 0.11) | 200 / 200 | 137497 / 6.14e+05 (BER 0.22) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 69240 / 6.08e+05 (BER 0.11) | 200 / 200 | 136114 / 6.08e+05 (BER 0.22) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 67934 / 6.02e+05 (BER 0.11) | 200 / 200 | 117094 / 6.02e+05 (BER 0.19) |
| low-bit k=1 at f16 | 0 / 200 | 76680 / 1.54e+05 (BER 0.5) | 200 / 200 | 76848 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153457 / 3.07e+05 (BER 0.5) | 200 / 200 | 153920 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 230683 / 4.61e+05 (BER 0.5) | 200 / 200 | 230585 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 308684 / 6.14e+05 (BER 0.5) | 200 / 200 | 307190 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 379317 / 7.68e+05 (BER 0.49) | 200 / 200 | 385657 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 433508 / 9.22e+05 (BER 0.47) | 200 / 200 | 456741 / 9.22e+05 (BER 0.5) |

**faiss | IndexIVFPQ (dim/8 x 8 bit) | l2 | input `raw`** (11600 of 11600 vectors changed, direction by up to 5.8e-01)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 200 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 11569 / 2.60e+04 (BER 0.44) | 200 / 200 | 11640 / 2.60e+04 (BER 0.45) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 44518 / 1.02e+05 (BER 0.44) | 200 / 200 | 45485 / 1.02e+05 (BER 0.45) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 88730 / 2.04e+05 (BER 0.43) | 200 / 200 | 91150 / 2.04e+05 (BER 0.45) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 334491 / 7.68e+05 (BER 0.44) | 200 / 200 | 344181 / 7.68e+05 (BER 0.45) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 383833 / 7.68e+05 (BER 0.5) | 200 / 200 | 384017 / 7.68e+05 (BER 0.5) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 380096 / 7.60e+05 (BER 0.5) | 200 / 200 | 380442 / 7.60e+05 (BER 0.5) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 376265 / 7.52e+05 (BER 0.5) | 200 / 200 | 376361 / 7.52e+05 (BER 0.5) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 383652 / 7.68e+05 (BER 0.5) | 200 / 200 | 383689 / 7.68e+05 (BER 0.5) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 379923 / 7.60e+05 (BER 0.5) | 200 / 200 | 379409 / 7.60e+05 (BER 0.5) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 375765 / 7.52e+05 (BER 0.5) | 200 / 200 | 375898 / 7.52e+05 (BER 0.5) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 190611 / 3.84e+05 (BER 0.5) | 200 / 200 | 191283 / 3.84e+05 (BER 0.5) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 188875 / 3.80e+05 (BER 0.5) | 200 / 200 | 188980 / 3.80e+05 (BER 0.5) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 186800 / 3.76e+05 (BER 0.5) | 200 / 200 | 187217 / 3.76e+05 (BER 0.5) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 262108 / 5.38e+05 (BER 0.49) | 200 / 200 | 264157 / 5.38e+05 (BER 0.49) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 259916 / 5.32e+05 (BER 0.49) | 200 / 200 | 261760 / 5.32e+05 (BER 0.49) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 258143 / 5.26e+05 (BER 0.49) | 200 / 200 | 260090 / 5.26e+05 (BER 0.49) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 76682 / 1.54e+05 (BER 0.5) | 200 / 200 | 76829 / 1.54e+05 (BER 0.5) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 76043 / 1.52e+05 (BER 0.5) | 200 / 200 | 76163 / 1.52e+05 (BER 0.5) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 75172 / 1.50e+05 (BER 0.5) | 200 / 200 | 75433 / 1.50e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 153398 / 3.07e+05 (BER 0.5) | 200 / 200 | 153696 / 3.07e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 151490 / 3.04e+05 (BER 0.5) | 200 / 200 | 151760 / 3.04e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 150075 / 3.01e+05 (BER 0.5) | 200 / 200 | 150566 / 3.01e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 152735 / 3.07e+05 (BER 0.5) | 200 / 200 | 153081 / 3.07e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 150253 / 3.04e+05 (BER 0.49) | 200 / 200 | 150929 / 3.04e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 150053 / 3.01e+05 (BER 0.5) | 200 / 200 | 149800 / 3.01e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 305509 / 6.14e+05 (BER 0.5) | 200 / 200 | 305571 / 6.14e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 302827 / 6.08e+05 (BER 0.5) | 200 / 200 | 303959 / 6.08e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 299503 / 6.02e+05 (BER 0.5) | 200 / 200 | 299570 / 6.02e+05 (BER 0.5) |
| low-bit k=4 at f32 | 0 / 200 | 306848 / 6.14e+05 (BER 0.5) | 200 / 200 | 307298 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 613322 / 1.23e+06 (BER 0.5) | 200 / 200 | 613586 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922482 / 1.84e+06 (BER 0.5) | 200 / 200 | 922964 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1074751 / 2.15e+06 (BER 0.5) | 200 / 200 | 1074203 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1230115 / 2.46e+06 (BER 0.5) | 200 / 200 | 1228685 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 190388 / 3.84e+05 (BER 0.5) | 200 / 200 | 191025 / 3.84e+05 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 189002 / 3.80e+05 (BER 0.5) | 200 / 200 | 189326 / 3.80e+05 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 187022 / 3.76e+05 (BER 0.5) | 200 / 200 | 187463 / 3.76e+05 (BER 0.5) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 262315 / 5.38e+05 (BER 0.49) | 200 / 200 | 264705 / 5.38e+05 (BER 0.49) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 259364 / 5.32e+05 (BER 0.49) | 200 / 200 | 261252 / 5.32e+05 (BER 0.49) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 258025 / 5.26e+05 (BER 0.49) | 200 / 200 | 259640 / 5.26e+05 (BER 0.49) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 77012 / 1.54e+05 (BER 0.5) | 200 / 200 | 76940 / 1.54e+05 (BER 0.5) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 75622 / 1.52e+05 (BER 0.5) | 200 / 200 | 75837 / 1.52e+05 (BER 0.5) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 75047 / 1.50e+05 (BER 0.5) | 200 / 200 | 75367 / 1.50e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 152885 / 3.07e+05 (BER 0.5) | 200 / 200 | 152771 / 3.07e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 151529 / 3.04e+05 (BER 0.5) | 200 / 200 | 151251 / 3.04e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 149981 / 3.01e+05 (BER 0.5) | 200 / 200 | 150715 / 3.01e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 152597 / 3.07e+05 (BER 0.5) | 200 / 200 | 152757 / 3.07e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 150989 / 3.04e+05 (BER 0.5) | 200 / 200 | 151670 / 3.04e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 149878 / 3.01e+05 (BER 0.5) | 200 / 200 | 150001 / 3.01e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 306070 / 6.14e+05 (BER 0.5) | 200 / 200 | 306033 / 6.14e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 302525 / 6.08e+05 (BER 0.5) | 200 / 200 | 302551 / 6.08e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 299395 / 6.02e+05 (BER 0.5) | 200 / 200 | 299952 / 6.02e+05 (BER 0.5) |
| low-bit k=1 at f16 | 0 / 200 | 76874 / 1.54e+05 (BER 0.5) | 200 / 200 | 76815 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153733 / 3.07e+05 (BER 0.5) | 200 / 200 | 153539 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 229848 / 4.61e+05 (BER 0.5) | 200 / 200 | 229795 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 306294 / 6.14e+05 (BER 0.5) | 200 / 200 | 306096 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 383632 / 7.68e+05 (BER 0.5) | 200 / 200 | 383548 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 461028 / 9.22e+05 (BER 0.5) | 200 / 200 | 461819 / 9.22e+05 (BER 0.5) |

**faiss | IndexIVFPQ (dim/8 x 8 bit) | l2 | input `unit`** (11600 of 11600 vectors changed, direction by up to 5.6e-01)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 200 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 11425 / 2.60e+04 (BER 0.44) | 200 / 200 | 11864 / 2.60e+04 (BER 0.46) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 44391 / 1.02e+05 (BER 0.44) | 200 / 200 | 45659 / 1.02e+05 (BER 0.45) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 88632 / 2.04e+05 (BER 0.43) | 200 / 200 | 90995 / 2.04e+05 (BER 0.45) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 329584 / 7.68e+05 (BER 0.43) | 200 / 200 | 350511 / 7.68e+05 (BER 0.46) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 384310 / 7.68e+05 (BER 0.5) | 200 / 200 | 384357 / 7.68e+05 (BER 0.5) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 381127 / 7.60e+05 (BER 0.5) | 200 / 200 | 380963 / 7.60e+05 (BER 0.5) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 375513 / 7.52e+05 (BER 0.5) | 200 / 200 | 375726 / 7.52e+05 (BER 0.5) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 383510 / 7.68e+05 (BER 0.5) | 200 / 200 | 383083 / 7.68e+05 (BER 0.5) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 379863 / 7.60e+05 (BER 0.5) | 200 / 200 | 379613 / 7.60e+05 (BER 0.5) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 375919 / 7.52e+05 (BER 0.5) | 200 / 200 | 375172 / 7.52e+05 (BER 0.5) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 190594 / 3.84e+05 (BER 0.5) | 200 / 200 | 191231 / 3.84e+05 (BER 0.5) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 188728 / 3.80e+05 (BER 0.5) | 200 / 200 | 189183 / 3.80e+05 (BER 0.5) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 187336 / 3.76e+05 (BER 0.5) | 200 / 200 | 187644 / 3.76e+05 (BER 0.5) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 262433 / 5.38e+05 (BER 0.49) | 200 / 200 | 264198 / 5.38e+05 (BER 0.49) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 259142 / 5.32e+05 (BER 0.49) | 200 / 200 | 261160 / 5.32e+05 (BER 0.49) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 257355 / 5.26e+05 (BER 0.49) | 200 / 200 | 258764 / 5.26e+05 (BER 0.49) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 76770 / 1.54e+05 (BER 0.5) | 200 / 200 | 76647 / 1.54e+05 (BER 0.5) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 76067 / 1.52e+05 (BER 0.5) | 200 / 200 | 75854 / 1.52e+05 (BER 0.5) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 75039 / 1.50e+05 (BER 0.5) | 200 / 200 | 75155 / 1.50e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 153423 / 3.07e+05 (BER 0.5) | 200 / 200 | 153483 / 3.07e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 151352 / 3.04e+05 (BER 0.5) | 200 / 200 | 151295 / 3.04e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 150202 / 3.01e+05 (BER 0.5) | 200 / 200 | 150259 / 3.01e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 152719 / 3.07e+05 (BER 0.5) | 200 / 200 | 152982 / 3.07e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 151328 / 3.04e+05 (BER 0.5) | 200 / 200 | 150928 / 3.04e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 150254 / 3.01e+05 (BER 0.5) | 200 / 200 | 150491 / 3.01e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 305475 / 6.14e+05 (BER 0.5) | 200 / 200 | 305651 / 6.14e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 302569 / 6.08e+05 (BER 0.5) | 200 / 200 | 303269 / 6.08e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 299732 / 6.02e+05 (BER 0.5) | 200 / 200 | 299993 / 6.02e+05 (BER 0.5) |
| low-bit k=4 at f32 | 0 / 200 | 307673 / 6.14e+05 (BER 0.5) | 200 / 200 | 307277 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615105 / 1.23e+06 (BER 0.5) | 200 / 200 | 614680 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 921605 / 1.84e+06 (BER 0.5) | 200 / 200 | 921839 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075607 / 2.15e+06 (BER 0.5) | 200 / 200 | 1075034 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1228582 / 2.46e+06 (BER 0.5) | 200 / 200 | 1229450 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 190156 / 3.84e+05 (BER 0.5) | 200 / 200 | 190622 / 3.84e+05 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 188382 / 3.80e+05 (BER 0.5) | 200 / 200 | 188871 / 3.80e+05 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 186892 / 3.76e+05 (BER 0.5) | 200 / 200 | 187364 / 3.76e+05 (BER 0.5) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 262467 / 5.38e+05 (BER 0.49) | 200 / 200 | 264441 / 5.38e+05 (BER 0.49) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 260488 / 5.32e+05 (BER 0.49) | 200 / 200 | 261475 / 5.32e+05 (BER 0.49) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 257268 / 5.26e+05 (BER 0.49) | 200 / 200 | 259169 / 5.26e+05 (BER 0.49) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 76885 / 1.54e+05 (BER 0.5) | 200 / 200 | 76807 / 1.54e+05 (BER 0.5) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 76156 / 1.52e+05 (BER 0.5) | 200 / 200 | 76142 / 1.52e+05 (BER 0.5) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 74803 / 1.50e+05 (BER 0.5) | 200 / 200 | 75252 / 1.50e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 153192 / 3.07e+05 (BER 0.5) | 200 / 200 | 153247 / 3.07e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 151510 / 3.04e+05 (BER 0.5) | 200 / 200 | 151100 / 3.04e+05 (BER 0.5) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 150108 / 3.01e+05 (BER 0.5) | 200 / 200 | 150107 / 3.01e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 152093 / 3.07e+05 (BER 0.5) | 200 / 200 | 152795 / 3.07e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 150828 / 3.04e+05 (BER 0.5) | 200 / 200 | 151332 / 3.04e+05 (BER 0.5) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 150133 / 3.01e+05 (BER 0.5) | 200 / 200 | 150118 / 3.01e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 306116 / 6.14e+05 (BER 0.5) | 200 / 200 | 306652 / 6.14e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 302734 / 6.08e+05 (BER 0.5) | 200 / 200 | 303089 / 6.08e+05 (BER 0.5) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 299053 / 6.02e+05 (BER 0.5) | 200 / 200 | 299884 / 6.02e+05 (BER 0.5) |
| low-bit k=1 at f16 | 0 / 200 | 76944 / 1.54e+05 (BER 0.5) | 200 / 200 | 77262 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153491 / 3.07e+05 (BER 0.5) | 200 / 200 | 154035 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 230880 / 4.61e+05 (BER 0.5) | 200 / 200 | 230436 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 307276 / 6.14e+05 (BER 0.5) | 200 / 200 | 307247 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 383849 / 7.68e+05 (BER 0.5) | 200 / 200 | 383913 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 460070 / 9.22e+05 (BER 0.5) | 200 / 200 | 460215 / 9.22e+05 (BER 0.5) |

**chroma | embedded | cosine | input `raw`** (11598 of 11600 vectors changed, direction by up to 4.7e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 163 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 161 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 159 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 172 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 161 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 158 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 155 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 163 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 163 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 160 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 164 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 165 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 156 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 164 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 164 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 162 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 158 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 165 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 158 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 155 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 159 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 159 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 150 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 158 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 160 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 169 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 167 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 164 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 155 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 62242 / 6.14e+05 (BER 0.1) | 162 / 200 | 67600 / 6.14e+05 (BER 0.11) |
| low-bit k=8 at f32 | 0 / 200 | 72125 / 1.23e+06 (BER 0.059) | 170 / 200 | 79075 / 1.23e+06 (BER 0.064) |
| low-bit k=12 at f32 | 0 / 200 | 65034 / 1.84e+06 (BER 0.035) | 151 / 200 | 73443 / 1.84e+06 (BER 0.04) |
| low-bit k=14 at f32 | 0 / 200 | 69868 / 2.15e+06 (BER 0.032) | 170 / 200 | 80520 / 2.15e+06 (BER 0.037) |
| low-bit k=16 at f32 | 0 / 200 | 76200 / 2.46e+06 (BER 0.031) | 178 / 200 | 81410 / 2.46e+06 (BER 0.033) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 167 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 165 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 164 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 1 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 179 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 176 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 171 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 164 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 170 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 173 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 167 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 171 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 166 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 172 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 169 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 174 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 165 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 176 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 1 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 165 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 175 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 181 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 173 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 165 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 177 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 165 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**chroma | embedded | cosine | input `unit`** (5426 of 11600 vectors changed, direction by up to 4.4e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 150 / 200 | — | 19 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 127 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 37 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 150 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 24 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 138 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 28 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 144 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 28 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 142 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 31 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 139 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 30 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 146 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 23 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 137 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 24 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 150 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 25 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 149 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 20 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 139 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 29 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 147 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 31 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 149 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 24 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 140 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 21 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 147 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 21 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 144 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 22 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 144 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 29 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 152 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 22 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 149 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 26 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 148 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 25 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 147 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 28 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 145 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 27 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 151 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 24 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 141 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 34 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 142 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 26 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 152 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 28 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 149 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 30 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 149 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 26 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 146 / 200 | 40273 / 6.14e+05 (BER 0.066) | 23 / 200 | 39515 / 6.14e+05 (BER 0.064) |
| low-bit k=8 at f32 | 149 / 200 | 49464 / 1.23e+06 (BER 0.04) | 27 / 200 | 50282 / 1.23e+06 (BER 0.041) |
| low-bit k=12 at f32 | 93 / 200 | 47332 / 1.84e+06 (BER 0.026) | 89 / 200 | 50381 / 1.84e+06 (BER 0.027) |
| low-bit k=14 at f32 | 35 / 200 | 45144 / 2.15e+06 (BER 0.021) | 162 / 200 | 47435 / 2.15e+06 (BER 0.022) |
| low-bit k=16 at f32 | 8 / 200 | 77707 / 2.46e+06 (BER 0.032) | 191 / 200 | 82448 / 2.46e+06 (BER 0.034) |
| arc eps=0.05 b=5 store=f16 naive | 46 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 87 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 52 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 97 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 59 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 89 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 49 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 95 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 52 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 92 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 48 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 95 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 117 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 2 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 121 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 1 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 58 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 88 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 129 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 134 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 1 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 56 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 99 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 128 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 2 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 116 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 1 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 38 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 105 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 116 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 6 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 125 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 1 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 47 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 99 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 17 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 162 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 19 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 170 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 6 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 189 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 2 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 194 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 1 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 196 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 198 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**lancedb | float16 column | cosine | input `raw`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**lancedb | float16 column | cosine | input `unit`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**qdrant-local | local mode | cosine | input `raw`** (normalised to unit length; 11600 of 11600 vectors changed, direction by up to 3.6e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 67 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 54 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 59 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 61 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 59 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 58 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 66 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 60 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 53 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 55 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 57 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 56 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 57 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 62 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 54 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 60 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 61 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 64 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 64 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 64 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 55 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 57 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 57 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 62 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 61 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 55 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 59 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 62 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 66 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307029 / 6.14e+05 (BER 0.5) | 69 / 200 | 306865 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614471 / 1.23e+06 (BER 0.5) | 69 / 200 | 614490 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922834 / 1.84e+06 (BER 0.5) | 70 / 200 | 922206 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075859 / 2.15e+06 (BER 0.5) | 62 / 200 | 1075847 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1229781 / 2.46e+06 (BER 0.5) | 79 / 200 | 1229846 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 47 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 57 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 56 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 45 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 38 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 52 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 44 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 48 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 50 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 44 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 44 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 46 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 42 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 58 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 46 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 56 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 41 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 45 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 76672 / 1.54e+05 (BER 0.5) | 44 / 200 | 76671 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153673 / 3.07e+05 (BER 0.5) | 46 / 200 | 153682 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 231052 / 4.61e+05 (BER 0.5) | 49 / 200 | 231056 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 307072 / 6.14e+05 (BER 0.5) | 46 / 200 | 307076 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 383892 / 7.68e+05 (BER 0.5) | 53 / 200 | 383891 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 459861 / 9.22e+05 (BER 0.5) | 54 / 200 | 459862 / 9.22e+05 (BER 0.5) |

**qdrant-local | local mode | cosine | input `unit`** (normalised to unit length for 3688 of 3689 vectors off unit norm; 5884 of 11600 vectors changed, direction by up to 2.9e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 178 / 200 | — | 12 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 191 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 6 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 183 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 6 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 189 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 7 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 179 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 14 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 184 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 13 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 182 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 12 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 190 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 5 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 182 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 9 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 174 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 10 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 177 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 11 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 175 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 15 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 184 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 9 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 178 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 9 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 174 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 17 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 178 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 8 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 175 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 13 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 160 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 13 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 178 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 5 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 177 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 8 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 150 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 11 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 155 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 9 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 163 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 8 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 124 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 13 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 131 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 10 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 115 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 9 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 94 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 17 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 81 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 21 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 85 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 24 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 139 / 200 | 86692 / 6.14e+05 (BER 0.14) | 11 / 200 | 78896 / 6.14e+05 (BER 0.13) |
| low-bit k=8 at f32 | 16 / 200 | 404615 / 1.23e+06 (BER 0.33) | 33 / 200 | 403603 / 1.23e+06 (BER 0.33) |
| low-bit k=12 at f32 | 0 / 200 | 715959 / 1.84e+06 (BER 0.39) | 49 / 200 | 715862 / 1.84e+06 (BER 0.39) |
| low-bit k=14 at f32 | 0 / 200 | 863415 / 2.15e+06 (BER 0.4) | 32 / 200 | 863782 / 2.15e+06 (BER 0.4) |
| low-bit k=16 at f32 | 0 / 200 | 1031416 / 2.46e+06 (BER 0.42) | 43 / 200 | 1031598 / 2.46e+06 (BER 0.42) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 29 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 22 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 1 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 38 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 34 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 44 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 1 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 38 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 129 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 28 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 138 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 23 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 36 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 125 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 13 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 125 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 17 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 30 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 102 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 21 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 104 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 8 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 29 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 81 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 19 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 69 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 25 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 27 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 20 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 38 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 0 / 200 | 11784 / 4.61e+05 (BER 0.026) | 42 / 200 | 11783 / 4.61e+05 (BER 0.026) |
| low-bit k=4 at f16 | 0 / 200 | 80700 / 6.14e+05 (BER 0.13) | 31 / 200 | 80691 / 6.14e+05 (BER 0.13) |
| low-bit k=5 at f16 | 0 / 200 | 172553 / 7.68e+05 (BER 0.22) | 37 / 200 | 172553 / 7.68e+05 (BER 0.22) |
| low-bit k=6 at f16 | 0 / 200 | 256127 / 9.22e+05 (BER 0.28) | 44 / 200 | 256128 / 9.22e+05 (BER 0.28) |

**qdrant | default (float32) | cosine | input `raw`** (normalised to unit length; 11600 of 11600 vectors changed, direction by up to 3.0e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 306861 / 6.14e+05 (BER 0.5) | 0 / 200 | 306861 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614654 / 1.23e+06 (BER 0.5) | 0 / 200 | 614654 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922569 / 1.84e+06 (BER 0.5) | 0 / 200 | 922569 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075724 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075724 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1229749 / 2.46e+06 (BER 0.5) | 0 / 200 | 1229749 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 76673 / 1.54e+05 (BER 0.5) | 0 / 200 | 76673 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153673 / 3.07e+05 (BER 0.5) | 0 / 200 | 153673 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 231053 / 4.61e+05 (BER 0.5) | 0 / 200 | 231053 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 307066 / 6.14e+05 (BER 0.5) | 0 / 200 | 307066 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 383889 / 7.68e+05 (BER 0.5) | 0 / 200 | 383889 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 459863 / 9.22e+05 (BER 0.5) | 0 / 200 | 459863 / 9.22e+05 (BER 0.5) |

**qdrant | default (float32) | cosine | input `unit`** (normalised to unit length; 3821 of 11600 vectors changed, direction by up to 3.1e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 200 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 200 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 200 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 200 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 200 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 200 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 200 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 200 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 200 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 200 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 197 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 196 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=8 at f32 | 113 / 200 | 219594 / 1.23e+06 (BER 0.18) | 0 / 200 | 219594 / 1.23e+06 (BER 0.18) |
| low-bit k=12 at f32 | 8 / 200 | 700908 / 1.84e+06 (BER 0.38) | 0 / 200 | 700908 / 1.84e+06 (BER 0.38) |
| low-bit k=14 at f32 | 2 / 200 | 860236 / 2.15e+06 (BER 0.4) | 0 / 200 | 860236 / 2.15e+06 (BER 0.4) |
| low-bit k=16 at f32 | 0 / 200 | 1031465 / 2.46e+06 (BER 0.42) | 0 / 200 | 1031465 / 2.46e+06 (BER 0.42) |
| arc eps=0.05 b=5 store=f16 naive | 4 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 2 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 7 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 8 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 7 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 10 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 8 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 6 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 5 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 5 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 1 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 0 / 200 | 11785 / 4.61e+05 (BER 0.026) | 0 / 200 | 11785 / 4.61e+05 (BER 0.026) |
| low-bit k=4 at f16 | 0 / 200 | 80701 / 6.14e+05 (BER 0.13) | 0 / 200 | 80701 / 6.14e+05 (BER 0.13) |
| low-bit k=5 at f16 | 0 / 200 | 172559 / 7.68e+05 (BER 0.22) | 0 / 200 | 172559 / 7.68e+05 (BER 0.22) |
| low-bit k=6 at f16 | 0 / 200 | 256131 / 9.22e+05 (BER 0.28) | 0 / 200 | 256131 / 9.22e+05 (BER 0.28) |

**qdrant | scalar int8 quantization | cosine | input `raw`** (normalised to unit length; 11600 of 11600 vectors changed, direction by up to 3.0e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 306861 / 6.14e+05 (BER 0.5) | 0 / 200 | 306861 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614654 / 1.23e+06 (BER 0.5) | 0 / 200 | 614654 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922569 / 1.84e+06 (BER 0.5) | 0 / 200 | 922569 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075724 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075724 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1229749 / 2.46e+06 (BER 0.5) | 0 / 200 | 1229749 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 76673 / 1.54e+05 (BER 0.5) | 0 / 200 | 76673 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153673 / 3.07e+05 (BER 0.5) | 0 / 200 | 153673 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 231053 / 4.61e+05 (BER 0.5) | 0 / 200 | 231053 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 307066 / 6.14e+05 (BER 0.5) | 0 / 200 | 307066 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 383889 / 7.68e+05 (BER 0.5) | 0 / 200 | 383889 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 459863 / 9.22e+05 (BER 0.5) | 0 / 200 | 459863 / 9.22e+05 (BER 0.5) |

**qdrant | scalar int8 quantization | cosine | input `unit`** (normalised to unit length; 3821 of 11600 vectors changed, direction by up to 3.1e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 200 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 200 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 200 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 200 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 200 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 200 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 200 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 200 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 200 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 200 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 197 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 196 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=8 at f32 | 113 / 200 | 219594 / 1.23e+06 (BER 0.18) | 0 / 200 | 219594 / 1.23e+06 (BER 0.18) |
| low-bit k=12 at f32 | 8 / 200 | 700908 / 1.84e+06 (BER 0.38) | 0 / 200 | 700908 / 1.84e+06 (BER 0.38) |
| low-bit k=14 at f32 | 2 / 200 | 860236 / 2.15e+06 (BER 0.4) | 0 / 200 | 860236 / 2.15e+06 (BER 0.4) |
| low-bit k=16 at f32 | 0 / 200 | 1031465 / 2.46e+06 (BER 0.42) | 0 / 200 | 1031465 / 2.46e+06 (BER 0.42) |
| arc eps=0.05 b=5 store=f16 naive | 4 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 2 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 7 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 8 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 7 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 10 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 8 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 6 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 5 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 5 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 1 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 0 / 200 | 11785 / 4.61e+05 (BER 0.026) | 0 / 200 | 11785 / 4.61e+05 (BER 0.026) |
| low-bit k=4 at f16 | 0 / 200 | 80701 / 6.14e+05 (BER 0.13) | 0 / 200 | 80701 / 6.14e+05 (BER 0.13) |
| low-bit k=5 at f16 | 0 / 200 | 172559 / 7.68e+05 (BER 0.22) | 0 / 200 | 172559 / 7.68e+05 (BER 0.22) |
| low-bit k=6 at f16 | 0 / 200 | 256131 / 9.22e+05 (BER 0.28) | 0 / 200 | 256131 / 9.22e+05 (BER 0.28) |

**qdrant | datatype float16 | dot | input `raw`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**qdrant | datatype float16 | dot | input `unit`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**qdrant | datatype float16 | cosine | input `raw`** (normalised to unit length; returned on the float16 grid; 11600 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173779 / 7.68e+05 (BER 0.23) | 0 / 200 | 173779 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171488 / 7.60e+05 (BER 0.23) | 0 / 200 | 171488 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182549 / 7.52e+05 (BER 0.24) | 0 / 200 | 182549 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 99399 / 7.68e+05 (BER 0.13) | 0 / 200 | 99399 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98322 / 7.60e+05 (BER 0.13) | 0 / 200 | 98322 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107876 / 7.52e+05 (BER 0.14) | 0 / 200 | 107876 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 36 / 5.26e+05 (BER 6.8e-05) | 0 / 200 | 36 / 5.26e+05 (BER 6.8e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1074836 / 2.15e+06 (BER 0.5) | 0 / 200 | 1074836 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1229053 / 2.46e+06 (BER 0.5) | 0 / 200 | 1229053 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 65 / 3.76e+05 (BER 0.00017) | 0 / 200 | 65 / 3.76e+05 (BER 0.00017) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 61 / 5.26e+05 (BER 0.00012) | 0 / 200 | 61 / 5.26e+05 (BER 0.00012) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 76673 / 1.54e+05 (BER 0.5) | 0 / 200 | 76673 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153673 / 3.07e+05 (BER 0.5) | 0 / 200 | 153673 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 231053 / 4.61e+05 (BER 0.5) | 0 / 200 | 231053 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 307066 / 6.14e+05 (BER 0.5) | 0 / 200 | 307066 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 383889 / 7.68e+05 (BER 0.5) | 0 / 200 | 383889 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 459863 / 9.22e+05 (BER 0.5) | 0 / 200 | 459863 / 9.22e+05 (BER 0.5) |

**qdrant | datatype float16 | cosine | input `unit`** (normalised to unit length for 25 of 3689 vectors off unit norm; returned on the float16 grid; 7215 of 11600 vectors changed, direction by up to 3.1e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075253 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075253 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1135805 / 2.46e+06 (BER 0.46) | 0 / 200 | 1135805 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 178 / 200 | 11785 / 4.61e+05 (BER 0.026) | 0 / 200 | 11785 / 4.61e+05 (BER 0.026) |
| low-bit k=4 at f16 | 111 / 200 | 80701 / 6.14e+05 (BER 0.13) | 0 / 200 | 80701 / 6.14e+05 (BER 0.13) |
| low-bit k=5 at f16 | 60 / 200 | 172559 / 7.68e+05 (BER 0.22) | 0 / 200 | 172559 / 7.68e+05 (BER 0.22) |
| low-bit k=6 at f16 | 36 / 200 | 256131 / 9.22e+05 (BER 0.28) | 0 / 200 | 256131 / 9.22e+05 (BER 0.28) |

**qdrant | datatype turbo8 | dot | input `raw`** (11600 of 11600 vectors changed, direction by up to 1.1e-02)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 35 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 3539 / 2.60e+04 (BER 0.14) | 52 / 200 | 3539 / 2.60e+04 (BER 0.14) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 13478 / 1.02e+05 (BER 0.13) | 34 / 200 | 13478 / 1.02e+05 (BER 0.13) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 28012 / 2.04e+05 (BER 0.14) | 53 / 200 | 28012 / 2.04e+05 (BER 0.14) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 104445 / 7.68e+05 (BER 0.14) | 32 / 200 | 104445 / 7.68e+05 (BER 0.14) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 369711 / 7.68e+05 (BER 0.48) | 39 / 200 | 369716 / 7.68e+05 (BER 0.48) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 365855 / 7.60e+05 (BER 0.48) | 38 / 200 | 365854 / 7.60e+05 (BER 0.48) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 361937 / 7.52e+05 (BER 0.48) | 37 / 200 | 361938 / 7.52e+05 (BER 0.48) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 331181 / 7.68e+05 (BER 0.43) | 37 / 200 | 331179 / 7.68e+05 (BER 0.43) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 327760 / 7.60e+05 (BER 0.43) | 35 / 200 | 327758 / 7.60e+05 (BER 0.43) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 324663 / 7.52e+05 (BER 0.43) | 39 / 200 | 324662 / 7.52e+05 (BER 0.43) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 98237 / 3.84e+05 (BER 0.26) | 40 / 200 | 98237 / 3.84e+05 (BER 0.26) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 96754 / 3.80e+05 (BER 0.25) | 30 / 200 | 96754 / 3.80e+05 (BER 0.25) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 95508 / 3.76e+05 (BER 0.25) | 31 / 200 | 95508 / 3.76e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 103657 / 5.38e+05 (BER 0.19) | 46 / 200 | 103657 / 5.38e+05 (BER 0.19) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 102801 / 5.32e+05 (BER 0.19) | 43 / 200 | 102801 / 5.32e+05 (BER 0.19) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 101411 / 5.26e+05 (BER 0.19) | 42 / 200 | 101411 / 5.26e+05 (BER 0.19) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 74561 / 1.54e+05 (BER 0.49) | 35 / 200 | 74561 / 1.54e+05 (BER 0.49) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 73240 / 1.52e+05 (BER 0.48) | 37 / 200 | 73240 / 1.52e+05 (BER 0.48) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 72699 / 1.50e+05 (BER 0.48) | 45 / 200 | 72699 / 1.50e+05 (BER 0.48) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 99858 / 3.07e+05 (BER 0.33) | 42 / 200 | 99858 / 3.07e+05 (BER 0.33) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 98881 / 3.04e+05 (BER 0.33) | 50 / 200 | 98881 / 3.04e+05 (BER 0.33) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 98917 / 3.01e+05 (BER 0.33) | 34 / 200 | 98917 / 3.01e+05 (BER 0.33) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 39135 / 3.07e+05 (BER 0.13) | 31 / 200 | 39135 / 3.07e+05 (BER 0.13) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 38597 / 3.04e+05 (BER 0.13) | 38 / 200 | 38597 / 3.04e+05 (BER 0.13) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 38880 / 3.01e+05 (BER 0.13) | 47 / 200 | 38880 / 3.01e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 78056 / 6.14e+05 (BER 0.13) | 45 / 200 | 78056 / 6.14e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 77163 / 6.08e+05 (BER 0.13) | 40 / 200 | 77163 / 6.08e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 77597 / 6.02e+05 (BER 0.13) | 44 / 200 | 77597 / 6.02e+05 (BER 0.13) |
| low-bit k=4 at f32 | 0 / 200 | 307501 / 6.14e+05 (BER 0.5) | 36 / 200 | 307437 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614494 / 1.23e+06 (BER 0.5) | 28 / 200 | 614299 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922418 / 1.84e+06 (BER 0.5) | 38 / 200 | 922138 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075014 / 2.15e+06 (BER 0.5) | 38 / 200 | 1074742 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1229374 / 2.46e+06 (BER 0.5) | 32 / 200 | 1229787 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 98392 / 3.84e+05 (BER 0.26) | 31 / 200 | 98392 / 3.84e+05 (BER 0.26) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 96968 / 3.80e+05 (BER 0.26) | 29 / 200 | 96968 / 3.80e+05 (BER 0.26) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 95783 / 3.76e+05 (BER 0.25) | 35 / 200 | 95783 / 3.76e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 103868 / 5.38e+05 (BER 0.19) | 38 / 200 | 103869 / 5.38e+05 (BER 0.19) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 102116 / 5.32e+05 (BER 0.19) | 39 / 200 | 102116 / 5.32e+05 (BER 0.19) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 100975 / 5.26e+05 (BER 0.19) | 32 / 200 | 100975 / 5.26e+05 (BER 0.19) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 74166 / 1.54e+05 (BER 0.48) | 37 / 200 | 74166 / 1.54e+05 (BER 0.48) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 73322 / 1.52e+05 (BER 0.48) | 37 / 200 | 73322 / 1.52e+05 (BER 0.48) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 72411 / 1.50e+05 (BER 0.48) | 37 / 200 | 72411 / 1.50e+05 (BER 0.48) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 99864 / 3.07e+05 (BER 0.33) | 33 / 200 | 99864 / 3.07e+05 (BER 0.33) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 98820 / 3.04e+05 (BER 0.33) | 40 / 200 | 98820 / 3.04e+05 (BER 0.33) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 98659 / 3.01e+05 (BER 0.33) | 44 / 200 | 98659 / 3.01e+05 (BER 0.33) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 39199 / 3.07e+05 (BER 0.13) | 46 / 200 | 39199 / 3.07e+05 (BER 0.13) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 38876 / 3.04e+05 (BER 0.13) | 30 / 200 | 38876 / 3.04e+05 (BER 0.13) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 39194 / 3.01e+05 (BER 0.13) | 42 / 200 | 39195 / 3.01e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 78054 / 6.14e+05 (BER 0.13) | 39 / 200 | 78053 / 6.14e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 77769 / 6.08e+05 (BER 0.13) | 42 / 200 | 77769 / 6.08e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 77515 / 6.02e+05 (BER 0.13) | 35 / 200 | 77515 / 6.02e+05 (BER 0.13) |
| low-bit k=1 at f16 | 0 / 200 | 76788 / 1.54e+05 (BER 0.5) | 41 / 200 | 76787 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153887 / 3.07e+05 (BER 0.5) | 42 / 200 | 153891 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 230184 / 4.61e+05 (BER 0.5) | 40 / 200 | 230185 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 306591 / 6.14e+05 (BER 0.5) | 49 / 200 | 306596 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 375455 / 7.68e+05 (BER 0.49) | 42 / 200 | 375457 / 7.68e+05 (BER 0.49) |
| low-bit k=6 at f16 | 0 / 200 | 431340 / 9.22e+05 (BER 0.47) | 40 / 200 | 431337 / 9.22e+05 (BER 0.47) |

**qdrant | datatype turbo8 | dot | input `unit`** (11600 of 11600 vectors changed, direction by up to 1.1e-02)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 44 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 3636 / 2.60e+04 (BER 0.14) | 36 / 200 | 3636 / 2.60e+04 (BER 0.14) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 13604 / 1.02e+05 (BER 0.13) | 36 / 200 | 13604 / 1.02e+05 (BER 0.13) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 28139 / 2.04e+05 (BER 0.14) | 32 / 200 | 28139 / 2.04e+05 (BER 0.14) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 103414 / 7.68e+05 (BER 0.13) | 31 / 200 | 103414 / 7.68e+05 (BER 0.13) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 369937 / 7.68e+05 (BER 0.48) | 40 / 200 | 369936 / 7.68e+05 (BER 0.48) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 365952 / 7.60e+05 (BER 0.48) | 36 / 200 | 365952 / 7.60e+05 (BER 0.48) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 361402 / 7.52e+05 (BER 0.48) | 37 / 200 | 361402 / 7.52e+05 (BER 0.48) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 330882 / 7.68e+05 (BER 0.43) | 38 / 200 | 330881 / 7.68e+05 (BER 0.43) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 327316 / 7.60e+05 (BER 0.43) | 42 / 200 | 327316 / 7.60e+05 (BER 0.43) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 324425 / 7.52e+05 (BER 0.43) | 24 / 200 | 324427 / 7.52e+05 (BER 0.43) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 98171 / 3.84e+05 (BER 0.26) | 34 / 200 | 98171 / 3.84e+05 (BER 0.26) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 97120 / 3.80e+05 (BER 0.26) | 27 / 200 | 97120 / 3.80e+05 (BER 0.26) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 95910 / 3.76e+05 (BER 0.26) | 31 / 200 | 95910 / 3.76e+05 (BER 0.26) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 103429 / 5.38e+05 (BER 0.19) | 25 / 200 | 103429 / 5.38e+05 (BER 0.19) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 102504 / 5.32e+05 (BER 0.19) | 42 / 200 | 102504 / 5.32e+05 (BER 0.19) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 101043 / 5.26e+05 (BER 0.19) | 38 / 200 | 101043 / 5.26e+05 (BER 0.19) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 74077 / 1.54e+05 (BER 0.48) | 32 / 200 | 74077 / 1.54e+05 (BER 0.48) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 73746 / 1.52e+05 (BER 0.49) | 35 / 200 | 73746 / 1.52e+05 (BER 0.49) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 73123 / 1.50e+05 (BER 0.49) | 36 / 200 | 73123 / 1.50e+05 (BER 0.49) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 99798 / 3.07e+05 (BER 0.32) | 37 / 200 | 99798 / 3.07e+05 (BER 0.32) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 99100 / 3.04e+05 (BER 0.33) | 27 / 200 | 99100 / 3.04e+05 (BER 0.33) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 98719 / 3.01e+05 (BER 0.33) | 27 / 200 | 98720 / 3.01e+05 (BER 0.33) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 38910 / 3.07e+05 (BER 0.13) | 43 / 200 | 38910 / 3.07e+05 (BER 0.13) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 38962 / 3.04e+05 (BER 0.13) | 43 / 200 | 38962 / 3.04e+05 (BER 0.13) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 39238 / 3.01e+05 (BER 0.13) | 34 / 200 | 39238 / 3.01e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 77880 / 6.14e+05 (BER 0.13) | 45 / 200 | 77880 / 6.14e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 77683 / 6.08e+05 (BER 0.13) | 29 / 200 | 77683 / 6.08e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 77579 / 6.02e+05 (BER 0.13) | 38 / 200 | 77579 / 6.02e+05 (BER 0.13) |
| low-bit k=4 at f32 | 0 / 200 | 306963 / 6.14e+05 (BER 0.5) | 44 / 200 | 307182 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614239 / 1.23e+06 (BER 0.5) | 35 / 200 | 614234 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922234 / 1.84e+06 (BER 0.5) | 36 / 200 | 922743 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1074799 / 2.15e+06 (BER 0.5) | 39 / 200 | 1074887 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1229221 / 2.46e+06 (BER 0.5) | 34 / 200 | 1229211 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 98001 / 3.84e+05 (BER 0.26) | 35 / 200 | 98001 / 3.84e+05 (BER 0.26) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 96700 / 3.80e+05 (BER 0.25) | 35 / 200 | 96700 / 3.80e+05 (BER 0.25) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 95492 / 3.76e+05 (BER 0.25) | 35 / 200 | 95492 / 3.76e+05 (BER 0.25) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 103642 / 5.38e+05 (BER 0.19) | 40 / 200 | 103642 / 5.38e+05 (BER 0.19) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 102395 / 5.32e+05 (BER 0.19) | 41 / 200 | 102395 / 5.32e+05 (BER 0.19) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 100719 / 5.26e+05 (BER 0.19) | 42 / 200 | 100719 / 5.26e+05 (BER 0.19) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 74137 / 1.54e+05 (BER 0.48) | 29 / 200 | 74137 / 1.54e+05 (BER 0.48) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 73431 / 1.52e+05 (BER 0.48) | 42 / 200 | 73431 / 1.52e+05 (BER 0.48) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 72814 / 1.50e+05 (BER 0.48) | 35 / 200 | 72814 / 1.50e+05 (BER 0.48) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 100063 / 3.07e+05 (BER 0.33) | 43 / 200 | 100063 / 3.07e+05 (BER 0.33) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 98953 / 3.04e+05 (BER 0.33) | 33 / 200 | 98953 / 3.04e+05 (BER 0.33) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 98599 / 3.01e+05 (BER 0.33) | 41 / 200 | 98599 / 3.01e+05 (BER 0.33) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 39338 / 3.07e+05 (BER 0.13) | 53 / 200 | 39338 / 3.07e+05 (BER 0.13) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 38944 / 3.04e+05 (BER 0.13) | 37 / 200 | 38944 / 3.04e+05 (BER 0.13) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 39182 / 3.01e+05 (BER 0.13) | 45 / 200 | 39182 / 3.01e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 78397 / 6.14e+05 (BER 0.13) | 38 / 200 | 78397 / 6.14e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 77477 / 6.08e+05 (BER 0.13) | 42 / 200 | 77477 / 6.08e+05 (BER 0.13) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 77438 / 6.02e+05 (BER 0.13) | 37 / 200 | 77438 / 6.02e+05 (BER 0.13) |
| low-bit k=1 at f16 | 0 / 200 | 76976 / 1.54e+05 (BER 0.5) | 39 / 200 | 76974 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153640 / 3.07e+05 (BER 0.5) | 28 / 200 | 153642 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 230182 / 4.61e+05 (BER 0.5) | 28 / 200 | 230181 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 306055 / 6.14e+05 (BER 0.5) | 36 / 200 | 306056 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 374976 / 7.68e+05 (BER 0.49) | 31 / 200 | 374975 / 7.68e+05 (BER 0.49) |
| low-bit k=6 at f16 | 0 / 200 | 430299 / 9.22e+05 (BER 0.47) | 35 / 200 | 430303 / 9.22e+05 (BER 0.47) |

**qdrant-rest | default (float32) | cosine | input `raw`** (normalised to unit length; 11600 of 11600 vectors changed, direction by up to 4.0e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 306861 / 6.14e+05 (BER 0.5) | 0 / 200 | 306861 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614654 / 1.23e+06 (BER 0.5) | 0 / 200 | 614654 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922569 / 1.84e+06 (BER 0.5) | 0 / 200 | 922569 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075724 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075724 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1229749 / 2.46e+06 (BER 0.5) | 0 / 200 | 1229749 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 76675 / 1.54e+05 (BER 0.5) | 0 / 200 | 76675 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153681 / 3.07e+05 (BER 0.5) | 0 / 200 | 153681 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 231059 / 4.61e+05 (BER 0.5) | 0 / 200 | 231059 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 307068 / 6.14e+05 (BER 0.5) | 0 / 200 | 307068 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 383892 / 7.68e+05 (BER 0.5) | 0 / 200 | 383892 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 459861 / 9.22e+05 (BER 0.5) | 0 / 200 | 459861 / 9.22e+05 (BER 0.5) |

**qdrant-rest | default (float32) | cosine | input `unit`** (normalised to unit length for 3688 of 3689 vectors off unit norm; 3821 of 11600 vectors changed, direction by up to 3.8e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 200 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 200 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 200 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 200 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 200 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 200 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 200 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 200 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 200 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 200 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 197 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 196 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=8 at f32 | 113 / 200 | 219594 / 1.23e+06 (BER 0.18) | 0 / 200 | 219594 / 1.23e+06 (BER 0.18) |
| low-bit k=12 at f32 | 8 / 200 | 700908 / 1.84e+06 (BER 0.38) | 0 / 200 | 700908 / 1.84e+06 (BER 0.38) |
| low-bit k=14 at f32 | 2 / 200 | 860236 / 2.15e+06 (BER 0.4) | 0 / 200 | 860236 / 2.15e+06 (BER 0.4) |
| low-bit k=16 at f32 | 0 / 200 | 1031465 / 2.46e+06 (BER 0.42) | 0 / 200 | 1031465 / 2.46e+06 (BER 0.42) |
| arc eps=0.05 b=5 store=f16 naive | 4 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 2 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 7 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 8 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 7 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 10 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 8 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 6 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 5 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 5 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 1 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 0 / 200 | 11772 / 4.61e+05 (BER 0.026) | 0 / 200 | 11772 / 4.61e+05 (BER 0.026) |
| low-bit k=4 at f16 | 0 / 200 | 80709 / 6.14e+05 (BER 0.13) | 0 / 200 | 80709 / 6.14e+05 (BER 0.13) |
| low-bit k=5 at f16 | 0 / 200 | 172554 / 7.68e+05 (BER 0.22) | 0 / 200 | 172554 / 7.68e+05 (BER 0.22) |
| low-bit k=6 at f16 | 0 / 200 | 256130 / 9.22e+05 (BER 0.28) | 0 / 200 | 256130 / 9.22e+05 (BER 0.28) |

**pgvector | halfvec column | cosine | input `raw`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**pgvector | halfvec column | cosine | input `unit`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**redis | hash, FLAT FLOAT16 | cosine | input `raw`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**redis | hash, FLAT FLOAT16 | cosine | input `unit`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**chroma-http | server | cosine | input `raw`** (11595 of 11600 vectors changed, direction by up to 5.1e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 159 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 159 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 158 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 161 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 154 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 164 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 167 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 155 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 168 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 168 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 158 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 159 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 162 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 164 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 158 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 167 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 169 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 163 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 164 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 164 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 162 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 161 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 163 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 170 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 168 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 169 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 159 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 160 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 154 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 64352 / 6.14e+05 (BER 0.1) | 160 / 200 | 67966 / 6.14e+05 (BER 0.11) |
| low-bit k=8 at f32 | 0 / 200 | 67137 / 1.23e+06 (BER 0.055) | 154 / 200 | 75331 / 1.23e+06 (BER 0.061) |
| low-bit k=12 at f32 | 0 / 200 | 68021 / 1.84e+06 (BER 0.037) | 158 / 200 | 75350 / 1.84e+06 (BER 0.041) |
| low-bit k=14 at f32 | 0 / 200 | 68986 / 2.15e+06 (BER 0.032) | 164 / 200 | 75641 / 2.15e+06 (BER 0.035) |
| low-bit k=16 at f32 | 0 / 200 | 67486 / 2.46e+06 (BER 0.027) | 163 / 200 | 77071 / 2.46e+06 (BER 0.031) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 179 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 168 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 175 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 1 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 149 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 1 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 162 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 162 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 1 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 163 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 156 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 164 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 160 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 170 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 159 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 163 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 166 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 170 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 1 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 167 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 166 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 1 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 175 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 161 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 159 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 166 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 173 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 164 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 165 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**chroma-http | server | cosine | input `unit`** (5436 of 11600 vectors changed, direction by up to 5.1e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 135 / 200 | — | 29 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 147 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 27 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 145 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 23 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 153 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 22 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 137 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 23 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 134 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 30 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 149 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 16 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 125 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 31 / 200 | 1 / 7.52e+05 (BER 1.3e-06) |
| arc eps=0.02 b=10 store=f32 naive | 134 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 31 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 137 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 27 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 116 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 35 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 134 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 22 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 141 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 23 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 143 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 16 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 147 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 25 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 146 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 28 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 131 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 22 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 146 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 22 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 148 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 23 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 135 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 26 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 141 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 26 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 136 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 28 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 141 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 25 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 136 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 26 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 143 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 26 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 157 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 23 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 146 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 27 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 147 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 23 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 147 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 28 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 144 / 200 | 33898 / 6.14e+05 (BER 0.055) | 27 / 200 | 33023 / 6.14e+05 (BER 0.054) |
| low-bit k=8 at f32 | 157 / 200 | 43475 / 1.23e+06 (BER 0.035) | 15 / 200 | 43712 / 1.23e+06 (BER 0.036) |
| low-bit k=12 at f32 | 97 / 200 | 43012 / 1.84e+06 (BER 0.023) | 86 / 200 | 44682 / 1.84e+06 (BER 0.024) |
| low-bit k=14 at f32 | 32 / 200 | 44118 / 2.15e+06 (BER 0.021) | 164 / 200 | 46749 / 2.15e+06 (BER 0.022) |
| low-bit k=16 at f32 | 5 / 200 | 77024 / 2.46e+06 (BER 0.031) | 194 / 200 | 78303 / 2.46e+06 (BER 0.032) |
| arc eps=0.05 b=5 store=f16 naive | 46 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 92 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 58 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 85 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 49 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 87 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 52 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 79 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 49 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 99 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 42 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 105 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 153 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 5 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 150 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 4 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 51 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 94 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 138 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 3 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 144 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 7 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 62 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 87 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 136 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 11 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 134 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 10 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 45 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 111 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 123 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 15 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 128 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 24 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 49 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 96 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 22 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 151 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 10 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 172 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 6 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 191 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 3 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 192 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 1 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 196 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 1 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 197 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**milvus | FLOAT16_VECTOR, FLAT | cosine | input `raw`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) | 0 / 200 | 173404 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) | 0 / 200 | 171591 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) | 0 / 200 | 182403 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) | 0 / 200 | 100125 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) | 0 / 200 | 98363 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) | 0 / 200 | 107482 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**milvus | FLOAT16_VECTOR, FLAT | cosine | input `unit`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) | 0 / 200 | 173644 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) | 0 / 200 | 171191 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) | 0 / 200 | 99511 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) | 0 / 200 | 98307 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) | 0 / 200 | 107390 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**opensearch | faiss HNSW | cosine | input `raw`** (normalised to unit length; 11600 of 11600 vectors changed, direction by up to 4.2e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307000 / 6.14e+05 (BER 0.5) | 0 / 200 | 307000 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614331 / 1.23e+06 (BER 0.5) | 0 / 200 | 614331 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922612 / 1.84e+06 (BER 0.5) | 0 / 200 | 922612 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075856 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075856 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1229844 / 2.46e+06 (BER 0.5) | 0 / 200 | 1229844 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 76675 / 1.54e+05 (BER 0.5) | 0 / 200 | 76675 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153682 / 3.07e+05 (BER 0.5) | 0 / 200 | 153682 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 231059 / 4.61e+05 (BER 0.5) | 0 / 200 | 231059 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 307061 / 6.14e+05 (BER 0.5) | 0 / 200 | 307061 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 383894 / 7.68e+05 (BER 0.5) | 0 / 200 | 383894 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 459863 / 9.22e+05 (BER 0.5) | 0 / 200 | 459863 / 9.22e+05 (BER 0.5) |

**opensearch | faiss HNSW | cosine | input `unit`** (normalised to unit length for 1019 of 3689 vectors off unit norm; 1019 of 11600 vectors changed, direction by up to 3.6e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 200 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 200 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 200 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 200 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 200 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 200 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 200 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 200 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 200 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 200 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=8 at f32 | 200 / 200 | 0 / 1.23e+06 (BER < 2.4e-06) | 0 / 200 | 0 / 1.23e+06 (BER < 2.4e-06) |
| low-bit k=12 at f32 | 200 / 200 | 0 / 1.84e+06 (BER < 1.6e-06) | 0 / 200 | 0 / 1.84e+06 (BER < 1.6e-06) |
| low-bit k=14 at f32 | 169 / 200 | 153612 / 2.15e+06 (BER 0.071) | 0 / 200 | 153612 / 2.15e+06 (BER 0.071) |
| low-bit k=16 at f32 | 44 / 200 | 838181 / 2.46e+06 (BER 0.34) | 0 / 200 | 838181 / 2.46e+06 (BER 0.34) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 167 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 101 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 54 / 200 | 11774 / 4.61e+05 (BER 0.026) | 0 / 200 | 11774 / 4.61e+05 (BER 0.026) |
| low-bit k=4 at f16 | 28 / 200 | 80706 / 6.14e+05 (BER 0.13) | 0 / 200 | 80706 / 6.14e+05 (BER 0.13) |
| low-bit k=5 at f16 | 10 / 200 | 172540 / 7.68e+05 (BER 0.22) | 0 / 200 | 172540 / 7.68e+05 (BER 0.22) |
| low-bit k=6 at f16 | 8 / 200 | 256130 / 9.22e+05 (BER 0.28) | 0 / 200 | 256130 / 9.22e+05 (BER 0.28) |

**opensearch | on_disk mode (32x) | cosine | input `raw`** (normalised to unit length; 11600 of 11600 vectors changed, direction by up to 4.2e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307000 / 6.14e+05 (BER 0.5) | 0 / 200 | 307000 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614331 / 1.23e+06 (BER 0.5) | 0 / 200 | 614331 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922612 / 1.84e+06 (BER 0.5) | 0 / 200 | 922612 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075856 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075856 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1229844 / 2.46e+06 (BER 0.5) | 0 / 200 | 1229844 / 2.46e+06 (BER 0.5) |
| arc eps=0.05 b=5 store=f16 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 0 / 200 | 76675 / 1.54e+05 (BER 0.5) | 0 / 200 | 76675 / 1.54e+05 (BER 0.5) |
| low-bit k=2 at f16 | 0 / 200 | 153682 / 3.07e+05 (BER 0.5) | 0 / 200 | 153682 / 3.07e+05 (BER 0.5) |
| low-bit k=3 at f16 | 0 / 200 | 231059 / 4.61e+05 (BER 0.5) | 0 / 200 | 231059 / 4.61e+05 (BER 0.5) |
| low-bit k=4 at f16 | 0 / 200 | 307061 / 6.14e+05 (BER 0.5) | 0 / 200 | 307061 / 6.14e+05 (BER 0.5) |
| low-bit k=5 at f16 | 0 / 200 | 383894 / 7.68e+05 (BER 0.5) | 0 / 200 | 383894 / 7.68e+05 (BER 0.5) |
| low-bit k=6 at f16 | 0 / 200 | 459863 / 9.22e+05 (BER 0.5) | 0 / 200 | 459863 / 9.22e+05 (BER 0.5) |

**opensearch | on_disk mode (32x) | cosine | input `unit`** (normalised to unit length for 1019 of 3689 vectors off unit norm; 1019 of 11600 vectors changed, direction by up to 3.6e-08)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 200 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 200 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 200 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 200 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 skip | 200 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 protect | 200 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.02 b=10 store=f32 naive | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 skip | 200 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.60e+05 (BER < 3.9e-06) |
| arc eps=0.02 b=10 store=f32 protect | 200 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) | 0 / 200 | 0 / 7.52e+05 (BER < 4.0e-06) |
| arc eps=0.05 b=5 store=f32 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 200 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) | 0 / 200 | 0 / 3.76e+05 (BER < 8.0e-06) |
| arc eps=0.2 b=7 store=f32 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 200 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) | 0 / 200 | 0 / 5.26e+05 (BER < 5.7e-06) |
| qim delta=0.005 M=2 store=f32 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=8 at f32 | 200 / 200 | 0 / 1.23e+06 (BER < 2.4e-06) | 0 / 200 | 0 / 1.23e+06 (BER < 2.4e-06) |
| low-bit k=12 at f32 | 200 / 200 | 0 / 1.84e+06 (BER < 1.6e-06) | 0 / 200 | 0 / 1.84e+06 (BER < 1.6e-06) |
| low-bit k=14 at f32 | 169 / 200 | 153612 / 2.15e+06 (BER 0.071) | 0 / 200 | 153612 / 2.15e+06 (BER 0.071) |
| low-bit k=16 at f32 | 44 / 200 | 838181 / 2.46e+06 (BER 0.34) | 0 / 200 | 838181 / 2.46e+06 (BER 0.34) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 167 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 101 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 54 / 200 | 11774 / 4.61e+05 (BER 0.026) | 0 / 200 | 11774 / 4.61e+05 (BER 0.026) |
| low-bit k=4 at f16 | 28 / 200 | 80706 / 6.14e+05 (BER 0.13) | 0 / 200 | 80706 / 6.14e+05 (BER 0.13) |
| low-bit k=5 at f16 | 10 / 200 | 172540 / 7.68e+05 (BER 0.22) | 0 / 200 | 172540 / 7.68e+05 (BER 0.22) |
| low-bit k=6 at f16 | 8 / 200 | 256130 / 9.22e+05 (BER 0.28) | 0 / 200 | 256130 / 9.22e+05 (BER 0.28) |

**opensearch | faiss HNSW, half_float data type | l2 | input `raw`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173405 / 7.68e+05 (BER 0.23) | 0 / 200 | 173405 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171588 / 7.60e+05 (BER 0.23) | 0 / 200 | 171588 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182407 / 7.52e+05 (BER 0.24) | 0 / 200 | 182407 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 100120 / 7.68e+05 (BER 0.13) | 0 / 200 | 100120 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98362 / 7.60e+05 (BER 0.13) | 0 / 200 | 98362 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107481 / 7.52e+05 (BER 0.14) | 0 / 200 | 107481 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) | 0 / 200 | 23 / 3.76e+05 (BER 6.1e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) | 0 / 200 | 31 / 5.26e+05 (BER 5.9e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) | 0 / 200 | 307427 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) | 0 / 200 | 614325 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) | 0 / 200 | 922264 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075031 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) | 0 / 200 | 1132143 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 28 / 3.76e+05 (BER 7.4e-05) | 0 / 200 | 28 / 3.76e+05 (BER 7.4e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 41 / 5.26e+05 (BER 7.8e-05) | 0 / 200 | 41 / 5.26e+05 (BER 7.8e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

**opensearch | faiss HNSW, half_float data type | l2 | input `unit`** (rounded to float16; 6800 of 11600 vectors changed, direction by up to 2.3e-04)

| channel | bit-exact | bit errors / bits after the write | changed again by the re-write | bit errors / bits after the re-write |
|---|---:|---|---:|---|
| clean | 0 / 200 | — | 0 / 200 | — |
| arc eps=pi b=10 pairs=3.4% | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) | 0 / 200 | 0 / 2.60e+04 (BER < 1.2e-04) |
| arc eps=pi b=10 pairs=13% | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) | 0 / 200 | 0 / 1.02e+05 (BER < 2.9e-05) |
| arc eps=pi b=10 pairs=27% | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) | 0 / 200 | 0 / 2.04e+05 (BER < 1.5e-05) |
| arc eps=pi b=10 pairs=100% | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| arc eps=0.005 b=10 store=f32 naive | 0 / 200 | 173635 / 7.68e+05 (BER 0.23) | 0 / 200 | 173635 / 7.68e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 skip | 0 / 200 | 171202 / 7.60e+05 (BER 0.23) | 0 / 200 | 171202 / 7.60e+05 (BER 0.23) |
| arc eps=0.005 b=10 store=f32 protect | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) | 0 / 200 | 182735 / 7.52e+05 (BER 0.24) |
| arc eps=0.02 b=10 store=f32 naive | 0 / 200 | 99506 / 7.68e+05 (BER 0.13) | 0 / 200 | 99506 / 7.68e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 skip | 0 / 200 | 98303 / 7.60e+05 (BER 0.13) | 0 / 200 | 98303 / 7.60e+05 (BER 0.13) |
| arc eps=0.02 b=10 store=f32 protect | 0 / 200 | 107392 / 7.52e+05 (BER 0.14) | 0 / 200 | 107392 / 7.52e+05 (BER 0.14) |
| arc eps=0.05 b=5 store=f32 naive | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f32 skip | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f32 protect | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) | 0 / 200 | 22 / 3.76e+05 (BER 5.9e-05) |
| arc eps=0.2 b=7 store=f32 naive | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 skip | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f32 protect | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) | 0 / 200 | 24 / 5.26e+05 (BER 4.6e-05) |
| qim delta=0.005 M=2 store=f32 naive | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 skip | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f32 protect | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f32 naive | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f32 skip | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f32 protect | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f32 naive | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 skip | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f32 protect | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=4 at f32 | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) | 0 / 200 | 307421 / 6.14e+05 (BER 0.5) |
| low-bit k=8 at f32 | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) | 0 / 200 | 615418 / 1.23e+06 (BER 0.5) |
| low-bit k=12 at f32 | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) | 0 / 200 | 921357 / 1.84e+06 (BER 0.5) |
| low-bit k=14 at f32 | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) | 0 / 200 | 1075948 / 2.15e+06 (BER 0.5) |
| low-bit k=16 at f32 | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) | 0 / 200 | 1133074 / 2.46e+06 (BER 0.46) |
| arc eps=0.05 b=5 store=f16 naive | 200 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) | 0 / 200 | 0 / 3.84e+05 (BER < 7.8e-06) |
| arc eps=0.05 b=5 store=f16 skip | 200 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) | 0 / 200 | 0 / 3.80e+05 (BER < 7.9e-06) |
| arc eps=0.05 b=5 store=f16 protect | 200 / 200 | 29 / 3.76e+05 (BER 7.7e-05) | 0 / 200 | 29 / 3.76e+05 (BER 7.7e-05) |
| arc eps=0.2 b=7 store=f16 naive | 200 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.38e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 skip | 200 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) | 0 / 200 | 0 / 5.32e+05 (BER < 5.6e-06) |
| arc eps=0.2 b=7 store=f16 protect | 200 / 200 | 30 / 5.26e+05 (BER 5.7e-05) | 0 / 200 | 30 / 5.26e+05 (BER 5.7e-05) |
| qim delta=0.005 M=2 store=f16 naive | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 skip | 200 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.52e+05 (BER < 2.0e-05) |
| qim delta=0.005 M=2 store=f16 protect | 200 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.50e+05 (BER < 2.0e-05) |
| qim delta=0.01 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.01 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.01 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.02 M=4 store=f16 naive | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| qim delta=0.02 M=4 store=f16 skip | 200 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) | 0 / 200 | 0 / 3.04e+05 (BER < 9.9e-06) |
| qim delta=0.02 M=4 store=f16 protect | 200 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) | 0 / 200 | 0 / 3.01e+05 (BER < 1.0e-05) |
| qim delta=0.05 M=16 store=f16 naive | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 skip | 200 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.08e+05 (BER < 4.9e-06) |
| qim delta=0.05 M=16 store=f16 protect | 200 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) | 0 / 200 | 0 / 6.02e+05 (BER < 5.0e-06) |
| low-bit k=1 at f16 | 200 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) | 0 / 200 | 0 / 1.54e+05 (BER < 2.0e-05) |
| low-bit k=2 at f16 | 200 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) | 0 / 200 | 0 / 3.07e+05 (BER < 9.8e-06) |
| low-bit k=3 at f16 | 200 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) | 0 / 200 | 0 / 4.61e+05 (BER < 6.5e-06) |
| low-bit k=4 at f16 | 200 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) | 0 / 200 | 0 / 6.14e+05 (BER < 4.9e-06) |
| low-bit k=5 at f16 | 200 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) | 0 / 200 | 0 / 7.68e+05 (BER < 3.9e-06) |
| low-bit k=6 at f16 | 200 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) | 0 / 200 | 0 / 9.22e+05 (BER < 3.3e-06) |

## 7. Not run

Every selected engine started and every configuration ran.

Run time: 2599 s in the engines (start, write, read, re-write, stop), 12 s to encode the channels.
