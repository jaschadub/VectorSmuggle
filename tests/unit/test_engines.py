# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the engine wrapper of the revised evaluation (``vector_backends/engines.py``).

Embedded engines are exercised for real. The container engines are not
started here: their lifecycle is tested against a stand-in for the Docker
command line, so that no container and no Docker daemon is needed.
"""

from __future__ import annotations

import json
import uuid

import numpy as np
import pytest

from vector_backends import engines as eg

DIM = 32


def vectors(n: int, dim: int = DIM, seed: int = 0, scale: float = 2.5) -> np.ndarray:
    return (np.random.default_rng(seed).normal(size=(n, dim)) * scale).astype(np.float32)


def bits(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)


def returned_bits(result: eg.ReadResult) -> np.ndarray:
    return bits(result.vectors.astype(np.float32))


# --- helpers of the module --------------------------------------------------------


def test_make_ids_are_canonical_uuids_and_deterministic():
    ids = eg.make_ids(50)
    assert ids == eg.make_ids(50)
    assert len(set(ids)) == 50
    assert all(str(uuid.UUID(i)) == i and i == i.lower() for i in ids)
    assert set(ids).isdisjoint(eg.make_ids(50, namespace="other"))


def test_as_float32_keeps_exact_values_and_refuses_a_silent_cast():
    x = vectors(4)
    assert eg._as_float32(x).dtype == np.float32
    np.testing.assert_array_equal(bits(eg._as_float32(x.astype(np.float64))), bits(x))
    with pytest.raises(ValueError, match="not exactly representable"):
        eg._as_float32(np.full((2, 3), 0.1, dtype=np.float64))
    with pytest.raises(ValueError, match="matrix"):
        eg._as_float32(x[0])


def test_order_follows_the_request_and_reports_missing_ids():
    found = {"b": ([1.0, 2.0], "mb"), "a": ([3.0, 4.0], None)}
    got = eg._order(["a", "b"], found, "list[float]")
    assert got.ids == ["a", "b"] and got.metadata == [None, "mb"]
    np.testing.assert_array_equal(got.vectors, [[3.0, 4.0], [1.0, 2.0]])
    assert got.vectors.dtype == np.float64
    with pytest.raises(eg.MissingRecords):
        eg._order(["a", "c"], found, "list[float]")
    assert eg._order([], {}, "nothing", dim=5).vectors.shape == (0, 5)


def test_registry_and_standard_configurations_are_consistent():
    assert set(eg.EMBEDDED_ENGINES) | set(eg.DOCKER_ENGINES) == set(eg.ENGINES)
    assert set(eg.EMBEDDED_ENGINES) == {"faiss", "chroma", "lancedb", "qdrant-local"}
    keys = set()
    for config in eg.STANDARD_CONFIGS:
        cls = eg.ENGINES[config.engine]
        assert config.metric in cls.metrics, config
        assert config.originals in ("float32", "codes", "float32+codes"), config
        keys.add((config.engine, config.label, config.metric))
        json.dumps(config.as_dict())
    assert len(keys) == len(eg.STANDARD_CONFIGS)
    for name, cls in eg.ENGINES.items():
        configs = eg.standard_configs(name)
        assert configs, name
        # a cosine and a dot-product or L2 collection wherever the engine has cosine
        if "cosine" in cls.metrics:
            assert {"cosine"} < {c.metric for c in configs}, name
        # a configuration that keeps codes only and one that keeps the vectors, for every engine that can quantise
        if name not in ("chroma", "chroma-http", "qdrant-local", "qdrant-rest", "weaviate"):
            assert {"float32", "codes"} <= {c.originals for c in configs}, name
    with pytest.raises(KeyError):
        eg.open_engine("no-such-engine")


def test_container_engines_use_only_the_images_at_hand_and_the_memory_limits():
    images = {cls.image for cls in eg.ENGINES.values() if cls.kind == "docker"}
    assert images == {"qdrant/qdrant:latest", "pgvector/pgvector:pg17", "semitechnologies/weaviate:latest",
                      "redis/redis-stack-server:latest", "chromadb/chroma:latest", "milvusdb/milvus:latest",
                      "opensearchproject/opensearch:latest"}
    for name in eg.DOCKER_ENGINES:
        assert eg.ENGINES[name].memory == ("4g" if name in ("milvus", "opensearch") else "3g"), name


# --- FAISS --------------------------------------------------------------------------


@pytest.fixture
def faiss_engine():
    pytest.importorskip("faiss")
    with eg.open_engine("faiss") as engine:
        yield engine


@pytest.mark.parametrize(("index", "metric"), [("flat", "dot"), ("flat", "l2"), ("hnsw", "dot"), ("ivfpq_refine", "l2")])
def test_faiss_indexes_that_keep_the_vectors_return_them_bit_for_bit(faiss_engine, index, metric):
    x, ids = vectors(300), eg.make_ids(300)
    faiss_engine.create("c", DIM, metric, index=index)
    faiss_engine.write("c", ids, x, [f"m{i}" for i in range(300)])
    got = faiss_engine.read("c", ids[::-1])
    np.testing.assert_array_equal(returned_bits(got), bits(x[::-1]))
    assert got.metadata[0] == "m299" and got.ids == ids[::-1]
    assert faiss_engine.describe("c")["code_bits"] is None and faiss_engine.describe("c")["codebook_bits"] is None
    json.dumps(faiss_engine.describe("c"))  # no index object leaks into the description


def test_faiss_has_no_cosine_metric(faiss_engine):
    with pytest.raises(eg.ConfigUnsupported, match="cosine"):
        faiss_engine.create("c", DIM, "cosine")


def test_faiss_half_precision_codes_are_the_float16_rounding(faiss_engine):
    x, ids = vectors(64), eg.make_ids(64)
    faiss_engine.create("c", DIM, "l2", index="sqfp16")
    faiss_engine.write("c", ids, x)
    got = faiss_engine.read("c", ids)
    np.testing.assert_array_equal(got.vectors, x.astype(np.float16).astype(np.float64))
    assert faiss_engine.describe("c")["code_bits"] == 16 * DIM and faiss_engine.describe("c")["codebook_bits"] == 0


def test_faiss_scalar_quantiser_keeps_256_levels_per_dimension(faiss_engine):
    x, ids = vectors(1000), eg.make_ids(1000)
    faiss_engine.create("c", DIM, "l2", index="sq8")
    faiss_engine.write("c", ids, x)
    got = faiss_engine.read("c", ids).vectors
    assert not np.array_equal(got.astype(np.float32), x)
    assert max(np.unique(got[:, j]).size for j in range(DIM)) <= 256
    assert np.abs(got - x).max() < (x.max() - x.min()) / 255
    described = faiss_engine.describe("c")
    # one byte per dimension, and a range (two float32 numbers) per dimension shared by all records
    assert described["code_bits"] == 8 * DIM and described["codebook_bits"] == 2 * DIM * 32 and described["trained_on"] == 1000


def test_faiss_product_quantiser_code_size_and_training_requirement(faiss_engine):
    faiss_engine.create("small", DIM, "l2", index="ivfpq")
    with pytest.raises(eg.ConfigUnsupported, match="at least 256"):
        faiss_engine.write("small", eg.make_ids(100), vectors(100))
    with pytest.raises(eg.ConfigUnsupported, match="multiple"):
        faiss_engine.create("odd", 30, "l2", index="ivfpq", m=4)
    x, ids = vectors(400), eg.make_ids(400)
    faiss_engine.create("c", DIM, "l2", index="ivfpq")
    faiss_engine.write("c", ids, x)
    got = faiss_engine.read("c", ids).vectors
    # dim / 8 sub-vectors of 8 bits and the number of one of 16 lists; 256 centroids per sub-vector and 16 list centres
    described = faiss_engine.describe("c")
    assert described["code_bits"] == (DIM // 8) * 8 + 4 and described["codebook_bits"] == (256 + 16) * DIM * 32
    assert described["trained_on"] == 400 and described["training_recommended"] == 39 * 256
    assert got.shape == x.shape and not np.array_equal(got.astype(np.float32), x)
    relative = np.linalg.norm(got - x, axis=1) / np.linalg.norm(x, axis=1)
    assert 0.0 < relative.mean() < 1.0


def test_faiss_write_replaces_existing_ids_and_appends_new_ones(faiss_engine):
    x, ids = vectors(20), eg.make_ids(20)
    faiss_engine.create("c", DIM, "dot")
    faiss_engine.write("c", ids[:10], x[:10], ["old"] * 10)
    replacement = vectors(5, seed=9)
    faiss_engine.write("c", ids[5:10] + ids[10:15], np.concatenate([replacement, x[10:15]]), ["new"] * 10)
    got = faiss_engine.read("c", ids[:15])
    np.testing.assert_array_equal(returned_bits(got), bits(np.concatenate([x[:5], replacement, x[10:15]])))
    assert got.metadata == ["old"] * 5 + ["new"] * 10
    with pytest.raises(eg.MissingRecords):
        faiss_engine.read("c", ids[14:16])
    faiss_engine.set_metadata("c", ids[:1], ["changed"])
    assert faiss_engine.read("c", ids[:2]).metadata == ["changed", "old"]


def test_faiss_query_finds_the_record_and_respects_the_id_restriction(faiss_engine):
    x, ids = vectors(200), eg.make_ids(200)
    faiss_engine.create("c", DIM, "l2")
    faiss_engine.write("c", ids, x)
    hits = faiss_engine.query("c", x[7], k=3)
    assert hits[0].id == ids[7] and hits[0].score == pytest.approx(0.0, abs=1e-4)
    restricted = faiss_engine.query("c", x[7], k=3, ids=ids[50:60])
    assert len(restricted) == 3 and all(h.id in ids[50:60] for h in restricted)
    faiss_engine.drop("c")
    with pytest.raises(KeyError):
        faiss_engine.read("c", ids[:1])


# --- Chroma, LanceDB and the local mode of the Qdrant client -------------------------


def exercise(engine: eg.Engine, name: str, metric: str, x: np.ndarray, **options) -> eg.ReadResult:
    """Create, write, read in another order, query, change metadata; return what the read gave."""
    ids = eg.make_ids(x.shape[0])
    engine.create(name, x.shape[1], metric, **options)
    engine.write(name, ids, x, [f"m{i}" for i in range(len(ids))])
    engine.finalize(name)
    order = ids[::-1]
    got = engine.read(name, order)
    assert got.ids == order and got.metadata[0] == f"m{len(ids) - 1}"
    assert got.vectors.shape == x.shape and got.vectors.dtype == np.float64
    hits = engine.query(name, x[3], k=3, ids=ids[:10])
    assert hits and hits[0].id == ids[3] and all(h.id in ids[:10] for h in hits)
    engine.set_metadata(name, ids[:2], ["new0", "new1"])
    assert engine.read(name, ids[:3]).metadata == ["new0", "new1", "m2"]
    with pytest.raises(eg.MissingRecords):
        engine.read(name, [ids[0], str(uuid.uuid4())])
    return got


def test_chroma_returns_the_vectors_of_l2_and_inner_product_collections_bit_for_bit():
    pytest.importorskip("chromadb")
    x = vectors(60)
    with eg.open_engine("chroma") as engine:
        assert "chromadb" in engine.versions()["client"]
        for metric in ("l2", "dot"):
            got = exercise(engine, f"col-{metric}", metric, x)
            np.testing.assert_array_equal(returned_bits(got), bits(x[::-1]))
        # a second write under the same ids replaces the vectors
        ids = eg.make_ids(60)
        engine.write("col-l2", ids[:5], vectors(5, seed=4))
        np.testing.assert_array_equal(returned_bits(engine.read("col-l2", ids[:5])), bits(vectors(5, seed=4)))
        engine.drop("col-l2")
        with pytest.raises(Exception):  # noqa: B017, PT011 - whatever the client raises for a missing collection
            engine.read("col-l2", ids[:1])


def test_chroma_cosine_collection_keeps_the_length_of_the_vectors():
    pytest.importorskip("chromadb")
    x = vectors(60)
    with eg.open_engine("chroma") as engine:
        got = exercise(engine, "col-cos", "cosine", x)
        # this wrapper does not normalise, and whatever the library does, it hands back vectors of the written length
        np.testing.assert_allclose(got.vectors, x[::-1].astype(np.float64), rtol=1e-5, atol=1e-6)


def test_lancedb_column_types_and_upsert():
    pytest.importorskip("lancedb")
    x = vectors(300)
    with eg.open_engine("lancedb") as engine:
        got = exercise(engine, "f32", "cosine", x)
        np.testing.assert_array_equal(returned_bits(got), bits(x[::-1]))
        assert "float" in got.native_type and engine.describe("f32")["harness_cast"] is None
        ids = eg.make_ids(300)
        engine.write("f32", ids[:5], vectors(5, seed=4))
        np.testing.assert_array_equal(returned_bits(engine.read("f32", ids[:5])), bits(vectors(5, seed=4)))
        np.testing.assert_array_equal(returned_bits(engine.read("f32", ids[5:9])), bits(x[5:9]))

        half = exercise(engine, "f16", "dot", x, datatype="float16")
        np.testing.assert_array_equal(half.vectors, x[::-1].astype(np.float16).astype(np.float64))
        assert engine.describe("f16")["code_bits"] == 16 * DIM

        indexed = exercise(engine, "pq", "l2", x, index="ivf_pq", num_sub_vectors=4, num_partitions=2)
        np.testing.assert_array_equal(returned_bits(indexed), bits(x[::-1]))
        assert engine.describe("pq")["index_built"] is True

        with pytest.raises(eg.ConfigUnsupported):
            engine.create("bad", DIM, "l2", datatype="int8")
        engine.create("tiny", DIM, "l2", index="ivf_pq")
        engine.write("tiny", ids[:10], x[:10])
        with pytest.raises(eg.ConfigUnsupported, match="256"):
            engine.finalize("tiny")


def test_qdrant_local_mode_normalises_cosine_collections_only():
    pytest.importorskip("qdrant_client")
    x = vectors(60)
    with eg.open_engine("qdrant-local") as engine:
        assert "local mode" in engine.versions()["client"]
        got = exercise(engine, "dot", "dot", x)
        np.testing.assert_array_equal(returned_bits(got), bits(x[::-1]))
        cosine = exercise(engine, "cos", "cosine", x)
        np.testing.assert_allclose(np.linalg.norm(cosine.vectors, axis=1), 1.0, atol=1e-6)
        unit = x[::-1] / np.linalg.norm(x[::-1], axis=1, keepdims=True)
        np.testing.assert_allclose(cosine.vectors, unit, atol=1e-6)
        with pytest.raises(eg.ConfigUnsupported, match="quantization"):
            engine.create("bad", DIM, "dot", quantization="no-such-method")
        with pytest.raises(eg.ConfigUnsupported, match="datatype"):
            engine.create("bad2", DIM, "dot", datatype="float12")
        assert "bad2" not in engine._info


# --- container lifecycle, against a stand-in for the Docker command line -------------


class FakeDocker:
    """Records the Docker commands the module issues and answers them like a daemon holding ``containers``."""

    def __init__(self, containers: tuple[str, ...] = (), image_present: bool = True, state: str = "running") -> None:
        self.calls: list[tuple[str, ...]] = []
        self.containers = list(containers)
        self.image_present = image_present
        self.state = state

    def __call__(self, *args: str, timeout: float = 120.0, check: bool = True) -> str:
        self.calls.append(args)
        if args[:2] == ("image", "inspect"):
            return "sha256:0123456789abcdef\n" if self.image_present else ""
        if args[0] == "ps":
            return "".join(name + "\n" for name in self.containers)
        if args[0] == "create":
            self.containers.append(args[args.index("--name") + 1])
        if args[0] == "port":
            return f"127.0.0.1:4{args[2].split('/')[0][-4:]}\n"
        if args[0] == "inspect":
            return self.state + "\n"
        if args[0] == "rm" and args[-1] in self.containers:
            self.containers.remove(args[-1])
        return ""

    def issued(self, command: str) -> list[tuple[str, ...]]:
        return [call for call in self.calls if call[0] == command]


class FakeServer(eg.DockerEngine):
    name = "fake"
    image = "example/fake:latest"
    container_ports = (1234, 5678)
    env = {"SETTING": "value"}
    ready = True

    def _connect(self) -> None:
        if not self.ready:
            raise RuntimeError("connection refused")
        self.connected = True

    def _disconnect(self) -> None:
        self.connected = False


@pytest.fixture
def fake_docker(monkeypatch):
    fake = FakeDocker(containers=("unrelated-db",))
    monkeypatch.setattr(eg, "docker", fake)
    monkeypatch.setattr(eg.atexit, "register", lambda *args, **kwargs: None)
    monkeypatch.setattr(eg.time, "sleep", lambda seconds: None)
    return fake


def test_container_is_created_with_limits_on_loopback_and_removed_by_stop(fake_docker):
    engine = FakeServer(container_prefix="vsb-", cpus=1.5, cpu_shares=256)
    with engine:
        name = engine.container
        assert name.startswith("vsb-fake-") and name in fake_docker.containers
        (create,) = fake_docker.issued("create")
        assert create[1:3] == ("--pull", "never")
        for flag, value in (("--name", name), ("--memory", "3g"), ("--cpus", "1.5"), ("--cpu-shares", "256")):
            assert create[create.index(flag) + 1] == value
        published = [create[i + 1] for i, arg in enumerate(create) if arg == "-p"]
        assert published == ["127.0.0.1::1234", "127.0.0.1::5678"]
        assert "SETTING=value" in create and create[-1] == "example/fake:latest"
        assert engine.ports == {1234: 41234, 5678: 45678} and engine.connected
        assert engine.versions()["image_id"] == "sha256:0123456789abcdef"
    assert engine.container is None and not engine.connected
    assert fake_docker.issued("rm") == [("rm", "-f", "-v", name)]
    # the container that was there before is still there
    assert fake_docker.containers == ["unrelated-db"]


def test_container_start_refuses_a_missing_image_and_a_second_container(fake_docker):
    fake_docker.image_present = False
    with pytest.raises(eg.EngineUnavailable, match="not present locally"), FakeServer(container_prefix="vsb-"):
        pass
    assert not fake_docker.issued("create") and not fake_docker.issued("pull")

    fake_docker.image_present = True
    fake_docker.containers.append("vsb-left-over")
    with pytest.raises(eg.EngineUnavailable, match="vsb-left-over"), FakeServer(container_prefix="vsb-"):
        pass
    assert not fake_docker.issued("create")
    # another prefix does not see it
    with FakeServer(container_prefix="other-") as engine:
        assert engine.container.startswith("other-fake-")
    assert "vsb-left-over" in fake_docker.containers


@pytest.mark.parametrize(("state", "words"), [("exited", "exited"), ("running", "not ready")])
def test_container_that_never_becomes_ready_is_removed(fake_docker, state, words):
    fake_docker.state = state
    engine = FakeServer(container_prefix="vsb-", start_timeout=0.0)
    engine.ready = False
    with pytest.raises(eg.EngineUnavailable, match=words), engine:
        pass
    assert fake_docker.containers == ["unrelated-db"]
    assert len(fake_docker.issued("rm")) == 1 and fake_docker.issued("rm")[0][-1].startswith("vsb-fake-")


def test_leftover_removal_touches_only_the_prefix(fake_docker):
    fake_docker.containers += ["vsb-a", "vsb-b", "vs-eval-c"]
    assert eg.evaluation_containers("vsb-") == ["vsb-a", "vsb-b"]
    assert eg.evaluation_containers() == ["vs-eval-c"]
    assert eg.remove_evaluation_containers("vsb-") == ["vsb-a", "vsb-b"]
    assert fake_docker.containers == ["unrelated-db", "vs-eval-c"]
    assert [call[-1] for call in fake_docker.issued("rm")] == ["vsb-a", "vsb-b"]
    with pytest.raises(ValueError, match="empty"):
        eg.evaluation_containers("")
    with pytest.raises(ValueError, match="empty"):
        FakeServer(container_prefix="")


def test_docker_command_missing_is_reported_as_unavailable(monkeypatch):
    monkeypatch.setattr(eg.shutil, "which", lambda name: None)
    with pytest.raises(eg.EngineUnavailable, match="not installed"):
        eg.docker("ps")
