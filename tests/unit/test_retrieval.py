from pathlib import Path

import numpy as np
import pytest

from codelens.chunking import Chunk
from codelens.exceptions import VectorStoreError
from codelens.indexing import index_chunks
from codelens.retrieval import SemanticRetriever
from codelens.vectorstore import QdrantStore, collection_name_for
from tests.conftest import FakeEmbedder, make_chunk

CHUNKS = [
    make_chunk("def create_user(name):\n    return User(name)\n", "app/users.py"),
    make_chunk("def delete_user(user_id):\n    db.remove(user_id)\n", "app/users.py", start=10),
    make_chunk("class Router:\n    def add_route(self, path):\n        pass\n", "app/routing.py"),
    make_chunk("def connect_database(url):\n    return engine(url)\n", "app/db.py"),
]


@pytest.fixture
def store() -> QdrantStore:
    return QdrantStore.in_memory("test")


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


def build(store: QdrantStore, embedder: FakeEmbedder, chunks: list[Chunk] = CHUNKS) -> None:
    index_chunks(chunks, embedder, store, metadata={"repo": "x/y", "commit": "abc"})


def test_collection_name_is_safe() -> None:
    assert collection_name_for("fastapi/fastapi", "fixed") == "fastapi__fastapi__fixed"
    assert collection_name_for("a b/c$d", "file") == "a_b__c_d__file"


def test_relevant_chunk_is_ranked_first(store: QdrantStore, embedder: FakeEmbedder) -> None:
    build(store, embedder)
    retriever = SemanticRetriever(embedder, store)
    top = retriever.retrieve("connect database url", top_k=2)
    assert top[0].chunk.file_path == "app/db.py"
    assert top[0].score >= top[1].score


def test_result_carries_exact_citation_metadata(store: QdrantStore, embedder: FakeEmbedder) -> None:
    build(store, embedder)
    hit = SemanticRetriever(embedder, store).retrieve("delete user", top_k=1)[0]
    assert hit.chunk == CHUNKS[1]  # round-trips through the store unchanged
    assert (hit.chunk.start_line, hit.chunk.end_line) == (10, 12)


def test_top_k_limits_results(store: QdrantStore, embedder: FakeEmbedder) -> None:
    build(store, embedder)
    r = SemanticRetriever(embedder, store)
    assert len(r.retrieve("user", top_k=1)) == 1
    assert len(r.retrieve("user", top_k=100)) == len(CHUNKS)
    with pytest.raises(ValueError):
        r.retrieve("user", top_k=0)


def test_metadata_filter_on_file(store: QdrantStore, embedder: FakeEmbedder) -> None:
    build(store, embedder)
    hits = SemanticRetriever(embedder, store).retrieve(
        "connect database", top_k=10, filters={"file_path": "app/users.py"}
    )
    assert {h.chunk.file_path for h in hits} == {"app/users.py"}
    assert len(hits) == 2


def test_filter_matching_nothing_returns_empty(store: QdrantStore, embedder: FakeEmbedder) -> None:
    build(store, embedder)
    r = SemanticRetriever(embedder, store)
    assert r.retrieve("user", filters={"file_path": "nope.py"}) == []


def test_reindexing_replaces_content_without_duplicates(
    store: QdrantStore, embedder: FakeEmbedder
) -> None:
    build(store, embedder)
    build(store, embedder, CHUNKS[:2])
    assert store.info()["points"] == 2
    assert store.info()["chunk_count"] == 2


def test_upserting_same_chunk_twice_does_not_duplicate(
    store: QdrantStore, embedder: FakeEmbedder
) -> None:
    store.create(embedder.dimension, {"embedding_model": embedder.name})
    vectors = embedder.embed_documents([c.text for c in CHUNKS])
    store.upsert(CHUNKS, vectors)
    store.upsert(CHUNKS, vectors)
    assert store.info()["points"] == len(CHUNKS)


def test_index_metadata_records_model_and_dimension(
    store: QdrantStore, embedder: FakeEmbedder
) -> None:
    build(store, embedder)
    info = store.info()
    assert info["embedding_model"] == "fake-model"
    assert info["dimension"] == 64
    assert info["repo"] == "x/y"
    assert info["commit"] == "abc"


def test_retriever_rejects_index_built_with_other_model(
    store: QdrantStore, embedder: FakeEmbedder
) -> None:
    build(store, embedder)
    with pytest.raises(VectorStoreError, match="embedding model"):
        SemanticRetriever(FakeEmbedder("different-model"), store)


def test_missing_collection_raises(store: QdrantStore, embedder: FakeEmbedder) -> None:
    with pytest.raises(VectorStoreError, match="does not exist"):
        SemanticRetriever(embedder, store)


def test_create_existing_without_recreate_raises(store: QdrantStore) -> None:
    store.create(8, {})
    with pytest.raises(VectorStoreError, match="already exists"):
        store.create(8, {})


def test_upsert_rejects_dimension_mismatch_and_length_mismatch(store: QdrantStore) -> None:
    store.create(8, {})
    with pytest.raises(VectorStoreError, match="dimension"):
        store.upsert(CHUNKS[:1], np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(VectorStoreError, match="vectors"):
        store.upsert(CHUNKS[:2], np.zeros((1, 8), dtype=np.float32))


def test_persists_on_disk_across_reopen(tmp_path: Path, embedder: FakeEmbedder) -> None:
    first = QdrantStore.local(tmp_path / "q", "c")
    build(first, embedder)
    first.close()

    second = QdrantStore.local(tmp_path / "q", "c")
    try:
        hits = SemanticRetriever(embedder, second).retrieve("connect database", top_k=1)
        assert hits[0].chunk.file_path == "app/db.py"
    finally:
        second.close()
