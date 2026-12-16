from pathlib import Path

import numpy as np
import pytest

from codelens.embeddings import CachedEmbedder, EmbeddingCache
from codelens.embeddings.embedding_cache import cache_key
from tests.conftest import FakeEmbedder


def test_key_depends_on_model_and_text() -> None:
    assert cache_key("m1", "x") == cache_key("m1", "x")
    assert cache_key("m1", "x") != cache_key("m2", "x")
    assert cache_key("m1", "x") != cache_key("m1", "y")


def test_cache_round_trip_and_persistence(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "cache.sqlite"
    vec = np.arange(4, dtype=np.float32)
    with EmbeddingCache(path) as cache:
        cache.put_many({"k": vec})
        assert len(cache) == 1
    with EmbeddingCache(path) as reopened:
        got = reopened.get_many(["k", "missing"])
    assert list(got) == ["k"]
    np.testing.assert_array_equal(got["k"], vec)


def test_second_call_is_served_from_cache() -> None:
    inner = FakeEmbedder()
    with EmbeddingCache(":memory:") as cache:
        embedder = CachedEmbedder(inner, cache)
        first = embedder.embed_documents(["alpha beta", "gamma"])
        second = embedder.embed_documents(["alpha beta", "gamma"])
    np.testing.assert_array_equal(first, second)
    assert len(inner.document_calls) == 1  # the second call never reached the model
    assert (embedder.hits, embedder.misses) == (2, 2)


def test_only_uncached_texts_are_embedded_and_order_is_preserved() -> None:
    inner = FakeEmbedder()
    with EmbeddingCache(":memory:") as cache:
        embedder = CachedEmbedder(inner, cache)
        embedder.embed_documents(["alpha"])
        out = embedder.embed_documents(["gamma", "alpha", "delta"])
    assert inner.document_calls[1] == ["gamma", "delta"]
    np.testing.assert_array_equal(out, inner.embed_documents(["gamma", "alpha", "delta"]))


def test_duplicate_texts_in_one_batch_are_embedded_once() -> None:
    inner = FakeEmbedder()
    with EmbeddingCache(":memory:") as cache:
        out = CachedEmbedder(inner, cache).embed_documents(["same", "same", "same"])
    assert inner.document_calls == [["same"]]
    assert out.shape == (3, inner.dimension)


def test_different_models_do_not_share_entries() -> None:
    with EmbeddingCache(":memory:") as cache:
        CachedEmbedder(FakeEmbedder("model-a"), cache).embed_documents(["x"])
        other = FakeEmbedder("model-b")
        CachedEmbedder(other, cache).embed_documents(["x"])
    assert other.document_calls == [["x"]]


def test_empty_input() -> None:
    with EmbeddingCache(":memory:") as cache:
        out = CachedEmbedder(FakeEmbedder(), cache).embed_documents([])
    assert out.shape == (0, 64)


def test_queries_bypass_the_cache() -> None:
    inner = FakeEmbedder()
    with EmbeddingCache(":memory:") as cache:
        CachedEmbedder(inner, cache).embed_query("hello")
        assert len(cache) == 0


def test_vectors_are_unit_length() -> None:
    out = FakeEmbedder().embed_documents(["some code here", "other words"])
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-5)


@pytest.mark.parametrize("n", [0, 1])
def test_len(n: int) -> None:
    with EmbeddingCache(":memory:") as cache:
        if n:
            cache.put_many({"k": np.zeros(2, dtype=np.float32)})
        assert len(cache) == n
