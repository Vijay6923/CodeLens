"""Runs the real BGE model. Slow (downloads ~130 MB on first use): `uv run pytest -m slow`."""

import numpy as np
import pytest

from codelens.embeddings import SentenceTransformerEmbedder

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")


def test_shape_and_normalization(embedder: SentenceTransformerEmbedder) -> None:
    vectors = embedder.embed_documents(["def f(): pass", "class A: ..."])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-4)


def test_query_matches_the_right_code(embedder: SentenceTransformerEmbedder) -> None:
    docs = [
        "def connect_to_database(url):\n    return create_engine(url)\n",
        "def render_template(name, context):\n    return templates.get(name).render(context)\n",
        "def hash_password(password):\n    return bcrypt.hash(password)\n",
    ]
    doc_vectors = embedder.embed_documents(docs)
    scores = doc_vectors @ embedder.embed_query("how are passwords hashed?")
    assert int(np.argmax(scores)) == 2
