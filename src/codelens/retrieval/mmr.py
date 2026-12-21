"""Maximal Marginal Relevance (MMR): pick results one at a time, trading relevance for diversity.

At each step choose the candidate maximizing
    lambda * relevance(d) - (1 - lambda) * max over already-chosen s of similarity(d, s).
``lambda = 1`` reproduces the plain relevance ranking; smaller values penalize candidates that
resemble ones already chosen (an identical chunk has similarity 1 and is pushed down). Relevance is
min-max normalized over the candidates so it is on the same scale as the similarity.
"""

import time
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from codelens.chunking import ScoredChunk
from codelens.embeddings import Embedder
from codelens.retrieval.hybrid_search import Retriever, min_max


def mmr_select(
    relevance: Sequence[float], similarity: NDArray[np.float32], k: int, lambda_: float
) -> list[int]:
    """Indices of the chosen candidates, in selection order."""
    if not 0 <= lambda_ <= 1:
        raise ValueError("lambda_ must be between 0 and 1")
    n = len(relevance)
    rel = min_max(relevance)
    chosen: list[int] = []
    remaining = list(range(n))
    while remaining and len(chosen) < k:

        def objective(i: int) -> float:
            redundancy = max((float(similarity[i, j]) for j in chosen), default=0.0)
            return lambda_ * rel[i] - (1 - lambda_) * redundancy

        best = max(remaining, key=lambda i: (objective(i), -i))  # ties: lowest index
        chosen.append(best)
        remaining.remove(best)
    return chosen


class MmrRetriever:
    """Diversify the base retriever's top ``candidates`` using dense-embedding similarity."""

    def __init__(
        self, base: Retriever, embedder: Embedder, lambda_: float = 0.7, candidates: int = 30
    ) -> None:
        if candidates <= 0:
            raise ValueError("candidates must be positive")
        if not 0 <= lambda_ <= 1:
            raise ValueError("lambda_ must be between 0 and 1")
        self._base, self._embedder = base, embedder
        self.lambda_, self.candidates = lambda_, candidates
        self.timings: dict[str, float] = {}

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        pool = self._base.retrieve(query, max(self.candidates, top_k))
        base_timings = dict(getattr(self._base, "timings", {}))
        started = time.perf_counter()
        if len(pool) <= 1:
            chosen = list(range(len(pool)))
        else:
            vectors = self._embedder.embed_documents([hit.chunk.text for hit in pool])
            chosen = mmr_select([h.score for h in pool], vectors @ vectors.T, top_k, self.lambda_)
        self.timings = {**base_timings, "mmr": time.perf_counter() - started}
        return [pool[i] for i in chosen[:top_k]]
