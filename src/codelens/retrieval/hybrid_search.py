"""Hybrid retrieval: merge a dense and a keyword ranking into one.

Two fusion methods:

* ``weighted``: min-max normalize each retriever's scores over its candidate list to [0, 1], then
  ``alpha * dense + (1 - alpha) * sparse``; a chunk missing from a list contributes 0 for it. Scores
  of different retrievers are not comparable (cosine vs BM25), so normalization is required, and
  min-max depends on the candidate list (an outlier compresses the rest).
* ``rrf`` (reciprocal rank fusion): ``sum over lists of 1 / (k + rank)``, rank starting at 1. It
  ignores score values entirely, so it needs no calibration; ``k`` (60 in the original paper)
  damps the influence of the very top ranks.
"""

import time
from collections.abc import Sequence
from typing import Literal, Protocol

from codelens.chunking import ScoredChunk

Fusion = Literal["weighted", "rrf"]


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]: ...


def min_max(scores: Sequence[float]) -> list[float]:
    """Scale to [0, 1]; a list with no spread (including a single item) maps to all 1.0."""
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [1.0] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]


def _rank_by_score(totals: dict[str, float], chunks: dict[str, ScoredChunk]) -> list[ScoredChunk]:
    first_seen = {cid: i for i, cid in enumerate(chunks)}
    order = sorted(totals, key=lambda cid: (-totals[cid], first_seen[cid]))
    return [ScoredChunk(chunk=chunks[cid].chunk, score=totals[cid]) for cid in order]


def weighted_fusion(
    dense: Sequence[ScoredChunk], sparse: Sequence[ScoredChunk], alpha: float = 0.5
) -> list[ScoredChunk]:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    totals: dict[str, float] = {}
    chunks: dict[str, ScoredChunk] = {}
    for weight, results in ((alpha, dense), (1 - alpha, sparse)):
        for hit, norm in zip(results, min_max([h.score for h in results]), strict=True):
            chunks.setdefault(hit.chunk.chunk_id, hit)
            totals[hit.chunk.chunk_id] = totals.get(hit.chunk.chunk_id, 0.0) + weight * norm
    return _rank_by_score(totals, chunks)


def rrf_fusion(rankings: Sequence[Sequence[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    if k < 0:
        raise ValueError("k must be non-negative")
    totals: dict[str, float] = {}
    chunks: dict[str, ScoredChunk] = {}
    for results in rankings:
        for rank, hit in enumerate(results, start=1):
            chunks.setdefault(hit.chunk.chunk_id, hit)
            totals[hit.chunk.chunk_id] = totals.get(hit.chunk.chunk_id, 0.0) + 1.0 / (k + rank)
    return _rank_by_score(totals, chunks)


class HybridRetriever:
    def __init__(
        self,
        dense: Retriever,
        sparse: Retriever,
        *,
        fusion: Fusion = "weighted",
        alpha: float = 0.5,
        rrf_k: int = 60,
        candidates: int = 50,
    ) -> None:
        if candidates <= 0:
            raise ValueError("candidates must be positive")
        self._dense, self._sparse = dense, sparse
        self.fusion, self.alpha, self.rrf_k, self.candidates = fusion, alpha, rrf_k, candidates
        self.timings: dict[str, float] = {}

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        pool = max(self.candidates, top_k)
        t0 = time.perf_counter()
        dense = self._dense.retrieve(query, pool)
        t1 = time.perf_counter()
        sparse = self._sparse.retrieve(query, pool)
        t2 = time.perf_counter()
        if self.fusion == "weighted":
            fused = weighted_fusion(dense, sparse, self.alpha)
        else:
            fused = rrf_fusion([dense, sparse], self.rrf_k)
        self.timings = {"dense": t1 - t0, "bm25": t2 - t1, "fusion": time.perf_counter() - t2}
        return fused[:top_k]
