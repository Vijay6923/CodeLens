"""Cross-encoder reranking of a candidate list.

A bi-encoder (our dense retriever) embeds query and chunk separately and compares vectors. A
cross-encoder reads the query and the chunk *together* and outputs one relevance score, which is
more accurate but costs a model forward pass per (query, chunk) pair, so it only reorders a short
candidate list from a cheaper first stage. It cannot recover a chunk the first stage missed.
"""

import time
from collections.abc import Sequence
from typing import Protocol

from codelens.chunking import ScoredChunk
from codelens.exceptions import CodeLensError
from codelens.retrieval.hybrid_search import Retriever


class RerankError(CodeLensError):
    """Loading or running the reranker failed."""


class Reranker(Protocol):
    model: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """A BGE reranker (or any sentence-transformers CrossEncoder) running locally."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        batch_size: int = 16,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        from sentence_transformers import CrossEncoder  # lazy: torch is slow to import

        self.model = model_name
        self.batch_size = batch_size
        try:
            self._model = CrossEncoder(model_name, max_length=max_length, device=device)
        except Exception as exc:
            raise RerankError(f"Could not load reranker {model_name!r}: {exc}") from exc

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        try:
            scores = self._model.predict(
                [(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False
            )
        except Exception as exc:
            raise RerankError(f"Reranking {len(texts)} candidates failed: {exc}") from exc
        return [float(s) for s in scores]


class RerankingRetriever:
    """Take the base retriever's top ``candidates`` and reorder them by reranker score."""

    def __init__(self, base: Retriever, reranker: Reranker, candidates: int = 30) -> None:
        if candidates <= 0:
            raise ValueError("candidates must be positive")
        self._base, self._reranker, self.candidates = base, reranker, candidates
        self.timings: dict[str, float] = {}

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        pool = self._base.retrieve(query, max(self.candidates, top_k))
        base_timings = dict(getattr(self._base, "timings", {}))
        started = time.perf_counter()
        scores = self._reranker.score(query, [hit.chunk.text for hit in pool])
        order = sorted(
            range(len(pool)), key=lambda i: (-scores[i], i)
        )  # ties keep first-stage order
        self.timings = {**base_timings, "rerank": time.perf_counter() - started}
        return [ScoredChunk(chunk=pool[i].chunk, score=scores[i]) for i in order[:top_k]]
