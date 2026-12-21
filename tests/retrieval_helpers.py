"""Shared fakes and builders for the retrieval-technique tests."""

from collections.abc import Sequence

from codelens.chunking import ScoredChunk
from tests.conftest import make_chunk


def hit(name: str, score: float) -> ScoredChunk:
    return ScoredChunk(chunk=make_chunk(f"text of {name}\n", f"{name}.py"), score=score)


def names(hits: Sequence[ScoredChunk]) -> list[str]:
    return [h.chunk.file_path.removesuffix(".py") for h in hits]


def scores_by_name(hits: Sequence[ScoredChunk]) -> dict[str, float]:
    return {h.chunk.file_path.removesuffix(".py"): h.score for h in hits}


class FixedRetriever:
    """Returns a fixed ranking and records the pool size it was asked for."""

    def __init__(self, hits: list[ScoredChunk]) -> None:
        self.hits = hits
        self.asked: list[int] = []
        self.timings: dict[str, float] = {"base": 0.001}

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        self.asked.append(top_k)
        return self.hits[:top_k]


class OverlapReranker:
    """Scores a candidate by how many query words its text contains."""

    model = "fake"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        words = set(query.split())
        return [float(len(words & set(t.split()))) for t in texts]
