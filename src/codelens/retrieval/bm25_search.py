"""BM25 keyword retrieval, independent of any vector store.

Score of document d for query q: sum over distinct query terms t of
    idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
with idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)) (never negative). ``k1`` saturates the benefit
of repeated terms; ``b`` controls how much long documents are penalized.
"""

import math
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from codelens.chunking import Chunk, ScoredChunk
from codelens.retrieval.tokenizer import tokenize_code


class Bm25Index:
    def __init__(
        self,
        documents: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = tokenize_code,
    ) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("require k1 >= 0 and 0 <= b <= 1")
        self._tokenizer = tokenizer
        self.k1 = k1
        self.size = len(documents)
        counts = [Counter(tokenizer(doc)) for doc in documents]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float64)
        avgdl = float(lengths.mean()) if self.size and lengths.sum() else 1.0
        self._norm = k1 * (1 - b + b * lengths / avgdl)  # per-document length normalization
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for doc_id, counter in enumerate(counts):
            for term, tf in counter.items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(doc_id)
                tfs.append(tf)
        self._postings = {
            t: (np.array(ids, dtype=np.int64), np.array(tfs, dtype=np.float64))
            for t, (ids, tfs) in postings.items()
        }
        self._idf = {
            t: math.log(1 + (self.size - len(ids) + 0.5) / (len(ids) + 0.5))
            for t, (ids, _) in self._postings.items()
        }

    def scores(self, query: str) -> NDArray[np.float64]:
        scores = np.zeros(self.size, dtype=np.float64)
        for term in set(self._tokenizer(query)):
            if term in self._postings:
                ids, tf = self._postings[term]
                scores[ids] += self._idf[term] * tf * (self.k1 + 1) / (tf + self._norm[ids])
        return scores

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        """The ``k`` best (document index, score) pairs with a positive score, best first."""
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")[:k]  # stable: equal scores keep index order
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


class Bm25Retriever:
    """BM25 over chunk text (the same raw text that is stored and cited)."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = list(chunks)
        self._index = Bm25Index([c.text for c in self._chunks], k1=k1, b=b)

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        return [
            ScoredChunk(chunk=self._chunks[i], score=s) for i, s in self._index.top(query, top_k)
        ]
