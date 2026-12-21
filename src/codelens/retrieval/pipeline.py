"""Configuration and assembly of a retrieval pipeline: first stage, then optional rerank and MMR."""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, model_validator

from codelens.chunking import Chunk
from codelens.embeddings import Embedder
from codelens.retrieval.bm25_search import Bm25Retriever
from codelens.retrieval.hybrid_search import Fusion, HybridRetriever, Retriever
from codelens.retrieval.mmr import MmrRetriever
from codelens.retrieval.reranker import Reranker, RerankingRetriever
from codelens.retrieval.semantic_search import SemanticRetriever
from codelens.vectorstore import QdrantStore


class RerankSpec(BaseModel):
    model: str = "BAAI/bge-reranker-base"
    candidates: int = 30  # how many first-stage results are reranked


class MmrSpec(BaseModel):
    lambda_: float = 0.7  # 1.0 = pure relevance, 0.0 = pure diversity
    candidates: int = 30


class RetrievalConfig(BaseModel):
    method: Literal["semantic", "bm25", "hybrid"] = "semantic"
    top_k: int = 10
    # hybrid only
    fusion: Fusion = "weighted"
    alpha: float = 0.5  # weight of the dense score in weighted fusion
    rrf_k: int = 60
    candidates: int = 50  # per first-stage retriever
    # bm25 (and the sparse half of hybrid)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    # optional later stages, applied in this order
    rerank: RerankSpec | None = None
    mmr: MmrSpec | None = None

    @model_validator(mode="after")
    def _check(self) -> "RetrievalConfig":
        if not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        if self.method == "hybrid" and self.candidates < self.top_k:
            raise ValueError("candidates must be >= top_k")
        return self

    @property
    def needs_dense_index(self) -> bool:
        return self.method in ("semantic", "hybrid")

    @property
    def needs_embedder(self) -> bool:
        return self.needs_dense_index or self.mmr is not None

    def label(self) -> str:
        base = f"hybrid-{self.fusion}" if self.method == "hybrid" else self.method
        text = f"{base}:top{self.top_k}"
        if self.rerank:
            text += f"+rerank{self.rerank.candidates}"
        if self.mmr:
            text += f"+mmr{self.mmr.lambda_:g}"
        return text


def build_retriever(
    spec: RetrievalConfig,
    *,
    chunks: Sequence[Chunk],
    embedder: Embedder | None,
    store: QdrantStore | None,
    reranker: Reranker | None = None,
) -> Retriever:
    """Assemble the pipeline described by ``spec`` over already-built indexes."""
    retriever: Retriever
    if spec.method == "bm25":
        retriever = Bm25Retriever(chunks, k1=spec.bm25_k1, b=spec.bm25_b)
    else:
        if embedder is None or store is None:
            raise ValueError(f"method {spec.method!r} needs an embedder and a vector index")
        dense = SemanticRetriever(embedder, store)
        if spec.method == "semantic":
            retriever = dense
        else:
            retriever = HybridRetriever(
                dense,
                Bm25Retriever(chunks, k1=spec.bm25_k1, b=spec.bm25_b),
                fusion=spec.fusion,
                alpha=spec.alpha,
                rrf_k=spec.rrf_k,
                candidates=spec.candidates,
            )
    if spec.rerank:
        if reranker is None:
            raise ValueError("rerank is configured but no reranker was provided")
        retriever = RerankingRetriever(retriever, reranker, spec.rerank.candidates)
    if spec.mmr:
        if embedder is None:
            raise ValueError("mmr is configured but no embedder was provided")
        retriever = MmrRetriever(retriever, embedder, spec.mmr.lambda_, spec.mmr.candidates)
    return retriever
