import json
from pathlib import Path

import pytest

from codelens.config import Settings
from codelens.evaluation import run_experiment
from codelens.retrieval import RetrievalConfig, build_retriever
from codelens.retrieval.bm25_search import Bm25Retriever
from codelens.retrieval.mmr import MmrRetriever
from codelens.retrieval.pipeline import MmrSpec, RerankSpec
from codelens.retrieval.reranker import RerankingRetriever
from tests.conftest import FakeEmbedder, make_chunk
from tests.retrieval_helpers import OverlapReranker
from tests.unit.test_experiment_runner import config, setup


class TestRetrievalConfig:
    def test_labels(self) -> None:
        assert RetrievalConfig().label() == "semantic:top10"
        assert RetrievalConfig(method="bm25").label() == "bm25:top10"
        assert RetrievalConfig(method="hybrid", fusion="rrf").label() == "hybrid-rrf:top10"
        full = RetrievalConfig(
            method="hybrid", rerank=RerankSpec(candidates=30), mmr=MmrSpec(lambda_=0.7)
        )
        assert full.label() == "hybrid-weighted:top10+rerank30+mmr0.7"

    def test_what_each_pipeline_needs(self) -> None:
        assert not RetrievalConfig(method="bm25").needs_embedder
        assert RetrievalConfig(method="bm25", mmr=MmrSpec()).needs_embedder
        assert RetrievalConfig(method="hybrid").needs_dense_index
        assert not RetrievalConfig(method="bm25", mmr=MmrSpec()).needs_dense_index

    def test_validation(self) -> None:
        with pytest.raises(ValueError):
            RetrievalConfig(alpha=1.5)
        with pytest.raises(ValueError, match="candidates"):
            RetrievalConfig(method="hybrid", top_k=20, candidates=10)

    def test_old_semantic_config_json_still_loads(self) -> None:
        assert (
            RetrievalConfig.model_validate({"method": "semantic", "top_k": 10}).label()
            == "semantic:top10"
        )


class TestBuildRetriever:
    CHUNKS = [make_chunk("alpha text\n", "a.py"), make_chunk("beta text\n", "b.py")]

    def test_bm25_needs_no_embedder_or_store(self) -> None:
        r = build_retriever(
            RetrievalConfig(method="bm25"), chunks=self.CHUNKS, embedder=None, store=None
        )
        assert isinstance(r, Bm25Retriever)

    def test_dense_methods_require_an_index(self) -> None:
        with pytest.raises(ValueError, match="embedder and a vector index"):
            build_retriever(
                RetrievalConfig(method="hybrid"), chunks=self.CHUNKS, embedder=None, store=None
            )

    def test_stages_are_stacked_in_order_and_require_their_dependencies(self) -> None:
        spec = RetrievalConfig(method="bm25", rerank=RerankSpec(), mmr=MmrSpec())
        r = build_retriever(
            spec,
            chunks=self.CHUNKS,
            embedder=FakeEmbedder(),
            store=None,
            reranker=OverlapReranker(),
        )
        assert isinstance(r, MmrRetriever) and isinstance(r._base, RerankingRetriever)
        assert isinstance(r._base._base, Bm25Retriever)
        with pytest.raises(ValueError, match="reranker"):
            build_retriever(spec, chunks=self.CHUNKS, embedder=FakeEmbedder(), store=None)
        with pytest.raises(ValueError, match="embedder"):
            build_retriever(
                RetrievalConfig(method="bm25", mmr=MmrSpec()),
                chunks=self.CHUNKS,
                embedder=None,
                store=None,
            )


class TestRunnerWithNewPipelines:
    def run(self, tmp_path: Path, retrieval: dict, **kwargs):  # type: ignore[no-untyped-def]
        ds_path, repo, results = setup(tmp_path, "draft")
        cfg = config(ds_path, retrieval=retrieval, id="P0")
        return run_experiment(
            cfg, Settings(data_dir=tmp_path / "data"), results, repo=repo, **kwargs
        )

    def test_bm25_only_run_loads_no_model_and_finds_the_obvious_chunks(
        self, tmp_path: Path
    ) -> None:
        result, _ = self.run(
            tmp_path, {"method": "bm25", "top_k": 3}
        )  # embedder=None: nothing may be loaded
        assert result.metrics["entity.mrr"] == 1.0 and result.index_seconds == 0.0
        assert set(result.stage_latency_ms) == set()  # plain BM25 has no timed sub-stages

    def test_hybrid_rerank_mmr_run_records_stage_latency_and_label(self, tmp_path: Path) -> None:
        retrieval = {
            "method": "hybrid",
            "fusion": "rrf",
            "top_k": 3,
            "candidates": 3,
            "rerank": {"candidates": 3},
            "mmr": {"lambda_": 0.7, "candidates": 3},
        }
        result, path = self.run(
            tmp_path, retrieval, embedder=FakeEmbedder(), reranker=OverlapReranker()
        )
        assert {"dense", "bm25", "fusion", "rerank", "mmr"} <= set(result.stage_latency_ms)
        assert result.config.retrieval.label() == "hybrid-rrf:top3+rerank3+mmr0.7"
        assert json.loads(path.read_text())["config"]["retrieval"]["fusion"] == "rrf"
