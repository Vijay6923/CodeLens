import pytest

from codelens.retrieval import HybridRetriever, rrf_fusion, weighted_fusion
from codelens.retrieval.hybrid_search import min_max
from tests.retrieval_helpers import FixedRetriever, hit, names, scores_by_name


class TestMinMax:
    def test_scales_to_unit_interval(self) -> None:
        assert min_max([2.0, 4.0, 6.0]) == [0.0, 0.5, 1.0]

    def test_no_spread_single_item_and_empty(self) -> None:
        assert min_max([3.0, 3.0]) == [1.0, 1.0]
        assert min_max([7.0]) == [1.0]
        assert min_max([]) == []


class TestWeightedFusion:
    DENSE = [hit("A", 0.9), hit("B", 0.5), hit("C", 0.1)]  # normalized 1.0, 0.5, 0.0
    SPARSE = [hit("B", 10.0), hit("D", 5.0), hit("A", 0.0)]  # normalized 1.0, 0.5, 0.0

    def test_hand_computed_scores(self) -> None:
        fused = weighted_fusion(self.DENSE, self.SPARSE, 0.5)
        assert scores_by_name(fused) == {
            "B": pytest.approx(0.75),  # 0.5 * 0.5 + 0.5 * 1.0
            "A": pytest.approx(0.5),  # 0.5 * 1.0 + 0.5 * 0.0
            "D": pytest.approx(0.25),  # absent from dense: 0.5 * 0.5
            "C": pytest.approx(0.0),
        }
        assert names(fused) == ["B", "A", "D", "C"]

    def test_alpha_one_is_dense_order_and_zero_is_sparse_order(self) -> None:
        assert names(weighted_fusion(self.DENSE, self.SPARSE, 1.0))[:3] == ["A", "B", "C"]
        assert names(weighted_fusion(self.DENSE, self.SPARSE, 0.0))[:2] == ["B", "D"]

    def test_chunk_missing_from_one_list_contributes_zero_there(self) -> None:
        fused = weighted_fusion([hit("A", 1.0)], [hit("Z", 1.0)], 0.5)
        assert scores_by_name(fused) == {"A": 0.5, "Z": 0.5}

    def test_invalid_alpha_and_empty_inputs(self) -> None:
        with pytest.raises(ValueError):
            weighted_fusion([], [], 1.5)
        assert weighted_fusion([], [], 0.5) == []


class TestRrf:
    def test_hand_computed_scores(self) -> None:
        first = [hit("A", 0), hit("B", 0), hit("C", 0)]
        second = [hit("B", 0), hit("D", 0), hit("A", 0)]
        fused = rrf_fusion([first, second], k=60)
        assert scores_by_name(fused) == {
            "B": pytest.approx(1 / 62 + 1 / 61),
            "A": pytest.approx(1 / 61 + 1 / 63),
            "D": pytest.approx(1 / 62),
            "C": pytest.approx(1 / 63),
        }
        assert names(fused) == ["B", "A", "D", "C"]

    def test_ignores_score_values_and_validates_k(self) -> None:
        a = rrf_fusion([[hit("A", 100.0), hit("B", 0.001)]])
        b = rrf_fusion([[hit("A", 0.2), hit("B", 0.1)]])
        assert [h.score for h in a] == [h.score for h in b]
        with pytest.raises(ValueError):
            rrf_fusion([], k=-1)


class TestHybridRetriever:
    def test_asks_each_retriever_for_the_candidate_pool_and_returns_top_k(self) -> None:
        dense = FixedRetriever([hit("A", 0.9), hit("B", 0.5)])
        sparse = FixedRetriever([hit("B", 3.0), hit("C", 1.0)])
        retriever = HybridRetriever(dense, sparse, fusion="rrf", candidates=50)
        result = retriever.retrieve("q", top_k=2)
        assert dense.asked == sparse.asked == [50]
        assert len(result) == 2 and names(result)[0] == "B"  # B is in both lists
        assert set(retriever.timings) == {"dense", "bm25", "fusion"}

    def test_pool_is_at_least_top_k(self) -> None:
        dense = FixedRetriever([hit("A", 1.0)])
        HybridRetriever(dense, FixedRetriever([]), candidates=3).retrieve("q", top_k=10)
        assert dense.asked == [10]
