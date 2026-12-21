from codelens.retrieval import RerankingRetriever
from tests.retrieval_helpers import FixedRetriever, OverlapReranker, hit, names


class TestReranking:
    POOL = [hit("A", 0.9), hit("B", 0.8), hit("C", 0.7), hit("D", 0.6)]

    def reranker(self, base: FixedRetriever, candidates: int = 4) -> RerankingRetriever:
        return RerankingRetriever(base, OverlapReranker(), candidates=candidates)

    def test_reorders_by_reranker_score_and_trims_to_top_k(self) -> None:
        # "text of D" overlaps D's text on 3 words and every other text on 2 ("text", "of")
        result = self.reranker(FixedRetriever(self.POOL)).retrieve("text of D", top_k=2)
        assert names(result) == ["D", "A"]  # D first; the tied rest keep first-stage order
        assert [h.score for h in result] == [3.0, 2.0]

    def test_ties_keep_first_stage_order(self) -> None:
        result = self.reranker(FixedRetriever(self.POOL)).retrieve("nothing matches", top_k=4)
        assert names(result) == ["A", "B", "C", "D"]

    def test_only_the_candidate_pool_is_reranked(self) -> None:
        base = FixedRetriever(self.POOL)
        result = self.reranker(base, candidates=2).retrieve("text of D", top_k=2)
        assert base.asked == [2] and set(names(result)) == {"A", "B"}  # D was outside the pool

    def test_records_rerank_time_and_keeps_base_timings(self) -> None:
        retriever = self.reranker(FixedRetriever(self.POOL))
        retriever.retrieve("q", top_k=2)
        assert set(retriever.timings) == {"base", "rerank"}
