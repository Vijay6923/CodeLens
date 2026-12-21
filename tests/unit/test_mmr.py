import numpy as np
import pytest

from codelens.chunking import Chunk, ScoredChunk
from codelens.retrieval import MmrRetriever, mmr_select
from tests.conftest import FakeEmbedder, make_chunk
from tests.retrieval_helpers import FixedRetriever, hit, names


class TestMmr:
    # candidates 0 and 1 are identical to each other; candidate 2 is different
    SIM = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.float32)

    def test_lambda_one_is_the_relevance_order(self) -> None:
        assert mmr_select([1.0, 0.9, 0.8], self.SIM, 3, 1.0) == [0, 1, 2]

    def test_diversity_pushes_the_duplicate_down(self) -> None:
        # step 2 at lambda 0.5: candidate 1 scores 0.5*0.5 - 0.5*1 = -0.25, candidate 2 scores 0
        assert mmr_select([1.0, 0.9, 0.8], self.SIM, 3, 0.5) == [0, 2, 1]

    def test_lambda_zero_is_pure_diversity(self) -> None:
        assert mmr_select([1.0, 0.9, 0.8], self.SIM, 3, 0.0) == [0, 2, 1]

    def test_k_limits_and_edge_cases(self) -> None:
        assert mmr_select([1.0, 0.9, 0.8], self.SIM, 2, 0.5) == [0, 2]
        assert mmr_select([], np.zeros((0, 0), dtype=np.float32), 3, 0.5) == []
        with pytest.raises(ValueError):
            mmr_select([1.0], np.ones((1, 1), dtype=np.float32), 1, 1.5)

    def test_retriever_drops_an_identical_chunk_for_a_different_one(self) -> None:
        same = make_chunk("alpha beta gamma\n", "x.py")
        twin = Chunk(**{**same.model_dump(), "chunk_id": "twin", "file_path": "y.py"})
        other = make_chunk("delta epsilon zeta\n", "z.py")
        base = FixedRetriever(
            [
                ScoredChunk(chunk=same, score=1.0),
                ScoredChunk(chunk=twin, score=0.95),
                ScoredChunk(chunk=other, score=0.5),
            ]
        )
        result = MmrRetriever(base, FakeEmbedder(), lambda_=0.5, candidates=3).retrieve("q", 2)
        assert [h.chunk.file_path for h in result] == ["x.py", "z.py"]

    def test_single_candidate_and_validation(self) -> None:
        base = FixedRetriever([hit("A", 1.0)])
        assert names(MmrRetriever(base, FakeEmbedder()).retrieve("q", 3)) == ["A"]
        with pytest.raises(ValueError):
            MmrRetriever(base, FakeEmbedder(), lambda_=2.0)
