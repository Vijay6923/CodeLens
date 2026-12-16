import math

import pytest

from codelens.chunking import Chunk
from codelens.evaluation.dataset import (
    EvalQuestion,
    ExpectedEntity,
    ResolvedEntity,
    ResolvedQuestion,
)
from codelens.evaluation.retrieval_metrics import (
    aggregate,
    covers,
    hit_at_k,
    judge,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_question,
)
from tests.conftest import make_chunk

T, F = True, False


class TestCovers:
    @pytest.mark.parametrize(
        ("chunk", "entity", "expected"),
        [
            ((10, 20), (10, 20), True),  # identical
            ((1, 100), (10, 20), True),  # chunk contains the whole entity
            ((12, 18), (1, 100), True),  # chunk entirely inside a big entity
            ((90, 110), (1, 100), True),  # 11 of the chunk's 21 lines (52%) are inside
            ((60, 160), (1, 100), False),  # straddles the end: 41% of chunk, 41% of entity
            ((1, 40), (40, 1000), False),  # touches by a single line only
            ((1, 9), (10, 20), False),  # disjoint
            ((21, 30), (10, 20), False),  # disjoint, adjacent
        ],
    )
    def test_cases(self, chunk: tuple[int, int], entity: tuple[int, int], expected: bool) -> None:
        assert covers(*chunk, *entity, 0.5) is expected


class TestPrimitives:
    def test_precision_at_k(self) -> None:
        rel = [T, F, T, F, F]
        assert precision_at_k(rel, 1) == 1.0
        assert precision_at_k(rel, 3) == pytest.approx(2 / 3)
        assert precision_at_k(rel, 5) == pytest.approx(0.4)
        assert precision_at_k([T], 5) == pytest.approx(0.2)  # short list still divided by K

    def test_hit_at_k(self) -> None:
        assert hit_at_k([F, F, T], 2) == 0.0
        assert hit_at_k([F, F, T], 3) == 1.0

    def test_reciprocal_rank(self) -> None:
        assert reciprocal_rank([T]) == 1.0
        assert reciprocal_rank([F, F, T, T]) == pytest.approx(1 / 3)
        assert reciprocal_rank([F, F]) == 0.0
        assert reciprocal_rank([]) == 0.0

    def test_recall_at_k(self) -> None:
        new = [[0], [], [1, 2], []]  # entity 0 at rank 1; entities 1 and 2 at rank 3
        assert recall_at_k(new, 3, 1) == pytest.approx(1 / 3)
        assert recall_at_k(new, 3, 2) == pytest.approx(1 / 3)
        assert recall_at_k(new, 3, 3) == 1.0
        assert recall_at_k(new, 4, 4) == 0.75

    def test_recall_with_nothing_expected_is_undefined(self) -> None:
        assert recall_at_k([[]], 0, 1) is None

    def test_ndcg_hand_computed(self) -> None:
        # gains by rank [2, 0, 1]; best possible ordering of grades [2, 1]
        dcg = 2 / math.log2(2) + 0 + 1 / math.log2(4)
        idcg = 2 / math.log2(2) + 1 / math.log2(3)
        assert ndcg_at_k([2, 0, 1], [2, 1], 3) == pytest.approx(dcg / idcg)

    def test_ndcg_perfect_none_and_undefined(self) -> None:
        assert ndcg_at_k([2, 1], [1, 2], 2) == pytest.approx(1.0)  # ideal order is sorted
        assert ndcg_at_k([0, 0, 0], [2, 1], 3) == 0.0
        assert ndcg_at_k([1], [], 3) is None

    def test_ndcg_rewards_ranking_the_primary_first(self) -> None:
        good = ndcg_at_k([2, 1], [2, 1], 2)
        bad = ndcg_at_k([1, 2], [2, 1], 2)
        assert good is not None and bad is not None and good > bad


def truth(entities: list[tuple[str, int, int, str]], files: list[str]) -> ResolvedQuestion:
    question = EvalQuestion(
        id="q",
        question="?",
        category="basic",
        difficulty="easy",
        expected_files=files,
        expected_entities=[
            ExpectedEntity(file=f, name=f"e{i}", role=r) for i, (f, _, _, r) in enumerate(entities)
        ],  # type: ignore[arg-type]
        key_points=["x"],
    )
    resolved = [
        ResolvedEntity(f, f"e{i}", r, "function", s, e)  # type: ignore[arg-type]
        for i, (f, s, e, r) in enumerate(entities)
    ]
    return ResolvedQuestion(question, resolved)


def chunk(file: str, start: int, end: int) -> Chunk:
    c = make_chunk("x\n" * (end - start + 1), file, start)
    return c.model_copy(update={"end_line": end})


class TestJudgeAndScore:
    # E0: a.py 10-20 primary, E1: a.py 50-60 supporting; expected files a.py and b.py
    GT = truth([("a.py", 10, 20, "primary"), ("a.py", 50, 60, "supporting")], ["a.py", "b.py"])

    def ranked(self) -> list[Chunk]:
        return [
            chunk("a.py", 1, 9),  # rank 1: right file, no entity
            chunk("a.py", 10, 20),  # rank 2: covers E0
            chunk("a.py", 10, 20),  # rank 3: duplicate of rank 2
            chunk("a.py", 40, 70),  # rank 4: covers E1 (entire entity inside chunk)
        ]

    def test_judgement(self) -> None:
        j = judge(self.ranked(), self.GT, 0.5)
        assert j.entity_relevant == [F, T, T, T]
        assert j.entity_new == [[], [0], [], [1]]  # the duplicate earns nothing new
        assert j.file_relevant == [T, T, T, T]
        assert j.file_new == [[0], [], [], []]  # b.py is never retrieved

    def test_scores_at_k4(self) -> None:
        m = score_question(judge(self.ranked(), self.GT, 0.5), self.GT, [1, 2, 4])
        assert m["entity.precision@4"] == pytest.approx(3 / 4)  # duplicates still count here
        assert m["entity.recall@4"] == 1.0
        assert m["entity.recall@2"] == 0.5
        assert m["entity.hit@1"] == 0.0 and m["entity.hit@2"] == 1.0
        assert m["entity.mrr"] == 0.5
        dcg = 2 / math.log2(3) + 1 / math.log2(5)
        idcg = 2 + 1 / math.log2(3)
        assert m["entity.ndcg@4"] == pytest.approx(dcg / idcg)
        assert m["file.recall@4"] == 0.5  # a.py found, b.py not
        assert m["file.mrr"] == 1.0

    def test_duplicates_can_never_push_ndcg_above_one(self) -> None:
        dupes = [chunk("a.py", 10, 20)] * 5 + [chunk("a.py", 50, 60)]
        m = score_question(judge(dupes, self.GT, 0.5), self.GT, [10])
        assert m["entity.ndcg@10"] is not None and m["entity.ndcg@10"] <= 1.0

    def test_one_big_chunk_covering_everything_cannot_exceed_one_either(self) -> None:
        m = score_question(judge([chunk("a.py", 1, 100)], self.GT, 0.5), self.GT, [1, 5])
        assert m["entity.recall@1"] == 1.0
        assert m["entity.ndcg@1"] is not None and m["entity.ndcg@1"] <= 1.0

    def test_wrong_file_scores_zero(self) -> None:
        m = score_question(judge([chunk("c.py", 10, 20)], self.GT, 0.5), self.GT, [1])
        assert m["entity.hit@1"] == 0.0 and m["entity.recall@1"] == 0.0
        assert m["file.hit@1"] == 0.0 and m["entity.ndcg@1"] == 0.0

    def test_empty_retrieval(self) -> None:
        m = score_question(judge([], self.GT, 0.5), self.GT, [5])
        assert m["entity.mrr"] == 0.0 and m["entity.recall@5"] == 0.0
        assert m["entity.precision@5"] == 0.0

    def test_question_without_expected_entities_has_undefined_entity_metrics(self) -> None:
        gt = truth([], ["a.py"])
        m = score_question(judge([chunk("a.py", 1, 5)], gt, 0.5), gt, [5])
        assert m["entity.recall@5"] is None and m["entity.ndcg@5"] is None
        assert m["entity.mrr"] is None and m["entity.precision@5"] is None
        assert m["file.recall@5"] == 1.0 and m["file.mrr"] == 1.0


def test_aggregate_skips_undefined_values() -> None:
    agg = aggregate([{"a": 1.0, "b": None}, {"a": 0.0, "b": 0.5}, {"a": 0.5, "b": None}])
    assert agg == {"a": pytest.approx(0.5), "b": 0.5}
    assert aggregate([{"a": None}]) == {"a": None}
    assert aggregate([]) == {}
