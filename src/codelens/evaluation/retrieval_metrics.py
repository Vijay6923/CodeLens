"""Retrieval metrics.

A retriever returns a ranked list of chunks. Each chunk is judged against the ground truth at two
levels:

* **entity level (strict):** a chunk *covers* an expected entity if their line ranges overlap
  "enough" (see ``covers``). This is the headline view.
* **file level (lenient):** a chunk is relevant if it comes from an expected file.

Metrics (``K`` = cutoff, ranks are 1-based):

* Hit@K        1 if any of the top K chunks is relevant, else 0.
* Precision@K  (relevant chunks in top K) / K. A list shorter than K is still divided by K.
* Recall@K     (distinct expected items covered by the top K) / (number of expected items).
* MRR          1 / rank of the first relevant chunk (0 if none). Averaged over questions.
* NDCG@K       DCG@K / IDCG@K with DCG = sum_i gain_i / log2(i + 1). Gain is the grade of the
               expected entity a chunk covers *for the first time* (primary=2, supporting=1), so a
               duplicate or redundant chunk earns 0 and NDCG can never exceed 1. IDCG is the best
               possible ranking: every expected entity in its own chunk, highest grade first.

A metric whose denominator is empty (e.g. entity recall for a question with no expected
entities) is ``None`` and is excluded from averages. It is not counted as 0 or 1.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from codelens.chunking import Chunk
from codelens.evaluation.dataset import ResolvedQuestion

GRADE = {"primary": 2, "supporting": 1}

Metrics = dict[str, float | None]


def covers(
    chunk_start: int, chunk_end: int, entity_start: int, entity_end: int, min_fraction: float
) -> bool:
    """True if the chunk is mostly inside the entity OR contains most of the entity.

    With ``min_fraction`` 0.5: at least half of the chunk's lines lie in the entity, or at least
    half of the entity's lines lie in the chunk. One shared line is not enough: a 990-line entity
    would otherwise be "hit" by any chunk that touches it.
    """
    shared = min(chunk_end, entity_end) - max(chunk_start, entity_start) + 1
    if shared <= 0:
        return False
    chunk_len = chunk_end - chunk_start + 1
    entity_len = entity_end - entity_start + 1
    return shared / chunk_len >= min_fraction or shared / entity_len >= min_fraction


@dataclass(frozen=True)
class RankedJudgement:
    """Per-rank judgement of a retrieved list against one question's ground truth."""

    entity_relevant: list[bool]  # chunk covers at least one expected entity
    entity_new: list[list[int]]  # indices of expected entities first covered at this rank
    file_relevant: list[bool]
    file_new: list[list[int]]  # indices of expected files first seen at this rank


def covered_entities(chunk: Chunk, truth: ResolvedQuestion, min_fraction: float) -> list[int]:
    """Indices of the expected entities this chunk covers."""
    return [
        i
        for i, e in enumerate(truth.entities)
        if e.file == chunk.file_path
        and covers(chunk.start_line, chunk.end_line, e.start_line, e.end_line, min_fraction)
    ]


def judge(chunks: Sequence[Chunk], truth: ResolvedQuestion, min_fraction: float) -> RankedJudgement:
    files = truth.question.expected_files
    covered_so_far: set[int] = set()
    seen_files: set[int] = set()
    judgement = RankedJudgement([], [], [], [])

    for chunk in chunks:
        hit = covered_entities(chunk, truth, min_fraction)
        new_entities = [i for i in hit if i not in covered_so_far]
        covered_so_far.update(hit)
        judgement.entity_relevant.append(bool(hit))
        judgement.entity_new.append(new_entities)

        file_hit = [i for i, f in enumerate(files) if f == chunk.file_path]
        new_files = [i for i in file_hit if i not in seen_files]
        seen_files.update(file_hit)
        judgement.file_relevant.append(bool(file_hit))
        judgement.file_new.append(new_files)
    return judgement


# --- metric primitives (pure, hand-checkable) ------------------------------------------------


def hit_at_k(relevant: Sequence[bool], k: int) -> float:
    return 1.0 if any(relevant[:k]) else 0.0


def precision_at_k(relevant: Sequence[bool], k: int) -> float:
    return sum(relevant[:k]) / k


def reciprocal_rank(relevant: Sequence[bool]) -> float:
    for rank, is_relevant in enumerate(relevant, start=1):
        if is_relevant:
            return 1.0 / rank
    return 0.0


def recall_at_k(new_at_rank: Sequence[Sequence[int]], n_expected: int, k: int) -> float | None:
    if n_expected == 0:
        return None
    return len({i for ranked in new_at_rank[:k] for i in ranked}) / n_expected


def dcg(gains: Sequence[float], k: int) -> float:
    return sum(g / math.log2(rank + 1) for rank, g in enumerate(gains[:k], start=1))


def ndcg_at_k(gains: Sequence[float], ideal_grades: Sequence[float], k: int) -> float | None:
    ideal = dcg(sorted(ideal_grades, reverse=True), k)
    if ideal == 0:
        return None
    return dcg(gains, k) / ideal


# --- per-question scoring -------------------------------------------------------------------


def score_question(
    judgement: RankedJudgement, truth: ResolvedQuestion, ks: Sequence[int]
) -> Metrics:
    """All metrics for one question, keyed like ``entity.recall@5`` / ``file.mrr``."""
    grades = [GRADE[e.role] for e in truth.entities]
    gains = [float(max((grades[i] for i in new), default=0)) for new in judgement.entity_new]
    n_entities = len(truth.entities)
    n_files = len(truth.question.expected_files)
    has_entities = n_entities > 0

    metrics: Metrics = {
        "entity.mrr": reciprocal_rank(judgement.entity_relevant) if has_entities else None,
        "file.mrr": reciprocal_rank(judgement.file_relevant),
    }
    for k in ks:
        metrics[f"entity.hit@{k}"] = (
            hit_at_k(judgement.entity_relevant, k) if has_entities else None
        )
        metrics[f"entity.precision@{k}"] = (
            precision_at_k(judgement.entity_relevant, k) if has_entities else None
        )
        metrics[f"entity.recall@{k}"] = recall_at_k(judgement.entity_new, n_entities, k)
        metrics[f"entity.ndcg@{k}"] = ndcg_at_k(gains, grades, k) if has_entities else None
        metrics[f"file.hit@{k}"] = hit_at_k(judgement.file_relevant, k)
        metrics[f"file.precision@{k}"] = precision_at_k(judgement.file_relevant, k)
        metrics[f"file.recall@{k}"] = recall_at_k(judgement.file_new, n_files, k)
    return metrics


def aggregate(per_question: Sequence[Metrics]) -> Metrics:
    """Mean of each metric over the questions where it is defined (None values are skipped)."""
    keys = list(per_question[0]) if per_question else []
    result: Metrics = {}
    for key in keys:
        values = [m[key] for m in per_question if m.get(key) is not None]
        result[key] = (sum(values) / len(values)) if values else None  # type: ignore[arg-type]
    return result
