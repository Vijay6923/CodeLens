"""Descriptive statistics for a set of chunks (spec 6.3: recorded for every strategy)."""

import statistics
from collections import Counter
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel

from codelens.chunking.base import Chunk
from codelens.text import estimate_tokens


class ChunkStats(BaseModel):
    count: int
    mean_chars: float
    median_chars: float
    min_chars: int
    max_chars: int
    p95_chars: float
    oversized: int  # chunks longer than the size limit (e.g. one very long line)
    truncated: int  # chunks that had lines dropped to respect the limit
    est_tokens_mean: float  # estimated (chars/4), not a real tokenizer
    est_tokens_max: int
    entity_types: dict[str, int] = {}  # chunk count per entity_type (AST chunkers)


def compute_chunk_stats(chunks: Sequence[Chunk], size_limit: int) -> ChunkStats:
    if not chunks:
        return ChunkStats(
            count=0, mean_chars=0, median_chars=0, min_chars=0, max_chars=0, p95_chars=0,
            oversized=0, truncated=0, est_tokens_mean=0, est_tokens_max=0,
        )  # fmt: skip
    sizes = [len(c.text) for c in chunks]
    tokens = [estimate_tokens(c.text) for c in chunks]
    return ChunkStats(
        count=len(chunks),
        mean_chars=round(statistics.fmean(sizes), 1),
        median_chars=float(statistics.median(sizes)),
        min_chars=min(sizes),
        max_chars=max(sizes),
        p95_chars=float(np.percentile(sizes, 95)),
        oversized=sum(s > size_limit for s in sizes),
        truncated=sum(c.truncated for c in chunks),
        est_tokens_mean=round(statistics.fmean(tokens), 1),
        est_tokens_max=max(tokens),
        entity_types=dict(Counter(c.entity_type for c in chunks if c.entity_type)),
    )
