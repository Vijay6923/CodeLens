"""Turn ranked retrieval hits into the context sent to the LLM.

Not a plain concatenation: identical and fully-contained chunks are dropped, a token budget is
enforced (highest-ranked chunks win), and each kept snippet carries an id plus its exact
``path:start-end`` so the model can cite it and we can verify the citation afterwards.
"""

from dataclasses import dataclass

from codelens.chunking import Chunk, ScoredChunk
from codelens.text import estimate_tokens


@dataclass(frozen=True)
class ContextSnippet:
    ref: int  # 1-based id the model cites as [ref]
    chunk: Chunk
    score: float

    @property
    def location(self) -> str:
        c = self.chunk
        return f"{c.file_path}:{c.start_line}-{c.end_line}"

    def render(self) -> str:
        c = self.chunk
        # The closing tag is escaped so retrieved code cannot terminate its own wrapper early.
        body = c.text.rstrip("\n").replace("</snippet>", "<\\/snippet>")
        return (
            f'<snippet id="{self.ref}" path="{c.file_path}" lines="{c.start_line}-{c.end_line}">\n'
            f"{body}\n</snippet>"
        )


@dataclass(frozen=True)
class Context:
    snippets: list[ContextSnippet]
    tokens: int  # estimated
    duplicates_dropped: int
    over_budget_dropped: int

    def render(self) -> str:
        return "\n\n".join(s.render() for s in self.snippets)


def _covered_by(chunk: Chunk, kept: list[ContextSnippet]) -> bool:
    return any(
        k.chunk.file_path == chunk.file_path
        and k.chunk.start_line <= chunk.start_line
        and chunk.end_line <= k.chunk.end_line
        for k in kept
    )


def build_context(hits: list[ScoredChunk], token_budget: int) -> Context:
    kept: list[ContextSnippet] = []
    seen_texts: set[str] = set()
    used = 0
    duplicates = 0
    over_budget = 0

    for hit in sorted(hits, key=lambda h: h.score, reverse=True):
        chunk = hit.chunk
        if chunk.text in seen_texts or _covered_by(chunk, kept):
            duplicates += 1
            continue
        snippet = ContextSnippet(ref=len(kept) + 1, chunk=chunk, score=hit.score)
        cost = estimate_tokens(snippet.render())
        if used + cost > token_budget:
            over_budget += 1
            continue
        kept.append(snippet)
        seen_texts.add(chunk.text)
        used += cost

    return Context(
        snippets=kept, tokens=used, duplicates_dropped=duplicates, over_budget_dropped=over_budget
    )
