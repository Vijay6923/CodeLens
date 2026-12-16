"""Extract ``path:start-end`` citations from an answer and check them against the context.

This only verifies that a citation points at lines the model was actually shown. It cannot tell
whether the cited code supports the claim; that needs the evaluation work in Phase 2.
"""

import re
from dataclasses import dataclass

from codelens.generation.context_builder import Context

_CITATION = re.compile(r"(?<![\w/.-])(\w[\w./-]*\.py):(\d+)(?:\s*[-–]\s*(\d+))?")


@dataclass(frozen=True)
class Citation:
    path: str
    start: int
    end: int

    def __str__(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"


@dataclass(frozen=True)
class CitationReport:
    valid: list[Citation]
    invalid: list[Citation]


def extract_citations(text: str) -> list[Citation]:
    """Unique citations in order of first appearance."""
    found: dict[Citation, None] = {}
    for match in _CITATION.finditer(text):
        start = int(match[2])
        end = int(match[3]) if match[3] else start
        found[Citation(match[1], start, end)] = None
    return list(found)


def verify_citations(text: str, context: Context) -> CitationReport:
    valid: list[Citation] = []
    invalid: list[Citation] = []
    for citation in extract_citations(text):
        supported = citation.start <= citation.end and any(
            s.chunk.file_path == citation.path
            and s.chunk.start_line <= citation.start
            and citation.end <= s.chunk.end_line
            for s in context.snippets
        )
        (valid if supported else invalid).append(citation)
    return CitationReport(valid=valid, invalid=invalid)
