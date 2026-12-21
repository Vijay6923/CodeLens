"""Run the AST parser and chunkers over the real FastAPI checkout (skipped if it is not cloned).

Needs no model or network: it reads the checkout that `codelens index/ingest` created.
"""

from collections import Counter
from pathlib import Path

import pytest

from codelens.chunking import AstChunker
from codelens.evaluation.dataset import index_entities
from codelens.ingestion import FilterConfig, collect_source_files
from codelens.parsing import parse_module
from codelens.text import split_lines

ROOT = Path("data/repos/fastapi__fastapi")
pytestmark = pytest.mark.skipif(
    not (ROOT / "fastapi").is_dir(), reason="FastAPI checkout not present"
)


@pytest.fixture(scope="module")
def files():
    return collect_source_files(ROOT, FilterConfig(include_paths=("fastapi",)))


def test_every_file_parses(files) -> None:
    assert files and all(parse_module(f).error is None for f in files)


@pytest.mark.parametrize("granularity", ["function", "class"])
def test_chunks_partition_every_file(files, granularity: str) -> None:
    chunker = AstChunker(granularity, 1500)  # type: ignore[arg-type]
    for f in files:
        lines = split_lines(f.content)
        seen: Counter[int] = Counter()
        for c in chunker.chunk_file(f):
            assert c.text == "".join(lines[c.start_line - 1 : c.end_line])
            assert len(c.text) <= 1500 or c.start_line == c.end_line
            seen.update(range(c.start_line, c.end_line + 1))
        bad = [i for i, t in enumerate(lines, 1) if t.strip() and seen[i] != 1]
        assert not bad, (f.relative_path, bad[:5])


def test_parser_agrees_with_the_independent_ground_truth_resolver(files) -> None:
    """Resolver (ground truth) and parser (system) are separate code on purpose; they must agree."""
    mismatches = []
    for f in files:
        truth = index_entities(f.content)
        for e in parse_module(f).entities:
            expected_end = e.header_end_line if e.kind == "class" else e.end_line
            ranges = {(s, end) for _, s, end in truth.get(e.qualified_name, [])}
            if (e.start_line, expected_end) not in ranges:
                mismatches.append(
                    (f.relative_path, e.qualified_name, (e.start_line, expected_end), ranges)
                )
    assert not mismatches, mismatches[:5]
