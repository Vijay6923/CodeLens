from codelens.chunking import AstChunker, Chunk, embedding_text
from codelens.indexing import index_chunks
from codelens.ingestion import SourceFile
from codelens.retrieval import SemanticRetriever
from codelens.vectorstore import QdrantStore
from tests.conftest import FakeEmbedder, make_chunk

SRC = "class Box:\n    def a(self, x: int) -> int:\n        return x\n\n\ndef f():\n    return 1\n"


def chunks_of(src: str, max_chars: int = 10_000) -> dict[str, Chunk]:
    file = SourceFile(relative_path="pkg/mod.py", size_bytes=len(src), sha256="0" * 64, content=src)
    return {
        c.entity_name or c.entity_type or "": c
        for c in AstChunker("function", max_chars).chunk_file(file)
    }


def test_raw_mode_is_the_chunk_text() -> None:
    chunk = make_chunk("x = 1\n")
    assert embedding_text(chunk) == chunk.text == embedding_text(chunk, "raw")


def test_header_mode_adds_file_parent_and_signature_before_the_unchanged_text() -> None:
    method = chunks_of(SRC)["Box.a"]
    text = embedding_text(method, "header")
    assert text.splitlines()[:3] == [
        "# file: pkg/mod.py",
        "# in: Box",
        "# def a(self, x: int) -> int",
    ]
    assert (
        text.endswith(method.text)
        and method.text == "    def a(self, x: int) -> int:\n        return x\n"
    )


def test_header_for_top_level_function_has_no_parent_line() -> None:
    text = embedding_text(chunks_of(SRC)["f"], "header")
    assert text.startswith("# file: pkg/mod.py\n# def f()\n")


def test_header_for_module_chunk_is_only_the_file() -> None:
    chunk = make_chunk("import os\n")  # no entity metadata
    assert embedding_text(chunk, "header") == "# file: pkg/mod.py\nimport os\n"


def test_header_marks_parts_of_split_units() -> None:
    body = "".join(f"    value_{i} = compute({i})\n" for i in range(12))
    src = f"def big():\n{body}"
    file = SourceFile(relative_path="pkg/mod.py", size_bytes=len(src), sha256="0" * 64, content=src)
    parts = AstChunker("function", 120).chunk_file(file)
    assert len(parts) > 1
    text = embedding_text(parts[1], "header")
    assert f"# part 2 of {parts[1].part_count}" in text and "# def big()" in text


def test_header_does_not_modify_the_chunk() -> None:
    chunk = chunks_of(SRC)["Box.a"]
    before = chunk.model_dump()
    embedding_text(chunk, "header")
    assert chunk.model_dump() == before


def test_index_embeds_the_header_but_stores_and_returns_raw_text() -> None:
    embedder, store = FakeEmbedder(), QdrantStore.in_memory("t")
    chunk = chunks_of(SRC)["Box.a"]
    index_chunks(
        [chunk], embedder, store, metadata={},
        embed_text=lambda c: embedding_text(c, "header"),
    )  # fmt: skip
    assert embedder.document_calls == [[embedding_text(chunk, "header")]]
    (hit,) = SemanticRetriever(embedder, store).retrieve("Box a", top_k=1)
    assert hit.chunk.text == chunk.text and "# file:" not in hit.chunk.text


def test_header_lets_a_query_match_the_enclosing_class() -> None:
    """The class name lives only in the header, so only header mode can match a query naming it."""
    embedder = FakeEmbedder()
    scheduler = make_chunk("    def run(self):\n        return 1\n", "pkg/a.py")
    printer = make_chunk("    def run(self):\n        return 1\n", "pkg/b.py")
    chunks = [
        scheduler.model_copy(update={"parent": "Scheduler"}),
        printer.model_copy(update={"parent": "Printer"}),
    ]
    store = QdrantStore.in_memory("t")
    index_chunks(
        chunks, embedder, store, metadata={}, embed_text=lambda c: embedding_text(c, "header")
    )
    top = SemanticRetriever(embedder, store).retrieve("Scheduler run", top_k=1)[0].chunk
    assert top.parent == "Scheduler"
