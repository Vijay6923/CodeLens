import math

import pytest

from codelens.retrieval.bm25_search import Bm25Index, Bm25Retriever
from codelens.retrieval.tokenizer import tokenize_code
from tests.conftest import make_chunk


class TestTokenizer:
    def test_snake_case_keeps_whole_and_parts(self) -> None:
        assert tokenize_code("solve_dependencies") == [
            "solve_dependencies",
            "solve",
            "dependencies",
        ]

    def test_camel_case_keeps_whole_and_parts(self) -> None:
        assert tokenize_code("OAuth2PasswordBearer") == [
            "oauth2passwordbearer", "auth", "password", "bearer",
        ]  # fmt: skip

    def test_acronyms_and_dunder(self) -> None:
        assert tokenize_code("HTTPException") == ["httpexception", "http", "exception"]
        assert tokenize_code("__init__") == ["__init__", "init"]

    def test_plain_words_and_punctuation(self) -> None:
        assert tokenize_code("How does it work? (really)") == [
            "how",
            "does",
            "it",
            "work",
            "really",
        ]

    def test_short_tokens_dropped_and_empty(self) -> None:
        assert tokenize_code("a = b + 1") == []
        assert tokenize_code("") == []

    def test_query_and_code_produce_the_same_tokens(self) -> None:
        assert tokenize_code("def get_dependant(path):") == [
            "def",
            "get_dependant",
            "get",
            "dependant",
            "path",
        ]


class TestBm25Index:
    DOCS = ["apple banana", "apple apple cherry", "durian"]

    def test_scores_match_the_formula(self) -> None:
        idx = Bm25Index(self.DOCS, k1=1.5, b=0.75)
        idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))  # apple is in 2 of 3 documents
        avgdl = (2 + 3 + 1) / 3

        def expected(tf: int, dl: int) -> float:
            return idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * dl / avgdl))

        scores = idx.scores("apple")
        assert scores[0] == pytest.approx(expected(1, 2))
        assert scores[1] == pytest.approx(expected(2, 3))
        assert scores[2] == 0.0

    def test_ranking_and_positive_scores_only(self) -> None:
        idx = Bm25Index(self.DOCS)
        assert [i for i, _ in idx.top("apple", 10)] == [1, 0]  # doc 2 has no match, so it is absent
        assert idx.top("zzz", 5) == []
        assert idx.top("", 5) == []

    def test_rare_term_outweighs_common_term(self) -> None:
        idx = Bm25Index(["common rare", "common", "common", "common"])
        assert idx.top("common rare", 1)[0][0] == 0
        assert idx.scores("rare")[0] > idx.scores("common")[0]

    def test_repeated_query_terms_count_once(self) -> None:
        idx = Bm25Index(self.DOCS)
        assert list(idx.scores("apple apple apple")) == list(idx.scores("apple"))

    def test_saturation_and_length_normalization(self) -> None:
        idx = Bm25Index(["filler " * 50 + "needle", "filler needle"], k1=1.5, b=0.75)
        short, long_ = idx.scores("needle")[1], idx.scores("needle")[0]
        assert short > long_  # same term frequency, shorter document scores higher

    def test_ties_keep_document_order(self) -> None:
        idx = Bm25Index(["same words", "same words", "other"])
        assert [i for i, _ in idx.top("same", 2)] == [0, 1]

    def test_empty_corpus_and_invalid_parameters(self) -> None:
        assert Bm25Index([]).top("anything", 3) == []
        with pytest.raises(ValueError):
            Bm25Index(["a b"], b=1.5)


class TestBm25Retriever:
    CHUNKS = [
        make_chunk(
            "def solve_dependencies(request):\n    return resolve(request)\n", "dep/utils.py"
        ),
        make_chunk("def render_page(template):\n    return template.render()\n", "web/pages.py"),
        make_chunk("# resolve things\nthings = resolve_all()\n", "misc/things.py"),
    ]

    def test_exact_identifier_ranks_its_definition_first(self) -> None:
        hits = Bm25Retriever(self.CHUNKS).retrieve("where is solve_dependencies defined", top_k=3)
        assert hits[0].chunk.file_path == "dep/utils.py"

    def test_descriptive_words_match_identifier_parts(self) -> None:
        hits = Bm25Retriever(self.CHUNKS).retrieve("render the page", top_k=1)
        assert hits[0].chunk.file_path == "web/pages.py"

    def test_top_k_validation_and_limits(self) -> None:
        r = Bm25Retriever(self.CHUNKS)
        assert len(r.retrieve("resolve", top_k=1)) == 1
        with pytest.raises(ValueError):
            r.retrieve("resolve", top_k=0)
