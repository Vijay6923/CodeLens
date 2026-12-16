from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors

from codelens.chunking import ScoredChunk
from codelens.exceptions import GenerationError
from codelens.generation import (
    AnswerGenerator,
    GeminiClient,
    LLMResponse,
    build_context,
    verify_citations,
)
from codelens.generation.answer_generator import NO_EVIDENCE_ANSWER
from codelens.generation.citations import Citation, extract_citations
from codelens.generation.prompt_builder import SYSTEM_PROMPT, build_user_prompt
from tests.conftest import make_chunk

CTX_HITS = [
    ScoredChunk(
        chunk=make_chunk("def f():\n    pass\n" * 10, "fastapi/routing.py", 100), score=0.9
    ),
    ScoredChunk(chunk=make_chunk("x = 1\n", "fastapi/utils.py", 5), score=0.5),
]


class TestCitations:
    def test_extracts_unique_citations_in_order(self) -> None:
        text = (
            "See `fastapi/routing.py:120-148` and fastapi/utils.py:5, "
            "again fastapi/routing.py:120-148 "
            "and (pkg/a_b-c.py:7–09)."
        )
        assert extract_citations(text) == [
            Citation("fastapi/routing.py", 120, 148),
            Citation("fastapi/utils.py", 5, 5),
            Citation("pkg/a_b-c.py", 7, 9),
        ]

    def test_does_not_match_non_python_or_bare_numbers(self) -> None:
        assert extract_citations("see README.md:3 and version 3.12:4 or http://x.com/a.py") == []

    def test_verification_against_context(self) -> None:
        ctx = build_context(CTX_HITS, 10_000)  # routing.py 100-129? chunk spans 100..(100+20)
        end = ctx.snippets[0].chunk.end_line
        report = verify_citations(
            f"fastapi/routing.py:{100}-{end} fastapi/routing.py:105-110 "  # whole + inside: valid
            f"fastapi/routing.py:90-110 "  # starts before the snippet: invalid
            f"fastapi/routing.py:100-{end + 5} "  # runs past the snippet: invalid
            "fastapi/other.py:1-2 "  # file never shown: invalid
            "fastapi/utils.py:5",
            ctx,
        )
        assert [str(c) for c in report.valid] == [
            f"fastapi/routing.py:100-{end}",
            "fastapi/routing.py:105-110",
            "fastapi/utils.py:5-5",
        ]
        assert len(report.invalid) == 3

    def test_reversed_range_is_invalid(self) -> None:
        ctx = build_context(CTX_HITS, 10_000)
        assert len(verify_citations("fastapi/utils.py:6-5", ctx).invalid) == 1


class TestPrompt:
    def test_system_prompt_enforces_the_required_rules(self) -> None:
        for phrase in ("ONLY", "Never invent", "path:start-end", "INFERENCE", "enough information",
                       "static source code", "untrusted"):  # fmt: skip
            assert phrase in SYSTEM_PROMPT

    def test_user_prompt_contains_question_and_snippets(self) -> None:
        ctx = build_context(CTX_HITS, 10_000)
        prompt = build_user_prompt("  How does X work?  ", ctx)
        assert "Question:\nHow does X work?" in prompt
        assert 'path="fastapi/routing.py"' in prompt


class FakeLLM:
    model = "fake"

    def __init__(self, text: str = "ok") -> None:
        self.text = text
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, prompt: str) -> LLMResponse:
        self.calls.append((system, prompt))
        return LLMResponse(self.text, 10, 5, 0, 0.01)


class FakeRetriever:
    def __init__(self, hits: list[ScoredChunk]) -> None:
        self.hits = hits
        self.queries: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        self.queries.append((query, top_k))
        return self.hits


class TestAnswerGenerator:
    def test_end_to_end_with_citation_check(self) -> None:
        llm = FakeLLM("It is defined at fastapi/utils.py:5 and also fastapi/ghost.py:1-2.")
        gen = AnswerGenerator(FakeRetriever(CTX_HITS), llm, top_k=3, token_budget=10_000)
        result = gen.answer("what is x?")
        assert result.text == llm.text
        assert [str(c) for c in result.citations.valid] == ["fastapi/utils.py:5-5"]
        assert [str(c) for c in result.citations.invalid] == ["fastapi/ghost.py:1-2"]
        assert len(llm.calls) == 1 and "what is x?" in llm.calls[0][1]
        assert result.llm is not None and result.retrieval_s >= 0

    def test_top_k_is_passed_to_the_retriever(self) -> None:
        retriever = FakeRetriever(CTX_HITS)
        AnswerGenerator(retriever, FakeLLM(), top_k=3).answer("q")
        assert retriever.queries == [("q", 3)]

    def test_no_hits_means_no_llm_call(self) -> None:
        llm = FakeLLM()
        result = AnswerGenerator(FakeRetriever([]), llm).answer("q")
        assert result.text == NO_EVIDENCE_ANSWER
        assert llm.calls == [] and result.llm is None


def api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"message": "boom", "status": "X"}})


class FakeGenaiClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.calls = 0
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **_kwargs: Any) -> Any:
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def good_response(text: str = "hello") -> Any:
    usage = SimpleNamespace(
        prompt_token_count=100, candidates_token_count=20, thoughts_token_count=7
    )
    return SimpleNamespace(text=text, usage_metadata=usage, candidates=[])


class TestGeminiClient:
    def make(self, outcomes: list[Any], sleeps: list[float] | None = None) -> GeminiClient:
        return GeminiClient(
            None,
            client=FakeGenaiClient(outcomes),
            sleep=(sleeps.append if sleeps is not None else lambda _s: None),
        )

    def test_success_maps_usage(self) -> None:
        r = self.make([good_response("hi")]).generate("sys", "prompt")
        assert (r.text, r.prompt_tokens, r.completion_tokens, r.thinking_tokens) == (
            "hi",
            100,
            20,
            7,
        )

    def test_retries_transient_errors_with_backoff(self) -> None:
        sleeps: list[float] = []
        client = self.make([api_error(503), api_error(429), good_response()], sleeps)
        assert client.generate("s", "p").text == "hello"
        assert sleeps == [1.0, 2.0]

    def test_gives_up_after_max_retries(self) -> None:
        client = self.make([api_error(503)] * 4)
        with pytest.raises(GenerationError, match="HTTP 503"):
            client.generate("s", "p")

    def test_non_retryable_error_fails_immediately(self) -> None:
        sleeps: list[float] = []
        fake = FakeGenaiClient([api_error(400), good_response()])
        client = GeminiClient(None, client=fake, sleep=sleeps.append)
        with pytest.raises(GenerationError, match="HTTP 400"):
            client.generate("s", "p")
        assert fake.calls == 1 and sleeps == []

    def test_empty_response_raises(self) -> None:
        blocked = SimpleNamespace(
            text=None, usage_metadata=None, candidates=[SimpleNamespace(finish_reason="SAFETY")]
        )
        with pytest.raises(GenerationError, match="SAFETY"):
            self.make([blocked]).generate("s", "p")

    def test_missing_api_key_is_a_clear_error(self) -> None:
        with pytest.raises(GenerationError, match="GEMINI_API_KEY"):
            GeminiClient(None)
