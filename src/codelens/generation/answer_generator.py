import time
from dataclasses import dataclass
from typing import Protocol

from codelens.chunking import ScoredChunk
from codelens.generation.citations import CitationReport, verify_citations
from codelens.generation.context_builder import Context, build_context
from codelens.generation.llm_client import LLMClient, LLMResponse
from codelens.generation.prompt_builder import SYSTEM_PROMPT, build_user_prompt

NO_EVIDENCE_ANSWER = (
    "I could not retrieve any code from the index that is relevant to this question, "
    "so I can't answer it from the source."
)


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]: ...


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    hits: list[ScoredChunk]  # everything retrieved, in rank order
    context: Context  # what was actually sent to the LLM
    citations: CitationReport
    llm: LLMResponse | None  # None when no LLM call was made
    retrieval_s: float


class AnswerGenerator:
    """retrieve -> build context -> prompt the LLM -> verify citations."""

    def __init__(
        self, retriever: Retriever, llm: LLMClient, *, top_k: int = 8, token_budget: int = 6000
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._top_k = top_k
        self._token_budget = token_budget

    def answer(self, question: str) -> Answer:
        started = time.perf_counter()
        hits = self._retriever.retrieve(question, self._top_k)
        retrieval_s = time.perf_counter() - started

        context = build_context(hits, self._token_budget)
        if not context.snippets:
            return Answer(
                question, NO_EVIDENCE_ANSWER, hits, context,
                CitationReport([], []), None, retrieval_s,
            )  # fmt: skip

        response = self._llm.generate(SYSTEM_PROMPT, build_user_prompt(question, context))
        return Answer(
            question=question,
            text=response.text,
            hits=hits,
            context=context,
            citations=verify_citations(response.text, context),
            llm=response,
            retrieval_s=retrieval_s,
        )
