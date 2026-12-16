"""LLM access behind a small interface so providers (Gemini now, Groq later) are swappable."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from codelens.exceptions import GenerationError

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int  # reasoning tokens (billed as output by Gemini 2.5)
    latency_s: float


class LLMClient(Protocol):
    model: str

    def generate(self, system: str, prompt: str) -> LLMResponse: ...


class GeminiClient:
    """Google Gemini via the ``google-genai`` SDK. Retries transient errors with backoff."""

    def __init__(
        self,
        api_key: str | None,
        model: str = "gemini-3.5-flash",
        *,
        temperature: float = 0.0,
        max_retries: int = 3,
        timeout_s: int = 60,
        client: Any = None,  # injectable for tests
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self._temperature = temperature
        self._max_retries = max_retries
        self._sleep = sleep
        if client is not None:
            self._client = client
            return
        if not api_key:
            raise GenerationError("GEMINI_API_KEY is not set (put it in .env or the environment)")
        from google import genai
        from google.genai import types

        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=timeout_s * 1000)
        )

    def generate(self, system: str, prompt: str) -> LLMResponse:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system, temperature=self._temperature
        )
        for attempt in range(self._max_retries + 1):
            started = time.perf_counter()
            try:
                response = self._client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
            except errors.APIError as exc:
                retryable = exc.code in _RETRYABLE_STATUS
                if retryable and attempt < self._max_retries:
                    delay = 2.0**attempt
                    logger.warning(
                        "Gemini error %s; retrying in %.0fs (%d/%d)",
                        exc.code, delay, attempt + 1, self._max_retries,
                    )  # fmt: skip
                    self._sleep(delay)
                    continue
                raise GenerationError(f"Gemini request failed (HTTP {exc.code}): {exc}") from exc
            except Exception as exc:  # network errors, timeouts
                raise GenerationError(
                    f"Gemini request failed: {type(exc).__name__}: {exc}"
                ) from exc

            text = response.text
            if not text:
                reason = (
                    response.candidates[0].finish_reason if response.candidates else "no candidates"
                )
                raise GenerationError(f"Gemini returned no text (finish reason: {reason})")
            usage = response.usage_metadata
            return LLMResponse(
                text=text,
                prompt_tokens=(usage.prompt_token_count or 0) if usage else 0,
                completion_tokens=(usage.candidates_token_count or 0) if usage else 0,
                thinking_tokens=(usage.thoughts_token_count or 0) if usage else 0,
                latency_s=time.perf_counter() - started,
            )
        raise GenerationError("unreachable")  # pragma: no cover
