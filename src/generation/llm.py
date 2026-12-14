"""Chat completions through a local Ollama model."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import httpx
import ollama

from src.config import Settings, settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    pass


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    duration_ms: float  # wall time of the request
    # Ollama's own split; on CPU reading the prompt is usually the slow part.
    # An identical prompt prefix is served from Ollama's cache and takes almost no time.
    prompt_ms: float = 0.0
    generation_ms: float = 0.0
    # True when generation stopped at max_tokens instead of finishing
    truncated: bool = False


class OllamaLLM:
    def __init__(
        self,
        model: str,
        host: str,
        options: dict | None = None,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        max_tokens: int = 400,
        timeout_s: float | None = None,
    ) -> None:
        self.model = model
        self.host = host
        self.num_ctx = num_ctx
        self.options = {
            **(options or {}),
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": max_tokens,
            "seed": 42,
        }
        self._client = ollama.Client(host=host, timeout=timeout_s)

    @classmethod
    def from_settings(cls, s: Settings = settings) -> OllamaLLM:
        return cls(
            model=s.llm_model,
            host=s.ollama_host,
            options=s.ollama_options(),
            temperature=s.llm_temperature,
            num_ctx=s.llm_num_ctx,
            max_tokens=s.llm_max_tokens,
            timeout_s=s.llm_timeout_s,
        )

    def unload(self) -> None:
        """Ask Ollama to drop the model from memory, which also clears its prompt cache."""
        try:
            self._client.generate(model=self.model, keep_alive=0)
        except (ollama.ResponseError, ConnectionError, httpx.HTTPError) as exc:
            logger.warning("could not unload %s: %s", self.model, exc)

    def chat(self, system: str, user: str) -> LLMResponse:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        start = time.perf_counter()
        try:
            resp = self._client.chat(model=self.model, messages=messages, options=self.options)
        except ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise LLMError(f"LLM '{self.model}' not found, run: ollama pull {self.model}") from exc
            raise LLMError(f"Ollama error: {exc.error}") from exc
        except httpx.TimeoutException as exc:
            raise LLMError(f"Ollama did not answer within the timeout ({self.model})") from exc
        except (ConnectionError, httpx.HTTPError) as exc:
            raise LLMError(f"cannot reach Ollama at {self.host}; is it running?") from exc
        duration_ms = (time.perf_counter() - start) * 1000

        prompt_tokens = resp.prompt_eval_count or 0
        if prompt_tokens >= self.num_ctx:
            # Ollama drops the start of the prompt in this case, which would
            # remove the instructions or the first sources
            logger.warning(
                "prompt used %d tokens, the full context window of %d; it was probably cut",
                prompt_tokens, self.num_ctx,
            )
        return LLMResponse(
            text=(resp.message.content or "").strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=resp.eval_count or 0,
            duration_ms=duration_ms,
            prompt_ms=(resp.prompt_eval_duration or 0) / 1e6,  # Ollama reports nanoseconds
            generation_ms=(resp.eval_duration or 0) / 1e6,
            truncated=resp.done_reason == "length",
        )
