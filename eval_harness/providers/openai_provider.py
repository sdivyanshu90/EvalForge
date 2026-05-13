"""OpenAI provider adapter.

The adapter pattern keeps all OpenAI-specific request shaping, retries, token
counting, and error handling behind a small interface. The rest of the harness
only consumes :class:`ModelResponse`, which means swapping to another provider
does not require changing the runner or scorers.
"""

from __future__ import annotations

import os
import time

import httpx
import tiktoken
from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI, BadRequestError, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

from eval_harness.providers.base import ModelProvider
from eval_harness.types import ModelResponse

DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 4
SUPPORTED_MODELS = frozenset({"gpt-4o", "gpt-4o-mini", "o1-preview", "o3-mini"})
REASONING_MODELS = frozenset({"o1-preview", "o3-mini"})
OPENAI_MODEL_PRICING_USD_PER_1K = {
    "gpt-4o": {"input": 0.0050, "output": 0.0150},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.00060},
    "o1-preview": {"input": 0.0150, "output": 0.0600},
    "o3-mini": {"input": 0.0015, "output": 0.0060},
}


class OpenAIProvider(ModelProvider):
    """Async provider adapter for OpenAI chat and reasoning models."""

    def __init__(
        self,
        model_id: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize the OpenAI adapter.

        Args:
            model_id: OpenAI model identifier.
            api_key: Optional API key override.
            base_url: Optional base URL override.
            timeout_seconds: Per-request timeout.

        Returns:
            None.

        Raises:
            ValueError: If the model is unsupported or the API key is missing.

        Example:
            >>> provider = OpenAIProvider(model_id="gpt-4o-mini", api_key="test-key")
            >>> provider.model_id
            'gpt-4o-mini'
        """

        if model_id not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported OpenAI model: {model_id}")

        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            raise ValueError("OPENAI_API_KEY is required to use the OpenAI provider.")

        super().__init__(model_id=model_id, cost_per_1k_tokens=OPENAI_MODEL_PRICING_USD_PER_1K[model_id])
        self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._client = AsyncOpenAI(
            api_key=resolved_api_key,
            base_url=base_url or os.getenv("OPENAI_BASE_URL"),
            http_client=self._http_client,
            timeout=timeout_seconds,
        )

    @property
    def provider_name(self) -> str:
        """Return the provider label used in reports.

        Returns:
            The string `openai`.

        Example:
            >>> OpenAIProvider(model_id="gpt-4o-mini", api_key="test-key").provider_name
            'openai'
        """

        return "openai"

    async def close(self) -> None:
        """Close the underlying HTTP client.

        Returns:
            None.

        Example:
            Provider instances are typically closed by the CLI after a run completes.
        """

        await self._http_client.aclose()

    def _encoding(self) -> tiktoken.Encoding:
        """Resolve the tokenizer used for approximate token counting.

        Returns:
            A tiktoken encoding instance.

        Example:
            >>> OpenAIProvider(model_id="gpt-4o-mini", api_key="test-key")._encoding().name != ""
            True
        """

        try:
            return tiktoken.encoding_for_model(self.model_id)
        except KeyError:
            return tiktoken.get_encoding("cl100k_base")

    def _estimate_tokens(self, text: str) -> int:
        """Estimate tokens for accounting fallback.

        Args:
            text: Text to tokenize.

        Returns:
            Estimated token count.

        Example:
            >>> OpenAIProvider(model_id="gpt-4o-mini", api_key="test-key")._estimate_tokens("hello world") > 0
            True
        """

        return len(self._encoding().encode(text))

    def _build_request_payload(
        self,
        prompt: str,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int,
        stop_sequences: list[str] | None,
    ) -> dict[str, object]:
        """Build the OpenAI Responses API payload.

        The payload uses `object` values because the SDK request schema is a
        heterogeneous nested structure that cannot be expressed precisely without
        depending on SDK-internal types.

        Args:
            prompt: Rendered user prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum output tokens.
            stop_sequences: Optional stop strings.

        Returns:
            Request payload compatible with `AsyncOpenAI.responses.create`.

        Example:
            >>> payload = OpenAIProvider(model_id="gpt-4o-mini", api_key="test-key")._build_request_payload("hi", None, 0.0, 32, None)
            >>> payload["model"]
            'gpt-4o-mini'
        """

        messages: list[dict[str, object]] = []
        if system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": system_prompt}],
                }
            )
        messages.append(
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            }
        )

        payload: dict[str, object] = {
            "model": self.model_id,
            "input": messages,
            "max_output_tokens": max_tokens,
        }
        if stop_sequences:
            payload["stop"] = stop_sequences
        if self.model_id not in REASONING_MODELS:
            payload["temperature"] = temperature
        return payload

    @retry(
        reraise=True,
        stop=stop_after_attempt(DEFAULT_MAX_RETRIES),
        wait=wait_random_exponential(multiplier=1, min=1, max=20),
        retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
    )
    async def _create_response(self, payload: dict[str, object]) -> object:
        """Call the OpenAI Responses API with retry handling.

        Args:
            payload: Request payload built by :meth:`_build_request_payload`.

        Returns:
            SDK response object.

        Example:
            This method is exercised indirectly through :meth:`generate`.
        """

        return await self._client.responses.create(**payload)

    def _extract_output_text(self, response: object) -> str:
        """Extract text content from a Responses API object.

        Args:
            response: SDK response object.

        Returns:
            Flattened output text.

        Example:
            This method falls back across several response layouts for robustness.
        """

        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()

        chunks: list[str] = []
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                text = getattr(content, "text", None)
                if isinstance(text, str) and text.strip():
                    chunks.append(text.strip())
        return "\n".join(chunks).strip()

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop_sequences: list[str] | None = None,
    ) -> ModelResponse:
        """Generate a model response using the OpenAI Responses API.

        Args:
            prompt: Rendered user prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature for non-reasoning models.
            max_tokens: Maximum output tokens.
            stop_sequences: Optional stop strings.

        Returns:
            Normalized model response with token and cost accounting.

        Raises:
            RuntimeError: If the provider request fails.

        Example:
            This method is typically invoked by :class:`eval_harness.runner.EvalRunner`.
        """

        payload = self._build_request_payload(prompt, system_prompt, temperature, max_tokens, stop_sequences)
        started_at = time.perf_counter()
        try:
            response = await self._create_response(payload)
        except RateLimitError as exc:
            raise RuntimeError(f"OpenAI rate limit exceeded for {self.model_id}: {exc}") from exc
        except APITimeoutError as exc:
            raise RuntimeError(f"OpenAI request timed out for {self.model_id}: {exc}") from exc
        except APIConnectionError as exc:
            raise RuntimeError(f"OpenAI connection error for {self.model_id}: {exc}") from exc
        except BadRequestError as exc:
            message = str(exc)
            if "context" in message.lower() or "maximum context" in message.lower():
                raise RuntimeError(f"OpenAI context length exceeded for {self.model_id}: {message}") from exc
            raise RuntimeError(f"OpenAI request rejected for {self.model_id}: {message}") from exc
        except APIError as exc:
            raise RuntimeError(f"OpenAI API error for {self.model_id}: {exc}") from exc

        latency_ms = (time.perf_counter() - started_at) * 1000.0
        output_text = self._extract_output_text(response)
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or self._estimate_tokens((system_prompt or "") + prompt))
        output_tokens = int(getattr(usage, "output_tokens", 0) or self._estimate_tokens(output_text))
        request_cost = await self._record_usage(input_tokens=input_tokens, output_tokens=output_tokens)
        stop_reason = str(getattr(response, "status", "completed"))

        raw_response = {
            "id": str(getattr(response, "id", "")),
            "status": stop_reason,
            "created_at": str(getattr(response, "created_at", "")),
        }
        return ModelResponse(
            model_id=self.model_id,
            provider_name=self.provider_name,
            output_text=output_text,
            latency_ms=latency_ms,
            tokens={"input": input_tokens, "output": output_tokens, "total": input_tokens + output_tokens},
            cost_usd=request_cost,
            stop_reason=stop_reason,
            raw_response=raw_response,
        )


__all__ = ["OPENAI_MODEL_PRICING_USD_PER_1K", "OpenAIProvider", "SUPPORTED_MODELS"]
