"""Anthropic provider adapter.

Anthropic models expose a different request shape and optional extended thinking
controls. This adapter hides those details while preserving the same output and
accounting contract used by the rest of the harness.
"""

from __future__ import annotations

import os
import time

import httpx
from anthropic import APIConnectionError, APIError, APITimeoutError, AsyncAnthropic, BadRequestError, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

from eval_harness.providers.base import ModelProvider
from eval_harness.types import ModelResponse

DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 4
SUPPORTED_MODELS = frozenset({"claude-opus-4-5", "claude-sonnet-4-5", "claude-haiku-4-5"})
ANTHROPIC_MODEL_PRICING_USD_PER_1K = {
    "claude-opus-4-5": {"input": 0.0150, "output": 0.0750},
    "claude-sonnet-4-5": {"input": 0.0030, "output": 0.0150},
    "claude-haiku-4-5": {"input": 0.0008, "output": 0.0040},
}


class AnthropicProvider(ModelProvider):
    """Async provider adapter for Anthropic Claude models."""

    def __init__(
        self,
        model_id: str,
        api_key: str | None = None,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        thinking_budget_tokens: int | None = None,
    ) -> None:
        """Initialize the Anthropic adapter.

        Args:
            model_id: Anthropic model identifier.
            api_key: Optional API key override.
            timeout_seconds: Per-request timeout.
            thinking_budget_tokens: Optional extended thinking token budget.

        Returns:
            None.

        Raises:
            ValueError: If the model is unsupported or the API key is missing.

        Example:
            >>> provider = AnthropicProvider(model_id="claude-haiku-4-5", api_key="test-key")
            >>> provider.model_id
            'claude-haiku-4-5'
        """

        if model_id not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported Anthropic model: {model_id}")

        resolved_api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not resolved_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required to use the Anthropic provider.")

        super().__init__(model_id=model_id, cost_per_1k_tokens=ANTHROPIC_MODEL_PRICING_USD_PER_1K[model_id])
        self._thinking_budget_tokens = thinking_budget_tokens
        self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._client = AsyncAnthropic(api_key=resolved_api_key, timeout=timeout_seconds, http_client=self._http_client)

    @property
    def provider_name(self) -> str:
        """Return the provider label used in reports.

        Returns:
            The string `anthropic`.

        Example:
            >>> AnthropicProvider(model_id="claude-haiku-4-5", api_key="test-key").provider_name
            'anthropic'
        """

        return "anthropic"

    async def close(self) -> None:
        """Close the underlying HTTP client.

        Returns:
            None.

        Example:
            Provider instances are typically closed by the CLI after a run completes.
        """

        await self._http_client.aclose()

    def _build_request_payload(
        self,
        prompt: str,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int,
        stop_sequences: list[str] | None,
    ) -> dict[str, object]:
        """Build the Anthropic messages payload.

        Args:
            prompt: Rendered user prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum output tokens.
            stop_sequences: Optional stop strings.

        Returns:
            Request payload compatible with `AsyncAnthropic.messages.create`.

        Example:
            >>> payload = AnthropicProvider(model_id="claude-haiku-4-5", api_key="test-key")._build_request_payload("hi", None, 0.0, 32, None)
            >>> payload["model"]
            'claude-haiku-4-5'
        """

        payload: dict[str, object] = {
            "model": self.model_id,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt
        if stop_sequences:
            payload["stop_sequences"] = stop_sequences
        if self._thinking_budget_tokens is not None:
            payload["thinking"] = {"type": "enabled", "budget_tokens": self._thinking_budget_tokens}
        return payload

    @retry(
        reraise=True,
        stop=stop_after_attempt(DEFAULT_MAX_RETRIES),
        wait=wait_random_exponential(multiplier=1, min=1, max=20),
        retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
    )
    async def _create_message(self, payload: dict[str, object]) -> object:
        """Call the Anthropic Messages API with retry handling.

        Args:
            payload: Request payload built by :meth:`_build_request_payload`.

        Returns:
            SDK response object.

        Example:
            This method is exercised indirectly through :meth:`generate`.
        """

        return await self._client.messages.create(**payload)

    def _extract_output_text(self, response: object) -> str:
        """Flatten text blocks from an Anthropic messages response.

        Args:
            response: SDK response object.

        Returns:
            Combined text content.

        Example:
            This method tolerates multi-block responses produced by tool-aware models.
        """

        chunks: list[str] = []
        for block in getattr(response, "content", []) or []:
            text = getattr(block, "text", None)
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
        """Generate a model response using Anthropic's Messages API.

        Args:
            prompt: Rendered user prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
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
            response = await self._create_message(payload)
        except RateLimitError as exc:
            raise RuntimeError(f"Anthropic rate limit exceeded for {self.model_id}: {exc}") from exc
        except APITimeoutError as exc:
            raise RuntimeError(f"Anthropic request timed out for {self.model_id}: {exc}") from exc
        except APIConnectionError as exc:
            raise RuntimeError(f"Anthropic connection error for {self.model_id}: {exc}") from exc
        except BadRequestError as exc:
            message = str(exc)
            if "context" in message.lower() or "maximum" in message.lower():
                raise RuntimeError(f"Anthropic context length exceeded for {self.model_id}: {message}") from exc
            raise RuntimeError(f"Anthropic request rejected for {self.model_id}: {message}") from exc
        except APIError as exc:
            raise RuntimeError(f"Anthropic API error for {self.model_id}: {exc}") from exc

        latency_ms = (time.perf_counter() - started_at) * 1000.0
        output_text = self._extract_output_text(response)
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0))
        output_tokens = int(getattr(usage, "output_tokens", 0))
        request_cost = await self._record_usage(input_tokens=input_tokens, output_tokens=output_tokens)
        stop_reason = str(getattr(response, "stop_reason", "completed"))

        raw_response = {
            "id": str(getattr(response, "id", "")),
            "type": str(getattr(response, "type", "message")),
            "stop_reason": stop_reason,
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


__all__ = ["ANTHROPIC_MODEL_PRICING_USD_PER_1K", "AnthropicProvider", "SUPPORTED_MODELS"]
