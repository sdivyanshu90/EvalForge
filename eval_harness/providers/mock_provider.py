"""Deterministic mock provider used for tests and dry runs.

The mock provider makes scorer and runner tests fast, reproducible, and free of
network dependency. Because it still emits realistic latency, token, and cost
metadata, the rest of the harness can be tested under conditions that resemble
real provider behavior.
"""

from __future__ import annotations

import asyncio

from eval_harness.providers.base import ModelProvider
from eval_harness.types import ModelResponse

DEFAULT_LATENCY_MS = 5.0


class MockProvider(ModelProvider):
    """Deterministic provider for unit and integration tests."""

    def __init__(
        self,
        model_id: str = "mock:deterministic",
        response_map: dict[str, str] | None = None,
        default_response: str = "The answer is 0.",
        error_map: dict[str, str] | None = None,
        latency_ms: float = DEFAULT_LATENCY_MS,
        token_overrides: dict[str, dict[str, int]] | None = None,
    ) -> None:
        """Initialize the mock provider.

        Args:
            model_id: Logical mock model identifier.
            response_map: Exact prompt to response mapping.
            default_response: Fallback response when no mapping exists.
            error_map: Prompt substring to error message mapping.
            latency_ms: Simulated latency per call.
            token_overrides: Optional prompt-specific token accounting overrides.

        Returns:
            None.

        Example:
            >>> provider = MockProvider(response_map={"hi": "hello"})
            >>> provider.model_id
            'mock:deterministic'
        """

        super().__init__(model_id=model_id, cost_per_1k_tokens={"input": 0.0, "output": 0.0})
        self._response_map = response_map or {}
        self._default_response = default_response
        self._error_map = error_map or {}
        self._latency_ms = latency_ms
        self._token_overrides = token_overrides or {}

    @property
    def provider_name(self) -> str:
        """Return the provider label used in reports.

        Returns:
            The string `mock`.

        Example:
            >>> MockProvider().provider_name
            'mock'
        """

        return "mock"

    def _resolve_response(self, prompt: str) -> str:
        """Resolve the deterministic response for a prompt.

        Args:
            prompt: Incoming prompt.

        Returns:
            The configured mock response.

        Raises:
            RuntimeError: If the prompt matches a configured simulated error.

        Example:
            >>> MockProvider(response_map={"x": "y"})._resolve_response("x")
            'y'
        """

        for needle, message in self._error_map.items():
            if needle in prompt:
                raise RuntimeError(message)
        return self._response_map.get(prompt, self._default_response)

    def _resolve_tokens(self, prompt: str, output_text: str) -> tuple[int, int]:
        """Resolve prompt and completion token counts.

        Args:
            prompt: Incoming prompt.
            output_text: Mock output text.

        Returns:
            Tuple of `(input_tokens, output_tokens)`.

        Example:
            >>> MockProvider()._resolve_tokens("one two", "three")
            (2, 1)
        """

        override = self._token_overrides.get(prompt)
        if override is not None:
            return int(override.get("input", 0)), int(override.get("output", 0))
        return max(1, len(prompt.split())), max(1, len(output_text.split()))

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop_sequences: list[str] | None = None,
    ) -> ModelResponse:
        """Generate a deterministic response without making network calls.

        Args:
            prompt: Rendered prompt.
            system_prompt: Optional system prompt, ignored by the mock.
            temperature: Sampling temperature, ignored by the mock.
            max_tokens: Maximum output tokens, ignored by the mock.
            stop_sequences: Optional stop sequences, ignored by the mock.

        Returns:
            Normalized model response.

        Raises:
            RuntimeError: If the prompt triggers a configured simulated error.

        Example:
            >>> import asyncio
            >>> response = asyncio.run(MockProvider(response_map={"hi": "hello"}).generate("hi"))
            >>> response.output_text
            'hello'
        """

        del system_prompt, temperature, max_tokens, stop_sequences
        await asyncio.sleep(self._latency_ms / 1000.0)
        output_text = self._resolve_response(prompt)
        input_tokens, output_tokens = self._resolve_tokens(prompt, output_text)
        request_cost = await self._record_usage(input_tokens=input_tokens, output_tokens=output_tokens)
        return ModelResponse(
            model_id=self.model_id,
            provider_name=self.provider_name,
            output_text=output_text,
            latency_ms=self._latency_ms,
            tokens={"input": input_tokens, "output": output_tokens, "total": input_tokens + output_tokens},
            cost_usd=request_cost,
            stop_reason="mock_complete",
            raw_response={"mock": True, "prompt": prompt},
        )


__all__ = ["MockProvider"]
