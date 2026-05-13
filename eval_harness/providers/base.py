"""Provider adapter interfaces and shared accounting utilities.

The runner should not care whether a response came from OpenAI, Anthropic, or a
local mock. This module defines the narrow interface that each provider adapter
must satisfy and centralizes token and cost accounting so downstream reporting is
consistent across backends.
"""

from __future__ import annotations

import abc
import asyncio
from collections.abc import Sequence

from eval_harness.types import ModelResponse

DEFAULT_BATCH_CONCURRENCY = 5


class ModelProvider(abc.ABC):
    """Abstract provider adapter used by the eval runner.

    Concrete providers translate a normalized generation request into provider-
    specific API calls while preserving shared accounting semantics.
    """

    def __init__(self, model_id: str, cost_per_1k_tokens: dict[str, float]) -> None:
        """Initialize the provider adapter.

        Args:
            model_id: Model identifier understood by the provider.
            cost_per_1k_tokens: Mapping containing `input` and `output` prices.

        Returns:
            None.

        Example:
            >>> class _DemoProvider(ModelProvider):
            ...     @property
            ...     def provider_name(self) -> str:
            ...         return "demo"
            ...     async def generate(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0, max_tokens: int = 256, stop_sequences: list[str] | None = None) -> ModelResponse:
            ...         raise NotImplementedError
            >>> _DemoProvider("demo:model", {"input": 0.0, "output": 0.0}).model_id
            'demo:model'
        """

        self._model_id = model_id
        self._cost_per_1k_tokens = cost_per_1k_tokens
        self._accounting_lock = asyncio.Lock()
        self._cumulative_cost_usd = 0.0
        self._cumulative_tokens = {"input": 0, "output": 0, "total": 0}
        self._request_count = 0

    @property
    def model_id(self) -> str:
        """Return the fully qualified model identifier.

        Returns:
            The configured model identifier.

        Example:
            >>> class _DemoProvider(ModelProvider):
            ...     @property
            ...     def provider_name(self) -> str:
            ...         return "demo"
            ...     async def generate(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0, max_tokens: int = 256, stop_sequences: list[str] | None = None) -> ModelResponse:
            ...         raise NotImplementedError
            >>> _DemoProvider("demo:model", {"input": 0.0, "output": 0.0}).model_id
            'demo:model'
        """

        return self._model_id

    @property
    @abc.abstractmethod
    def provider_name(self) -> str:
        """Return the logical provider name.

        Returns:
            Provider identifier such as `openai` or `anthropic`.

        Example:
            Implementations return a short provider label used in reports.
        """

    @property
    def cost_per_1k_tokens(self) -> dict[str, float]:
        """Return input and output pricing for the configured model.

        Returns:
            Mapping of token type to price per 1,000 tokens.

        Example:
            >>> class _DemoProvider(ModelProvider):
            ...     @property
            ...     def provider_name(self) -> str:
            ...         return "demo"
            ...     async def generate(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0, max_tokens: int = 256, stop_sequences: list[str] | None = None) -> ModelResponse:
            ...         raise NotImplementedError
            >>> _DemoProvider("demo:model", {"input": 0.1, "output": 0.2}).cost_per_1k_tokens["input"]
            0.1
        """

        return dict(self._cost_per_1k_tokens)

    @property
    def cumulative_cost_usd(self) -> float:
        """Return cumulative provider cost across all requests.

        Returns:
            Total estimated cost in USD.

        Example:
            >>> class _DemoProvider(ModelProvider):
            ...     @property
            ...     def provider_name(self) -> str:
            ...         return "demo"
            ...     async def generate(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0, max_tokens: int = 256, stop_sequences: list[str] | None = None) -> ModelResponse:
            ...         raise NotImplementedError
            >>> _DemoProvider("demo:model", {"input": 0.0, "output": 0.0}).cumulative_cost_usd
            0.0
        """

        return self._cumulative_cost_usd

    @property
    def cumulative_tokens(self) -> dict[str, int]:
        """Return aggregate token counts across all requests.

        Returns:
            Token totals keyed by `input`, `output`, and `total`.

        Example:
            >>> class _DemoProvider(ModelProvider):
            ...     @property
            ...     def provider_name(self) -> str:
            ...         return "demo"
            ...     async def generate(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0, max_tokens: int = 256, stop_sequences: list[str] | None = None) -> ModelResponse:
            ...         raise NotImplementedError
            >>> _DemoProvider("demo:model", {"input": 0.0, "output": 0.0}).cumulative_tokens["total"]
            0
        """

        return dict(self._cumulative_tokens)

    @abc.abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop_sequences: list[str] | None = None,
    ) -> ModelResponse:
        """Generate a completion for a single prompt.

        Args:
            prompt: Task prompt rendered for the model under test.
            system_prompt: Optional system instruction.
            temperature: Sampling temperature.
            max_tokens: Maximum output tokens.
            stop_sequences: Optional stop sequences.

        Returns:
            A normalized provider response.

        Raises:
            RuntimeError: If the provider request fails.

        Example:
            Implementations call their remote API and normalize the response.
        """

    async def generate_batch(self, prompts: Sequence[str], **kwargs: object) -> list[ModelResponse]:
        """Generate completions for many prompts concurrently.

        Args:
            prompts: Ordered prompt sequence.
            **kwargs: Keyword arguments forwarded to :meth:`generate`.

        Returns:
            Ordered list of normalized provider responses.

        Example:
            Implementations inherit this method when provider-side batching is not available.
        """

        batch_concurrency = int(kwargs.pop("batch_concurrency", DEFAULT_BATCH_CONCURRENCY))
        semaphore = asyncio.Semaphore(max(1, batch_concurrency))

        async def _wrapped(prompt: str) -> ModelResponse:
            async with semaphore:
                return await self.generate(prompt=prompt, **kwargs)

        return list(await asyncio.gather(*[_wrapped(prompt) for prompt in prompts]))

    async def close(self) -> None:
        """Close any provider-side resources.

        Returns:
            None.

        Example:
            Providers that own HTTP clients override this method.
        """

    async def __aenter__(self) -> "ModelProvider":
        """Enter the provider context manager.

        Returns:
            The provider instance itself.

        Example:
            >>> class _DemoProvider(ModelProvider):
            ...     @property
            ...     def provider_name(self) -> str:
            ...         return "demo"
            ...     async def generate(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0, max_tokens: int = 256, stop_sequences: list[str] | None = None) -> ModelResponse:
            ...         raise NotImplementedError
            >>> isinstance(_DemoProvider("demo:model", {"input": 0.0, "output": 0.0}), ModelProvider)
            True
        """

        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Exit the provider context manager and close resources.

        Args:
            exc_type: Exception type, if one was raised.
            exc: Exception instance, if one was raised.
            tb: Traceback object, if one was raised.

        Returns:
            None.

        Example:
            Providers with network clients close them here.
        """

        await self.close()

    async def _record_usage(self, input_tokens: int, output_tokens: int) -> float:
        """Update cumulative token and cost accounting.

        Args:
            input_tokens: Prompt-side token count.
            output_tokens: Completion-side token count.

        Returns:
            Estimated cost for the current request in USD.

        Example:
            >>> import asyncio
            >>> class _DemoProvider(ModelProvider):
            ...     @property
            ...     def provider_name(self) -> str:
            ...         return "demo"
            ...     async def generate(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0, max_tokens: int = 256, stop_sequences: list[str] | None = None) -> ModelResponse:
            ...         raise NotImplementedError
            >>> asyncio.run(_DemoProvider("demo:model", {"input": 0.1, "output": 0.2})._record_usage(1000, 1000))
            0.30000000000000004
        """

        request_cost = (
            (input_tokens / 1000.0) * self._cost_per_1k_tokens.get("input", 0.0)
            + (output_tokens / 1000.0) * self._cost_per_1k_tokens.get("output", 0.0)
        )
        async with self._accounting_lock:
            self._request_count += 1
            self._cumulative_tokens["input"] += input_tokens
            self._cumulative_tokens["output"] += output_tokens
            self._cumulative_tokens["total"] += input_tokens + output_tokens
            self._cumulative_cost_usd += request_cost
        return request_cost


__all__ = ["DEFAULT_BATCH_CONCURRENCY", "ModelProvider"]
