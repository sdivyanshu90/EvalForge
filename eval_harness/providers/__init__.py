"""Provider factory for the evaluation harness."""

from __future__ import annotations

from eval_harness.providers.anthropic_provider import AnthropicProvider
from eval_harness.providers.base import ModelProvider
from eval_harness.providers.mock_provider import MockProvider
from eval_harness.providers.openai_provider import OpenAIProvider

OPENAI_PREFIXES = ("gpt-", "o1-", "o3-")
ANTHROPIC_PREFIXES = ("claude-",)
MOCK_PREFIXES = ("mock",)


def get_provider(model_id: str) -> ModelProvider:
    """Infer and instantiate the provider adapter for a model identifier.

    Args:
        model_id: Model identifier or mock prefix.

        Returns:
            Provider adapter instance.

        Raises:
            ValueError: If the provider cannot be inferred.

        Example:
            >>> get_provider("mock:test").provider_name
            'mock'
    """

    if model_id.startswith(MOCK_PREFIXES):
        return MockProvider(model_id=model_id)
    if model_id.startswith(OPENAI_PREFIXES):
        return OpenAIProvider(model_id=model_id)
    if model_id.startswith(ANTHROPIC_PREFIXES):
        return AnthropicProvider(model_id=model_id)
    raise ValueError(
        f"Could not infer provider from model_id={model_id!r}. Expected OpenAI, Anthropic, or mock prefix."
    )


__all__ = ["AnthropicProvider", "ModelProvider", "MockProvider", "OpenAIProvider", "get_provider"]
