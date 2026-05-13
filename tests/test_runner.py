"""Integration tests for the eval runner."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from eval_harness.dataset import EvalDataset
from eval_harness.providers.mock_provider import MockProvider
from eval_harness.runner import EvalRunner, RunnerConfig
from eval_harness.scorers.exact_match import ExactMatchScorer
from eval_harness.templates import PromptTemplate
from eval_harness.types import EvalSample, ModelResponse


def _build_response_map(dataset: EvalDataset, template: PromptTemplate) -> dict[str, str]:
    """Build a prompt-to-output mapping for a deterministic mock provider.

    Args:
        dataset: Dataset whose prompts should be mapped.
        template: Template used to render prompts.

    Returns:
        Mapping from rendered prompt to expected output.

    Example:
        Runner tests use this to align mock outputs with sample references.
    """

    return {template.render(sample): sample.expected_output or "" for sample in dataset}


@pytest.mark.asyncio
async def test_runner_saves_partial_and_final_results(sample_dataset: EvalDataset, temp_output_dir: Path) -> None:
    """Verify crash-safe partial writes and final run artifact creation.

    Args:
        sample_dataset: Fixture dataset.
        temp_output_dir: Temporary output directory.

    Returns:
        None.

    Example:
        Both `.partial.jsonl` and `.json` should be created for a successful run.
    """

    template = PromptTemplate(PromptTemplate.ZERO_SHOT_QA, template_name="zero-shot")
    provider = MockProvider(response_map=_build_response_map(sample_dataset, template))
    runner = EvalRunner(
        provider=provider,
        scorer=ExactMatchScorer(mode="strict"),
        template=template,
        config=RunnerConfig(output_dir=str(temp_output_dir), task_name="runner-test"),
    )
    eval_run = await runner.run(sample_dataset)
    partial_path = temp_output_dir / f"{runner.config.run_id}.partial.jsonl"
    final_path = temp_output_dir / f"{runner.config.run_id}.json"
    assert len(eval_run.results) == len(sample_dataset)
    assert partial_path.exists()
    assert final_path.exists()
    assert all(result.error is None for result in eval_run.results)


@pytest.mark.asyncio
async def test_runner_handles_provider_errors(sample_dataset: EvalDataset, temp_output_dir: Path) -> None:
    """Ensure provider failures are captured per sample instead of crashing the run.

    Args:
        sample_dataset: Fixture dataset.
        temp_output_dir: Temporary output directory.

    Returns:
        None.

    Example:
        One failing sample should still produce a completed run artifact.
    """

    template = PromptTemplate(PromptTemplate.ZERO_SHOT_QA, template_name="zero-shot")
    response_map = _build_response_map(sample_dataset, template)
    provider = MockProvider(
        response_map=response_map,
        error_map={"sky": "simulated provider failure"},
    )
    runner = EvalRunner(
        provider=provider,
        scorer=ExactMatchScorer(mode="strict"),
        template=template,
        config=RunnerConfig(output_dir=str(temp_output_dir), task_name="runner-error-test"),
    )
    eval_run = await runner.run(sample_dataset)
    assert any(result.error is not None for result in eval_run.results)
    assert eval_run.aggregate_metrics["error_rate"] > 0.0


class TrackingMockProvider(MockProvider):
    """Mock provider that tracks maximum concurrent requests."""

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the tracking provider.

        Args:
            *args: Positional arguments forwarded to the mock provider.
            **kwargs: Keyword arguments forwarded to the mock provider.

        Returns:
            None.

        Example:
            Tests inspect `max_in_flight` after the run completes.
        """

        super().__init__(*args, **kwargs)
        self.in_flight = 0
        self.max_in_flight = 0

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop_sequences: list[str] | None = None,
    ) -> ModelResponse:
        """Track concurrent calls while delegating to the mock provider.

        Args:
            prompt: Rendered prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Output token limit.
            stop_sequences: Optional stop sequences.

        Returns:
            Mock provider response.

        Example:
            The runner test asserts that `max_in_flight` exceeds one.
        """

        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0.02)
            return await super().generate(prompt, system_prompt, temperature, max_tokens, stop_sequences)
        finally:
            self.in_flight -= 1


@pytest.mark.asyncio
async def test_runner_uses_configured_concurrency(sample_dataset: EvalDataset, temp_output_dir: Path) -> None:
    """Verify that the runner issues multiple concurrent requests when allowed.

    Args:
        sample_dataset: Fixture dataset.
        temp_output_dir: Temporary output directory.

    Returns:
        None.

    Example:
        The tracking provider records the peak number of concurrent in-flight calls.
    """

    template = PromptTemplate(PromptTemplate.ZERO_SHOT_QA, template_name="zero-shot")
    provider = TrackingMockProvider(response_map=_build_response_map(sample_dataset, template), latency_ms=1.0)
    runner = EvalRunner(
        provider=provider,
        scorer=ExactMatchScorer(mode="strict"),
        template=template,
        config=RunnerConfig(output_dir=str(temp_output_dir), task_name="runner-concurrency-test", concurrency=3),
    )
    await runner.run(sample_dataset)
    assert provider.max_in_flight >= 2


@pytest.mark.asyncio
async def test_runner_dry_run_skips_live_calls(sample_dataset: EvalDataset, temp_output_dir: Path) -> None:
    """Verify dry-run mode stays offline and emits placeholder scores.

    Args:
        sample_dataset: Fixture dataset.
        temp_output_dir: Temporary output directory.

    Returns:
        None.

    Example:
        Dry runs should populate `dry_run` metrics without calling live APIs.
    """

    template = PromptTemplate(PromptTemplate.ZERO_SHOT_QA, template_name="zero-shot")
    runner = EvalRunner(
        provider=MockProvider(model_id="gpt-4o-mini", default_response="ignored"),
        scorer=ExactMatchScorer(mode="strict"),
        template=template,
        config=RunnerConfig(
            output_dir=str(temp_output_dir),
            task_name="runner-dry-run-test",
            dry_run=True,
        ),
    )
    eval_run = await runner.run(sample_dataset)
    assert all(result.error is None for result in eval_run.results)
    assert all(result.scores["dry_run"] == 1.0 for result in eval_run.results)