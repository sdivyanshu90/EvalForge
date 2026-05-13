"""Async evaluation orchestration engine.

The runner coordinates three competing constraints: throughput, reliability, and
recoverability. It uses asyncio concurrency to keep provider calls in flight,
bounded semaphores to respect rate limits, and immediate JSONL persistence so a
crash loses at most the currently running samples.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import aiofiles
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from eval_harness.dataset import EvalDataset
from eval_harness.providers.base import ModelProvider
from eval_harness.scorers.base import Scorer
from eval_harness.templates import PromptTemplate
from eval_harness.types import EvalResult, EvalRun, EvalSample, ScorerOutput, utc_now

DEFAULT_DRY_RUN_OUTPUT = "Dry run enabled. The answer is 0."
OutputParser = Callable[[str, EvalSample], str | None]


class RunnerConfig(BaseModel):
    """Serializable configuration for the eval runner."""

    model_config = ConfigDict(strict=True, extra="forbid")

    concurrency: int = Field(default=5, description="Maximum number of concurrent in-flight samples.")
    retry_failed: bool = Field(default=False, description="Whether failed samples should be retried once.")
    save_partial_results: bool = Field(default=True, description="Whether to append each sample result to JSONL immediately.")
    output_dir: str = Field(default="results", description="Directory where run artifacts are written.")
    tags: list[str] = Field(default_factory=list, description="Arbitrary run tags stored with the run metadata.")
    run_id: str = Field(default_factory=lambda: str(uuid4()), description="Stable identifier for the run.")
    dry_run: bool = Field(default=False, description="Whether to skip live provider calls and emit mock outputs.")
    task_name: str = Field(default="custom", description="Logical task name for reporting and output paths.")
    system_prompt: str | None = Field(default=None, description="Optional system prompt forwarded to the model provider.")

    @field_validator("concurrency")
    @classmethod
    def validate_concurrency(cls, value: int) -> int:
        """Ensure concurrency is positive.

        Args:
            value: Candidate concurrency.

        Returns:
            Validated concurrency.

        Raises:
            ValueError: If concurrency is not positive.

        Example:
            >>> RunnerConfig(concurrency=2).concurrency
            2
        """

        if value <= 0:
            raise ValueError("RunnerConfig.concurrency must be positive.")
        return value


class EvalRunner:
    """Coordinate prompt rendering, model generation, scoring, and persistence."""

    def __init__(
        self,
        provider: ModelProvider,
        scorer: Scorer,
        template: PromptTemplate,
        config: RunnerConfig,
        *,
        output_parser: OutputParser | None = None,
        few_shot_examples: list[EvalSample] | None = None,
    ) -> None:
        """Initialize the eval runner.

        Args:
            provider: Model provider under test.
            scorer: Scorer used to evaluate model outputs.
            template: Prompt template used to render each sample.
            config: Serializable runner configuration.
            output_parser: Optional parser applied before scoring.
            few_shot_examples: Optional examples rendered into each prompt.

        Returns:
            None.

        Example:
            >>> from eval_harness.providers.mock_provider import MockProvider
            >>> from eval_harness.scorers.exact_match import ExactMatchScorer
            >>> runner = EvalRunner(
            ...     provider=MockProvider(default_response="4"),
            ...     scorer=ExactMatchScorer(mode="strict"),
            ...     template=PromptTemplate(PromptTemplate.ZERO_SHOT_QA),
            ...     config=RunnerConfig(),
            ... )
            >>> runner.config.task_name
            'custom'
        """

        self.provider = provider
        self.scorer = scorer
        self.template = template
        self.config = config
        self.output_parser = output_parser
        self.few_shot_examples = list(few_shot_examples or [])
        self._write_lock = asyncio.Lock()

    @property
    def partial_results_path(self) -> Path:
        """Return the JSONL path used for crash-safe partial results.

        Returns:
            JSONL artifact path.

        Example:
            >>> EvalRunner(
            ...     provider=__import__('eval_harness.providers.mock_provider', fromlist=['MockProvider']).MockProvider(),
            ...     scorer=__import__('eval_harness.scorers.exact_match', fromlist=['ExactMatchScorer']).ExactMatchScorer(),
            ...     template=PromptTemplate(PromptTemplate.ZERO_SHOT_QA),
            ...     config=RunnerConfig(run_id="run-1"),
            ... ).partial_results_path.name
            'run-1.partial.jsonl'
        """

        return Path(self.config.output_dir) / f"{self.config.run_id}.partial.jsonl"

    @property
    def final_results_path(self) -> Path:
        """Return the JSON artifact path used for the final run summary.

        Returns:
            JSON artifact path.

        Example:
            >>> EvalRunner(
            ...     provider=__import__('eval_harness.providers.mock_provider', fromlist=['MockProvider']).MockProvider(),
            ...     scorer=__import__('eval_harness.scorers.exact_match', fromlist=['ExactMatchScorer']).ExactMatchScorer(),
            ...     template=PromptTemplate(PromptTemplate.ZERO_SHOT_QA),
            ...     config=RunnerConfig(run_id="run-1"),
            ... ).final_results_path.name
            'run-1.json'
        """

        return Path(self.config.output_dir) / f"{self.config.run_id}.json"

    async def run(self, dataset: EvalDataset) -> EvalRun:
        """Execute the evaluation run over an entire dataset.

        Args:
            dataset: Dataset to evaluate.

        Returns:
            Full eval run artifact.

        Example:
            This method is commonly called from the CLI's `eval run` command.
        """

        started_at = utc_now()
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if self.config.save_partial_results and self.partial_results_path.exists():
            self.partial_results_path.unlink()

        semaphore = asyncio.Semaphore(self.config.concurrency)
        collected_results: list[EvalResult] = []

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("avg={task.fields[avg_score]}"),
            TextColumn("cost={task.fields[cost]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        )

        async def _execute(sample: EvalSample, task_id: int) -> EvalResult:
            async with semaphore:
                result = await self._run_with_optional_retry(sample)
                collected_results.append(result)
                if self.config.save_partial_results:
                    await self._persist_partial_result(result)
                completed_scores = [
                    item.scores.get("final", next(iter(item.scores.values()), 0.0))
                    for item in collected_results
                    if item.error is None and item.scores
                ]
                avg_score = float(np.mean(completed_scores)) if completed_scores else 0.0
                progress.update(
                    task_id,
                    advance=1,
                    avg_score=f"{avg_score:.3f}",
                    cost=f"${self.provider.cumulative_cost_usd:.4f}",
                )
                return result

        with progress:
            task_id = progress.add_task(
                f"Evaluating {self.config.task_name} on {self.provider.model_id}",
                total=len(dataset),
                avg_score="0.000",
                cost="$0.0000",
            )
            gathered = await asyncio.gather(
                *[_execute(sample, task_id) for sample in dataset],
                return_exceptions=True,
            )

        normalized_results: list[EvalResult] = []
        for sample, maybe_result in zip(dataset, gathered, strict=True):
            if isinstance(maybe_result, Exception):
                normalized_results.append(
                    EvalResult(
                        sample_id=sample.id,
                        model_id=self.provider.model_id,
                        input_text=sample.input,
                        expected_output=sample.expected_output,
                        raw_output="",
                        parsed_output=None,
                        scores={},
                        score_reasoning={},
                        latency_ms=0.0,
                        tokens_used={"input": 0, "output": 0, "total": 0},
                        sample_metadata=sample.metadata,
                        tags=sample.tags,
                        error=str(maybe_result),
                    )
                )
            else:
                normalized_results.append(maybe_result)

        finished_at = utc_now()
        aggregate_metrics = self._aggregate_metrics(normalized_results)
        eval_run = EvalRun(
            run_id=self.config.run_id,
            model_id=self.provider.model_id,
            task_name=self.config.task_name,
            config={
                "concurrency": self.config.concurrency,
                "retry_failed": self.config.retry_failed,
                "save_partial_results": self.config.save_partial_results,
                "output_dir": self.config.output_dir,
                "tags": self.config.tags,
                "dry_run": self.config.dry_run,
                "system_prompt": self.config.system_prompt,
                "template": self.template.name,
                "scorer": self.scorer.name,
            },
            results=normalized_results,
            aggregate_metrics=aggregate_metrics,
            started_at=started_at,
            finished_at=finished_at,
        )
        await self._persist_final_run(eval_run)
        return eval_run

    async def _run_with_optional_retry(self, sample: EvalSample) -> EvalResult:
        """Execute a sample once or twice depending on retry policy.

        Args:
            sample: Sample to evaluate.

        Returns:
            Final sample result.

        Example:
            Failed samples are retried once when `retry_failed=True`.
        """

        attempts = 2 if self.config.retry_failed else 1
        last_result: EvalResult | None = None
        for _ in range(attempts):
            result = await self.run_single(sample)
            last_result = result
            if result.error is None:
                return result
        if last_result is None:
            raise RuntimeError("run_single did not produce a result.")
        return last_result

    async def run_single(self, sample: EvalSample) -> EvalResult:
        """Evaluate a single sample end to end.

        Args:
            sample: Sample to evaluate.

        Returns:
            Per-sample evaluation result.

        Example:
            The runner uses this method inside a concurrency-limited task pool.
        """

        started_at = perf_counter()
        raw_output = ""
        parsed_output: str | None = None
        tokens_used = {"input": 0, "output": 0, "total": 0}
        try:
            prompt = self.template.render(sample, few_shot_examples=self.few_shot_examples)
            if self.config.dry_run:
                raw_output = sample.expected_output or DEFAULT_DRY_RUN_OUTPUT
                latency_ms = (perf_counter() - started_at) * 1000.0
                return EvalResult(
                    sample_id=sample.id,
                    model_id=self.provider.model_id,
                    input_text=sample.input,
                    expected_output=sample.expected_output,
                    raw_output=raw_output,
                    parsed_output=raw_output,
                    scores={"dry_run": 1.0, "final": 1.0},
                    score_reasoning={
                        "dry_run": "Dry run bypassed model and scorer API calls.",
                        "final": "Dry run bypassed model and scorer API calls.",
                    },
                    latency_ms=latency_ms,
                    tokens_used=tokens_used,
                    sample_metadata=sample.metadata,
                    tags=sample.tags,
                    error=None,
                )
            else:
                response = await self.provider.generate(
                    prompt=prompt,
                    system_prompt=self.config.system_prompt,
                    temperature=0.0,
                    max_tokens=512,
                )
                raw_output = response.output_text
                tokens_used = response.tokens
            parsed_output = self._parse_output(raw_output, sample)
            scorer_output = await self.scorer.score(sample, parsed_output or raw_output)
            latency_ms = (perf_counter() - started_at) * 1000.0
            return EvalResult(
                sample_id=sample.id,
                model_id=self.provider.model_id,
                input_text=sample.input,
                expected_output=sample.expected_output,
                raw_output=raw_output,
                parsed_output=parsed_output,
                scores=self._flatten_scores(scorer_output),
                score_reasoning=self._flatten_reasoning(scorer_output),
                latency_ms=latency_ms,
                tokens_used=tokens_used,
                sample_metadata=sample.metadata,
                tags=sample.tags,
                error=None,
            )
        except Exception as exc:
            latency_ms = (perf_counter() - started_at) * 1000.0
            return EvalResult(
                sample_id=sample.id,
                model_id=self.provider.model_id,
                input_text=sample.input,
                expected_output=sample.expected_output,
                raw_output=raw_output,
                parsed_output=parsed_output,
                scores={},
                score_reasoning={},
                latency_ms=latency_ms,
                tokens_used=tokens_used,
                sample_metadata=sample.metadata,
                tags=sample.tags,
                error=str(exc),
            )

    def _parse_output(self, raw_output: str, sample: EvalSample) -> str | None:
        """Apply the optional output parser.

        Args:
            raw_output: Raw model output.
            sample: Sample associated with the output.

        Returns:
            Parsed string output or `None`.

        Example:
            Math tasks often parse `The answer is X` before exact-match scoring.
        """

        if self.output_parser is None:
            return raw_output
        return self.output_parser(raw_output, sample)

    def _flatten_scores(self, scorer_output: ScorerOutput) -> dict[str, float]:
        """Flatten a scorer output into the result's score dictionary.

        Args:
            scorer_output: Top-level scorer output.

        Returns:
            Mapping of metric name to normalized score.

        Example:
            Composite scorer breakdowns are expanded into individual metrics here.
        """

        scores = {scorer_output.scorer_name: scorer_output.score, "final": scorer_output.score}
        breakdown = scorer_output.metadata.get("breakdown")
        if isinstance(breakdown, dict):
            for name, score in breakdown.items():
                if isinstance(name, str) and isinstance(score, float):
                    scores[name] = score
        return scores

    def _flatten_reasoning(self, scorer_output: ScorerOutput) -> dict[str, str]:
        """Flatten scorer explanations into the result artifact.

        Args:
            scorer_output: Top-level scorer output.

        Returns:
            Mapping of scorer name to human-readable explanation.

        Example:
            Composite scorer child explanations are expanded here for failure analysis.
        """

        reasonings = {scorer_output.scorer_name: scorer_output.reasoning or "", "final": scorer_output.reasoning or ""}
        metadata_reasonings = scorer_output.metadata.get("reasonings")
        if isinstance(metadata_reasonings, dict):
            for name, reasoning in metadata_reasonings.items():
                if isinstance(name, str) and isinstance(reasoning, str):
                    reasonings[name] = reasoning
        return reasonings

    async def _persist_partial_result(self, result: EvalResult) -> None:
        """Append a single sample result to the partial JSONL artifact.

        Args:
            result: Per-sample result to persist.

        Returns:
            None.

        Example:
            Partial writes make long evals crash-safe.
        """

        async with self._write_lock:
            async with aiofiles.open(self.partial_results_path, mode="a", encoding="utf-8") as handle:
                await handle.write(json.dumps(result.model_dump(mode="json"), ensure_ascii=True) + "\n")

    async def _persist_final_run(self, eval_run: EvalRun) -> None:
        """Write the final JSON run artifact.

        Args:
            eval_run: Completed eval run.

        Returns:
            None.

        Example:
            The final artifact is used by the reporter and CLI compare commands.
        """

        async with aiofiles.open(self.final_results_path, mode="w", encoding="utf-8") as handle:
            await handle.write(eval_run.model_dump_json(indent=2))

    def _aggregate_metrics(self, results: list[EvalResult]) -> dict[str, float]:
        """Compute a lightweight aggregate summary for the run artifact.

        Args:
            results: Completed per-sample results.

        Returns:
            Flat metric summary.

        Example:
            Detailed reporting is handled by :class:`eval_harness.reporter.EvalReporter`.
        """

        successful = [result for result in results if result.error is None]
        final_scores = [result.scores.get("final", 0.0) for result in successful if result.scores]
        latencies = [result.latency_ms for result in results]
        error_rate = len([result for result in results if result.error is not None]) / len(results) if results else 0.0
        return {
            "mean_final_score": float(np.mean(final_scores)) if final_scores else 0.0,
            "pass_rate": float(np.mean([score >= 0.5 for score in final_scores])) if final_scores else 0.0,
            "latency_p50_ms": float(np.percentile(latencies, 50)) if latencies else 0.0,
            "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
            "cost_total_usd": float(self.provider.cumulative_cost_usd),
            "error_rate": float(error_rate),
        }


__all__ = ["EvalRunner", "RunnerConfig"]