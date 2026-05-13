"""Typer-based command-line interface for the eval harness."""

from __future__ import annotations

import asyncio
import inspect
import os
from pathlib import Path
from typing import Annotated, Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from eval_harness.dataset import EvalDataset, validate_dataset
from eval_harness.providers.base import ModelProvider
from eval_harness.providers import get_provider
from eval_harness.providers.mock_provider import MockProvider
from eval_harness.reporter import EvalReporter
from eval_harness.runner import EvalRunner, RunnerConfig
from eval_harness.scorers import get_scorer
from eval_harness.scorers.base import Scorer
from eval_harness.tasks import get_task
from eval_harness.types import EvalRun

app = typer.Typer(
    name="eval",
    no_args_is_help=True,
    add_completion=False,
    help="Run, compare, inspect, and validate LLM evaluations from the command line.",
)
console = Console()
EXIT_SUCCESS = 0
EXIT_THRESHOLD = 1
EXIT_ERROR = 2


async def _close_provider(provider: ModelProvider) -> None:
    """Close the provider adapter.

    Args:
        provider: Provider adapter to close.

    Returns:
        None.

    Example:
        Providers are closed after CLI commands finish.
    """

    await provider.close()


async def _close_scorer_resources(scorer: Scorer, visited: set[int] | None = None) -> None:
    """Recursively close scorer-owned async resources when present.

    Args:
        scorer: Scorer tree to close.
        visited: Internal set of visited object ids.

    Returns:
        None.

    Example:
        Embedding scorers and judge providers may own HTTP clients.
    """

    visited = visited or set()
    if id(scorer) in visited:
        return
    visited.add(id(scorer))

    close_method = getattr(scorer, "close", None)
    if callable(close_method):
        result = close_method()
        if inspect.isawaitable(result):
            await result

    child_scorers = getattr(scorer, "scorers", None)
    if isinstance(child_scorers, list):
        for child in child_scorers:
            if isinstance(child, Scorer):
                await _close_scorer_resources(child, visited)

    judge_provider = getattr(scorer, "_judge_provider", None)
    if isinstance(judge_provider, ModelProvider):
        await judge_provider.close()


def _load_run(path: Path) -> EvalRun:
    """Load a serialized eval run from disk.

    Args:
        path: Path to the JSON run artifact.

    Returns:
        Deserialized eval run.

    Example:
        Compare and inspect commands share this helper.
    """

    return EvalRun.model_validate_json(path.read_text(encoding="utf-8"))


@app.command("run")
def run_eval(
    task: Annotated[str, typer.Option(help="Registered task name such as math_cot or summarization.")],
    model: Annotated[str, typer.Option(help="Model identifier under test, for example gpt-4o-mini.")],
    dataset: Annotated[Path, typer.Option(help="Path to a JSONL dataset file.")],
    scorer: Annotated[str, typer.Option(help="Scorer override. Use composite to keep the task default.")] = "composite",
    concurrency: Annotated[int, typer.Option(help="Maximum number of in-flight samples.")] = 5,
    output_dir: Annotated[Path, typer.Option(help="Directory where run artifacts are written.")] = Path(
        os.getenv("EVAL_OUTPUT_DIR", "results")
    ),
    judge_model: Annotated[Optional[str], typer.Option(help="Optional override for the judge model identifier.")] = None,
    fail_below: Annotated[
        Optional[float],
        typer.Option(help="Exit with code 1 if the mean final score is below this threshold."),
    ] = None,
    dry_run: Annotated[bool, typer.Option(help="Skip live provider calls and return dry-run outputs.")] = False,
) -> None:
    """Run an evaluation task against a model and dataset.

    Args:
        task: Registered task name.
        model: Model identifier under test.
        dataset: JSONL dataset path.
        scorer: Optional scorer override.
        concurrency: Maximum concurrency.
        output_dir: Artifact directory.
        judge_model: Optional judge model override.
        fail_below: Optional threshold gate for CI.
        dry_run: Whether to skip live API calls.

    Returns:
        None.

    Raises:
        typer.Exit: With code 0 on success, 1 on threshold failure, or 2 on error.

    Example:
        `eval run --task math_cot --model gpt-4o-mini --dataset data/examples/gsm8k_sample.jsonl`
    """

    load_dotenv()

    async def _run_async() -> tuple[EvalReporter, EvalRunner]:
        judge_provider = None
        if dry_run:
            judge_provider = MockProvider(
                model_id="mock:judge-dry-run",
                default_response='{"score": 1.0, "reasoning": "Dry run placeholder verdict.", "criteria_scores": {"dry_run": 1.0}}',
            )
        task_definition = get_task(task, judge_model_id=judge_model, judge_provider=judge_provider)
        resolved_scorer = task_definition.scorer if scorer == "composite" else get_scorer(scorer)
        provider = MockProvider(model_id=model, default_response="Dry run enabled.") if dry_run else get_provider(model)
        runner = EvalRunner(
            provider=provider,
            scorer=resolved_scorer,
            template=task_definition.template,
            config=RunnerConfig(
                concurrency=concurrency,
                output_dir=str(output_dir),
                task_name=task_definition.name,
                system_prompt=task_definition.system_prompt,
                dry_run=dry_run,
            ),
            output_parser=task_definition.output_parser,
            few_shot_examples=task_definition.few_shot_examples,
        )
        try:
            eval_dataset = await EvalDataset.load_jsonl(dataset)
            eval_run = await runner.run(eval_dataset)
            return EvalReporter.from_run(eval_run), runner
        finally:
            await _close_provider(provider)
            await _close_scorer_resources(resolved_scorer)

    try:
        reporter, runner = asyncio.run(_run_async())
        reporter.print_rich_table()
        console.print(f"Saved run JSON to [bold]{runner.final_results_path}[/bold]")
        console.print(f"Saved partial JSONL to [bold]{runner.partial_results_path}[/bold]")
        metrics = reporter.aggregate_metrics()
        scorers = metrics["scorers"]
        mean_final = scorers.get("final", {}).get("mean", 0.0) if isinstance(scorers, dict) else 0.0
        if fail_below is not None and mean_final < fail_below:
            console.print(
                f"[yellow]Mean final score {mean_final:.3f} is below threshold {fail_below:.3f}.[/yellow]"
            )
            raise typer.Exit(code=EXIT_THRESHOLD)
        raise typer.Exit(code=EXIT_SUCCESS)
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[red]Eval run failed:[/red] {exc}")
        raise typer.Exit(code=EXIT_ERROR) from exc


@app.command("compare")
def compare_runs(
    run_a: Annotated[Path, typer.Option(help="Baseline run JSON path.")],
    run_b: Annotated[Path, typer.Option(help="Candidate run JSON path.")],
) -> None:
    """Compare two saved eval runs.

    Args:
        run_a: Baseline run JSON.
        run_b: Candidate run JSON.

    Returns:
        None.

    Raises:
        typer.Exit: With code 0 on success or 2 on error.

    Example:
        `eval compare --run-a results/baseline.json --run-b results/candidate.json`
    """

    try:
        baseline = EvalReporter.from_run(_load_run(run_a))
        candidate = EvalReporter.from_run(_load_run(run_b))
        comparison = baseline.compare(candidate)
        table = Table(title="Run Comparison")
        table.add_column("Metric")
        table.add_column("Delta", justify="right")
        for metric, value in comparison.delta_metrics.items():
            style = "green" if metric not in comparison.regressions else "red"
            table.add_row(metric, f"[{style}]{value:+.3f}[/{style}]")
        console.print(table)
        console.print(comparison.summary)
        if comparison.regressions:
            console.print(f"[yellow]Regressions:[/yellow] {', '.join(comparison.regressions)}")
        raise typer.Exit(code=EXIT_SUCCESS)
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[red]Run comparison failed:[/red] {exc}")
        raise typer.Exit(code=EXIT_ERROR) from exc


@app.command("inspect")
def inspect_run(
    run: Annotated[Path, typer.Option(help="Run JSON path to inspect.")],
    show_failures: Annotated[bool, typer.Option(help="Display the worst-performing samples.")] = False,
    n: Annotated[int, typer.Option(help="Number of failures to display when --show-failures is set.")] = 5,
) -> None:
    """Inspect a saved run artifact.

    Args:
        run: Run JSON path.
        show_failures: Whether to print failure analysis.
        n: Number of failures to display.

        Returns:
            None.

        Raises:
            typer.Exit: With code 0 on success or 2 on error.

        Example:
            `eval inspect --run results/run.json --show-failures --n 5`
    """

    try:
        reporter = EvalReporter.from_run(_load_run(run))
        reporter.print_rich_table()
        if show_failures:
            failures = reporter.failure_analysis(n=n)
            table = Table(title=f"Worst {len(failures)} Failures")
            table.add_column("Sample ID")
            table.add_column("Final Score", justify="right")
            table.add_column("Error")
            table.add_column("Reasoning")
            for failure in failures:
                table.add_row(
                    str(failure["sample_id"]),
                    f"{float(failure['final_score']):.3f}",
                    str(failure["error"] or "None"),
                    str(failure["reasoning"] or ""),
                )
            console.print(table)
        raise typer.Exit(code=EXIT_SUCCESS)
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[red]Run inspection failed:[/red] {exc}")
        raise typer.Exit(code=EXIT_ERROR) from exc


@app.command("validate-dataset")
def validate_dataset_command(
    path: Annotated[Path, typer.Option(help="Path to a JSONL dataset file.")],
) -> None:
    """Validate a dataset file and print the findings.

    Args:
        path: JSONL dataset path.

    Returns:
        None.

    Raises:
        typer.Exit: With code 0 on success or 2 on invalid dataset/error.

    Example:
        `eval validate-dataset --path data/examples/gsm8k_sample.jsonl`
    """

    try:
        report = validate_dataset(path)
        table = Table(title="Dataset Validation")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row("Path", str(report.path))
        table.add_row("Total lines", str(report.total_lines))
        table.add_row("Valid samples", str(report.valid_samples))
        table.add_row("Invalid samples", str(report.invalid_samples))
        console.print(table)
        if report.issues:
            issue_table = Table(title="Validation Issues")
            issue_table.add_column("Line")
            issue_table.add_column("Severity")
            issue_table.add_column("Message")
            for issue in report.issues:
                issue_table.add_row(str(issue.line_number or "-"), issue.severity, issue.message)
            console.print(issue_table)
        if report.invalid_samples > 0:
            raise typer.Exit(code=EXIT_ERROR)
        raise typer.Exit(code=EXIT_SUCCESS)
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[red]Dataset validation failed:[/red] {exc}")
        raise typer.Exit(code=EXIT_ERROR) from exc


if __name__ == "__main__":
    app()