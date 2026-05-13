"""Run-level aggregation, comparison, and presentation utilities.

A good eval report does more than show one mean score. It shows distribution,
latency, error rate, cost, and which slices of the data are actually failing.
Those breakdowns are what turn a metric into an engineering decision tool.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from rich.console import Console
from rich.table import Table

from eval_harness.types import ComparisonReport, EvalResult, EvalRun

DEFAULT_PASS_THRESHOLD = 0.5


def _safe_percentile(values: list[float], percentile: float) -> float:
    """Compute a percentile with empty-list protection.

    Args:
        values: Numeric values.
        percentile: Requested percentile.

    Returns:
        Percentile or `0.0` when no values are present.

    Example:
        >>> _safe_percentile([1.0, 2.0, 3.0], 50)
        2.0
    """

    return float(np.percentile(values, percentile)) if values else 0.0


class EvalReporter:
    """Aggregate and render metrics for a completed eval run."""

    def __init__(self, eval_run: EvalRun) -> None:
        """Initialize the reporter.

        Args:
            eval_run: Completed eval run artifact.

        Returns:
            None.

        Example:
            Reporter instances are usually built via :meth:`from_run`.
        """

        self.eval_run = eval_run

    @classmethod
    def from_run(cls, eval_run: EvalRun) -> "EvalReporter":
        """Create a reporter from an eval run.

        Args:
            eval_run: Completed eval run artifact.

        Returns:
            Reporter instance.

        Example:
            >>> EvalReporter.from_run(EvalRun(run_id='r', model_id='m', task_name='t', config={}, results=[], aggregate_metrics={}, started_at=__import__('eval_harness.types', fromlist=['utc_now']).utc_now(), finished_at=__import__('eval_harness.types', fromlist=['utc_now']).utc_now())).__class__.__name__
            'EvalReporter'
        """

        return cls(eval_run)

    def _successful_results(self) -> list[EvalResult]:
        """Return results that completed without errors.

        Returns:
            Successful sample results.

        Example:
            Empty runs return an empty list.
        """

        return [result for result in self.eval_run.results if result.error is None]

    def _score_series(self, results: list[EvalResult] | None = None) -> dict[str, list[float]]:
        """Collect per-scorer score series.

        Args:
            results: Optional result subset.

        Returns:
            Mapping from scorer name to list of scores.

        Example:
            The `final` score series is used for pass-rate calculations.
        """

        selected = results or self._successful_results()
        series: dict[str, list[float]] = defaultdict(list)
        for result in selected:
            for name, score in result.scores.items():
                series[name].append(score)
        return dict(series)

    def aggregate_metrics(self, threshold: float = DEFAULT_PASS_THRESHOLD) -> dict[str, object]:
        """Aggregate distributional metrics for the run.

        Args:
            threshold: Score threshold used for pass-rate metrics.

        Returns:
            Nested metrics dictionary.

        Example:
            This method powers markdown, JSON, and rich terminal reporting.
        """

        successful = self._successful_results()
        series = self._score_series(successful)
        scorer_metrics: dict[str, dict[str, float]] = {}
        for scorer_name, values in series.items():
            scorer_metrics[scorer_name] = {
                "mean": float(np.mean(values)) if values else 0.0,
                "median": float(np.median(values)) if values else 0.0,
                "std": float(np.std(values)) if values else 0.0,
                "p10": _safe_percentile(values, 10),
                "p90": _safe_percentile(values, 90),
                "pass_rate": float(np.mean([value >= threshold for value in values])) if values else 0.0,
            }

        latencies = [result.latency_ms for result in self.eval_run.results]
        cost_total = float(self.eval_run.aggregate_metrics.get("cost_total_usd", 0.0))
        total_results = len(self.eval_run.results)
        error_rate = (
            len([result for result in self.eval_run.results if result.error is not None]) / total_results
            if total_results
            else 0.0
        )
        return {
            "scorers": scorer_metrics,
            "cost_total": cost_total,
            "cost_per_sample": (cost_total / total_results) if total_results else 0.0,
            "latency_p50": _safe_percentile(latencies, 50),
            "latency_p95": _safe_percentile(latencies, 95),
            "error_rate": float(error_rate),
            "sample_count": total_results,
            "successful_count": len(successful),
        }

    def breakdown_by_tag(self) -> dict[str, dict[str, object]]:
        """Aggregate metrics separately for each sample tag.

        Returns:
            Mapping from tag to aggregate metrics.

        Example:
            Tags like `math` or `summarization` can reveal hidden regressions.
        """

        buckets: dict[str, list[EvalResult]] = defaultdict(list)
        for result in self.eval_run.results:
            if result.tags:
                for tag in result.tags:
                    buckets[tag].append(result)
            else:
                buckets["untagged"].append(result)

        breakdown: dict[str, dict[str, object]] = {}
        for tag, results in buckets.items():
            tag_run = EvalRun(
                run_id=self.eval_run.run_id,
                model_id=self.eval_run.model_id,
                task_name=self.eval_run.task_name,
                config=self.eval_run.config,
                results=results,
                aggregate_metrics=self.eval_run.aggregate_metrics,
                started_at=self.eval_run.started_at,
                finished_at=self.eval_run.finished_at,
            )
            breakdown[tag] = EvalReporter(tag_run).aggregate_metrics()
        return breakdown

    def failure_analysis(self, n: int = 10) -> list[dict[str, object]]:
        """Return the worst-performing samples with explanations.

        Args:
            n: Number of failures to return.

        Returns:
            List of failure summaries.

        Example:
            The CLI uses this method for `eval inspect --show-failures`.
        """

        def _failure_sort_key(result: EvalResult) -> tuple[int, float]:
            if result.error is not None:
                return (0, -1.0)
            return (1, result.scores.get("final", 0.0))

        ranked = sorted(self.eval_run.results, key=_failure_sort_key)
        failures: list[dict[str, object]] = []
        for result in ranked[:n]:
            failures.append(
                {
                    "sample_id": result.sample_id,
                    "tags": result.tags,
                    "input_text": result.input_text,
                    "expected_output": result.expected_output,
                    "raw_output": result.raw_output,
                    "final_score": result.scores.get("final", 0.0),
                    "error": result.error,
                    "reasoning": result.score_reasoning.get("final", ""),
                }
            )
        return failures

    def compare(self, other: "EvalReporter") -> ComparisonReport:
        """Compare this run against another run.

        Args:
            other: Candidate reporter to compare against.

        Returns:
            Structured comparison report.

        Example:
            The CLI's compare command calls this method and renders the deltas.
        """

        baseline_metrics = self.aggregate_metrics()
        candidate_metrics = other.aggregate_metrics()
        baseline_final = baseline_metrics["scorers"].get("final", {}) if isinstance(baseline_metrics["scorers"], dict) else {}
        candidate_final = candidate_metrics["scorers"].get("final", {}) if isinstance(candidate_metrics["scorers"], dict) else {}

        delta_metrics = {
            "mean_final": float(candidate_final.get("mean", 0.0) - baseline_final.get("mean", 0.0)),
            "pass_rate": float(candidate_final.get("pass_rate", 0.0) - baseline_final.get("pass_rate", 0.0)),
            "latency_p50": float(candidate_metrics["latency_p50"] - baseline_metrics["latency_p50"]),
            "latency_p95": float(candidate_metrics["latency_p95"] - baseline_metrics["latency_p95"]),
            "error_rate": float(candidate_metrics["error_rate"] - baseline_metrics["error_rate"]),
        }
        regressions = []
        if delta_metrics["mean_final"] < 0:
            regressions.append("mean_final")
        if delta_metrics["pass_rate"] < 0:
            regressions.append("pass_rate")
        if delta_metrics["latency_p50"] > 0:
            regressions.append("latency_p50")
        if delta_metrics["latency_p95"] > 0:
            regressions.append("latency_p95")
        if delta_metrics["error_rate"] > 0:
            regressions.append("error_rate")
        summary = (
            f"Compared candidate run {other.eval_run.run_id} against baseline {self.eval_run.run_id}. "
            f"Mean final delta: {delta_metrics['mean_final']:+.3f}, pass-rate delta: {delta_metrics['pass_rate']:+.3f}."
        )
        return ComparisonReport(
            baseline_run_id=self.eval_run.run_id,
            candidate_run_id=other.eval_run.run_id,
            delta_metrics=delta_metrics,
            regressions=regressions,
            summary=summary,
        )

    def to_markdown(self) -> str:
        """Render a markdown report.

        Returns:
            Markdown string summarizing the run.

        Example:
            The README walkthrough uses this representation for snapshots.
        """

        metrics = self.aggregate_metrics()
        lines = [
            f"# Eval Report: {self.eval_run.task_name}",
            "",
            f"- Run ID: `{self.eval_run.run_id}`",
            f"- Model: `{self.eval_run.model_id}`",
            f"- Samples: {metrics['sample_count']}",
            f"- Error rate: {metrics['error_rate']:.2%}",
            f"- Cost total: ${metrics['cost_total']:.4f}",
            "",
            "## Score Summary",
            "",
            "| Scorer | Mean | Median | Std | P10 | P90 | Pass Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        scorers = metrics["scorers"]
        if isinstance(scorers, dict):
            for scorer_name, scorer_metrics in scorers.items():
                lines.append(
                    f"| {scorer_name} | {scorer_metrics['mean']:.3f} | {scorer_metrics['median']:.3f} | "
                    f"{scorer_metrics['std']:.3f} | {scorer_metrics['p10']:.3f} | {scorer_metrics['p90']:.3f} | "
                    f"{scorer_metrics['pass_rate']:.2%} |"
                )
        lines.extend([
            "",
            "## Worst Failures",
            "",
        ])
        for failure in self.failure_analysis(n=5):
            lines.extend(
                [
                    f"### {failure['sample_id']}",
                    f"- Tags: {', '.join(failure['tags']) if failure['tags'] else 'untagged'}",
                    f"- Final score: {failure['final_score']:.3f}",
                    f"- Error: {failure['error'] or 'None'}",
                    f"- Reasoning: {failure['reasoning'] or 'No reasoning captured.'}",
                    "",
                ]
            )
        return "\n".join(lines)

    def to_json(self) -> str:
        """Render the aggregated report as JSON.

        Returns:
            JSON string.

        Example:
            JSON output is useful for CI checks and dashboards.
        """

        return json.dumps(self.aggregate_metrics(), indent=2)

    def print_rich_table(self) -> None:
        """Print a rich-formatted summary table to the terminal.

        Returns:
            None.

        Example:
            CLI commands use this method for human-readable summaries.
        """

        metrics = self.aggregate_metrics()
        table = Table(title=f"Eval Report: {self.eval_run.task_name}")
        table.add_column("Scorer", justify="left")
        table.add_column("Mean", justify="right")
        table.add_column("Median", justify="right")
        table.add_column("Std", justify="right")
        table.add_column("P10", justify="right")
        table.add_column("P90", justify="right")
        table.add_column("Pass Rate", justify="right")
        scorers = metrics["scorers"]
        if isinstance(scorers, dict):
            for scorer_name, scorer_metrics in scorers.items():
                table.add_row(
                    scorer_name,
                    f"{scorer_metrics['mean']:.3f}",
                    f"{scorer_metrics['median']:.3f}",
                    f"{scorer_metrics['std']:.3f}",
                    f"{scorer_metrics['p10']:.3f}",
                    f"{scorer_metrics['p90']:.3f}",
                    f"{scorer_metrics['pass_rate']:.2%}",
                )
        summary = Table(title="Run Summary")
        summary.add_column("Metric")
        summary.add_column("Value", justify="right")
        summary.add_row("Cost total", f"${metrics['cost_total']:.4f}")
        summary.add_row("Cost per sample", f"${metrics['cost_per_sample']:.4f}")
        summary.add_row("Latency p50", f"{metrics['latency_p50']:.1f} ms")
        summary.add_row("Latency p95", f"{metrics['latency_p95']:.1f} ms")
        summary.add_row("Error rate", f"{metrics['error_rate']:.2%}")
        console = Console()
        console.print(table)
        console.print(summary)


__all__ = ["EvalReporter"]
