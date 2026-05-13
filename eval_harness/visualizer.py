"""ASCII visualizations for quick terminal inspection.

These views are intentionally lightweight: they work over SSH, in CI logs, and in
plain terminals where rich graphics are unavailable.
"""

from __future__ import annotations

from collections import defaultdict

from rich.console import Console
from rich.table import Table

BAR_WIDTH = 24


def score_distribution_ascii(scores: list[float], bins: int = 10) -> str:
    """Render an ASCII histogram of scores.

    Args:
        scores: Normalized scores in `[0.0, 1.0]`.
        bins: Number of histogram bins.

    Returns:
        Multi-line ASCII histogram string.

    Example:
        >>> '0.0-0.1' in score_distribution_ascii([0.05, 0.95], bins=10)
        True
    """

    if not scores:
        return "No scores available."
    clamped = [min(1.0, max(0.0, score)) for score in scores]
    counts = [0] * bins
    for score in clamped:
        index = min(int(score * bins), bins - 1)
        counts[index] += 1
    max_count = max(counts) or 1
    lines: list[str] = []
    for index, count in enumerate(counts):
        left = index / bins
        right = (index + 1) / bins
        bar = "#" * max(1, round((count / max_count) * BAR_WIDTH)) if count else ""
        lines.append(f"{left:0.1f}-{right:0.1f} | {bar} ({count})")
    return "\n".join(lines)


def score_heatmap_by_tag(tag_to_scores: dict[str, list[float]]) -> None:
    """Print a color-coded ASCII heatmap using rich.

    Args:
        tag_to_scores: Mapping from tag to normalized score list.

    Returns:
        None.

    Example:
        The reporter can pass per-tag final scores to this function.
    """

    console = Console()
    table = Table(title="Score Heatmap by Tag")
    table.add_column("Tag")
    table.add_column("Mean Score")
    table.add_column("Heat")
    for tag, scores in sorted(tag_to_scores.items()):
        mean_score = sum(scores) / len(scores) if scores else 0.0
        cell_count = 10
        filled = int(round(mean_score * cell_count))
        heat = "[green]" + ("#" * filled) + "[/green]" + "[grey50]" + ("-" * (cell_count - filled)) + "[/grey50]"
        table.add_row(tag, f"{mean_score:.3f}", heat)
    console.print(table)


def radar_chart_ascii(metric_map: dict[str, float]) -> str:
    """Render a compact ASCII radar-style summary.

    Args:
        metric_map: Mapping from metric name to normalized score.

    Returns:
        Multi-line textual radar view.

    Example:
        >>> 'factuality' in radar_chart_ascii({'factuality': 0.8, 'coherence': 0.6})
        True
    """

    if not metric_map:
        return "No metrics available."
    lines = ["ASCII radar summary"]
    for metric, score in metric_map.items():
        bar = "*" * int(round(score * BAR_WIDTH))
        lines.append(f"{metric:<24} {bar:<24} {score:.3f}")
    return "\n".join(lines)


__all__ = ["radar_chart_ascii", "score_distribution_ascii", "score_heatmap_by_tag"]