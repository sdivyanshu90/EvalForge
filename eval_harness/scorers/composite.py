"""Composite scoring strategies.

How it works:
Composite scorers combine several normalized scorers into a single final score.
`weighted_average` is useful when you want smooth tradeoffs. `all_must_pass`
is useful when hard gates matter more than average quality, such as format
compliance or safety checks.

Worked example:
If exact match scores `1.0` and factuality judge scores `0.6`, a 50/50 weighted
average yields `0.8`. Under `all_must_pass` with a threshold of `0.7`, the same
sample fails and receives `0.0`.
"""

from __future__ import annotations

import asyncio

from eval_harness.scorers.base import Scorer
from eval_harness.types import EvalSample, ScorerOutput


class CompositeScorer(Scorer):
    """Scorer that combines multiple child scorers."""

    def __init__(
        self,
        scorers: list[Scorer],
        mode: str = "weighted_average",
        thresholds: dict[str, float] | float | None = None,
        weight: float = 1.0,
    ) -> None:
        """Initialize the composite scorer.

        Args:
            scorers: Child scorers to compose.
            mode: Composition mode in `{weighted_average, all_must_pass}`.
            thresholds: Threshold configuration for `all_must_pass`.
            weight: Composite scorer weight when nested inside another composite.

        Returns:
            None.

        Raises:
            ValueError: If the configuration is invalid.

        Example:
            >>> CompositeScorer(scorers=[Scorer.__subclasses__()[0]()])  # doctest: +SKIP
        """

        super().__init__(weight=weight)
        if not scorers:
            raise ValueError("CompositeScorer requires at least one child scorer.")
        if mode not in {"weighted_average", "all_must_pass"}:
            raise ValueError("CompositeScorer mode must be weighted_average or all_must_pass.")
        self.scorers = scorers
        self.mode = mode
        self.thresholds = thresholds

    async def score(self, sample: EvalSample, model_output: str) -> ScorerOutput:
        """Score a sample by combining child scorer outputs.

        Args:
            sample: Benchmark sample.
            model_output: Model output to score.

        Returns:
            Combined scorer output with detailed breakdown.

        Example:
            Composite scorers are often used as the top-level scorer in tasks.
        """

        raw_outputs = await asyncio.gather(
            *[scorer.score(sample, model_output) for scorer in self.scorers],
            return_exceptions=True,
        )

        successful_outputs: list[tuple[Scorer, ScorerOutput]] = []
        errors: dict[str, str] = {}
        for scorer, output in zip(self.scorers, raw_outputs, strict=True):
            if isinstance(output, Exception):
                errors[scorer.name] = str(output)
            else:
                successful_outputs.append((scorer, output))

        if not successful_outputs:
            raise RuntimeError(f"All child scorers failed: {errors}")

        breakdown = {output.scorer_name: output.score for _, output in successful_outputs}
        reasonings = {
            output.scorer_name: output.reasoning or ""
            for _, output in successful_outputs
        }

        if self.mode == "weighted_average":
            total_weight = sum(scorer.weight for scorer, _ in successful_outputs)
            final_score = sum(scorer.weight * output.score for scorer, output in successful_outputs) / total_weight
        else:
            threshold_map: dict[str, float]
            if isinstance(self.thresholds, dict):
                threshold_map = self.thresholds
            else:
                threshold = float(self.thresholds if self.thresholds is not None else 0.7)
                threshold_map = {scorer.name: threshold for scorer in self.scorers}
            final_score = 1.0 if all(
                breakdown[name] >= threshold_map.get(name, 0.7) for name in breakdown
            ) else 0.0

        reasoning = " ; ".join(f"{name}: {text}" for name, text in reasonings.items() if text)
        metadata: dict[str, object] = {
            "mode": self.mode,
            "breakdown": breakdown,
            "reasonings": reasonings,
        }
        if errors:
            metadata["errors"] = errors
        if self.mode == "all_must_pass":
            metadata["thresholds"] = threshold_map
        return ScorerOutput(
            scorer_name=self.name,
            score=final_score,
            reasoning=reasoning or "Composite score computed successfully.",
            metadata=metadata,
        )


__all__ = ["CompositeScorer"]
