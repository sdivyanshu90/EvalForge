"""Base scorer abstractions.

Every scorer converts some notion of quality into a normalized score in the range
`[0.0, 1.0]`. That normalization rule is what makes exact-match checks, ROUGE,
 embedding similarity, and LLM judges composable inside the same harness.
"""

from __future__ import annotations

import abc
import re

from eval_harness.types import EvalSample, ScorerOutput


def _camel_to_snake(name: str) -> str:
    """Convert a CamelCase class name to snake_case.

    Args:
        name: Class name to transform.

    Returns:
        Snake-case representation.

    Example:
        >>> _camel_to_snake("ExactMatchScorer")
        'exact_match_scorer'
    """

    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


class Scorer(abc.ABC):
    """Abstract scorer contract used by the eval runner."""

    def __init__(self, weight: float = 1.0) -> None:
        """Initialize the scorer.

        Args:
            weight: Contribution weight used by composite scorers.

        Returns:
            None.

        Raises:
            ValueError: If the weight is not positive.

        Example:
            >>> class _DemoScorer(Scorer):
            ...     async def score(self, sample: EvalSample, model_output: str) -> ScorerOutput:
            ...         return ScorerOutput(scorer_name=self.name, score=1.0, reasoning=None, metadata={})
            >>> _DemoScorer(weight=2.0).weight
            2.0
        """

        if weight <= 0:
            raise ValueError("Scorer weight must be positive.")
        self.weight = weight

    @property
    def name(self) -> str:
        """Return a stable scorer identifier.

        Returns:
            Snake-case scorer name derived from the class name.

        Example:
            >>> class _DemoScorer(Scorer):
            ...     async def score(self, sample: EvalSample, model_output: str) -> ScorerOutput:
            ...         return ScorerOutput(scorer_name=self.name, score=1.0, reasoning=None, metadata={})
            >>> _DemoScorer().name
            '_demo_scorer'
        """

        return _camel_to_snake(self.__class__.__name__).removesuffix("_scorer")

    @abc.abstractmethod
    async def score(self, sample: EvalSample, model_output: str) -> ScorerOutput:
        """Score a model output for a sample.

        Args:
            sample: Benchmark sample being evaluated.
            model_output: Raw or parsed model output.

        Returns:
            Normalized scorer output.

        Raises:
            RuntimeError: If scoring fails.

        Example:
            Implementations return a :class:`ScorerOutput` with score and reasoning.
        """


__all__ = ["Scorer"]
