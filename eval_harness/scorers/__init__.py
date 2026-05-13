"""Scorer exports and factory helpers."""

from __future__ import annotations

from eval_harness.scorers.base import Scorer
from eval_harness.scorers.composite import CompositeScorer
from eval_harness.scorers.embedding_similarity import EmbeddingSimilarityScorer
from eval_harness.scorers.exact_match import ExactMatchScorer
from eval_harness.scorers.llm_judge import (
    COHERENCE,
    FACTUALITY,
    FAITHFULNESS,
    HELPFULNESS,
    INSTRUCTION_FOLLOWING,
    LLMJudgeScorer,
)
from eval_harness.scorers.rouge import RougeScorer


def get_scorer(name: str, **kwargs: object) -> Scorer:
    """Instantiate a scorer by name.

    Args:
        name: Scorer name.
        **kwargs: Scorer-specific keyword arguments.

    Returns:
        Concrete scorer instance.

    Raises:
        ValueError: If the scorer name is unknown.

    Example:
        >>> get_scorer("exact_match", mode="lenient").name
        'exact_match'
    """

    normalized = name.strip().lower()
    factories = {
        "exact_match": ExactMatchScorer,
        "rouge": RougeScorer,
        "embedding_similarity": EmbeddingSimilarityScorer,
        "llm_judge": LLMJudgeScorer,
        "composite": CompositeScorer,
    }
    if normalized not in factories:
        raise ValueError(f"Unknown scorer: {name}")
    return factories[normalized](**kwargs)


__all__ = [
    "COHERENCE",
    "CompositeScorer",
    "EmbeddingSimilarityScorer",
    "ExactMatchScorer",
    "FACTUALITY",
    "FAITHFULNESS",
    "HELPFULNESS",
    "INSTRUCTION_FOLLOWING",
    "LLMJudgeScorer",
    "RougeScorer",
    "Scorer",
    "get_scorer",
]