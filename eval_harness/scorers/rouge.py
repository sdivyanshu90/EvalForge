"""ROUGE scoring implemented from scratch.

How it works:
ROUGE-N measures n-gram overlap between a candidate and a reference. ROUGE-L
measures the longest common subsequence, which captures sentence-level ordering
better than pure bag-of-words overlap.

Worked example:
Reference: `the cat sat on the mat`
Candidate: `the cat sat on mat`
ROUGE-1 F1 is high because most unigrams overlap.
ROUGE-2 F1 is slightly lower because one bigram is missing.
ROUGE-L F1 remains high because the candidate preserves most of the sequence.
"""

from __future__ import annotations

import re
from collections import Counter

from eval_harness.scorers.base import Scorer
from eval_harness.types import EvalSample, ScorerOutput

TOKEN_PATTERN = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase word tokens.

    Args:
        text: Input text.

    Returns:
        Token list.

    Example:
        >>> _tokenize("Hello, world!")
        ['hello', 'world']
    """

    return TOKEN_PATTERN.findall(text.lower())


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Construct ordered n-grams from token sequence.

    Args:
        tokens: Token sequence.
        n: N-gram order.

    Returns:
        List of n-gram tuples.

    Example:
        >>> _ngrams(['a', 'b', 'c'], 2)
        [('a', 'b'), ('b', 'c')]
    """

    if len(tokens) < n or n <= 0:
        return []
    return [tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1)]


def _f1_from_overlap(reference_count: int, candidate_count: int, overlap_count: int) -> float:
    """Compute F1 from overlap counts.

    Args:
        reference_count: Number of reference units.
        candidate_count: Number of candidate units.
        overlap_count: Number of overlapping units.

    Returns:
        F1 score in `[0.0, 1.0]`.

    Example:
        >>> round(_f1_from_overlap(4, 5, 3), 4)
        0.6667
    """

    if reference_count == 0 or candidate_count == 0 or overlap_count == 0:
        return 0.0
    precision = overlap_count / candidate_count
    recall = overlap_count / reference_count
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def rouge_n(reference: str, candidate: str, n: int) -> float:
    """Compute ROUGE-N F1 score.

    Args:
        reference: Reference text.
        candidate: Candidate text.
        n: N-gram order.

    Returns:
        ROUGE-N F1 score.

    Example:
        >>> round(rouge_n('the cat sat on the mat', 'the cat sat on mat', 1), 4)
        0.9091
    """

    reference_ngrams = Counter(_ngrams(_tokenize(reference), n))
    candidate_ngrams = Counter(_ngrams(_tokenize(candidate), n))
    overlap = sum(min(reference_ngrams[gram], candidate_ngrams[gram]) for gram in reference_ngrams)
    return _f1_from_overlap(sum(reference_ngrams.values()), sum(candidate_ngrams.values()), overlap)


def _lcs_length(reference_tokens: list[str], candidate_tokens: list[str]) -> int:
    """Compute the longest common subsequence length.

    Args:
        reference_tokens: Reference token sequence.
        candidate_tokens: Candidate token sequence.

    Returns:
        LCS length.

    Example:
        >>> _lcs_length(['the', 'cat', 'sat'], ['the', 'cat'])
        2
    """

    rows = len(reference_tokens) + 1
    cols = len(candidate_tokens) + 1
    matrix = [[0] * cols for _ in range(rows)]
    for row in range(1, rows):
        for col in range(1, cols):
            if reference_tokens[row - 1] == candidate_tokens[col - 1]:
                matrix[row][col] = matrix[row - 1][col - 1] + 1
            else:
                matrix[row][col] = max(matrix[row - 1][col], matrix[row][col - 1])
    return matrix[-1][-1]


def rouge_l(reference: str, candidate: str) -> float:
    """Compute ROUGE-L F1 score using longest common subsequence.

    Args:
        reference: Reference text.
        candidate: Candidate text.

    Returns:
        ROUGE-L F1 score.

    Example:
        >>> round(rouge_l('the cat sat on the mat', 'the cat sat on mat'), 4)
        0.9091
    """

    reference_tokens = _tokenize(reference)
    candidate_tokens = _tokenize(candidate)
    lcs = _lcs_length(reference_tokens, candidate_tokens)
    return _f1_from_overlap(len(reference_tokens), len(candidate_tokens), lcs)


class RougeScorer(Scorer):
    """ROUGE scorer returning a configurable primary metric."""

    def __init__(self, primary_metric: str = "rougeL", weight: float = 1.0) -> None:
        """Initialize the ROUGE scorer.

        Args:
            primary_metric: Metric used as the returned score in `{rouge1, rouge2, rougeL, average}`.
            weight: Composite scorer weight.

        Returns:
            None.

        Raises:
            ValueError: If the metric is unsupported.

        Example:
            >>> RougeScorer(primary_metric="rougeL").primary_metric
            'rougeL'
        """

        super().__init__(weight=weight)
        if primary_metric not in {"rouge1", "rouge2", "rougeL", "average"}:
            raise ValueError("RougeScorer primary_metric must be one of rouge1, rouge2, rougeL, or average.")
        self.primary_metric = primary_metric

    async def score(self, sample: EvalSample, model_output: str) -> ScorerOutput:
        """Compute ROUGE metrics for the candidate output.

        Args:
            sample: Benchmark sample with a reference output.
            model_output: Candidate summary or answer.

        Returns:
            ROUGE-based scorer output.

        Example:
            >>> import asyncio
            >>> sample = EvalSample(id="1", input="x", expected_output="the cat sat on the mat", metadata={}, tags=[])
            >>> round(asyncio.run(RougeScorer().score(sample, "the cat sat on mat")).score, 4)
            0.9091
        """

        if sample.expected_output is None:
            return ScorerOutput(
                scorer_name=self.name,
                score=0.0,
                reasoning="ROUGE requires a non-null expected_output.",
                metadata={"primary_metric": self.primary_metric},
            )

        rouge1 = rouge_n(sample.expected_output, model_output, 1)
        rouge2 = rouge_n(sample.expected_output, model_output, 2)
        rouge_l_score = rouge_l(sample.expected_output, model_output)
        metrics = {"rouge1": rouge1, "rouge2": rouge2, "rougeL": rouge_l_score}
        if self.primary_metric == "average":
            final_score = sum(metrics.values()) / len(metrics)
        else:
            final_score = metrics[self.primary_metric]
        reasoning = (
            f"ROUGE-1={rouge1:.3f}, ROUGE-2={rouge2:.3f}, ROUGE-L={rouge_l_score:.3f}; "
            f"returning {self.primary_metric}={final_score:.3f}."
        )
        return ScorerOutput(
            scorer_name=self.name,
            score=final_score,
            reasoning=reasoning,
            metadata={**metrics, "primary_metric": self.primary_metric},
        )


__all__ = ["RougeScorer", "rouge_l", "rouge_n"]
