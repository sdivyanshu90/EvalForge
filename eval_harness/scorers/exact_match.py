"""Exact-match scoring strategies.

How it works:
1. `strict` compares strings exactly.
2. `lenient` normalizes case, punctuation, and whitespace.
3. `number-aware` first tries to interpret both strings as the same number,
   then falls back to lenient matching.

Worked example:
Expected: `The answer is forty-two.`
Actual: `the answer is 42`
Strict score: `0.0`
Lenient score: `0.0`
Number-aware score: `1.0`
"""

from __future__ import annotations

import math
import re
import string

from eval_harness.scorers.base import Scorer
from eval_harness.types import EvalSample, ScorerOutput

UNITS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000}
NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")


def _normalize_lenient(text: str) -> str:
    """Normalize case, punctuation, and whitespace.

    Args:
        text: Text to normalize.

    Returns:
        Canonicalized text.

    Example:
        >>> _normalize_lenient(" Hello,  world! ")
        'hello world'
    """

    translator = str.maketrans("", "", string.punctuation)
    collapsed = " ".join(text.translate(translator).lower().split())
    return collapsed.strip()


def _words_to_number(text: str) -> float | None:
    """Parse a number written in English words.

    Args:
        text: Candidate text.

    Returns:
        Parsed numeric value when successful, otherwise `None`.

    Example:
        >>> _words_to_number("forty two")
        42.0
    """

    sanitized = re.sub(r"[^a-z\s-]", " ", text.lower()).replace("-", " ")
    tokens = [token for token in sanitized.split() if token not in {"and", "the", "answer", "is"}]
    if not tokens:
        return None

    total = 0
    current = 0
    matched = False
    for token in tokens:
        if token in UNITS:
            current += UNITS[token]
            matched = True
        elif token in TENS:
            current += TENS[token]
            matched = True
        elif token == "hundred":
            current = max(1, current) * 100
            matched = True
        elif token in {"thousand", "million"}:
            scale = SCALES[token]
            total += max(1, current) * scale
            current = 0
            matched = True
        else:
            return None
    if not matched:
        return None
    return float(total + current)


def _extract_number(text: str) -> float | None:
    """Extract the first meaningful numeric value from text.

    Args:
        text: Candidate text.

    Returns:
        Parsed numeric value or `None`.

    Example:
        >>> _extract_number("The answer is 42.")
        42.0
    """

    match = NUMBER_PATTERN.search(text)
    if match:
        return float(match.group())
    return _words_to_number(text)


class ExactMatchScorer(Scorer):
    """Exact-match scorer with strict, lenient, and number-aware modes."""

    def __init__(self, mode: str = "lenient", weight: float = 1.0) -> None:
        """Initialize the exact-match scorer.

        Args:
            mode: Matching mode in `{strict, lenient, number-aware}`.
            weight: Composite scorer weight.

        Returns:
            None.

        Raises:
            ValueError: If the mode is unsupported.

        Example:
            >>> ExactMatchScorer(mode="strict").mode
            'strict'
        """

        super().__init__(weight=weight)
        if mode not in {"strict", "lenient", "number-aware"}:
            raise ValueError("ExactMatchScorer mode must be strict, lenient, or number-aware.")
        self.mode = mode

    async def score(self, sample: EvalSample, model_output: str) -> ScorerOutput:
        """Score model output against the expected output.

        Args:
            sample: Benchmark sample with a reference answer.
            model_output: Model output to score.

        Returns:
            Normalized exact-match score with reasoning.

        Example:
            >>> import asyncio
            >>> sample = EvalSample(id="1", input="2+2", expected_output="4", metadata={}, tags=[])
            >>> asyncio.run(ExactMatchScorer(mode="strict").score(sample, "4")).score
            1.0
        """

        expected = sample.expected_output
        if expected is None:
            return ScorerOutput(
                scorer_name=self.name,
                score=0.0,
                reasoning="Exact match requires a non-null expected_output.",
                metadata={"mode": self.mode},
            )

        if self.mode == "strict":
            matched = model_output == expected
            reasoning = "Outputs match exactly." if matched else f"Strict mismatch: expected={expected!r}, actual={model_output!r}."
            return ScorerOutput(
                scorer_name=self.name,
                score=1.0 if matched else 0.0,
                reasoning=reasoning,
                metadata={"mode": self.mode},
            )

        normalized_expected = _normalize_lenient(expected)
        normalized_output = _normalize_lenient(model_output)

        if self.mode == "lenient":
            matched = normalized_expected == normalized_output
            reasoning = (
                "Outputs match after case, punctuation, and whitespace normalization."
                if matched
                else f"Lenient mismatch: expected={normalized_expected!r}, actual={normalized_output!r}."
            )
            return ScorerOutput(
                scorer_name=self.name,
                score=1.0 if matched else 0.0,
                reasoning=reasoning,
                metadata={"mode": self.mode},
            )

        expected_number = _extract_number(expected)
        actual_number = _extract_number(model_output)
        if expected_number is not None and actual_number is not None:
            matched = math.isclose(expected_number, actual_number, rel_tol=1e-9, abs_tol=1e-9)
            reasoning = (
                f"Parsed numbers match ({expected_number} == {actual_number})."
                if matched
                else f"Parsed numbers differ ({expected_number} != {actual_number})."
            )
            return ScorerOutput(
                scorer_name=self.name,
                score=1.0 if matched else 0.0,
                reasoning=reasoning,
                metadata={"mode": self.mode, "expected_number": expected_number, "actual_number": actual_number},
            )

        matched = normalized_expected == normalized_output
        reasoning = (
            "Fell back to lenient string matching and outputs matched."
            if matched
            else f"Could not parse comparable numbers and lenient fallback mismatched: expected={normalized_expected!r}, actual={normalized_output!r}."
        )
        return ScorerOutput(
            scorer_name=self.name,
            score=1.0 if matched else 0.0,
            reasoning=reasoning,
            metadata={"mode": self.mode},
        )


__all__ = ["ExactMatchScorer"]
