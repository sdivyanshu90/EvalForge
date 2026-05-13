"""Tests for scorer implementations."""

from __future__ import annotations

import numpy as np
import pytest

from eval_harness.providers.mock_provider import MockProvider
from eval_harness.scorers.composite import CompositeScorer
from eval_harness.scorers.embedding_similarity import EmbeddingSimilarityScorer
from eval_harness.scorers.exact_match import ExactMatchScorer
from eval_harness.scorers.llm_judge import LLMJudgeScorer
from eval_harness.scorers.rouge import RougeScorer, rouge_l, rouge_n
from eval_harness.types import EvalSample


@pytest.mark.asyncio
async def test_exact_match_modes_handle_numbers_and_normalization() -> None:
    """Verify exact-match modes on canonical examples.

    Returns:
        None.

    Example:
        Number-aware matching should align `forty-two` with `42`.
    """

    sample = EvalSample(id="1", input="x", expected_output="The answer is forty-two.", metadata={}, tags=[])
    strict = await ExactMatchScorer(mode="strict").score(sample, "the answer is 42")
    lenient = await ExactMatchScorer(mode="lenient").score(sample, "The answer is forty two")
    number_aware = await ExactMatchScorer(mode="number-aware").score(sample, "the answer is 42")
    assert strict.score == 0.0
    assert lenient.score == 0.0
    assert number_aware.score == 1.0


@pytest.mark.asyncio
async def test_exact_match_handles_none_expected_and_unicode() -> None:
    """Cover empty references and Unicode normalization behavior.

    Returns:
        None.

    Example:
        Lenient matching should preserve accented Unicode characters.
    """

    missing_reference = EvalSample(id="1", input="x", expected_output=None, metadata={}, tags=[])
    unicode_reference = EvalSample(id="2", input="x", expected_output="Café", metadata={}, tags=[])
    missing_score = await ExactMatchScorer(mode="strict").score(missing_reference, "anything")
    unicode_score = await ExactMatchScorer(mode="lenient").score(unicode_reference, "café")
    assert missing_score.score == 0.0
    assert unicode_score.score == 1.0


def test_rouge_known_values() -> None:
    """Verify ROUGE helpers against a known small example.

    Returns:
        None.

    Example:
        The values here are deterministic and easy to calculate by hand.
    """

    reference = "the cat sat on the mat"
    candidate = "the cat sat on mat"
    assert round(rouge_n(reference, candidate, 1), 4) == 0.9091
    assert round(rouge_n(reference, candidate, 2), 4) == 0.6667
    assert round(rouge_l(reference, candidate), 4) == 0.9091


@pytest.mark.asyncio
async def test_rouge_scorer_handles_empty_and_long_outputs() -> None:
    """Ensure ROUGE remains bounded on edge cases.

    Returns:
        None.

    Example:
        Extremely long outputs should still yield normalized scores.
    """

    sample = EvalSample(id="1", input="x", expected_output="short expected summary", metadata={}, tags=[])
    empty = await RougeScorer().score(sample, "")
    very_long = await RougeScorer().score(sample, "word " * 1000)
    assert empty.score == 0.0
    assert 0.0 <= very_long.score <= 1.0


@pytest.mark.asyncio
async def test_embedding_similarity_uses_cache(monkeypatch) -> None:
    """Verify embedding cache behavior without calling a live API.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Example:
        Identical repeated inputs should not re-fetch embeddings.
    """

    scorer = EmbeddingSimilarityScorer(api_key="test-key")
    call_count = {"count": 0}

    async def fake_embed_remote(text: str) -> np.ndarray:
        call_count["count"] += 1
        if text == "expected":
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(scorer, "_embed_remote", fake_embed_remote)
    sample = EvalSample(id="1", input="x", expected_output="expected", metadata={}, tags=[])
    first = await scorer.score(sample, "actual")
    second = await scorer.score(sample, "actual")
    await scorer.close()

    assert pytest.approx(first.score, rel=1e-6) == 1.0
    assert pytest.approx(second.score, rel=1e-6) == 1.0
    assert call_count["count"] == 2


@pytest.mark.asyncio
async def test_llm_judge_scores_with_mock_provider() -> None:
    """Verify LLM judge parsing and normalization with the mock provider.

    Returns:
        None.

    Example:
        The mock provider returns strict JSON that the judge scorer must parse.
    """

    judge = MockProvider(
        default_response='{"score": 0.8, "reasoning": "Mostly correct.", "criteria_scores": {"factuality": 0.8, "coherence": 0.9}}'
    )
    scorer = LLMJudgeScorer(rubric="Test rubric", judge_provider=judge, self_consistency_n=2)
    sample = EvalSample(id="1", input="Question", expected_output="Reference", metadata={}, tags=[])
    verdict = await scorer.score(sample, "Candidate")
    assert pytest.approx(verdict.score, rel=1e-6) == 0.8
    assert verdict.metadata["judge_model"] == judge.model_id


@pytest.mark.asyncio
async def test_composite_scorer_combines_outputs() -> None:
    """Check weighted-average composition.

    Returns:
        None.

    Example:
        A perfect exact match and an 0.8 judge score should average to 0.9 with equal weights.
    """

    judge = MockProvider(
        default_response='{"score": 0.8, "reasoning": "Mostly correct.", "criteria_scores": {"quality": 0.8}}'
    )
    composite = CompositeScorer(
        scorers=[
            ExactMatchScorer(mode="strict", weight=1.0),
            LLMJudgeScorer(rubric="Test rubric", judge_provider=judge, self_consistency_n=1, weight=1.0),
        ],
        mode="weighted_average",
    )
    sample = EvalSample(id="1", input="Question", expected_output="Answer", metadata={}, tags=[])
    output = await composite.score(sample, "Answer")
    assert pytest.approx(output.score, rel=1e-6) == 0.9
    assert output.metadata["breakdown"]["exact_match"] == 1.0
