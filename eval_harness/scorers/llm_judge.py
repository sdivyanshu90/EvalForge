"""Rubric-based LLM-as-a-Judge scoring.

How it works:
1. Build a judge prompt containing the task input, model output, reference answer,
   and explicit rubric criteria.
2. Randomize whether the candidate or reference appears first to reduce order bias.
3. Ask the judge to return strict JSON with a normalized overall score, reasoning,
   and criterion-level subscores.
4. Repeat the call `N` times and average the results for self-consistency.

Worked example:
If a summary captures the core facts but misses an important caveat, the rubric may
yield `coherence=0.90` and `factuality=0.65`, which averages to an overall score of
around `0.78`. That makes the tradeoff visible in a way exact match cannot.
"""

from __future__ import annotations

import json
import os
import random
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from eval_harness.providers.base import ModelProvider
from eval_harness.providers.mock_provider import MockProvider
from eval_harness.providers import get_provider
from eval_harness.scorers.base import Scorer
from eval_harness.types import EvalSample, ScorerOutput

DEFAULT_SELF_CONSISTENCY_N = 3
DEFAULT_JUDGE_MODEL = "gpt-4o-mini"

JUDGE_SYSTEM_PROMPT = """You are an expert evaluation model.

Your job is to score a candidate answer against a rubric, the original task input,
and a reference answer when one is available.

Rules:
1. Be strict, specific, and calibration-aware.
2. Score only the candidate answer, never the reference.
3. Use the reference answer as evidence, not as a formatting template.
4. Penalize fabricated facts, missing key constraints, unsafe omissions, and format violations.
5. Return valid JSON only. Do not wrap it in markdown.

Return this schema exactly:
{
  "score": <float in [0.0, 1.0]>,
  "reasoning": "<short paragraph>",
  "criteria_scores": {
    "criterion_name": <float in [0.0, 1.0]>
  }
}
"""

HELPFULNESS = """# Helpfulness rubric
- 1.0: Fully answers the user need with the right level of detail.
- 0.7: Mostly helpful but missing a notable detail or explanation.
- 0.4: Partially helpful; omits essential content.
- 0.0: Unhelpful or irrelevant.
"""

FACTUALITY = """# Factuality rubric
- 1.0: All material claims are supported by the task or reference.
- 0.7: Minor inaccuracies or one imprecise claim.
- 0.4: Multiple unsupported claims or a major factual miss.
- 0.0: Hallucinated or materially incorrect.
"""

COHERENCE = """# Coherence rubric
- 1.0: Clear, logically ordered, and easy to follow.
- 0.7: Mostly coherent but slightly disorganized or repetitive.
- 0.4: Hard to follow or internally inconsistent.
- 0.0: Incoherent.
"""

INSTRUCTION_FOLLOWING = """# Instruction-following rubric
- 1.0: Satisfies all explicit constraints and requested format.
- 0.7: Minor formatting or style deviation.
- 0.4: Misses an important instruction.
- 0.0: Ignores the requested task or format.
"""

FAITHFULNESS = """# Faithfulness rubric
- 1.0: Contains only claims that are grounded in the source content.
- 0.7: Mostly grounded but includes a slight inference beyond the source.
- 0.4: Several claims are weakly supported or speculative.
- 0.0: Includes unsupported or contradictory content.
"""


class JudgeVerdict(BaseModel):
    """Structured JSON verdict returned by the judge model."""

    model_config = ConfigDict(strict=True, extra="forbid")

    score: float = Field(description="Overall normalized score.")
    reasoning: str = Field(description="Judge explanation for the score.")
    criteria_scores: dict[str, float] = Field(description="Criterion-level normalized scores.")

    @field_validator("score")
    @classmethod
    def validate_score(cls, value: float) -> float:
        """Normalize judge scores to `[0.0, 1.0]`.

        Args:
            value: Candidate score.

        Returns:
            Normalized score.

        Raises:
            ValueError: If the score cannot be normalized.

        Example:
            >>> JudgeVerdict(score=0.8, reasoning="ok", criteria_scores={}).score
            0.8
        """

        if 0.0 <= value <= 1.0:
            return value
        if 1.0 < value <= 10.0:
            return value / 10.0
        raise ValueError("Judge score must be in [0.0, 1.0] or [0, 10].")

    @field_validator("criteria_scores")
    @classmethod
    def validate_criteria_scores(cls, value: dict[str, float]) -> dict[str, float]:
        """Normalize criterion-level judge scores.

        Args:
            value: Criterion scores.

        Returns:
            Normalized criterion scores.

        Raises:
            ValueError: If any criterion score cannot be normalized.

        Example:
            >>> JudgeVerdict(score=0.8, reasoning="ok", criteria_scores={"factuality": 8.0}).criteria_scores["factuality"]
            0.8
        """

        normalized: dict[str, float] = {}
        for key, score in value.items():
            if 0.0 <= score <= 1.0:
                normalized[key] = score
            elif 1.0 < score <= 10.0:
                normalized[key] = score / 10.0
            else:
                raise ValueError(f"Criterion score for {key!r} must be in [0.0, 1.0] or [0, 10].")
        return normalized


class LLMJudgeScorer(Scorer):
    """Rubric-based scorer backed by a judge LLM."""

    def __init__(
        self,
        rubric: str,
        judge_provider: ModelProvider | None = None,
        judge_model_id: str | None = None,
        self_consistency_n: int = DEFAULT_SELF_CONSISTENCY_N,
        temperature: float = 0.0,
        max_tokens: int = 400,
        weight: float = 1.0,
    ) -> None:
        """Initialize the judge scorer.

        Args:
            rubric: Markdown rubric describing the evaluation criteria.
            judge_provider: Optional injected provider for testing or custom routing.
            judge_model_id: Optional judge model identifier when no provider is injected.
            self_consistency_n: Number of independent judge calls to average.
            temperature: Judge temperature.
            max_tokens: Judge output budget.
            weight: Composite scorer weight.

        Returns:
            None.

        Raises:
            ValueError: If the self-consistency count is invalid.

        Example:
            >>> scorer = LLMJudgeScorer(rubric=FACTUALITY, judge_provider=MockProvider(response_map={}))
            >>> scorer.self_consistency_n
            3
        """

        super().__init__(weight=weight)
        if self_consistency_n <= 0:
            raise ValueError("self_consistency_n must be at least 1.")
        self.rubric = rubric.strip()
        self.self_consistency_n = self_consistency_n
        self.temperature = temperature
        self.max_tokens = max_tokens
        if judge_provider is not None:
            self._judge_provider = judge_provider
        else:
            resolved_model = judge_model_id or os.getenv("EVAL_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
            self._judge_provider = get_provider(resolved_model)

    def _build_prompt(self, sample: EvalSample, model_output: str, attempt: int) -> tuple[str, list[str]]:
        """Build the judge prompt with order randomization.

        Args:
            sample: Benchmark sample.
            model_output: Candidate output.
            attempt: Zero-based self-consistency attempt number.

        Returns:
            Tuple of prompt text and the section order used.

        Example:
            >>> scorer = LLMJudgeScorer(rubric=FACTUALITY, judge_provider=MockProvider())
            >>> prompt, order = scorer._build_prompt(EvalSample(id="1", input="x", expected_output="y", metadata={}, tags=[]), "z", 0)
            >>> len(order)
            2
        """

        rng = random.Random(f"{sample.id}-{attempt}")
        sections = [
            ("candidate_answer", model_output),
            ("reference_answer", sample.expected_output or "<no reference provided>"),
        ]
        rng.shuffle(sections)
        ordered_sections = "\n\n".join(f"{name.upper()}:\n{content}" for name, content in sections)
        prompt = f"""Evaluate the candidate answer using the rubric below.

TASK INPUT:
{sample.input}

RUBRIC:
{self.rubric}

SECTIONS:
{ordered_sections}

Instructions:
- Score only the CANDIDATE_ANSWER.
- Use the REFERENCE_ANSWER only as evidence when it exists.
- If the candidate is empty or off-task, score it low.
- Be concrete in the reasoning and mention the most important failure mode.
"""
        return prompt.strip(), [name for name, _ in sections]

    def _parse_verdict(self, response_text: str) -> JudgeVerdict:
        """Parse a strict JSON verdict from the judge output.

        Args:
            response_text: Raw judge response text.

        Returns:
            Parsed and validated verdict.

        Raises:
            RuntimeError: If the output cannot be parsed into the expected schema.

        Example:
            >>> verdict = LLMJudgeScorer(rubric=FACTUALITY, judge_provider=MockProvider())._parse_verdict('{"score": 0.8, "reasoning": "ok", "criteria_scores": {"factuality": 0.8}}')
            >>> verdict.score
            0.8
        """

        candidate = response_text.strip()
        if not candidate.startswith("{"):
            start = candidate.find("{")
            end = candidate.rfind("}")
            if start != -1 and end != -1:
                candidate = candidate[start : end + 1]
        try:
            payload = json.loads(candidate)
            return JudgeVerdict.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise RuntimeError(f"Judge output was not valid JSON: {response_text}") from exc

    async def score(self, sample: EvalSample, model_output: str) -> ScorerOutput:
        """Judge a model output with self-consistency averaging.

        Args:
            sample: Benchmark sample.
            model_output: Candidate output to judge.

        Returns:
            Averaged judge score and criterion-level breakdown.

        Example:
            The scorer is commonly paired with exact-match or ROUGE in a composite.
        """

        verdicts: list[JudgeVerdict] = []
        orders: list[list[str]] = []
        for attempt in range(self.self_consistency_n):
            prompt, order = self._build_prompt(sample, model_output, attempt)
            orders.append(order)
            response = await self._judge_provider.generate(
                prompt=prompt,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            verdicts.append(self._parse_verdict(response.output_text))

        overall_score = mean(verdict.score for verdict in verdicts)
        criterion_names = sorted({name for verdict in verdicts for name in verdict.criteria_scores})
        averaged_criteria = {
            name: mean(verdict.criteria_scores.get(name, overall_score) for verdict in verdicts) for name in criterion_names
        }
        reasoning = " | ".join(verdict.reasoning for verdict in verdicts)
        return ScorerOutput(
            scorer_name=self.name,
            score=overall_score,
            reasoning=reasoning,
            metadata={
                "judge_model": self._judge_provider.model_id,
                "self_consistency_n": self.self_consistency_n,
                "criteria_scores": averaged_criteria,
                "section_orders": [" > ".join(order) for order in orders],
            },
        )


__all__ = [
    "COHERENCE",
    "FACTUALITY",
    "FAITHFULNESS",
    "HELPFULNESS",
    "INSTRUCTION_FOLLOWING",
    "JUDGE_SYSTEM_PROMPT",
    "LLMJudgeScorer",
]
