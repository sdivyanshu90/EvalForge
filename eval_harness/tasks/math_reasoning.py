"""Built-in math reasoning task.

This task mirrors GSM8K-style arithmetic reasoning. It uses a chain-of-thought
prompt template, extracts the final answer from the reasoning trace, and scores
the output with both number-aware exact match and an LLM judge focused on factual
reasoning quality.
"""

from __future__ import annotations

import re
from pathlib import Path

from eval_harness.providers.base import ModelProvider
from eval_harness.scorers.composite import CompositeScorer
from eval_harness.scorers.exact_match import ExactMatchScorer
from eval_harness.scorers.llm_judge import FACTUALITY, LLMJudgeScorer
from eval_harness.templates import PromptTemplate
from eval_harness.types import EvalSample

from eval_harness.tasks import TaskDefinition

ANSWER_PATTERN = re.compile(r"the answer is\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
TASK_SYSTEM_PROMPT = "You are a precise math tutor. Reason carefully and always end with 'The answer is <value>.'"
REPO_ROOT = Path(__file__).resolve().parents[2]

FEW_SHOT_EXAMPLES = [
    EvalSample(
        id="math-few-shot-1",
        input="A crate holds 6 rows of apples with 8 apples in each row. If 5 apples are bruised, how many good apples remain?",
        expected_output="There are 6 * 8 = 48 apples at first. If 5 are bruised, then 48 - 5 = 43 good apples remain. The answer is 43.",
        metadata={"difficulty": "easy"},
        tags=["math", "few-shot"],
    ),
    EvalSample(
        id="math-few-shot-2",
        input="A store sells 14 notebooks on Monday and 19 on Tuesday. It restocks 8 notebooks before Wednesday and then sells 11 more. How many notebooks changed hands in total sales?",
        expected_output="Sales on Monday and Tuesday are 14 + 19 = 33 notebooks. Wednesday sales add 11 more, so total sales are 33 + 11 = 44 notebooks. The restock does not change the sales total. The answer is 44.",
        metadata={"difficulty": "easy"},
        tags=["math", "few-shot"],
    ),
    EvalSample(
        id="math-few-shot-3",
        input="A bus carries 37 passengers. At the first stop 9 get off and 6 get on. At the second stop 4 get off. How many passengers remain?",
        expected_output="Start with 37 passengers. After the first stop there are 37 - 9 + 6 = 34 passengers. After the second stop there are 34 - 4 = 30 passengers. The answer is 30.",
        metadata={"difficulty": "easy"},
        tags=["math", "few-shot"],
    ),
]


class MathReasoningTask:
    """Factory for the built-in math reasoning task."""

    @staticmethod
    def answer_extractor(raw_output: str, sample: EvalSample) -> str | None:
        """Extract the final numeric answer from a chain-of-thought response.

        Args:
            raw_output: Raw model output.
            sample: Sample associated with the output.

        Returns:
            Extracted answer string when found, otherwise the raw output.

        Example:
            >>> MathReasoningTask.answer_extractor('Reasoning... The answer is 12.', EvalSample(id='1', input='x', expected_output='12', metadata={}, tags=[]))
            '12'
        """

        del sample
        match = ANSWER_PATTERN.search(raw_output)
        if match:
            return match.group(1)
        return raw_output.strip() or None

    @classmethod
    def build(
        cls,
        judge_model_id: str | None = None,
        judge_provider: ModelProvider | None = None,
    ) -> TaskDefinition:
        """Build the math reasoning task definition.

        Args:
            judge_model_id: Optional override for the judge model identifier.
            judge_provider: Optional injected judge provider for testing.

        Returns:
            Fully configured task definition.

        Example:
            >>> MathReasoningTask.build().name
            'math_cot'
        """

        template = PromptTemplate.from_file(
            REPO_ROOT / "templates" / "math_cot.jinja2",
            few_shot_count=3,
            chain_of_thought=True,
        )
        scorer = CompositeScorer(
            scorers=[
                ExactMatchScorer(mode="number-aware", weight=0.65),
                LLMJudgeScorer(
                    rubric=FACTUALITY,
                    judge_model_id=judge_model_id,
                    judge_provider=judge_provider,
                    weight=0.35,
                ),
            ],
            mode="weighted_average",
        )
        return TaskDefinition(
            name="math_cot",
            description="GSM8K-style arithmetic reasoning with chain-of-thought prompting.",
            template=template,
            scorer=scorer,
            system_prompt=TASK_SYSTEM_PROMPT,
            output_parser=cls.answer_extractor,
            few_shot_examples=FEW_SHOT_EXAMPLES,
        )


__all__ = ["MathReasoningTask"]
