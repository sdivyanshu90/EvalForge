"""Built-in instruction-following task.

This task mixes programmatic format checks with an LLM judge so it can measure
both objective compliance and the softer question of whether the response really
followed the user's intent.
"""

from __future__ import annotations

import json

from eval_harness.providers.base import ModelProvider
from eval_harness.scorers.base import Scorer
from eval_harness.scorers.composite import CompositeScorer
from eval_harness.scorers.llm_judge import INSTRUCTION_FOLLOWING, LLMJudgeScorer
from eval_harness.templates import PromptTemplate
from eval_harness.types import EvalSample, ScorerOutput

from eval_harness.tasks import TaskDefinition

TASK_SYSTEM_PROMPT = "You are a precise assistant. Follow the requested structure exactly and avoid extra commentary."
INSTRUCTION_TEMPLATE = """You must follow the user's instructions exactly.

Instruction: {{ metadata.get('instruction', 'Respond exactly as requested.') }}
Constraints:
- max_words={{ metadata.get('max_words', 'none') }}
- min_words={{ metadata.get('min_words', 'none') }}
- must_have_bullets={{ metadata.get('must_have_bullets', false) }}
- must_be_json={{ metadata.get('must_be_json', false) }}
- required_prefix={{ metadata.get('required_prefix', 'none') }}

User request:
{{ sample.input }}

Return only the requested answer.
"""


class InstructionComplianceScorer(Scorer):
    """Programmatic compliance checks for instruction-following tasks."""

    async def score(self, sample: EvalSample, model_output: str) -> ScorerOutput:
        """Score deterministic compliance against metadata-defined constraints.

        Args:
            sample: Instruction-following sample.
            model_output: Model output to validate.

        Returns:
            Programmatic compliance score.

        Example:
            Word counts, bullets, and JSON validity are checked here.
        """

        checks: list[tuple[str, bool]] = []
        metadata = sample.metadata
        words = model_output.split()

        max_words = metadata.get("max_words")
        if isinstance(max_words, int):
            checks.append(("max_words", len(words) <= max_words))

        min_words = metadata.get("min_words")
        if isinstance(min_words, int):
            checks.append(("min_words", len(words) >= min_words))

        must_have_bullets = metadata.get("must_have_bullets")
        if isinstance(must_have_bullets, bool):
            checks.append(("must_have_bullets", "- " in model_output or "* " in model_output))

        required_prefix = metadata.get("required_prefix")
        if isinstance(required_prefix, str) and required_prefix:
            checks.append(("required_prefix", model_output.strip().startswith(required_prefix)))

        must_be_json = metadata.get("must_be_json")
        if isinstance(must_be_json, bool) and must_be_json:
            try:
                parsed = json.loads(model_output)
                checks.append(("must_be_json", isinstance(parsed, dict)))
                required_keys = metadata.get("required_keys")
                if isinstance(required_keys, list) and all(isinstance(key, str) for key in required_keys):
                    checks.append(("required_keys", all(key in parsed for key in required_keys)))
            except json.JSONDecodeError:
                checks.append(("must_be_json", False))

        if not checks:
            checks.append(("non_empty", bool(model_output.strip())))

        passed = [name for name, success in checks if success]
        failed = [name for name, success in checks if not success]
        score = len(passed) / len(checks) if checks else 0.0
        reasoning = f"Passed checks: {', '.join(passed) or 'none'}. Failed checks: {', '.join(failed) or 'none'}."
        return ScorerOutput(
            scorer_name=self.name,
            score=score,
            reasoning=reasoning,
            metadata={"checks": {name: success for name, success in checks}},
        )


class InstructionFollowingTask:
    """Factory for the built-in instruction-following task."""

    @classmethod
    def build(
        cls,
        judge_model_id: str | None = None,
        judge_provider: ModelProvider | None = None,
    ) -> TaskDefinition:
        """Build the instruction-following task definition.

        Args:
            judge_model_id: Optional override for the judge model identifier.
            judge_provider: Optional injected judge provider for testing.

        Returns:
            Fully configured task definition.

        Example:
            >>> InstructionFollowingTask.build().name
            'instruction_following'
        """

        template = PromptTemplate(INSTRUCTION_TEMPLATE, template_name="instruction_following")
        scorer = CompositeScorer(
            scorers=[
                InstructionComplianceScorer(weight=0.60),
                LLMJudgeScorer(
                    rubric=INSTRUCTION_FOLLOWING,
                    judge_model_id=judge_model_id,
                    judge_provider=judge_provider,
                    weight=0.40,
                ),
            ],
            mode="weighted_average",
        )
        return TaskDefinition(
            name="instruction_following",
            description="Format-sensitive instruction following with programmatic and judge-based checks.",
            template=template,
            scorer=scorer,
            system_prompt=TASK_SYSTEM_PROMPT,
            output_parser=None,
            few_shot_examples=[],
        )


__all__ = ["InstructionComplianceScorer", "InstructionFollowingTask"]
