"""Task registry for the evaluation harness."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from eval_harness.scorers.base import Scorer
from eval_harness.templates import PromptTemplate
from eval_harness.types import EvalSample

OutputParser = Callable[[str, EvalSample], str | None]


@dataclass(slots=True)
class TaskDefinition:
    """Bundle the pieces needed to run a built-in eval task."""

    name: str
    description: str
    template: PromptTemplate
    scorer: Scorer
    system_prompt: str | None = None
    output_parser: OutputParser | None = None
    few_shot_examples: list[EvalSample] = field(default_factory=list)


from eval_harness.tasks.instruction_following import InstructionFollowingTask
from eval_harness.tasks.math_reasoning import MathReasoningTask
from eval_harness.tasks.summarization import SummarizationTask

TASK_REGISTRY: dict[str, Callable[..., TaskDefinition]] = {
    "instruction_following": InstructionFollowingTask.build,
    "math_cot": MathReasoningTask.build,
    "summarization": SummarizationTask.build,
}


def get_task(name: str, **kwargs: object) -> TaskDefinition:
    """Instantiate a built-in task definition by name.

    Args:
        name: Registered task name.
        **kwargs: Keyword arguments forwarded to the task builder.

    Returns:
        Configured task definition.

    Raises:
        ValueError: If the task name is unknown.

    Example:
        >>> get_task('math_cot').name
        'math_cot'
    """

    normalized = name.strip().lower()
    if normalized not in TASK_REGISTRY:
        raise ValueError(f"Unknown task: {name}")
    return TASK_REGISTRY[normalized](**kwargs)


__all__ = [
    "InstructionFollowingTask",
    "MathReasoningTask",
    "SummarizationTask",
    "TASK_REGISTRY",
    "TaskDefinition",
    "get_task",
]