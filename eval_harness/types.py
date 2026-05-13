"""Typed models shared across the evaluation harness.

These models act as the contract between the dataset loader, provider adapters,
scorers, runner, and reporter. The models intentionally use Pydantic strict mode
so data issues are caught at the boundary instead of surfacing later as silent
metric corruption.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator

PrimitiveValue: TypeAlias = str | int | float | bool | None
StructuredValue: TypeAlias = PrimitiveValue | list[PrimitiveValue] | dict[str, PrimitiveValue]
MetricValue: TypeAlias = PrimitiveValue | list[float] | dict[str, float]


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp.

    Returns:
        The current UTC datetime.

    Example:
        >>> utc_now().tzinfo is not None
        True
    """

    return datetime.now(timezone.utc)


class StrictModel(BaseModel):
    """Base model that enforces strict validation and forbids extra fields."""

    model_config = ConfigDict(strict=True, extra="forbid")


class EvalSample(StrictModel):
    """Single benchmark item evaluated against a model.

    A sample carries the raw task input, the reference output if one exists,
    and enough metadata to support stratified sampling and post-hoc analysis.
    """

    id: str = Field(description="Stable sample identifier used across runs.")
    input: str = Field(description="User-visible task input that will be sent to the model.")
    expected_output: str | None = Field(
        default=None,
        description="Reference answer, summary, or label used for scoring.",
    )
    metadata: dict[str, StructuredValue] = Field(
        default_factory=dict,
        description="Flat structured metadata for filtering, grouping, and analysis.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Human-readable tags used for dataset slicing and reporting.",
    )

    @field_validator("id", "input")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        """Reject blank identifiers and inputs.

        Args:
            value: Candidate identifier or input text.

        Returns:
            The validated string.

        Raises:
            ValueError: If the value is blank after trimming whitespace.

        Example:
            >>> EvalSample(id="sample-1", input="question", expected_output=None, metadata={}, tags=[]).id
            'sample-1'
        """

        if not value.strip():
            raise ValueError("EvalSample id and input must be non-empty strings.")
        return value


class ScorerOutput(StrictModel):
    """Normalized output produced by an individual scorer.

    All scorer implementations emit a score in the closed interval `[0.0, 1.0]`
    so they can be composed without ad hoc rescaling.
    """

    scorer_name: str = Field(description="Stable scorer identifier.")
    score: float = Field(description="Normalized score between 0.0 and 1.0.")
    reasoning: str | None = Field(
        default=None,
        description="Optional human-readable explanation for the assigned score.",
    )
    metadata: dict[str, StructuredValue] = Field(
        default_factory=dict,
        description="Auxiliary scorer-specific data such as metric breakdowns.",
    )

    @field_validator("score")
    @classmethod
    def validate_score(cls, value: float) -> float:
        """Ensure scorer outputs are already normalized.

        Args:
            value: Candidate score.

        Returns:
            The validated score.

        Raises:
            ValueError: If the score lies outside `[0.0, 1.0]`.

        Example:
            >>> ScorerOutput(scorer_name="exact", score=1.0, reasoning=None, metadata={}).score
            1.0
        """

        if not 0.0 <= value <= 1.0:
            raise ValueError("ScorerOutput.score must be between 0.0 and 1.0 inclusive.")
        return value


class EvalResult(StrictModel):
    """Per-sample result produced by the eval runner."""

    sample_id: str = Field(description="Identifier of the evaluated sample.")
    model_id: str = Field(description="Model identifier used for this sample.")
    input_text: str = Field(description="Original sample input sent through the prompt template.")
    expected_output: str | None = Field(
        default=None,
        description="Reference output used for scoring when one exists.",
    )
    raw_output: str = Field(description="Raw text returned by the model provider.")
    parsed_output: StructuredValue = Field(
        default=None,
        description="Parsed answer used by downstream scorers, if applicable.",
    )
    scores: dict[str, float] = Field(
        default_factory=dict,
        description="Normalized scorer outputs keyed by scorer name.",
    )
    score_reasoning: dict[str, str] = Field(
        default_factory=dict,
        description="Human-readable scorer explanations keyed by scorer name.",
    )
    latency_ms: float = Field(description="End-to-end latency for the sample in milliseconds.")
    tokens_used: dict[str, int] = Field(
        default_factory=lambda: {"input": 0, "output": 0, "total": 0},
        description="Token usage summary for the model call.",
    )
    sample_metadata: dict[str, StructuredValue] = Field(
        default_factory=dict,
        description="Serialized sample metadata stored for breakdowns and analysis.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Sample tags stored with the result for breakdowns.",
    )
    error: str | None = Field(default=None, description="Error string when generation or scoring fails.")
    timestamp: datetime = Field(
        default_factory=utc_now,
        description="UTC timestamp at which the result was finalized.",
    )

    @field_validator("latency_ms")
    @classmethod
    def validate_latency(cls, value: float) -> float:
        """Ensure latency values are non-negative.

        Args:
            value: Reported latency in milliseconds.

        Returns:
            The validated latency.

        Raises:
            ValueError: If the latency is negative.

        Example:
            >>> EvalResult(
            ...     sample_id="1",
            ...     model_id="mock:model",
            ...     input_text="prompt",
            ...     expected_output="answer",
            ...     raw_output="answer",
            ...     parsed_output="answer",
            ...     scores={},
            ...     score_reasoning={},
            ...     latency_ms=12.5,
            ...     tokens_used={"input": 1, "output": 1, "total": 2},
            ...     sample_metadata={},
            ...     tags=[],
            ...     error=None,
            ... ).latency_ms
            12.5
        """

        if value < 0:
            raise ValueError("EvalResult.latency_ms cannot be negative.")
        return value

    @field_validator("scores")
    @classmethod
    def validate_scores(cls, value: dict[str, float]) -> dict[str, float]:
        """Verify that all stored scores are normalized.

        Args:
            value: Mapping of scorer name to score.

        Returns:
            The validated mapping.

        Raises:
            ValueError: If any score falls outside `[0.0, 1.0]`.

        Example:
            >>> EvalResult(
            ...     sample_id="1",
            ...     model_id="mock:model",
            ...     input_text="prompt",
            ...     expected_output="answer",
            ...     raw_output="answer",
            ...     parsed_output="answer",
            ...     scores={"exact_match": 1.0},
            ...     score_reasoning={"exact_match": "match"},
            ...     latency_ms=1.0,
            ...     tokens_used={"input": 1, "output": 1, "total": 2},
            ...     sample_metadata={},
            ...     tags=[],
            ...     error=None,
            ... ).scores["exact_match"]
            1.0
        """

        invalid = {name: score for name, score in value.items() if not 0.0 <= score <= 1.0}
        if invalid:
            raise ValueError(f"All EvalResult scores must be normalized, got: {invalid}")
        return value

    @field_validator("tokens_used")
    @classmethod
    def validate_tokens(cls, value: dict[str, int]) -> dict[str, int]:
        """Ensure token counters are non-negative.

        Args:
            value: Token counts keyed by token type.

        Returns:
            The validated token mapping.

        Raises:
            ValueError: If any token count is negative.

        Example:
            >>> EvalResult(
            ...     sample_id="1",
            ...     model_id="mock:model",
            ...     input_text="prompt",
            ...     expected_output="answer",
            ...     raw_output="answer",
            ...     parsed_output="answer",
            ...     scores={},
            ...     score_reasoning={},
            ...     latency_ms=1.0,
            ...     tokens_used={"input": 1, "output": 1, "total": 2},
            ...     sample_metadata={},
            ...     tags=[],
            ...     error=None,
            ... ).tokens_used["total"]
            2
        """

        invalid = {name: count for name, count in value.items() if count < 0}
        if invalid:
            raise ValueError(f"EvalResult token counts cannot be negative, got: {invalid}")
        return value


class EvalRun(StrictModel):
    """Artifact representing a full evaluation run across many samples."""

    run_id: str = Field(description="Unique identifier for the evaluation run.")
    model_id: str = Field(description="Identifier of the model under test.")
    task_name: str = Field(description="Logical task name used for this run.")
    config: dict[str, StructuredValue] = Field(
        default_factory=dict,
        description="Serializable runner configuration for reproducibility.",
    )
    results: list[EvalResult] = Field(
        default_factory=list,
        description="All per-sample results collected during the run.",
    )
    aggregate_metrics: dict[str, MetricValue] = Field(
        default_factory=dict,
        description="Summary metrics computed from the run results.",
    )
    started_at: datetime = Field(description="UTC timestamp marking the beginning of the run.")
    finished_at: datetime = Field(description="UTC timestamp marking the end of the run.")


class ModelResponse(StrictModel):
    """Normalized provider response returned by model adapters."""

    model_id: str = Field(description="Resolved model identifier that produced the output.")
    provider_name: str = Field(description="Logical provider name such as openai or anthropic.")
    output_text: str = Field(description="Raw text content produced by the model.")
    latency_ms: float = Field(description="Provider request latency in milliseconds.")
    tokens: dict[str, int] = Field(
        default_factory=lambda: {"input": 0, "output": 0, "total": 0},
        description="Token counts reported or estimated by the provider.",
    )
    cost_usd: float = Field(description="Estimated request cost in US dollars.")
    stop_reason: str | None = Field(default=None, description="Provider-specific stop reason.")
    raw_response: dict[str, StructuredValue] = Field(
        default_factory=dict,
        description="Serializable raw response payload subset for debugging.",
    )


class ValidationIssue(StrictModel):
    """Single validation finding produced while inspecting a dataset."""

    line_number: int | None = Field(default=None, description="One-based line number if applicable.")
    sample_id: str | None = Field(default=None, description="Sample identifier if it could be parsed.")
    severity: Literal["error", "warning"] = Field(description="Severity assigned to the issue.")
    message: str = Field(description="Human-readable explanation of the validation finding.")


class ValidationReport(StrictModel):
    """Summary of dataset validation results."""

    path: str = Field(description="Path to the dataset that was validated.")
    total_lines: int = Field(description="Number of JSONL lines encountered in the file.")
    valid_samples: int = Field(description="Number of samples that passed validation.")
    invalid_samples: int = Field(description="Number of samples rejected during validation.")
    issues: list[ValidationIssue] = Field(
        default_factory=list,
        description="Validation issues gathered while traversing the dataset.",
    )


class ComparisonReport(StrictModel):
    """Structured representation of a run-to-run comparison."""

    baseline_run_id: str = Field(description="Run identifier treated as the baseline.")
    candidate_run_id: str = Field(description="Run identifier treated as the candidate.")
    delta_metrics: dict[str, float] = Field(
        default_factory=dict,
        description="Metric deltas computed as candidate minus baseline.",
    )
    regressions: list[str] = Field(
        default_factory=list,
        description="Names of metrics that regressed beyond the configured threshold.",
    )
    summary: str = Field(description="Human-readable summary of the comparison.")
