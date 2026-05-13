"""Public package interface for the eval harness."""

from eval_harness.dataset import EvalDataset, validate_dataset
from eval_harness.providers import get_provider
from eval_harness.reporter import EvalReporter
from eval_harness.runner import EvalRunner, RunnerConfig
from eval_harness.scorers import get_scorer
from eval_harness.tasks import get_task
from eval_harness.templates import PromptTemplate
from eval_harness.types import EvalResult, EvalRun, EvalSample, ModelResponse, ScorerOutput, ValidationReport

__all__ = [
	"EvalDataset",
	"EvalReporter",
	"EvalResult",
	"EvalRun",
	"EvalRunner",
	"EvalSample",
	"ModelResponse",
	"PromptTemplate",
	"RunnerConfig",
	"ScorerOutput",
	"ValidationReport",
	"__version__",
	"get_provider",
	"get_scorer",
	"get_task",
	"validate_dataset",
]

__version__ = "0.1.0"