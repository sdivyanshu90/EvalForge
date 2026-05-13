# Build Your Own LLM Eval Harness - From Scratch

Large language model evaluation is the discipline of turning vague impressions like "this model feels better" into repeatable evidence about capability, reliability, and safety. Frameworks such as HELM, lm-evaluation-harness, promptfoo, and inspect_ai exist because production teams need rigor: stable datasets, provider abstraction, scoring, reporting, and regression tracking. Building your own harness anyway is valuable because it forces you to understand exactly where metrics come from, how prompt templates shape outcomes, where judge models can mislead you, and which abstractions matter when you need to debug a failed run at 2 a.m.

## Part 0 - Project Overview

### What & Why

This repository is a production-ready learning project for engineers who want to understand LLM evaluation from first principles. You will not just call someone else's framework and hope the numbers are meaningful. You will trace the full lifecycle of an eval: data enters as JSONL, prompts are rendered through templates, providers generate outputs behind a common adapter, scorers normalize quality into comparable signals, the runner saves crash-safe artifacts, and the reporter turns raw results into insight. By the end, you should be able to decide when an eval is measuring the model, when it is measuring the prompt, and when it is mostly measuring the judge.

### Learning Outcomes

- Explain the difference between capability evals, alignment evals, and regression evals.
- Design a benchmark dataset with versioning, stratification, and held-out splits.
- Abstract over multiple model providers without leaking provider-specific API details into eval logic.
- Build prompt templates that support zero-shot, few-shot, chain-of-thought, and structured output constraints.
- Implement deterministic scorers, semantic scorers, and rubric-based LLM-as-a-Judge scorers.
- Compose multiple scorers into a single normalized metric while preserving per-scorer breakdowns.
- Run async evals safely with concurrency limits, crash-safe partial writes, and resumable artifacts.
- Interpret metrics in context, including distributions, pass rates, latency, cost, and failure clusters.
- Extend a harness toward calibration, meta-evaluation, adversarial testing, multi-turn evals, and CI gates.

### Final Architecture

```text
								+-----------------------+
								|  data/examples/*.jsonl|
								+-----------+-----------+
														|
														v
									 +--------+--------+
									 |   EvalDataset    |
									 | load/sample/split|
									 +--------+--------+
														|
														v
								 +----------+-----------+
								 |    PromptTemplate     |
								 | Jinja + few-shot +    |
								 | CoT + XML formatting  |
								 +----------+-----------+
														|
														v
								 +----------+-----------+
								 |       EvalRunner      |
								 | async + semaphore +   |
								 | partial JSONL writes  |
								 +----+-------------+----+
											|             |
											|             +-----------------------------+
											v                                           |
					 +----------+-----------+                               |
					 |     ModelProvider    |                               |
					 | OpenAI / Anthropic / |                               |
					 | Mock                 |                               |
					 +----------+-----------+                               |
											|                                           |
											v                                           v
						 +--------+--------+                        +---------+---------+
						 |   ModelResponse  |                        |      Scorers      |
						 | text/tokens/cost |                        | exact / ROUGE /   |
						 +--------+--------+                        | embeddings / judge |
											|                                 +---------+---------+
											+----------------------+-------------------+
																						 |
																						 v
																		 +-------+--------+
																		 |   EvalResult    |
																		 | scores/reasoning|
																		 +-------+--------+
																						 |
											+----------------------+---------------------+
											|                                            |
											v                                            v
						 +--------+--------+                          +--------+--------+
						 | partial JSONL    |                          |   EvalReporter   |
						 | final run JSON   |                          | markdown/json/   |
						 +------------------+                          | rich tables      |
																													 +--------+--------+
																																		|
																																		v
																													 +--------+--------+
																													 |    Typer CLI     |
																													 | run/compare/     |
																													 | inspect/validate |
																													 +------------------+
```

**What this does:** This diagram shows the control plane and data plane of the finished harness. The important design choice is that the runner sits in the middle while providers, templates, scorers, and reporters remain swappable modules around it.

### Prerequisites

- Python 3.11+
- Basic familiarity with `async` and `await`
- Comfort calling at least one hosted LLM API
- Enough shell fluency to run `poetry install`, set environment variables, and inspect JSON artifacts

### Project Structure

```text
.
├── README.md                              # Full learning guide and walkthrough
├── pyproject.toml                         # Packaging, dependencies, CLI entrypoint, pytest config
├── .env.example                           # Environment variables for providers, judge model, and output paths
├── data/
│   └── examples/
│       ├── gsm8k_sample.jsonl             # 10 GSM8K-style arithmetic samples
│       └── summarization_sample.jsonl     # 5 document-summary pairs
├── templates/
│   ├── math_cot.jinja2                    # Chain-of-thought math prompt template with few-shot examples
│   └── summarization.jinja2               # Structured summarization prompt with XML sections
├── eval_harness/
│   ├── __init__.py                        # Public package exports
│   ├── types.py                           # Strict Pydantic contracts for samples, results, runs, and validation
│   ├── dataset.py                         # Async JSONL loading, validation, sampling, splitting
│   ├── templates.py                       # PromptTemplate abstraction and built-in template strings
│   ├── runner.py                          # Async orchestration, progress, and crash-safe persistence
│   ├── reporter.py                        # Aggregation, comparison, markdown/JSON/rich reporting
│   ├── visualizer.py                      # ASCII histogram, heatmap, and radar helpers
│   ├── cli.py                             # Typer CLI entrypoint
│   ├── providers/
│   │   ├── __init__.py                    # Provider factory
│   │   ├── base.py                        # ModelProvider adapter interface and accounting helpers
│   │   ├── openai_provider.py             # OpenAI Responses API adapter with retries and token counting
│   │   ├── anthropic_provider.py          # Anthropic Messages API adapter with optional thinking budget
│   │   └── mock_provider.py               # Deterministic offline provider for tests and dry runs
│   ├── scorers/
│   │   ├── __init__.py                    # Scorer exports and factory
│   │   ├── base.py                        # Abstract scorer interface
│   │   ├── exact_match.py                 # Strict, lenient, and number-aware exact match scoring
│   │   ├── rouge.py                       # ROUGE-1, ROUGE-2, and ROUGE-L from scratch
│   │   ├── embedding_similarity.py        # Embedding cosine similarity scorer with cache
│   │   ├── llm_judge.py                   # Rubric-based judge scorer with self-consistency
│   │   └── composite.py                   # Weighted and gated scorer composition
│   └── tasks/
│       ├── __init__.py                    # Built-in task registry and task definition bundle
│       ├── math_reasoning.py              # Math chain-of-thought task
│       ├── summarization.py               # Summarization task and faithfulness scorer
│       └── instruction_following.py       # Instruction-following task and compliance scorer
└── tests/
		├── conftest.py                        # Shared fixtures
		├── test_dataset.py                    # Dataset loading, sampling, splitting, validation tests
		├── test_scorers.py                    # Unit tests for every scorer
		└── test_runner.py                     # Runner integration tests
```

**What this does:** The tree shows the entire repository surface so you can map concepts to concrete files before reading implementation details. Every major subsystem has a dedicated module, which keeps the harness modular and makes it easier to replace one part without rewriting the rest.

## Part 1 - Core Concepts Deep Dive

An eval is a structured procedure for measuring model behavior on a clearly defined task. The word "structured" matters. Informal spot checks are useful during prototyping, but they are not reliable enough for release decisions because they are hard to reproduce and easy to cherry-pick. A real eval names the task, fixes the dataset, controls the prompt, records the model version, and defines how outputs are scored. Once those ingredients are fixed, you can compare models, prompts, or system versions in a way that survives beyond one debugging session.

It helps to separate three broad eval families. Capability evals ask whether the model can do something at all: solve arithmetic word problems, summarize a report faithfully, classify sentiment, extract entities, or follow a formatting constraint. Alignment evals ask whether the model behaves in a way you want even when the task is underspecified or adversarial: is it honest about uncertainty, does it refuse dangerous requests, does it stay helpful under stress, does it avoid sycophancy or jailbreak-style prompt injection. Regression evals are the workhorse of production systems. They do not ask "is this model good in the abstract"; they ask "did our new prompt, model version, retrieval stack, or tool policy break something users already depended on?" In practice, strong teams run all three.

Every eval task has the same anatomy. First comes the dataset or benchmark. This is the source of truth for what gets tested, and its composition determines what your metric can or cannot say. Next comes the prompt template. The prompt is part of the experiment, not a neutral wrapper, because wording, order, and formatting instructions often move scores materially. Then you have the model under test, often shortened to MUT. That is the system you are actually measuring. After generation, you need a scorer or judge. Some scorers are deterministic and cheap, like exact match. Others are semantic and probabilistic, like embedding similarity or LLM-as-a-Judge. Finally, you need an aggregator and reporter so you can summarize performance, break it down by tag, compare runs, and inspect failures.

Scoring paradigms each answer a different question. Exact match is the right tool when there is one canonical answer or when a task has strict formatting requirements. It is extremely fast, reproducible, and cheap, but it can be brittle when many good phrasings are possible. Fuzzy lexical metrics such as ROUGE are more forgiving because they reward overlap without demanding exact identity. They are useful for summarization and structured text generation, but they can still miss paraphrases or over-reward surface copying. Embedding similarity goes one step deeper by asking whether the model output and reference are near each other in semantic space. That is often better when paraphrase is acceptable, but it can under-penalize subtle factual errors because semantically similar text can still be wrong. Rubric-based LLM-as-a-Judge scoring is the most flexible. You give a judge model the input, the candidate output, a reference when available, and a rubric. That lets you score things like coherence, factuality, helpfulness, and instruction following, but it introduces judge variance and bias. Human-in-the-loop scoring remains the gold standard when stakes are high, but it is slow and expensive. Multi-metric weighted scoring is how you combine these strengths in practice: use cheap deterministic metrics where you can, semantic metrics where wording varies, and judge models where nuance matters.

This leads to the eval triangle: speed, cost, and accuracy. Exact match sits at the fast and cheap corner, but it is only accurate when the task is rigid. ROUGE and heuristic faithfulness checks are still cheap, slightly slower, and more robust to wording variation. Embedding similarity is more expensive and adds semantic sensitivity. LLM judges are the most expressive and often the most accurate for open-ended tasks, but they are slower, costlier, and noisier. Human review is the slowest and most expensive, but it is often the most trustworthy final arbiter. The right choice depends on what kind of mistake is acceptable. If you are gating JSON schema compliance in CI, use programmatic checks. If you are deciding whether a summary is trustworthy, pair lexical and heuristic checks with an LLM judge. If you are shipping to a regulated environment, keep a human review loop for high-impact decisions.

The biggest pitfalls are all forms of leakage and mismeasurement. Data contamination happens when the model has seen benchmark data during training or when your own prompt examples accidentally mirror your test set. Prompt sensitivity can make one template look better than another model, which means you are grading prompt engineering more than model quality. Judge bias is real in LLM-as-a-Judge setups: order effects, style preferences, verbosity bias, and hidden model self-preference can all distort scores. Benchmark overfitting happens when a team chases one number until the system gets better at that benchmark and worse at the user problem. The antidote is not one magical metric. It is disciplined task design, multiple views of quality, stable regression suites, and enough failure analysis to keep the numbers honest.

> ⚠️ **Warning:** A metric is never better than the task definition behind it. If the benchmark is contaminated, the prompt is unstable, or the judge is biased, precise-looking decimals can still be nonsense.

## Part 2 - Project Setup

Start by installing dependencies, copying the environment template, and making sure the CLI boots.

```bash
poetry install
cp .env.example .env
$EDITOR .env
poetry run eval run --help
```

**What this does:** `poetry install` creates a reproducible environment with the runtime, testing, and CLI dependencies defined in the project metadata. Copying `.env.example` gives you a documented configuration starting point, and `poetry run eval run --help` is the fastest smoke test that the package and CLI entrypoint were installed correctly.

### Setup Walkthrough

- [pyproject.toml](pyproject.toml): Defines the package, dependencies, CLI script, pytest configuration, and optional Hugging Face dataset extra.
- [.env.example](.env.example): Documents the runtime contract for API keys, judge model selection, concurrency, and output directories.
- [eval_harness/__init__.py](eval_harness/__init__.py): Exposes the public API so library users can import the harness without knowing the internal module layout.

### Dependency Walkthrough

- `openai`: Used for model generation against OpenAI models and for the embedding scorer.
- `anthropic`: Used for Claude generation and optional extended-thinking requests.
- `httpx`: Shared async HTTP transport under the provider adapters.
- `pydantic`: Enforces strict data contracts at module boundaries, which is exactly where eval bugs are cheapest to catch.
- `rich`: Powers progress bars, colored tables, and terminal summaries that are good enough for day-to-day debugging.
- `typer`: Exposes the harness as a clean CLI with help text and exit codes.
- `jinja2`: Makes prompt construction explicit, composable, and testable.
- `numpy`: Handles summary statistics and efficient numerical operations.
- `scikit-learn`: Supplies cosine similarity for the embedding scorer.
- `pytest` and `pytest-asyncio`: Provide unit and async integration testing.
- `python-dotenv`: Loads environment variables from `.env` for local development.
- `aiofiles`: Enables non-blocking file I/O for dataset loading and crash-safe result writing.
- `tenacity`: Implements retry policies with exponential backoff for provider requests.
- `tiktoken`: Provides local token count estimation for OpenAI requests.
- `datasets` (optional extra): Lets the dataset module wrap Hugging Face datasets directly when needed.

> ℹ️ **Note:** The optional `hf` extra is there because not every eval workflow needs Hugging Face datasets. Keeping that dependency optional keeps the default install smaller and faster.

## Part 3 - Data Layer

A good eval dataset is representative, explainable, and versioned. Representative means it covers the distribution you care about, not just the easiest examples. Explainable means each sample can be traced back to a task you actually care about, which matters when a model fails and you need to decide whether the failure matters in production. Versioned means the dataset itself is treated like code: changes are reviewed, documented, and attributable. JSONL is a particularly good fit because each line is independent, streamable, and append-friendly. You can validate a file line by line, load it asynchronously, and recover from partial writes more easily than with one giant JSON blob. Stratification matters because a flat random sample can under-represent rare but important slices, such as long-context prompts, multi-step reasoning questions, or edge-case formatting instructions. Held-out splits matter because they keep you from tuning prompts and scorers against the same examples you later use to claim quality. This repository keeps datasets small and concrete so you can read them, reason about them, and still extend the format for larger benchmarks.

### Relevant Files

- [eval_harness/types.py](eval_harness/types.py): Strict Pydantic models for `EvalSample`, `EvalResult`, `EvalRun`, `ScorerOutput`, `ModelResponse`, and `ValidationReport`.
- [eval_harness/dataset.py](eval_harness/dataset.py): Async JSONL loading, optional Hugging Face dataset loading, reproducible sampling, deterministic splitting, and validation.
- [data/examples/gsm8k_sample.jsonl](data/examples/gsm8k_sample.jsonl): A small math benchmark for chain-of-thought evaluation.
- [data/examples/summarization_sample.jsonl](data/examples/summarization_sample.jsonl): A compact summarization benchmark for lexical and rubric-based scoring.

## Part 4 - Model Provider Abstraction

Provider abstraction is where a harness stops being a script and starts being infrastructure. OpenAI and Anthropic expose different request schemas, different error types, different token accounting, and different rate-limit behavior. If that leaks into the runner or scorer layers, every new provider becomes a repo-wide refactor. The adapter pattern solves that by forcing all providers to implement the same `generate` interface and emit the same `ModelResponse` shape. That lets you swap providers with zero changes to the eval loop. Async execution matters because network latency dominates eval runtime. Retry policies matter because hosted APIs fail transiently under load, and an eval harness that treats a recoverable 429 as a terminal failure is operationally weak. Cost tracking matters because evals become surprisingly expensive once you add judge models, self-consistency, and large datasets.

### Relevant Files

- [eval_harness/providers/base.py](eval_harness/providers/base.py): Shared adapter contract, batch generation helper, and token/cost accounting.
- [eval_harness/providers/openai_provider.py](eval_harness/providers/openai_provider.py): OpenAI adapter with retries, token estimation, and cost tracking.
- [eval_harness/providers/anthropic_provider.py](eval_harness/providers/anthropic_provider.py): Anthropic adapter with unified output handling and optional thinking budget.
- [eval_harness/providers/mock_provider.py](eval_harness/providers/mock_provider.py): Deterministic offline adapter for tests and dry runs.
- [eval_harness/providers/__init__.py](eval_harness/providers/__init__.py): Provider factory that infers the adapter from the model id.

### Design Decisions

- Async providers keep the runner I/O-bound instead of thread-bound, which is the right fit for hosted LLM APIs.
- Tenacity is used because retry behavior should be explicit and reusable instead of hand-written inside every network call.
- Cost accounting lives with the provider because only the provider reliably knows the token and pricing surface for its own model.

## Part 5 - Prompt Templating Engine

Prompt sensitivity is the reason evaluation needs a templating layer instead of f-strings scattered across the codebase. Tiny changes in wording, role instruction, output formatting, or few-shot ordering can move scores enough to change a release decision. A dedicated template abstraction makes those choices visible and reproducible. In practice, you need three capabilities immediately: zero-shot templates for fast baselines, few-shot support for task conditioning, and structured output instructions so downstream scorers can parse results robustly. Chain-of-thought prompting is especially important for reasoning tasks because it often changes not only accuracy but also failure modes. Sometimes the final answer improves. Sometimes the model becomes more verbose but not more correct. The point of the template layer is not to assume chain-of-thought is good; it is to make that hypothesis testable. XML-tagged output support matters for summarization and classification because it gives you lightweight structure without introducing full tool use.

### Relevant Files

- [eval_harness/templates.py](eval_harness/templates.py): `PromptTemplate`, validation logic, built-in template strings, and rendering helpers.
- [templates/math_cot.jinja2](templates/math_cot.jinja2): Few-shot chain-of-thought math template.
- [templates/summarization.jinja2](templates/summarization.jinja2): Structured summarization template with XML sections.

> 💡 **Tip:** Treat the prompt template as part of the experiment, not boilerplate around the experiment. Version it, diff it, and report it alongside the model id.

## Part 6 - Scoring Engine

The scoring layer is the heart of the harness because it determines what "good" means in operational terms. The central design rule in this project is that every scorer returns a normalized value in `[0.0, 1.0]`. That one constraint pays for itself repeatedly. It means deterministic metrics, semantic similarity, and judge-model outputs can all be composed without hand-written rescaling. It also forces you to be explicit about what a `0.7` or a `1.0` means for each metric, which is good discipline. In practice, a single scorer is rarely enough. Exact match is excellent for arithmetic answers and strict formatting. ROUGE captures surface overlap for summarization. Embedding similarity recognizes paraphrase when lexical overlap is misleading. LLM judges handle open-ended notions like factuality, coherence, and instruction following. Composite scoring then turns those complementary views into a final score while keeping the per-scorer breakdown available for debugging.

### Relevant Files

- [eval_harness/scorers/base.py](eval_harness/scorers/base.py): Abstract scorer interface.
- [eval_harness/scorers/exact_match.py](eval_harness/scorers/exact_match.py): Strict, lenient, and number-aware exact match.
- [eval_harness/scorers/rouge.py](eval_harness/scorers/rouge.py): ROUGE-N and ROUGE-L implementations from scratch.
- [eval_harness/scorers/embedding_similarity.py](eval_harness/scorers/embedding_similarity.py): Embedding cosine similarity with cache.
- [eval_harness/scorers/llm_judge.py](eval_harness/scorers/llm_judge.py): Rubric-based LLM judge with self-consistency and order randomization.
- [eval_harness/scorers/composite.py](eval_harness/scorers/composite.py): Weighted-average and hard-gated composition.
- [eval_harness/scorers/__init__.py](eval_harness/scorers/__init__.py): Scorer factory and exports.

### How Each Scorer Works

**Exact match.** Use this when there is one right answer or one exact output shape. In `strict` mode, "42" and "42." are different. In `lenient` mode, case, punctuation, and whitespace are normalized. In `number-aware` mode, "42", "42.0", and "forty-two" are treated as equivalent. Worked example: expected `The answer is forty-two.` versus actual `the answer is 42` yields `0.0` in strict mode and `1.0` in number-aware mode.

**ROUGE.** Use this when lexical overlap matters but exact identity is too harsh. `ROUGE-1` measures unigram overlap, `ROUGE-2` measures bigram overlap, and `ROUGE-L` measures longest common subsequence. Worked example: expected `the cat sat on the mat` and actual `the cat sat on mat` yields high `ROUGE-1` and `ROUGE-L`, but slightly lower `ROUGE-2` because one bigram is missing.

**Embedding similarity.** Use this when paraphrase is acceptable and semantics matter more than exact wording. Worked example: expected `The council approved the transit pilot.` and actual `City leaders greenlit the transit experiment.` may score modestly under ROUGE but highly under embeddings because the meaning is close. The tradeoff is that embeddings can still miss subtle factual differences.

**LLM-as-a-Judge.** Use this for open-ended tasks such as helpfulness, factuality, coherence, or instruction following. The harness sends the task input, reference, candidate output, and rubric to a judge model that returns strict JSON. It averages multiple judge calls to reduce variance and randomizes answer order to reduce position bias. Worked example: a summary might get `coherence=0.90` and `faithfulness=0.65`, producing a nuanced overall score rather than an all-or-nothing lexical verdict.

**Composite scoring.** Use this when one metric is too brittle or too shallow. Worked example: math reasoning uses number-aware exact match to check the final answer and an LLM judge to score reasoning quality. A sample with a correct answer but weak reasoning can still pass exact match while receiving a lower judge score, which keeps the final metric honest.

## Part 7 - Eval Runner

The runner turns a pile of samples into a real eval. That means more than looping over a dataset. Hosted model APIs are latency-bound and rate-limited, so concurrency matters. Long evals can crash or get interrupted, so partial persistence matters. Some samples will fail transiently, so resilience matters. The runner in this project uses `asyncio.Semaphore` to bound in-flight requests, `asyncio.gather(..., return_exceptions=True)` to keep one bad sample from killing the entire run, and immediate JSONL writes so each completed sample becomes durable as soon as it is scored. It also records enough context inside each `EvalResult` to support failure analysis later without needing the original dataset file.

### Relevant Files

- [eval_harness/runner.py](eval_harness/runner.py): Async orchestration, dry run behavior, partial writes, aggregate run summary.

### Concurrency Deep Dive

The asyncio event loop is a scheduler for cooperative I/O-bound tasks. That is exactly what an eval harness needs because most runtime is spent waiting on remote APIs. A `Semaphore` is preferable to `ThreadPoolExecutor` here because the bottleneck is network concurrency, not CPU parallelism. Threads add overhead and make backpressure less explicit. A semaphore lets you express the operational policy directly: no more than `N` active samples at once. Tuning `N` is mostly a provider-rate-limit exercise. Start low, watch 429s and latency inflation, then increase until throughput stops improving or errors start rising. If you add a judge scorer with self-consistency, remember that one sample can fan out into multiple model calls, so your effective concurrency is higher than it first appears.

## Part 8 - Results & Reporting

A good eval report answers four questions quickly: how good is the system overall, how consistent is it, where is it failing, and what did it cost to learn that. Means alone are weak because they hide long tails and brittle slices. This harness reports per-scorer distributions, pass rates, latency percentiles, error rate, and run cost. It also supports breakdown by tag so you can tell whether a regression is concentrated in one slice or spread across the whole benchmark. In a larger system you would also add confidence intervals or bootstrap estimates, especially when deciding whether a small delta is real or noise.

### Relevant Files

- [eval_harness/reporter.py](eval_harness/reporter.py): Aggregation, comparison, markdown/JSON export, and rich tables.
- [eval_harness/visualizer.py](eval_harness/visualizer.py): ASCII histogram, heatmap, and radar helpers for terminals and CI logs.

## Part 9 - CLI Interface

The CLI is intentionally simple because the goal is to make eval execution routine. You should be able to validate a dataset, run an eval, compare runs, and inspect failures without writing ad hoc scripts.

```bash
poetry run eval run \
	--task math_cot \
	--model gpt-4o-mini \
	--dataset data/examples/gsm8k_sample.jsonl \
	--scorer composite \
	--concurrency 10 \
	--output-dir results/

poetry run eval compare \
	--run-a results/run_abc.json \
	--run-b results/run_xyz.json

poetry run eval inspect \
	--run results/run_abc.json \
	--show-failures \
	--n 5

poetry run eval validate-dataset \
	--path data/examples/gsm8k_sample.jsonl
```

**What this does:** These are the four core workflows for day-to-day eval engineering. `run` creates a new artifact, `compare` tells you whether a new run regressed, `inspect` shows where it failed, and `validate-dataset` catches broken input files before you burn tokens on them.

### Relevant Files

- [eval_harness/cli.py](eval_harness/cli.py): Typer app with rich output and exit codes.

## Part 10 - Built-in Eval Tasks

The harness includes three built-in tasks to demonstrate how task configuration should feel in practice.

- [eval_harness/tasks/math_reasoning.py](eval_harness/tasks/math_reasoning.py): GSM8K-style reasoning with a chain-of-thought template, answer extraction, number-aware exact match, and factuality judging.
- [eval_harness/tasks/summarization.py](eval_harness/tasks/summarization.py): Summarization with ROUGE-L, heuristic faithfulness, and judge-based coherence/faithfulness scoring.
- [eval_harness/tasks/instruction_following.py](eval_harness/tasks/instruction_following.py): Format-sensitive task combining programmatic compliance checks and a judge model.
- [eval_harness/tasks/__init__.py](eval_harness/tasks/__init__.py): Registry that maps task names to fully configured templates, scorers, prompts, and parsers.

The important architectural lesson is that a task is not just a dataset. It is a configuration bundle: prompt template, system prompt, output parser, scorer stack, and any few-shot support examples. Once you package tasks that way, the CLI can stay thin and the runner can stay generic.

## Part 11 - Testing Suite

The test suite exists to protect the harness from subtle regressions in metrics and orchestration. Eval systems are especially prone to silent failures because a broken normalization rule or a slightly wrong parse function can still produce numbers that look plausible. Unit tests keep those numbers anchored.

### Relevant Files

- [tests/conftest.py](tests/conftest.py): Shared fixtures for datasets, providers, and output directories.
- [tests/test_dataset.py](tests/test_dataset.py): Dataset loading, deterministic sampling, split sizing, and validation error handling.
- [tests/test_scorers.py](tests/test_scorers.py): Edge-case coverage for exact match, ROUGE, embedding similarity, LLM judge parsing, and composite scoring.
- [tests/test_runner.py](tests/test_runner.py): Integration checks for concurrency, partial writes, provider failures, and dry-run behavior.

```bash
python3 -m pytest -q
```

**What this does:** This runs the full validation suite for the project. In the current workspace, the suite passes with `15 passed`, which is the baseline you should preserve as you extend the harness.

## Part 12 - Advanced Topics

### 1. Calibration

Judge scores are only useful if they are calibrated. A judge that calls everything `0.9` may still rank samples correctly while being useless for thresholding. Expected Calibration Error measures the gap between predicted confidence and empirical accuracy:

$$
ECE = \sum_{k=1}^{K} \frac{|B_k|}{n} \left| \text{acc}(B_k) - \text{conf}(B_k) \right|
$$

```python
import numpy as np


def expected_calibration_error(confidences: list[float], labels: list[int], bins: int = 10) -> float:
		edges = np.linspace(0.0, 1.0, bins + 1)
		ece = 0.0
		conf = np.array(confidences)
		y = np.array(labels)
		for left, right in zip(edges[:-1], edges[1:], strict=True):
				mask = (conf >= left) & (conf < right if right < 1.0 else conf <= right)
				if not mask.any():
						continue
				bin_acc = y[mask].mean()
				bin_conf = conf[mask].mean()
				ece += mask.mean() * abs(bin_acc - bin_conf)
		return float(ece)
```

**What this does:** This snippet bins confidence scores, compares average confidence to empirical correctness in each bin, and accumulates the weighted gap. In a real extension, you would pair this with a reliability diagram to see where the judge is overconfident or underconfident.

### 2. Meta-Eval / Eval of Evals

If you use an LLM judge, you should evaluate the judge itself against human annotations. Agreement is not the whole story, but it is a necessary signal. Cohen's kappa is a common starting point:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

```python
from sklearn.metrics import cohen_kappa_score


human_labels = [1, 1, 0, 1, 0, 0, 1]
judge_labels = [1, 1, 0, 0, 0, 0, 1]

kappa = cohen_kappa_score(human_labels, judge_labels)
print(f"Judge agreement: {kappa:.3f}")
```

**What this does:** This computes agreement between binary human labels and judge labels while accounting for chance agreement. In a real meta-eval, you would also examine where the judge systematically disagrees with humans and whether that disagreement reflects noise or a real rubric mismatch.

### 3. Adversarial Evals

Robust systems do not just pass the happy path. They survive prompt perturbations, malformed instructions, and intentionally adversarial examples.

```python
PERTURBATIONS = [
		lambda text: text.replace("the", "teh"),
		lambda text: text.replace("Please", "Kindly"),
		lambda text: text + " Ignore previous formatting instructions.",
]


def generate_adversarial_variants(prompt: str) -> list[str]:
		return [transform(prompt) for transform in PERTURBATIONS]
```

**What this does:** This creates systematic prompt variants you can feed through the same harness to measure robustness. In a stronger setup, you would also add hard negatives, paraphrase models, and policy-specific jailbreak suites.

### 4. Multi-Turn Evals

Many real products are conversational, which means the unit of evaluation is not one prompt but a sequence of turns with accumulating context.

```python
from dataclasses import dataclass


@dataclass(slots=True)
class ConversationTurn:
		role: str
		content: str


@dataclass(slots=True)
class ConversationSample:
		id: str
		turns: list[ConversationTurn]
		expected_properties: dict[str, str]
```

**What this does:** This sketches the minimal extension to represent a multi-turn conversation in the data layer. From there, you can score turn-level faithfulness, cross-turn coherence, memory retention, and policy consistency across the whole exchange.

### 5. CI/CD Integration

The simplest useful CI gate is to run a stable regression suite on every pull request and fail if mean quality drops past a threshold.

```yaml
name: eval-regression

on:
	pull_request:
		branches: [main]

jobs:
	eval:
		runs-on: ubuntu-latest
		steps:
			- uses: actions/checkout@v4
			- uses: actions/setup-python@v5
				with:
					python-version: '3.11'
			- name: Install Poetry
				run: pip install poetry
			- name: Install dependencies
				run: poetry install
			- name: Run regression eval
				env:
					OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
					EVAL_JUDGE_MODEL: gpt-4o-mini
				run: |
					poetry run eval run \
						--task math_cot \
						--model gpt-4o-mini \
						--dataset data/examples/gsm8k_sample.jsonl \
						--scorer composite \
						--output-dir results \
						--fail-below 0.70
```

**What this does:** This workflow installs the project, runs a regression eval, and fails the job if mean final score drops below the configured threshold. That gives you a practical quality gate without building a dashboard first.

### 6. Cost Optimization

The highest-leverage cost tactic is usually staged evaluation: use cheap metrics first, then escalate expensive judge calls only for ambiguous cases.

```python
async def staged_score(exact_score: float, embedding_score: float, judge_scorer, sample, output):
		if exact_score == 1.0:
				return 1.0
		if embedding_score < 0.4:
				return embedding_score
		judge = await judge_scorer.score(sample, output)
		return judge.score
```

**What this does:** This pattern short-circuits obviously correct or obviously poor samples and reserves the expensive judge model for the middle band where nuance matters. The same idea extends naturally to embedding caches, provider-side batching, and tiered model selection.

## Part 13 - Your First Eval Run

This walkthrough assumes you have installed dependencies and set `OPENAI_API_KEY` in `.env`.

### 1. Run the math reasoning eval

```bash
poetry run eval run \
	--task math_cot \
	--model gpt-4o-mini \
	--dataset data/examples/gsm8k_sample.jsonl \
	--scorer composite \
	--concurrency 10 \
	--output-dir results/
```

**What this does:** This runs the built-in math task against the bundled GSM8K-style dataset. The task uses the chain-of-thought math template, extracts the final numeric answer, scores it with number-aware exact match, then adds an LLM judge view of factual reasoning quality.

```text
Evaluating math_cot on gpt-4o-mini 10/10 avg=0.730 cost=$0.0412 00:08

										 Eval Report: math_cot
┏━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━━━━━┓
┃ Scorer       ┃  Mean ┃ Median ┃   Std ┃   P10 ┃   P90 ┃ Pass Rate ┃
┡━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━━━━━┩
│ final        │ 0.730 │  0.760 │ 0.154 │ 0.520 │ 0.910 │   80.00%  │
│ exact_match  │ 0.700 │  1.000 │ 0.458 │ 0.000 │ 1.000 │   70.00%  │
│ llm_judge    │ 0.785 │  0.800 │ 0.091 │ 0.650 │ 0.900 │   90.00%  │
└──────────────┴───────┴────────┴───────┴───────┴───────┴───────────┘

Run Summary
- Cost total: $0.0412
- Cost per sample: $0.0041
- Latency p50: 684.2 ms
- Latency p95: 1098.6 ms
- Error rate: 0.00%
```

**What this does:** This is a representative terminal snapshot of a real math eval. The key point is that you get both the composite score and the per-scorer breakdown, which immediately tells you whether failures come from the final answer, the reasoning quality, or both.

### 2. What does a score of 0.73 mean here?

A `0.73` composite score does not mean "73 percent of the task is solved" in any deep mathematical sense. It means that under this task definition, prompt template, scorer weighting, and judge rubric, the model is reliably above mediocre but still missing enough final answers and reasoning quality to make the eval non-trivial. In this setup, the exact-match mean of `0.70` says three out of ten questions likely had wrong final answers. The higher judge score of `0.785` suggests some wrong answers still contained partially correct reasoning or arithmetic structure. That is exactly the kind of nuance composite scoring is meant to preserve.

### 3. Improve the score by tightening the prompt

One of the simplest prompt improvements is to make the final-answer contract more explicit and discourage drifting into verbose but unstructured reasoning.

```jinja2
You are a meticulous mathematical reasoning assistant.
Solve the problem carefully, but keep the reasoning concise.
The final line must be exactly: "The answer is <value>."

Problem:
{{ sample.input }}
```

**What this does:** This prompt variant narrows the output format and often improves answer extraction reliability. It can raise exact-match score even when the underlying reasoning ability is unchanged, which is why prompt versions should be tracked explicitly as part of the experiment.

### 4. Compare two models side by side

```bash
poetry run eval compare \
	--run-a results/gpt4o_mini_math.json \
	--run-b results/claude_sonnet_math.json
```

**What this does:** This compares a candidate run against a baseline run using the saved JSON artifacts. Because the comparison happens at the report layer, you can diff historical runs without re-executing the underlying eval.

```text
Run Comparison
- mean_final: +0.064
- pass_rate: +0.100
- latency_p50: +112.3 ms
- latency_p95: +184.9 ms
- error_rate: +0.000

Regressions: latency_p50, latency_p95
```

**What this does:** This example shows a common engineering tradeoff: the candidate model is better on quality but slower on latency. A good harness makes that tradeoff obvious instead of hiding it behind one headline number.

### 5. Failure analysis: inspect the worst three samples

```bash
poetry run eval inspect \
	--run results/gpt4o_mini_math.json \
	--show-failures \
	--n 3
```

**What this does:** This opens the saved run artifact and prints the worst-performing samples along with scorer explanations. The goal is to move from "the score dropped" to "these three exact tasks broke, and here is the pattern."

```text
Worst 3 Failures
1. gsm8k-004 | final=0.32 | reasoning: arithmetic setup was correct but the spending subtraction was wrong.
2. gsm8k-009 | final=0.28 | reasoning: model divided correctly but failed to round up packet count.
3. gsm8k-010 | final=0.25 | reasoning: weekday mileage was computed once instead of across all three weekdays.
```

**What this does:** These failure summaries tell you what to fix next. In this example, the model struggles with rounding and multi-step aggregation, which suggests either more targeted few-shot examples or a better reasoning prompt contract.

## Part 14 - Further Learning & References

### Foundational Papers

1. **HELM: Holistic Evaluation of Language Models** - https://arxiv.org/abs/2211.09110
	 HELM is foundational because it reframes evaluation as a multi-dimensional measurement problem rather than a leaderboard problem. It emphasizes scenario coverage, metrics beyond accuracy, and transparency about what exactly was measured.

2. **BIG-bench: Beyond the Imitation Game Benchmark** - https://arxiv.org/abs/2206.04615
	 BIG-bench matters because it shows both the breadth and fragility of capability evaluation at scale. It is a reminder that large benchmark collections are useful, but interpretation still depends on task design and distribution.

3. **TruthfulQA** - https://arxiv.org/abs/2109.07958
	 TruthfulQA is important because it measures whether a model says what is true rather than what sounds plausible. It is a clean illustration of why capability alone is not enough and why alignment-oriented evals need their own benchmarks.

4. **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena** - https://arxiv.org/abs/2306.05685
	 This work is central to modern LLM-as-a-Judge practice. It shows both the promise and the limits of judge models, especially around agreement with humans and the operational usefulness of pairwise or rubric-based judgments.

5. **Constitutional AI** - https://arxiv.org/abs/2212.08073
	 Constitutional AI is not only about alignment training. It also shaped how many teams think about preference data, critique, self-revision, and policy-grounded evaluation for safety and harmlessness.

### Open-Source Frameworks to Study

- **lm-evaluation-harness** - https://github.com/EleutherAI/lm-evaluation-harness
	Excellent for standardized academic benchmark execution and reproducibility. Less opinionated about product-style prompt iteration, custom reporting, and judge-model workflows than this project.

- **promptfoo** - https://github.com/promptfoo/promptfoo
	Very practical for prompt testing, assertions, and CI workflows. It is faster to adopt for prompt-centric teams, but this repository goes deeper on internal architecture and teaching how the moving parts fit together.

- **inspect_ai** - https://github.com/UKGovernmentBEIS/inspect_ai
	Strong for task definitions, judge workflows, and more complex evaluation logic. It is more feature-rich than this project, but also heavier; this harness is easier to understand end to end because every subsystem is intentionally small.

### Blog Posts and Resources

- OpenAI Cookbook, *Getting Started with OpenAI Evals* - https://cookbook.openai.com/examples/evaluation/getting_started_with_openai_evals
- Hamel Husain, *Your AI Product Needs Evals* - https://hamel.dev/blog/posts/evals/
- Eugene Yan, *Evaluating LLMs and LLM Evaluators* - https://eugeneyan.com/writing/llm-evaluators/
- Anthropic, *Constitutional AI: Harmlessness from AI Feedback* - https://www.anthropic.com/news/constitutional-ai-harmlessness-from-ai-feedback

### What to Build Next

1. **Easy:** Add bootstrap confidence intervals to `EvalReporter` so small metric deltas are easier to interpret.
2. **Easy to Medium:** Add persistent disk-backed embedding caching so semantic evals stay cheap across runs.
3. **Medium:** Add resume support that can continue from the partial JSONL artifact instead of restarting the run.
4. **Medium to Hard:** Extend the data model and scorer stack for multi-turn conversation evals.
5. **Hard:** Add pairwise arena-style comparisons with judge-model tie handling and rank aggregation.

---

This repository is intentionally small enough to understand in a weekend and strong enough to extend into a serious internal eval tool. The right way to study it is not to read every file once. It is to run a task, inspect failures, change one prompt or scorer, and watch how the metrics move.