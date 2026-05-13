"""Shared pytest fixtures for the eval harness test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval_harness.dataset import EvalDataset
from eval_harness.providers.mock_provider import MockProvider
from eval_harness.types import EvalSample


@pytest.fixture()
def sample_dataset() -> EvalDataset:
    """Return a small deterministic dataset used across tests.

    Returns:
        In-memory evaluation dataset.

    Example:
        Tests use this fixture for runner and dataset checks.
    """

    return EvalDataset(
        samples=[
            EvalSample(
                id="sample-1",
                input="What is 2 + 2?",
                expected_output="4",
                metadata={"difficulty": "easy"},
                tags=["math"],
            ),
            EvalSample(
                id="sample-2",
                input="What color is the sky on a clear day?",
                expected_output="blue",
                metadata={"difficulty": "easy"},
                tags=["qa"],
            ),
            EvalSample(
                id="sample-3",
                input="Write a JSON object with keys alpha and beta.",
                expected_output='{"alpha": 1, "beta": 2}',
                metadata={"must_be_json": True},
                tags=["format"],
            ),
        ],
        name="fixture-dataset",
    )


@pytest.fixture()
def mock_provider() -> MockProvider:
    """Return a deterministic mock provider.

    Returns:
        Mock provider instance.

    Example:
        The scorer and runner tests inject this fixture to avoid network calls.
    """

    return MockProvider(default_response="4")


@pytest.fixture()
def temp_output_dir(tmp_path: Path) -> Path:
    """Return a temporary output directory for run artifacts.

    Args:
        tmp_path: Built-in pytest temporary path fixture.

    Returns:
        Writable output directory.

    Example:
        Runner tests store partial and final artifacts here.
    """

    output_dir = tmp_path / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
