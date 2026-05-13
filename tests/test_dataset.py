"""Tests for dataset loading, sampling, splitting, and validation."""

from __future__ import annotations

import json

import pytest

from eval_harness.dataset import EvalDataset, validate_dataset


@pytest.mark.asyncio
async def test_load_jsonl_reads_example_dataset() -> None:
    """Load the bundled GSM8K-style sample file.

    Returns:
        None.

    Example:
        The loader should materialize 10 samples from the example dataset.
    """

    dataset = await EvalDataset.load_jsonl("data/examples/gsm8k_sample.jsonl")
    assert len(dataset) == 10
    assert dataset[0].id == "gsm8k-001"


def test_sample_is_reproducible(sample_dataset: EvalDataset) -> None:
    """Ensure deterministic sampling with a fixed seed.

    Args:
        sample_dataset: Fixture dataset.

    Returns:
        None.

    Example:
        Two calls with the same seed should return the same sample ids.
    """

    left = sample_dataset.sample(2, seed=7)
    right = sample_dataset.sample(2, seed=7)
    assert [sample.id for sample in left] == [sample.id for sample in right]


@pytest.mark.asyncio
async def test_split_sizes_on_example_dataset() -> None:
    """Split the example dataset into train, validation, and test subsets.

    Returns:
        None.

    Example:
        10 samples split by 0.6/0.2/0.2 should yield 6, 2, and 2 samples.
    """

    dataset = await EvalDataset.load_jsonl("data/examples/gsm8k_sample.jsonl")
    train, val, test = dataset.split(0.6, 0.2, 0.2, seed=11)
    assert (len(train), len(val), len(test)) == (6, 2, 2)


def test_validate_dataset_reports_invalid_rows(tmp_path) -> None:
    """Ensure validation captures malformed JSONL rows.

    Args:
        tmp_path: Temporary directory fixture.

    Returns:
        None.

    Example:
        The validation report should count invalid rows and include issue messages.
    """

    dataset_path = tmp_path / "bad.jsonl"
    dataset_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "ok", "input": "hello", "expected_output": "world", "metadata": {}, "tags": []}),
                '{"id": "bad", "input": ',
                json.dumps({"id": "missing-input", "expected_output": "world", "metadata": {}, "tags": []}),
            ]
        ),
        encoding="utf-8",
    )
    report = validate_dataset(dataset_path)
    assert report.valid_samples == 1
    assert report.invalid_samples == 2
    assert len(report.issues) >= 2
