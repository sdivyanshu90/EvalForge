"""Dataset loading, validation, and deterministic sampling utilities.

A good evaluation dataset is small enough to iterate on quickly, diverse enough
to surface behavioral blind spots, and versioned tightly enough that metric drift
can be traced back to concrete data changes. JSONL works well here because each
sample is independently parseable, append-friendly, and easy to stream.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterator, Sequence

import aiofiles
from pydantic import ValidationError

from eval_harness.types import EvalSample, ValidationIssue, ValidationReport

KNOWN_INPUT_FIELDS = ("input", "question", "prompt", "document", "context", "instruction")
KNOWN_EXPECTED_FIELDS = ("expected_output", "answer", "output", "summary", "label")
KNOWN_TAG_FIELDS = ("tags", "label", "category")


def _coerce_sample(record: dict[str, object], index: int) -> EvalSample:
    """Convert a generic mapping into an :class:`EvalSample`.

    Args:
        record: Parsed JSON object from disk or a dataset library.
        index: Zero-based fallback index used to synthesize an identifier.

    Returns:
        A validated :class:`EvalSample` instance.

    Raises:
        ValidationError: If the record cannot be mapped into a valid sample.

    Example:
        >>> sample = _coerce_sample({"input": "Hi", "expected_output": "Hello"}, 0)
        >>> sample.id
        'sample-00000'
    """

    sample_id = str(record.get("id") or f"sample-{index:05d}")
    input_value = None
    expected_value = record.get("expected_output")
    tags: list[str] = []

    for key in KNOWN_INPUT_FIELDS:
        value = record.get(key)
        if isinstance(value, str):
            input_value = value
            break

    if expected_value is None:
        for key in KNOWN_EXPECTED_FIELDS:
            value = record.get(key)
            if isinstance(value, str):
                expected_value = value
                break

    raw_tags = record.get("tags")
    if isinstance(raw_tags, list) and all(isinstance(item, str) for item in raw_tags):
        tags = list(raw_tags)
    else:
        for key in KNOWN_TAG_FIELDS:
            value = record.get(key)
            if isinstance(value, str):
                tags = [value]
                break

    metadata = record.get("metadata")
    parsed_metadata = metadata if isinstance(metadata, dict) else {}

    return EvalSample(
        id=sample_id,
        input=input_value or "",
        expected_output=expected_value if isinstance(expected_value, str) else None,
        metadata={key: value for key, value in parsed_metadata.items() if _is_supported_metadata(value)},
        tags=tags,
    )


def _is_supported_metadata(value: object) -> bool:
    """Return whether a metadata value fits the allowed structured shape.

    Args:
        value: Candidate metadata value.

    Returns:
        `True` when the value can be serialized into the strict metadata model.

    Example:
        >>> _is_supported_metadata({"difficulty": "easy"})
        True
    """

    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, list):
        return all(item is None or isinstance(item, (str, int, float, bool)) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and (item is None or isinstance(item, (str, int, float, bool)))
            for key, item in value.items()
        )
    return False


def _stratification_key(sample: EvalSample, stratify_by: str) -> str:
    """Compute the deterministic bucket key used for stratified sampling.

    Args:
        sample: Sample to bucket.
        stratify_by: Metadata key or the literal string `tags`.

    Returns:
        A bucket label.

    Example:
        >>> _stratification_key(EvalSample(id="1", input="x", expected_output=None, metadata={}, tags=["math"]), "tags")
        'math'
    """

    if stratify_by == "tags":
        return sample.tags[0] if sample.tags else "untagged"

    value = sample.metadata.get(stratify_by, "missing")
    return str(value)


class EvalDataset(Sequence[EvalSample]):
    """In-memory dataset wrapper with async loading and deterministic transforms."""

    def __init__(self, samples: list[EvalSample], name: str = "dataset", source_path: Path | None = None):
        """Initialize the dataset container.

        Args:
            samples: Materialized eval samples.
            name: Human-readable dataset name.
            source_path: Optional origin path.

        Returns:
            None.

        Example:
            >>> len(EvalDataset(samples=[]))
            0
        """

        self._samples = samples
        self.name = name
        self.source_path = source_path

    @classmethod
    async def load_jsonl(cls, path: str | Path) -> "EvalDataset":
        """Load a JSONL dataset asynchronously without reading the entire file at once.

        Args:
            path: Path to a JSONL file containing serialized samples.

        Returns:
            A validated dataset instance.

        Raises:
            FileNotFoundError: If the dataset path does not exist.
            ValueError: If no valid samples are found.

        Example:
            >>> import asyncio
            >>> async def _demo() -> int:
            ...     return len(await EvalDataset.load_jsonl("data/examples/gsm8k_sample.jsonl"))
        """

        dataset_path = Path(path)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        samples: list[EvalSample] = []
        async with aiofiles.open(dataset_path, mode="r", encoding="utf-8") as handle:
            line_number = 0
            async for raw_line in handle:
                line_number += 1
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"Line {line_number} in {dataset_path} is not a JSON object.")
                samples.append(_coerce_sample(record, len(samples)))

        if not samples:
            raise ValueError(f"Dataset {dataset_path} did not contain any valid samples.")

        return cls(samples=samples, name=dataset_path.stem, source_path=dataset_path)

    @classmethod
    async def load_hf_dataset(cls, name: str, split: str) -> "EvalDataset":
        """Load a Hugging Face dataset split when the optional dependency is installed.

        Args:
            name: Dataset identifier passed to `datasets.load_dataset`.
            split: Split name such as `train` or `test`.

        Returns:
            A validated dataset instance.

        Raises:
            ImportError: If the optional datasets dependency is not installed.

        Example:
            >>> # doctest: +SKIP
            >>> import asyncio
            >>> dataset = asyncio.run(EvalDataset.load_hf_dataset("gsm8k", "test"))
        """

        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "The datasets package is optional. Install it with `poetry install -E hf`."
            ) from exc

        hf_dataset = load_dataset(name, split=split)
        records = [dict(row) for row in hf_dataset]
        samples = [_coerce_sample(record, index) for index, record in enumerate(records)]
        return cls(samples=samples, name=f"{name}:{split}")

    def sample(self, n: int, seed: int = 0, stratify_by: str | None = None) -> "EvalDataset":
        """Return a reproducible sample of the dataset.

        Args:
            n: Number of samples to draw.
            seed: Seed controlling deterministic sampling.
            stratify_by: Optional metadata key or `tags` for proportional sampling.

        Returns:
            A new dataset containing the selected samples.

        Raises:
            ValueError: If `n` is not between 1 and the dataset size.

        Example:
            >>> dataset = EvalDataset([EvalSample(id=str(i), input=str(i), expected_output=None, metadata={}, tags=[]) for i in range(4)])
            >>> len(dataset.sample(2, seed=7))
            2
        """

        if n <= 0 or n > len(self._samples):
            raise ValueError(f"Requested sample size {n} must be between 1 and {len(self._samples)}.")

        rng = random.Random(seed)
        if stratify_by is None:
            indices = sorted(rng.sample(range(len(self._samples)), n))
            return EvalDataset([self._samples[index] for index in indices], name=f"{self.name}-sample")

        buckets: dict[str, list[EvalSample]] = defaultdict(list)
        for sample in self._samples:
            buckets[_stratification_key(sample, stratify_by)].append(sample)

        allocations: dict[str, int] = {}
        fractional_remainders: list[tuple[float, str]] = []
        for bucket_name, bucket_samples in buckets.items():
            exact_share = (len(bucket_samples) / len(self._samples)) * n
            floor_share = math.floor(exact_share)
            allocations[bucket_name] = min(floor_share, len(bucket_samples))
            fractional_remainders.append((exact_share - floor_share, bucket_name))

        remaining = n - sum(allocations.values())
        for _, bucket_name in sorted(fractional_remainders, reverse=True):
            if remaining == 0:
                break
            if allocations[bucket_name] < len(buckets[bucket_name]):
                allocations[bucket_name] += 1
                remaining -= 1

        sampled: list[EvalSample] = []
        for bucket_name in sorted(buckets):
            bucket_samples = list(buckets[bucket_name])
            rng.shuffle(bucket_samples)
            sampled.extend(bucket_samples[: allocations[bucket_name]])

        sampled.sort(key=lambda sample: sample.id)
        return EvalDataset(sampled, name=f"{self.name}-sample")

    def split(
        self,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        seed: int = 0,
    ) -> tuple["EvalDataset", "EvalDataset", "EvalDataset"]:
        """Split the dataset deterministically into train, validation, and test subsets.

        Args:
            train_ratio: Fraction assigned to the training split.
            val_ratio: Fraction assigned to the validation split.
            test_ratio: Fraction assigned to the test split.
            seed: Seed controlling the deterministic shuffle.

        Returns:
            A tuple of `(train, validation, test)` datasets.

        Raises:
            ValueError: If the ratios do not sum to one.

        Example:
            >>> dataset = EvalDataset([EvalSample(id=str(i), input=str(i), expected_output=None, metadata={}, tags=[]) for i in range(10)])
            >>> [len(split) for split in dataset.split(0.6, 0.2, 0.2, seed=1)]
            [6, 2, 2]
        """

        total_ratio = train_ratio + val_ratio + test_ratio
        if not math.isclose(total_ratio, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

        indices = list(range(len(self._samples)))
        random.Random(seed).shuffle(indices)

        train_end = int(len(indices) * train_ratio)
        val_end = train_end + int(len(indices) * val_ratio)

        train = [self._samples[index] for index in sorted(indices[:train_end])]
        val = [self._samples[index] for index in sorted(indices[train_end:val_end])]
        test = [self._samples[index] for index in sorted(indices[val_end:])]

        return (
            EvalDataset(train, name=f"{self.name}-train", source_path=self.source_path),
            EvalDataset(val, name=f"{self.name}-val", source_path=self.source_path),
            EvalDataset(test, name=f"{self.name}-test", source_path=self.source_path),
        )

    def __iter__(self) -> Iterator[EvalSample]:
        """Iterate over materialized samples.

        Returns:
            An iterator over :class:`EvalSample` instances.

        Example:
            >>> list(EvalDataset([EvalSample(id="1", input="x", expected_output=None, metadata={}, tags=[])]))
            [EvalSample(id='1', input='x', expected_output=None, metadata={}, tags=[])]
        """

        return iter(self._samples)

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns:
            Dataset size.

        Example:
            >>> len(EvalDataset([]))
            0
        """

        return len(self._samples)

    def __getitem__(self, index: int) -> EvalSample:
        """Return the sample at the provided index.

        Args:
            index: Zero-based sample index.

        Returns:
            The indexed sample.

        Example:
            >>> EvalDataset([EvalSample(id="1", input="x", expected_output=None, metadata={}, tags=[])])[0].id
            '1'
        """

        return self._samples[index]


def validate_dataset(path: str | Path) -> ValidationReport:
    """Validate a JSONL dataset and return a structured report.

    Args:
        path: Path to the dataset to validate.

    Returns:
        Structured validation results including all detected issues.

    Raises:
        FileNotFoundError: If the path does not exist.

    Example:
        >>> report = validate_dataset("data/examples/summarization_sample.jsonl")
        >>> report.invalid_samples
        0
    """

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    total_lines = 0
    valid_samples = 0
    invalid_samples = 0
    issues: list[ValidationIssue] = []

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            total_lines += 1
            line = raw_line.strip()
            record: dict[str, object] | None = None
            if not line:
                issues.append(
                    ValidationIssue(
                        line_number=line_number,
                        sample_id=None,
                        severity="warning",
                        message="Blank line skipped.",
                    )
                )
                continue

            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("JSONL entries must be objects.")
                sample = _coerce_sample(record, line_number - 1)
                if not sample.input:
                    raise ValueError("Sample input cannot be empty.")
                valid_samples += 1
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                invalid_samples += 1
                sample_id = None
                if isinstance(record, dict) and isinstance(record.get("id"), str):
                    sample_id = record["id"]
                issues.append(
                    ValidationIssue(
                        line_number=line_number,
                        sample_id=sample_id,
                        severity="error",
                        message=str(exc),
                    )
                )

    return ValidationReport(
        path=str(dataset_path),
        total_lines=total_lines,
        valid_samples=valid_samples,
        invalid_samples=invalid_samples,
        issues=issues,
    )
