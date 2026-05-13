"""Embedding-similarity scoring.

How it works:
This scorer embeds the expected answer and model output in the same vector space
and computes cosine similarity. It is usually better than ROUGE when meaning is
preserved through paraphrase, but worse when subtle factual errors leave the
semantic embedding almost unchanged.

Worked example:
Expected: `The council approved the transit pilot.`
Actual: `City officials greenlit the transit experiment.`
ROUGE may be modest because the phrasing changed.
Embedding similarity is often high because the semantic content is close.
"""

from __future__ import annotations

import asyncio
import os

import httpx
import numpy as np
from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI, RateLimitError
from sklearn.metrics.pairwise import cosine_similarity
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

from eval_harness.scorers.base import Scorer
from eval_harness.types import EvalSample, ScorerOutput

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 4


class EmbeddingSimilarityScorer(Scorer):
    """Semantic similarity scorer backed by OpenAI embeddings."""

    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        api_key: str | None = None,
        weight: float = 1.0,
    ) -> None:
        """Initialize the embedding scorer.

        Args:
            embedding_model: OpenAI embedding model identifier.
            api_key: Optional API key override.
            weight: Composite scorer weight.

        Returns:
            None.

        Raises:
            ValueError: If the API key is missing.

        Example:
            >>> scorer = EmbeddingSimilarityScorer(api_key="test-key")
            >>> scorer.embedding_model
            'text-embedding-3-small'
        """

        super().__init__(weight=weight)
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            raise ValueError("OPENAI_API_KEY is required for EmbeddingSimilarityScorer.")

        self.embedding_model = embedding_model
        self._cache: dict[str, np.ndarray] = {}
        self._cache_lock = asyncio.Lock()
        self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(DEFAULT_REQUEST_TIMEOUT_SECONDS))
        self._client = AsyncOpenAI(api_key=resolved_api_key, http_client=self._http_client)

    async def close(self) -> None:
        """Close the underlying HTTP client.

        Returns:
            None.

        Example:
            Long-lived CLI sessions close scorers at shutdown.
        """

        await self._http_client.aclose()

    @retry(
        reraise=True,
        stop=stop_after_attempt(DEFAULT_MAX_RETRIES),
        wait=wait_random_exponential(multiplier=1, min=1, max=20),
        retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
    )
    async def _embed_remote(self, text: str) -> np.ndarray:
        """Request an embedding from OpenAI.

        Args:
            text: Text to embed.

        Returns:
            Dense embedding vector.

        Raises:
            RuntimeError: If the provider request fails.

        Example:
            This method is exercised indirectly through :meth:`score`.
        """

        try:
            response = await self._client.embeddings.create(model=self.embedding_model, input=text)
        except APIError as exc:
            raise RuntimeError(f"Embedding request failed: {exc}") from exc
        vector = np.array(response.data[0].embedding, dtype=np.float32)
        return vector

    async def _embed(self, text: str) -> np.ndarray:
        """Embed text with an in-memory cache to avoid duplicate API calls.

        Args:
            text: Text to embed.

        Returns:
            Dense embedding vector.

        Example:
            This method caches vectors by the exact input string.
        """

        async with self._cache_lock:
            cached = self._cache.get(text)
            if cached is not None:
                return cached
        vector = await self._embed_remote(text)
        async with self._cache_lock:
            self._cache[text] = vector
        return vector

    async def score(self, sample: EvalSample, model_output: str) -> ScorerOutput:
        """Score semantic similarity between the expected and generated text.

        Args:
            sample: Benchmark sample with a reference output.
            model_output: Generated text to compare.

        Returns:
            Embedding-based similarity score.

        Example:
            This scorer is commonly used for summaries and paraphrastic answers.
        """

        if sample.expected_output is None:
            return ScorerOutput(
                scorer_name=self.name,
                score=0.0,
                reasoning="Embedding similarity requires a non-null expected_output.",
                metadata={"embedding_model": self.embedding_model},
            )
        if not model_output.strip():
            return ScorerOutput(
                scorer_name=self.name,
                score=0.0,
                reasoning="Empty model output cannot be semantically similar to the reference.",
                metadata={"embedding_model": self.embedding_model},
            )

        expected_embedding, actual_embedding = await asyncio.gather(
            self._embed(sample.expected_output),
            self._embed(model_output),
        )
        similarity = float(cosine_similarity([expected_embedding], [actual_embedding])[0][0])
        normalized = min(1.0, max(0.0, similarity))
        return ScorerOutput(
            scorer_name=self.name,
            score=normalized,
            reasoning=(
                f"Cosine similarity between expected and actual embeddings is {similarity:.4f}. "
                "This favors semantic agreement over lexical overlap."
            ),
            metadata={"embedding_model": self.embedding_model, "cosine_similarity": similarity},
        )


__all__ = ["EmbeddingSimilarityScorer"]
