from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence


class EmbeddingProviderError(RuntimeError):
    """Base error for embedding provider failures."""


class EmbeddingProviderUnavailable(EmbeddingProviderError):
    """Raised when an embedding provider dependency is missing or unusable."""


class BaseEmbeddingProvider(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the output vector dimension."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode input texts into dense vectors."""
