"""Embedder abstraction for generating vector representations of text.

The ``Embedder`` ABC decouples the rest of the codebase from any particular
embedding model.  The default implementation uses sentence-transformers
(all-MiniLM-L6-v2, 384 dimensions).  A lightweight ``StubEmbedder`` is
provided for use in tests without requiring model downloads.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod


class Embedder(ABC):
    """Abstract base class for text embedding models."""

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Number of dimensions in each output vector."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Embed a single text string.  Returns a list of *dimensions* floats."""

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple strings.  Subclasses may override for efficiency."""
        return [self.embed(t) for t in texts]


class SentenceTransformerEmbedder(Embedder):
    """Embedder backed by a sentence-transformers model.

    Parameters
    ----------
    model_name:
        Any model accepted by ``SentenceTransformer()``.
        Default: ``"all-MiniLM-L6-v2"`` (384 dims, ~80 MB, fast).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        # Deferred import so the module can be imported cheaply without
        # triggering the heavy torch/transformers loading.
        from sentence_transformers import SentenceTransformer  # type: ignore[import]
        self._model = SentenceTransformer(model_name)
        self._dims: int = self._model.get_sentence_embedding_dimension()

    @property
    def dimensions(self) -> int:
        return self._dims

    def embed(self, text: str) -> list[float]:
        return self._model.encode(text, convert_to_numpy=True).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, convert_to_numpy=True).tolist()


class StubEmbedder(Embedder):
    """Deterministic embedder for tests — no model download required.

    Produces vectors whose values are derived from an MD5 hash of the input
    text, giving stable, unique-ish vectors without a real model.
    """

    def __init__(self, dims: int = 4) -> None:
        self._dims = dims

    @property
    def dimensions(self) -> int:
        return self._dims

    def embed(self, text: str) -> list[float]:
        digest = hashlib.md5(text.encode()).digest()
        # Repeat the digest bytes to fill *dims* values, normalised to [0, 1).
        values = [(digest[i % len(digest)] / 255.0) for i in range(self._dims)]
        return values
