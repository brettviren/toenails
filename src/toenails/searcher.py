"""Semantic search query backend.

Covers tn-7s8.2 — embeds the query string and delegates to VectorStore.
"""

from __future__ import annotations

from pathlib import Path

from toenails.embedder import Embedder
from toenails.vecstore import VectorStore


class Searcher:
    """Execute semantic similarity searches against the vector store.

    Parameters
    ----------
    db_path:
        Path to ``toenails.db``.
    embedder:
        Embedder used to embed the query string.
    """

    def __init__(self, db_path: str | Path, embedder: Embedder) -> None:
        self._db_path = Path(db_path)
        self._embedder = embedder

    def search(
        self,
        query: str,
        limit: int = 10,
        threshold: float = 0.0,
        kind: str = "all",
    ) -> dict:
        """Return a result dict suitable for the output formatters.

        Parameters
        ----------
        query:
            Natural-language query string.
        limit:
            Maximum number of results to return.
        threshold:
            Minimum similarity score (0.0–1.0).  Results below this are
            discarded.
        kind:
            Fragment kind filter — ``function``, ``class``, ``module``,
            or ``all`` (no filter).
        """
        query_vec = self._embedder.embed(query)
        kind_filter = None if kind == "all" else kind

        with VectorStore(self._db_path, dims=self._embedder.dimensions) as vs:
            raw = vs.search(query_vec, k=limit, kind=kind_filter)

        results = [r for r in raw if r["score"] >= threshold]

        return {
            "query": query,
            "results": results,
            "count": len(results),
        }
