"""Structural find query backend.

Covers tn-7s8.1 — wraps GraphStore query methods and normalises their
output into a flat list of result dicts that the output formatters consume.
"""

from __future__ import annotations

from pathlib import Path

from toenails.store import GraphStore


class Finder:
    """Query structural relationships from the graph store.

    Parameters
    ----------
    db_path:
        Path to ``toenails.db``.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)

    def find(
        self,
        entity: str,
        relation: str = "all",
        limit: int = 20,
    ) -> dict:
        """Return a result dict suitable for the output formatters.

        Parameters
        ----------
        entity:
            Qualified name to look up (e.g. ``MyClass.process``).
        relation:
            One of ``callers``, ``callees``, ``readers``, ``writers``, ``all``.
        limit:
            Maximum number of rows returned *per relation type*.
        """
        results: list[dict] = []
        with GraphStore(self._db_path) as gs:
            if relation in ("callers", "all"):
                for row in gs.callers(entity)[:limit]:
                    results.append({
                        "relation": "caller",
                        "file": row["file"],
                        "line": row["line"],
                        "name": row["caller"],
                    })
            if relation in ("callees", "all"):
                for row in gs.callees(entity)[:limit]:
                    results.append({
                        "relation": "callee",
                        "file": row["file"],
                        "line": row["line"],
                        "name": row["callee"],
                    })
            if relation in ("readers", "all"):
                for row in gs.readers(entity)[:limit]:
                    results.append({
                        "relation": "reader",
                        "file": row["file"],
                        "line": row["line"],
                        "name": row["reader"],
                    })
            if relation in ("writers", "all"):
                for row in gs.writers(entity)[:limit]:
                    results.append({
                        "relation": "writer",
                        "file": row["file"],
                        "line": row["line"],
                        "name": row["writer"],
                    })

        return {
            "query": {"entity": entity, "relation": relation},
            "results": results,
            "count": len(results),
        }
