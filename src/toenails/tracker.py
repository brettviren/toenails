"""Change tracker — per-file indexing state and content hashing.

Covers two issues:
  tn-46g.1  Implement file metadata tracker
  tn-46g.2  Implement content hashing

The ``ChangeTracker`` owns the ``file_state`` table in toenails.db and
provides the hashing helper used by the indexer to detect content changes.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional


_FILE_STATE_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS file_state (
    path            TEXT PRIMARY KEY,
    mtime           REAL    NOT NULL,
    content_hash    TEXT    NOT NULL,
    graph_indexed   INTEGER NOT NULL DEFAULT 0,
    vector_indexed  INTEGER NOT NULL DEFAULT 0,
    indexed_at      REAL
);
"""

# Streaming chunk size for hashing large files without loading them fully.
_HASH_CHUNK = 65_536


class ChangeTracker:
    """Read/write access to the ``file_state`` table in toenails.db."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_FILE_STATE_DDL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ChangeTracker":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Content hashing  (tn-46g.2)
    # ------------------------------------------------------------------

    @staticmethod
    def hash_file(path: Path) -> str:
        """Return the SHA-256 hex digest of *path*'s contents.

        Reads in chunks so large files do not require a full in-memory load.
        """
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def hash_bytes(data: bytes) -> str:
        """Return the SHA-256 hex digest of *data* bytes (useful in tests)."""
        return hashlib.sha256(data).hexdigest()

    # ------------------------------------------------------------------
    # State read  (tn-46g.1)
    # ------------------------------------------------------------------

    def get_state(self, path: str) -> Optional[dict]:
        """Return the stored state for *path*, or ``None`` if not tracked."""
        row = self._conn.execute(
            "SELECT * FROM file_state WHERE path = ?", (path,)
        ).fetchone()
        return dict(row) if row else None

    def list_all_paths(self) -> list[str]:
        """Return every path currently in the tracker."""
        return [
            r[0] for r in
            self._conn.execute("SELECT path FROM file_state").fetchall()
        ]

    # ------------------------------------------------------------------
    # State write  (tn-46g.1)
    # ------------------------------------------------------------------

    def upsert(
        self,
        path: str,
        mtime: float,
        content_hash: str,
        *,
        graph_indexed: bool = False,
        vector_indexed: bool = False,
    ) -> None:
        """Insert or fully replace the state record for *path*."""
        self._conn.execute(
            "INSERT OR REPLACE INTO file_state"
            "(path, mtime, content_hash, graph_indexed, vector_indexed, indexed_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (path, mtime, content_hash,
             int(graph_indexed), int(vector_indexed), time.time()),
        )
        self._conn.commit()

    def mark_graph_indexed(self, path: str) -> None:
        """Set ``graph_indexed = 1`` for *path* (preserves other fields)."""
        self._conn.execute(
            "UPDATE file_state SET graph_indexed = 1 WHERE path = ?", (path,)
        )
        self._conn.commit()

    def mark_vector_indexed(self, path: str) -> None:
        """Set ``vector_indexed = 1`` for *path* (preserves other fields)."""
        self._conn.execute(
            "UPDATE file_state SET vector_indexed = 1 WHERE path = ?", (path,)
        )
        self._conn.commit()

    def remove_file(self, path: str) -> None:
        """Delete the tracker entry for *path* (called after file deletion)."""
        self._conn.execute("DELETE FROM file_state WHERE path = ?", (path,))
        self._conn.commit()
