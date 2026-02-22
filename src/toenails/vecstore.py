"""SQLite + sqlite-vec vector store for code fragment embeddings.

Schema (spec: tn-k25.8):

    fragments        — metadata for each embeddable code fragment
    vec_fragments    — sqlite-vec vec0 virtual table holding the embeddings

The ``VectorStore`` operates on the same ``toenails.db`` file as
``GraphStore``.  Both classes are intentionally separate so they can be
composed freely; the Phase 4 orchestrator coordinates writes to both.

sqlite-vec requires ``enable_load_extension(True)`` before the extension
can be loaded.  The ``VectorStore`` handles this automatically on open.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import sqlite_vec

_FRAGMENTS_DDL = """
CREATE TABLE IF NOT EXISTS fragments (
    id             INTEGER PRIMARY KEY,
    file_id        TEXT    NOT NULL,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL,
    kind           TEXT    NOT NULL,
    name           TEXT,
    qualified_name TEXT,
    language       TEXT    NOT NULL,
    text           TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_frag_file ON fragments(file_id);
CREATE INDEX IF NOT EXISTS idx_frag_kind ON fragments(kind);
"""

# The vec0 DDL is rendered at runtime so the embedding dimension is flexible.
_VEC_TABLE_DDL = "CREATE VIRTUAL TABLE IF NOT EXISTS vec_fragments USING vec0(fragment_id INTEGER PRIMARY KEY, embedding FLOAT[{dims}])"


class VectorStore:
    """Read/write access to the vector portion of toenails.db."""

    def __init__(self, db_path: str | Path, dims: int = 384) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._dims = dims
        self._conn = self._open_connection()
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def _init_schema(self) -> None:
        self._conn.executescript(_FRAGMENTS_DDL)
        self._conn.execute(_VEC_TABLE_DDL.format(dims=self._dims))
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add_fragments(
        self,
        fragments: list[Any],   # list[Fragment] from fragmenter
        vectors: list[list[float]],
    ) -> list[int]:
        """Insert *fragments* and their corresponding *vectors*.

        Returns the list of SQLite rowids assigned to the new fragments.
        The caller must ensure ``fragment.file_id`` already exists in
        ``nodes_file`` (written by ``GraphStore``).
        """
        if len(fragments) != len(vectors):
            raise ValueError(
                f"fragments/vectors length mismatch: {len(fragments)} vs {len(vectors)}"
            )
        ids: list[int] = []
        with self._conn:
            for frag, vec in zip(fragments, vectors):
                cur = self._conn.execute(
                    "INSERT INTO fragments"
                    "(file_id, start_line, end_line, kind, name, qualified_name, language, text)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (frag.file_id, frag.start_line, frag.end_line,
                     frag.kind, frag.name, frag.qualified_name,
                     frag.language, frag.text),
                )
                row_id = cur.lastrowid
                self._conn.execute(
                    "INSERT INTO vec_fragments(fragment_id, embedding) VALUES (?, ?)",
                    (row_id, sqlite_vec.serialize_float32(vec)),
                )
                ids.append(row_id)
        return ids

    def delete_by_file(self, file_id: str) -> int:
        """Remove all fragments and vectors for *file_id*.

        Returns the number of fragments deleted.
        """
        with self._conn:
            # Must delete from vec_fragments first (fragment_ids needed).
            frag_ids = [
                r[0] for r in
                self._conn.execute(
                    "SELECT id FROM fragments WHERE file_id = ?", (file_id,)
                ).fetchall()
            ]
            if frag_ids:
                placeholders = ",".join("?" * len(frag_ids))
                self._conn.execute(
                    f"DELETE FROM vec_fragments WHERE fragment_id IN ({placeholders})",
                    frag_ids,
                )
            self._conn.execute(
                "DELETE FROM fragments WHERE file_id = ?", (file_id,)
            )
        return len(frag_ids)

    # ------------------------------------------------------------------
    # Query operations
    # ------------------------------------------------------------------

    def search(
        self,
        query_vector: list[float],
        k: int = 10,
        kind: str | None = None,
    ) -> list[dict]:
        """Semantic similarity search.

        Parameters
        ----------
        query_vector: embedding of the query string (same dimensions as store)
        k:            maximum number of results to return
        kind:         optional filter — "function" | "class" | "module"

        Returns a list of result dicts, ordered by ascending distance
        (closest first).  Each dict has keys: score, file_id, start_line,
        end_line, kind, name, qualified_name, language, snippet (first 3 lines).
        """
        serialized = sqlite_vec.serialize_float32(query_vector)

        if kind is not None:
            rows = self._conn.execute(
                """
                SELECT f.*, v.distance
                FROM   vec_fragments v
                JOIN   fragments f ON f.id = v.fragment_id
                WHERE  v.embedding MATCH ?
                  AND  k = ?
                  AND  f.kind = ?
                ORDER  BY v.distance
                """,
                (serialized, k, kind),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT f.*, v.distance
                FROM   vec_fragments v
                JOIN   fragments f ON f.id = v.fragment_id
                WHERE  v.embedding MATCH ?
                  AND  k = ?
                ORDER  BY v.distance
                """,
                (serialized, k),
            ).fetchall()

        results = []
        for row in rows:
            d = dict(row)
            score = 1.0 - min(d.pop("distance"), 1.0)   # convert distance → similarity
            snippet_lines = (d.get("text") or "").splitlines()[:3]
            snippet = "\n".join(snippet_lines)
            if len((d.get("text") or "").splitlines()) > 3:
                snippet += "\n..."
            results.append({
                "score": round(score, 4),
                "file_id": d["file_id"],
                "start_line": d["start_line"],
                "end_line": d["end_line"],
                "kind": d["kind"],
                "name": d["name"],
                "qualified_name": d["qualified_name"],
                "language": d["language"],
                "snippet": snippet,
            })
        return results

    def fragment_count(self, file_id: str | None = None) -> int:
        """Return the total number of stored fragments, optionally filtered by file."""
        if file_id is not None:
            return self._conn.execute(
                "SELECT COUNT(*) FROM fragments WHERE file_id = ?", (file_id,)
            ).fetchone()[0]
        return self._conn.execute("SELECT COUNT(*) FROM fragments").fetchone()[0]
