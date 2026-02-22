"""SQLite-backed graph store for code structure relationships.

Schema follows the specification in tn-k25.8.  Only the graph tables are
created here; fragment/vector tables are added by the semantic analysis
component (Phase 3).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from toenails.models import (
    CallEdge,
    ClassRecord,
    FileRecord,
    FunctionRecord,
    ReadEdge,
    WriteEdge,
    file_id as make_file_id,
)

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_GRAPH_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS nodes_file (
    id        TEXT PRIMARY KEY,
    path      TEXT NOT NULL,
    language  TEXT NOT NULL,
    mtime     REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes_class (
    id             TEXT PRIMARY KEY,
    file_id        TEXT NOT NULL REFERENCES nodes_file(id) ON DELETE CASCADE,
    name           TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes_function (
    id             TEXT PRIMARY KEY,
    file_id        TEXT NOT NULL REFERENCES nodes_file(id) ON DELETE CASCADE,
    name           TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL,
    is_method      INTEGER NOT NULL DEFAULT 0,
    class_id       TEXT REFERENCES nodes_class(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS edges_calls (
    id             INTEGER PRIMARY KEY,
    caller_id      TEXT NOT NULL REFERENCES nodes_function(id) ON DELETE CASCADE,
    callee_name    TEXT NOT NULL,
    callee_id      TEXT REFERENCES nodes_function(id) ON DELETE SET NULL,
    call_site_line INTEGER NOT NULL,
    file_id        TEXT NOT NULL REFERENCES nodes_file(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS edges_reads (
    id          INTEGER PRIMARY KEY,
    reader_id   TEXT    NOT NULL REFERENCES nodes_function(id) ON DELETE CASCADE,
    attr_name   TEXT    NOT NULL,
    object_expr TEXT,
    site_line   INTEGER NOT NULL,
    file_id     TEXT    NOT NULL REFERENCES nodes_file(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS edges_writes (
    id          INTEGER PRIMARY KEY,
    writer_id   TEXT    NOT NULL REFERENCES nodes_function(id) ON DELETE CASCADE,
    attr_name   TEXT    NOT NULL,
    object_expr TEXT,
    site_line   INTEGER NOT NULL,
    file_id     TEXT    NOT NULL REFERENCES nodes_file(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_fn_file       ON nodes_function(file_id);
CREATE INDEX IF NOT EXISTS idx_cls_file      ON nodes_class(file_id);
CREATE INDEX IF NOT EXISTS idx_calls_caller  ON edges_calls(caller_id);
CREATE INDEX IF NOT EXISTS idx_calls_callee  ON edges_calls(callee_id);
CREATE INDEX IF NOT EXISTS idx_calls_name    ON edges_calls(callee_name);
CREATE INDEX IF NOT EXISTS idx_reads_reader  ON edges_reads(reader_id);
CREATE INDEX IF NOT EXISTS idx_reads_attr    ON edges_reads(attr_name);
CREATE INDEX IF NOT EXISTS idx_writes_writer ON edges_writes(writer_id);
CREATE INDEX IF NOT EXISTS idx_writes_attr   ON edges_writes(attr_name);
"""


# ---------------------------------------------------------------------------
# GraphStore
# ---------------------------------------------------------------------------

class GraphStore:
    """Read/write access to the graph portion of toenails.db."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(_GRAPH_DDL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "GraphStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add_file(self, record: FileRecord) -> str:
        """Insert or replace a file node. Returns the file_id."""
        fid = make_file_id(record.path)
        self._conn.execute(
            "INSERT OR REPLACE INTO nodes_file(id, path, language, mtime)"
            " VALUES (?, ?, ?, ?)",
            (fid, record.path, record.language, record.mtime),
        )
        self._conn.commit()
        return fid

    def add_class(self, record: ClassRecord) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO nodes_class"
            "(id, file_id, name, qualified_name, start_line, end_line)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (record.id, record.file_id, record.name, record.qualified_name,
             record.start_line, record.end_line),
        )
        self._conn.commit()

    def add_function(self, record: FunctionRecord) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO nodes_function"
            "(id, file_id, name, qualified_name, start_line, end_line, is_method, class_id)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (record.id, record.file_id, record.name, record.qualified_name,
             record.start_line, record.end_line, int(record.is_method), record.class_id),
        )
        self._conn.commit()

    def add_call_edge(self, edge: CallEdge) -> None:
        self._conn.execute(
            "INSERT INTO edges_calls"
            "(caller_id, callee_name, callee_id, call_site_line, file_id)"
            " VALUES (?, ?, ?, ?, ?)",
            (edge.caller_id, edge.callee_name, edge.callee_id,
             edge.call_site_line, edge.file_id),
        )
        self._conn.commit()

    def add_read_edge(self, edge: ReadEdge) -> None:
        self._conn.execute(
            "INSERT INTO edges_reads(reader_id, attr_name, object_expr, site_line, file_id)"
            " VALUES (?, ?, ?, ?, ?)",
            (edge.reader_id, edge.attr_name, edge.object_expr,
             edge.site_line, edge.file_id),
        )
        self._conn.commit()

    def add_write_edge(self, edge: WriteEdge) -> None:
        self._conn.execute(
            "INSERT INTO edges_writes(writer_id, attr_name, object_expr, site_line, file_id)"
            " VALUES (?, ?, ?, ?, ?)",
            (edge.writer_id, edge.attr_name, edge.object_expr,
             edge.site_line, edge.file_id),
        )
        self._conn.commit()

    def index_file(
        self,
        file_record: FileRecord,
        classes: list[ClassRecord],
        functions: list[FunctionRecord],
        calls: list[CallEdge],
        reads: list[ReadEdge],
        writes: list[WriteEdge],
    ) -> str:
        """Bulk-load all extracted entities and edges for one file.

        Deletes any existing data for the file first, then inserts fresh
        records atomically.  Returns the file_id.
        """
        fid = make_file_id(file_record.path)
        with self._conn:
            # Deleting the file node cascades to all child nodes and edges.
            self._conn.execute("DELETE FROM nodes_file WHERE id = ?", (fid,))
            self._conn.execute(
                "INSERT INTO nodes_file(id, path, language, mtime) VALUES (?, ?, ?, ?)",
                (fid, file_record.path, file_record.language, file_record.mtime),
            )
            for c in classes:
                self._conn.execute(
                    "INSERT OR REPLACE INTO nodes_class"
                    "(id, file_id, name, qualified_name, start_line, end_line)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (c.id, c.file_id, c.name, c.qualified_name,
                     c.start_line, c.end_line),
                )
            for f in functions:
                self._conn.execute(
                    "INSERT OR REPLACE INTO nodes_function"
                    "(id, file_id, name, qualified_name, start_line, end_line,"
                    " is_method, class_id)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (f.id, f.file_id, f.name, f.qualified_name,
                     f.start_line, f.end_line, int(f.is_method), f.class_id),
                )
            self._conn.executemany(
                "INSERT INTO edges_calls"
                "(caller_id, callee_name, callee_id, call_site_line, file_id)"
                " VALUES (?, ?, ?, ?, ?)",
                [(e.caller_id, e.callee_name, e.callee_id,
                  e.call_site_line, e.file_id) for e in calls],
            )
            self._conn.executemany(
                "INSERT INTO edges_reads(reader_id, attr_name, object_expr, site_line, file_id)"
                " VALUES (?, ?, ?, ?, ?)",
                [(e.reader_id, e.attr_name, e.object_expr,
                  e.site_line, e.file_id) for e in reads],
            )
            self._conn.executemany(
                "INSERT INTO edges_writes(writer_id, attr_name, object_expr, site_line, file_id)"
                " VALUES (?, ?, ?, ?, ?)",
                [(e.writer_id, e.attr_name, e.object_expr,
                  e.site_line, e.file_id) for e in writes],
            )
        return fid

    def reindex_graph_only(
        self,
        fid: str,
        mtime: float,
        classes: list[ClassRecord],
        functions: list[FunctionRecord],
        calls: list[CallEdge],
        reads: list[ReadEdge],
        writes: list[WriteEdge],
    ) -> None:
        """Re-index graph data for a file without touching nodes_file or fragments.

        Used for ``--force-graph`` where vector data should be preserved.
        Deleting nodes_function cascades to all edge tables automatically.
        """
        with self._conn:
            self._conn.execute("DELETE FROM nodes_function WHERE file_id = ?", (fid,))
            self._conn.execute("DELETE FROM nodes_class WHERE file_id = ?", (fid,))
            self._conn.execute("UPDATE nodes_file SET mtime = ? WHERE id = ?", (mtime, fid))
            for c in classes:
                self._conn.execute(
                    "INSERT OR REPLACE INTO nodes_class"
                    "(id, file_id, name, qualified_name, start_line, end_line)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (c.id, c.file_id, c.name, c.qualified_name, c.start_line, c.end_line),
                )
            for f in functions:
                self._conn.execute(
                    "INSERT OR REPLACE INTO nodes_function"
                    "(id, file_id, name, qualified_name, start_line, end_line,"
                    " is_method, class_id)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (f.id, f.file_id, f.name, f.qualified_name,
                     f.start_line, f.end_line, int(f.is_method), f.class_id),
                )
            self._conn.executemany(
                "INSERT INTO edges_calls"
                "(caller_id, callee_name, callee_id, call_site_line, file_id)"
                " VALUES (?, ?, ?, ?, ?)",
                [(e.caller_id, e.callee_name, e.callee_id,
                  e.call_site_line, e.file_id) for e in calls],
            )
            self._conn.executemany(
                "INSERT INTO edges_reads(reader_id, attr_name, object_expr, site_line, file_id)"
                " VALUES (?, ?, ?, ?, ?)",
                [(e.reader_id, e.attr_name, e.object_expr,
                  e.site_line, e.file_id) for e in reads],
            )
            self._conn.executemany(
                "INSERT INTO edges_writes(writer_id, attr_name, object_expr, site_line, file_id)"
                " VALUES (?, ?, ?, ?, ?)",
                [(e.writer_id, e.attr_name, e.object_expr,
                  e.site_line, e.file_id) for e in writes],
            )

    def delete_file(self, fid: str) -> None:
        """Remove all graph data for a file (cascades to nodes and edges)."""
        with self._conn:
            self._conn.execute("DELETE FROM nodes_file WHERE id = ?", (fid,))

    # ------------------------------------------------------------------
    # Query operations
    # ------------------------------------------------------------------

    def callers(self, name: str) -> list[dict]:
        """Return functions that call *name* (matched against callee_name)."""
        rows = self._conn.execute("""
            SELECT caller.qualified_name AS caller,
                   nf.path              AS file,
                   e.call_site_line     AS line,
                   e.callee_name        AS callee
            FROM   edges_calls e
            JOIN   nodes_function caller ON e.caller_id = caller.id
            JOIN   nodes_file     nf     ON caller.file_id = nf.id
            WHERE  e.callee_name = ?
               OR  e.callee_name LIKE ?
            ORDER  BY nf.path, e.call_site_line
        """, (name, f"%.{name}")).fetchall()
        return [dict(r) for r in rows]

    def callees(self, name: str) -> list[dict]:
        """Return all call-sites made from functions matching *name*."""
        rows = self._conn.execute("""
            SELECT e.callee_name        AS callee,
                   e.call_site_line     AS line,
                   caller.qualified_name AS caller,
                   nf.path              AS file
            FROM   edges_calls e
            JOIN   nodes_function caller ON e.caller_id = caller.id
            JOIN   nodes_file     nf     ON caller.file_id = nf.id
            WHERE  caller.qualified_name = ?
               OR  caller.name = ?
            ORDER  BY nf.path, e.call_site_line
        """, (name, name)).fetchall()
        return [dict(r) for r in rows]

    def readers(self, attr_name: str) -> list[dict]:
        """Return functions that read *attr_name*."""
        rows = self._conn.execute("""
            SELECT reader.qualified_name AS reader,
                   e.object_expr         AS object,
                   e.site_line           AS line,
                   nf.path               AS file
            FROM   edges_reads e
            JOIN   nodes_function reader ON e.reader_id = reader.id
            JOIN   nodes_file     nf     ON reader.file_id = nf.id
            WHERE  e.attr_name = ?
            ORDER  BY nf.path, e.site_line
        """, (attr_name,)).fetchall()
        return [dict(r) for r in rows]

    def writers(self, attr_name: str) -> list[dict]:
        """Return functions that write *attr_name*."""
        rows = self._conn.execute("""
            SELECT writer.qualified_name AS writer,
                   e.object_expr         AS object,
                   e.site_line           AS line,
                   nf.path               AS file
            FROM   edges_writes e
            JOIN   nodes_function writer ON e.writer_id = writer.id
            JOIN   nodes_file     nf     ON writer.file_id = nf.id
            WHERE  e.attr_name = ?
            ORDER  BY nf.path, e.site_line
        """, (attr_name,)).fetchall()
        return [dict(r) for r in rows]
