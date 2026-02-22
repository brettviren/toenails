"""Tests for the SQLite graph store."""

import pytest

from toenails.extractor import extract
from toenails.models import FileRecord, file_id as make_fid
from toenails.parser import SourceParser
from toenails.store import GraphStore

PARSER = SourceParser()

_FIXTURE_SRC = b"""\
class Engine:
    def start(self):
        self._running = True
        self.notify()

    def stop(self):
        self._running = False

    def notify(self):
        self._log.write()
"""


@pytest.fixture
def db(tmp_path):
    store = GraphStore(tmp_path / "toenails.db")
    yield store
    store.close()


@pytest.fixture
def populated_db(db, tmp_path):
    """A store pre-loaded with the fixture source."""
    fake_path = str(tmp_path / "engine.py")
    fid = make_fid(fake_path)
    tree = PARSER.parse_bytes(_FIXTURE_SRC, "python")
    classes, funcs, calls, reads, writes = extract(fid, tree, _FIXTURE_SRC, "python")

    rec = FileRecord(path=fake_path, rel_path="engine.py", language="python", mtime=0.0)
    db.index_file(rec, classes, funcs, calls, reads, writes)
    return db


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def test_schema_creates_tables(db):
    tables = {
        row[0] for row in
        db._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    for t in ("nodes_file", "nodes_class", "nodes_function",
              "edges_calls", "edges_reads", "edges_writes"):
        assert t in tables


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def test_index_file_stores_functions(populated_db):
    rows = populated_db._conn.execute("SELECT qualified_name FROM nodes_function").fetchall()
    names = {r[0] for r in rows}
    assert "Engine.start" in names
    assert "Engine.stop" in names
    assert "Engine.notify" in names


def test_index_file_stores_class(populated_db):
    rows = populated_db._conn.execute("SELECT name FROM nodes_class").fetchall()
    assert any(r[0] == "Engine" for r in rows)


def test_index_file_is_idempotent(populated_db, tmp_path):
    """Re-indexing the same file should not duplicate rows."""
    fake_path = str(tmp_path / "engine.py")
    fid = make_fid(fake_path)
    tree = PARSER.parse_bytes(_FIXTURE_SRC, "python")
    classes, funcs, calls, reads, writes = extract(fid, tree, _FIXTURE_SRC, "python")
    rec = FileRecord(path=fake_path, rel_path="engine.py", language="python", mtime=1.0)
    populated_db.index_file(rec, classes, funcs, calls, reads, writes)

    count = populated_db._conn.execute(
        "SELECT COUNT(*) FROM nodes_function"
    ).fetchone()[0]
    assert count == 3  # start, stop, notify — not doubled


# ---------------------------------------------------------------------------
# Query: callers / callees
# ---------------------------------------------------------------------------

def test_callers_of_notify(populated_db):
    results = populated_db.callers("notify")
    callers = {r["caller"] for r in results}
    assert "Engine.start" in callers


def test_callees_of_start(populated_db):
    results = populated_db.callees("Engine.start")
    callees = {r["callee"] for r in results}
    assert any("notify" in c for c in callees)


# ---------------------------------------------------------------------------
# Query: readers / writers
# ---------------------------------------------------------------------------

def test_writers_of_running(populated_db):
    results = populated_db.writers("_running")
    writers = {r["writer"] for r in results}
    assert "Engine.start" in writers
    assert "Engine.stop" in writers


def test_readers_of_log(populated_db):
    results = populated_db.readers("_log")
    readers = {r["reader"] for r in results}
    assert "Engine.notify" in readers


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------

def test_delete_file_removes_all_data(populated_db, tmp_path):
    fake_path = str(tmp_path / "engine.py")
    fid = make_fid(fake_path)
    populated_db.delete_file(fid)

    assert populated_db._conn.execute("SELECT COUNT(*) FROM nodes_function").fetchone()[0] == 0
    assert populated_db._conn.execute("SELECT COUNT(*) FROM edges_calls").fetchone()[0] == 0
