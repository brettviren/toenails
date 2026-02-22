"""Integration tests for the full indexing pipeline (tn-zq2.1).

Indexes a small multi-file fixture codebase and verifies the complete
chain: file walk → parse → extract → fragment → embed → store → tracker.
"""

import json
import time

import pytest

from toenails.embedder import StubEmbedder
from toenails.indexer import ACTION_FULL, ACTION_GRAPH, ACTION_SKIP, ACTION_VECTOR, Indexer
from toenails.store import GraphStore
from toenails.tracker import ChangeTracker
from toenails.vecstore import VectorStore

DIMS = 16
EMBEDDER = StubEmbedder(dims=DIMS)

# ---------------------------------------------------------------------------
# Fixture codebase
# ---------------------------------------------------------------------------

_MODELS_PY = b'''\
class User:
    """User data model."""
    name = ""
    email = ""

    def __init__(self, name, email):
        self.name = name
        self.email = email

    def validate(self):
        return "@" in self.email
'''

_SERVICE_PY = b'''\
class UserService:
    """User business logic."""

    def __init__(self):
        self._users = []

    def create_user(self, name, email):
        from models import User
        u = User(name, email)
        if u.validate():
            self._users.append(u)
            return u
        return None

    def get_user(self, name):
        return next(
            (u for u in self._users if u.name == name), None
        )
'''

_MAIN_PY = b'''\
from service import UserService


def run():
    svc = UserService()
    user = svc.create_user("alice", "alice@example.com")
    return user


def process(name):
    svc = UserService()
    return svc.get_user(name)
'''


@pytest.fixture
def fixture_dir(tmp_path):
    """Create a small multi-file Python fixture codebase."""
    (tmp_path / "models.py").write_bytes(_MODELS_PY)
    (tmp_path / "service.py").write_bytes(_SERVICE_PY)
    (tmp_path / "main.py").write_bytes(_MAIN_PY)
    return tmp_path


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "toenails.db"


@pytest.fixture
def indexer(db_path):
    return Indexer(db_path, EMBEDDER)


# ---------------------------------------------------------------------------
# (a) Graph entities and edges are correctly extracted
# ---------------------------------------------------------------------------

def test_index_extracts_classes(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with GraphStore(db_path) as gs:
        rows = gs._conn.execute(
            "SELECT name FROM nodes_class ORDER BY name"
        ).fetchall()
    names = [r["name"] for r in rows]
    assert "User" in names
    assert "UserService" in names


def test_index_extracts_functions(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with GraphStore(db_path) as gs:
        rows = gs._conn.execute(
            "SELECT name FROM nodes_function ORDER BY name"
        ).fetchall()
    names = [r["name"] for r in rows]
    assert "run" in names
    assert "process" in names
    assert "validate" in names
    assert "create_user" in names
    assert "get_user" in names


def test_index_extracts_call_edges(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with GraphStore(db_path) as gs:
        rows = gs._conn.execute(
            "SELECT callee_name FROM edges_calls"
        ).fetchall()
    callees = [r["callee_name"] for r in rows]
    # run() calls UserService() and svc.create_user()
    assert any("UserService" in c for c in callees)
    assert any("create_user" in c for c in callees)


def test_index_extracts_write_edges(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with GraphStore(db_path) as gs:
        rows = gs._conn.execute(
            "SELECT attr_name FROM edges_writes"
        ).fetchall()
    attrs = [r["attr_name"] for r in rows]
    # User.__init__ writes self.name and self.email
    assert "name" in attrs
    assert "email" in attrs


def test_index_all_three_files_tracked(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with ChangeTracker(db_path) as ct:
        paths = ct.list_all_paths()
    assert len(paths) == 3
    basenames = {p.split("/")[-1] for p in paths}
    assert basenames == {"models.py", "service.py", "main.py"}


def test_index_nodes_file_created_for_each(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with GraphStore(db_path) as gs:
        rows = gs._conn.execute("SELECT path FROM nodes_file").fetchall()
    assert len(rows) == 3


# ---------------------------------------------------------------------------
# (b) Vector fragments created with correct metadata
# ---------------------------------------------------------------------------

def test_index_creates_vector_fragments(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with VectorStore(db_path, dims=DIMS) as vs:
        count = vs.fragment_count()
    assert count > 0


def test_index_fragment_kinds_present(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with VectorStore(db_path, dims=DIMS) as vs:
        rows = vs._conn.execute(
            "SELECT DISTINCT kind FROM fragments"
        ).fetchall()
    kinds = {r["kind"] for r in rows}
    assert "function" in kinds
    assert "class" in kinds


def test_index_fragment_file_ids_match_graph(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with GraphStore(db_path) as gs:
        graph_fids = {
            r["id"] for r in
            gs._conn.execute("SELECT id FROM nodes_file").fetchall()
        }
    with VectorStore(db_path, dims=DIMS) as vs:
        vec_fids = {
            r["file_id"] for r in
            vs._conn.execute("SELECT DISTINCT file_id FROM fragments").fetchall()
        }
    # Every file indexed into graph should have fragments
    assert vec_fids.issubset(graph_fids)


# ---------------------------------------------------------------------------
# (c) Incremental reindex skips unchanged files
# ---------------------------------------------------------------------------

def test_second_run_skips_all(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    summary = indexer.index_path(fixture_dir)
    assert summary.skipped == 3
    assert summary.full == 0


def test_changed_file_gets_full_reindex(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    # Modify one file
    (fixture_dir / "main.py").write_bytes(
        _MAIN_PY + b"\ndef extra(): pass\n"
    )
    summary = indexer.index_path(fixture_dir)
    assert summary.full == 1
    assert summary.skipped == 2


def test_unchanged_file_tracker_state_preserved(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with ChangeTracker(db_path) as ct:
        state_before = ct.get_state(str(fixture_dir / "models.py"))

    indexer.index_path(fixture_dir)  # second run, unchanged
    with ChangeTracker(db_path) as ct:
        state_after = ct.get_state(str(fixture_dir / "models.py"))

    assert state_before["content_hash"] == state_after["content_hash"]
    assert state_before["indexed_at"] == state_after["indexed_at"]  # not re-indexed


# ---------------------------------------------------------------------------
# (d) Force flags
# ---------------------------------------------------------------------------

def test_force_reruns_all_files(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    summary = indexer.index_path(fixture_dir, force=True)
    assert summary.full == 3
    assert summary.skipped == 0


def test_force_graph_reruns_graph_only(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    summary = indexer.index_path(fixture_dir, force_graph=True)
    assert summary.graph == 3
    assert summary.full == 0
    assert summary.skipped == 0


def test_force_vector_reruns_vector_only(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    summary = indexer.index_path(fixture_dir, force_vector=True)
    assert summary.vector == 3
    assert summary.full == 0
    assert summary.skipped == 0


def test_force_graph_preserves_vector_fragments(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    with VectorStore(db_path, dims=DIMS) as vs:
        count_before = vs.fragment_count()
    indexer.index_path(fixture_dir, force_graph=True)
    with VectorStore(db_path, dims=DIMS) as vs:
        count_after = vs.fragment_count()
    assert count_before == count_after


# ---------------------------------------------------------------------------
# (e) Deleted file cleanup
# ---------------------------------------------------------------------------

def test_deleted_file_removed_from_all_stores(fixture_dir, db_path, indexer):
    indexer.index_path(fixture_dir)
    main_path = fixture_dir / "main.py"
    main_path.unlink()

    summary = indexer.index_path(fixture_dir)
    assert summary.deleted == 1

    with ChangeTracker(db_path) as ct:
        assert ct.get_state(str(main_path)) is None

    with GraphStore(db_path) as gs:
        rows = gs._conn.execute("SELECT path FROM nodes_file").fetchall()
    paths = {r["path"] for r in rows}
    assert str(main_path) not in paths


# ---------------------------------------------------------------------------
# (f) Non-source files are ignored
# ---------------------------------------------------------------------------

def test_non_python_files_not_indexed(fixture_dir, db_path, indexer):
    (fixture_dir / "README.md").write_bytes(b"# readme\n")
    (fixture_dir / "config.json").write_bytes(b'{"key": "value"}\n')
    indexer.index_path(fixture_dir)
    with ChangeTracker(db_path) as ct:
        paths = ct.list_all_paths()
    basenames = {p.split("/")[-1] for p in paths}
    assert "README.md" not in basenames
    assert "config.json" not in basenames


# ---------------------------------------------------------------------------
# (g) Exclude pattern
# ---------------------------------------------------------------------------

def test_exclude_subdir(tmp_path, db_path, indexer):
    (tmp_path / "app").mkdir()
    (tmp_path / "vendor").mkdir()
    (tmp_path / "app" / "core.py").write_bytes(b"def core(): pass\n")
    (tmp_path / "vendor" / "lib.py").write_bytes(b"def lib(): pass\n")

    summary = indexer.index_path(tmp_path, exclude=("vendor",))
    assert summary.total == 1
    with ChangeTracker(db_path) as ct:
        paths = ct.list_all_paths()
    assert all("vendor" not in p for p in paths)


# ---------------------------------------------------------------------------
# (h) Progress callback covers all files
# ---------------------------------------------------------------------------

def test_progress_callback_fires_for_all_files(fixture_dir, db_path):
    events = []
    idx = Indexer(db_path, EMBEDDER, on_progress=events.append)
    idx.index_path(fixture_dir)
    assert len(events) == 3
    assert all(e.ok for e in events)
    assert all(e.action == ACTION_FULL for e in events)
