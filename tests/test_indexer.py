"""Tests for the incremental index orchestrator (tn-46g.3)."""

import pytest

from toenails.embedder import StubEmbedder
from toenails.indexer import (
    ACTION_FULL,
    ACTION_GRAPH,
    ACTION_SKIP,
    ACTION_VECTOR,
    FileResult,
    Indexer,
    _decide,
)
from toenails.tracker import ChangeTracker


DIMS = 16
EMBEDDER = StubEmbedder(dims=DIMS)

_SIMPLE_SRC = b"def hello():\n    return 'world'\n"


# ---------------------------------------------------------------------------
# _decide unit tests
# ---------------------------------------------------------------------------

def test_decide_new_file():
    action, reason = _decide(None, "hash", force=False, force_graph=False, force_vector=False)
    assert action == ACTION_FULL
    assert reason == "new_file"


def test_decide_unchanged():
    state = {"content_hash": "same", "graph_indexed": 1, "vector_indexed": 1}
    action, reason = _decide(state, "same", force=False, force_graph=False, force_vector=False)
    assert action == ACTION_SKIP


def test_decide_content_changed():
    state = {"content_hash": "old", "graph_indexed": 1, "vector_indexed": 1}
    action, reason = _decide(state, "new", force=False, force_graph=False, force_vector=False)
    assert action == ACTION_FULL
    assert reason == "content_changed"


def test_decide_force():
    state = {"content_hash": "same", "graph_indexed": 1, "vector_indexed": 1}
    action, reason = _decide(state, "same", force=True, force_graph=False, force_vector=False)
    assert action == ACTION_FULL
    assert reason == "forced"


def test_decide_force_graph():
    state = {"content_hash": "same", "graph_indexed": 1, "vector_indexed": 1}
    action, reason = _decide(state, "same", force=False, force_graph=True, force_vector=False)
    assert action == ACTION_GRAPH


def test_decide_force_vector():
    state = {"content_hash": "same", "graph_indexed": 1, "vector_indexed": 1}
    action, reason = _decide(state, "same", force=False, force_graph=False, force_vector=True)
    assert action == ACTION_VECTOR


def test_decide_force_both_is_full():
    state = {"content_hash": "same", "graph_indexed": 1, "vector_indexed": 1}
    action, reason = _decide(state, "same", force=False, force_graph=True, force_vector=True)
    assert action == ACTION_FULL


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def src_file(tmp_path):
    f = tmp_path / "hello.py"
    f.write_bytes(_SIMPLE_SRC)
    return f


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "toenails.db"


@pytest.fixture
def indexer(db_path):
    return Indexer(db_path, EMBEDDER)


# ---------------------------------------------------------------------------
# index_path — single file
# ---------------------------------------------------------------------------

def test_index_new_file_is_full(indexer, src_file):
    summary = indexer.index_path(src_file)
    assert summary.full == 1
    assert summary.skipped == 0
    assert summary.errors == 0


def test_index_unchanged_file_is_skipped(indexer, src_file):
    indexer.index_path(src_file)  # first pass: full
    summary = indexer.index_path(src_file)  # second pass: skip
    assert summary.skipped == 1
    assert summary.full == 0


def test_index_changed_file_is_full(indexer, src_file):
    indexer.index_path(src_file)
    src_file.write_bytes(b"def bye(): pass\n")
    summary = indexer.index_path(src_file)
    assert summary.full == 1


def test_index_force_reruns_full(indexer, src_file):
    indexer.index_path(src_file)
    summary = indexer.index_path(src_file, force=True)
    assert summary.full == 1


def test_index_force_graph(indexer, src_file):
    indexer.index_path(src_file)
    summary = indexer.index_path(src_file, force_graph=True)
    assert summary.graph == 1


def test_index_force_vector(indexer, src_file):
    indexer.index_path(src_file)
    summary = indexer.index_path(src_file, force_vector=True)
    assert summary.vector == 1


# ---------------------------------------------------------------------------
# index_path — directory
# ---------------------------------------------------------------------------

def test_index_directory(tmp_path, db_path):
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "b.py").write_bytes(b"y = 2\n")
    idx = Indexer(db_path, EMBEDDER)
    summary = idx.index_path(tmp_path)
    assert summary.total == 2
    assert summary.full == 2


def test_index_skips_non_source_files(tmp_path, db_path):
    (tmp_path / "readme.txt").write_bytes(b"hello\n")
    (tmp_path / "code.py").write_bytes(b"x = 1\n")
    idx = Indexer(db_path, EMBEDDER)
    summary = idx.index_path(tmp_path)
    assert summary.total == 1  # only code.py


def test_index_excludes_directories(tmp_path, db_path):
    venv = tmp_path / "venv"
    venv.mkdir()
    (venv / "mod.py").write_bytes(b"pass\n")
    (tmp_path / "main.py").write_bytes(b"pass\n")
    idx = Indexer(db_path, EMBEDDER)
    summary = idx.index_path(tmp_path, exclude=("venv",))
    assert summary.total == 1


def test_index_skips_dotfiles(tmp_path, db_path):
    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "secret.py").write_bytes(b"pass\n")
    (tmp_path / "main.py").write_bytes(b"pass\n")
    idx = Indexer(db_path, EMBEDDER)
    summary = idx.index_path(tmp_path)
    assert summary.total == 1


# ---------------------------------------------------------------------------
# Stale file removal
# ---------------------------------------------------------------------------

def test_deleted_file_is_removed_from_tracker(tmp_path, db_path):
    f = tmp_path / "gone.py"
    f.write_bytes(b"x = 1\n")
    idx = Indexer(db_path, EMBEDDER)
    idx.index_path(tmp_path)

    # Remove file and re-index.
    f.unlink()
    summary = idx.index_path(tmp_path)
    assert summary.deleted == 1

    # Tracker should have no entry.
    with ChangeTracker(db_path) as t:
        assert t.get_state(str(f)) is None


# ---------------------------------------------------------------------------
# Progress callback
# ---------------------------------------------------------------------------

def test_progress_callback_called(indexer, src_file):
    events: list[FileResult] = []
    idx = Indexer(indexer._db_path, EMBEDDER, on_progress=events.append)
    idx.index_path(src_file)
    assert len(events) == 1
    assert events[0].path == str(src_file)
    assert events[0].ok is True


# ---------------------------------------------------------------------------
# Tracker state after indexing
# ---------------------------------------------------------------------------

def test_tracker_updated_after_full_index(indexer, src_file, db_path):
    indexer.index_path(src_file)
    with ChangeTracker(db_path) as t:
        state = t.get_state(str(src_file))
    assert state is not None
    assert state["graph_indexed"] == 1
    assert state["vector_indexed"] == 1
    assert state["content_hash"] == ChangeTracker.hash_bytes(_SIMPLE_SRC)
