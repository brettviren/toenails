"""Tests for ChangeTracker (tn-46g.1, tn-46g.2)."""

import pytest

from toenails.tracker import ChangeTracker


@pytest.fixture
def tracker(tmp_path):
    ct = ChangeTracker(tmp_path / "toenails.db")
    yield ct
    ct.close()


# ---------------------------------------------------------------------------
# Schema / construction
# ---------------------------------------------------------------------------

def test_tracker_creates_db(tmp_path):
    db = tmp_path / "toenails.db"
    with ChangeTracker(db):
        pass
    assert db.exists()


def test_tracker_context_manager(tmp_path):
    db = tmp_path / "toenails.db"
    with ChangeTracker(db) as ct:
        assert ct is not None


# ---------------------------------------------------------------------------
# hash_file / hash_bytes  (tn-46g.2)
# ---------------------------------------------------------------------------

def test_hash_bytes_is_sha256():
    import hashlib
    data = b"hello world"
    expected = hashlib.sha256(data).hexdigest()
    assert ChangeTracker.hash_bytes(data) == expected


def test_hash_bytes_is_deterministic():
    assert ChangeTracker.hash_bytes(b"abc") == ChangeTracker.hash_bytes(b"abc")


def test_hash_bytes_differs_on_different_data():
    assert ChangeTracker.hash_bytes(b"a") != ChangeTracker.hash_bytes(b"b")


def test_hash_file(tmp_path):
    content = b"some file content"
    f = tmp_path / "test.py"
    f.write_bytes(content)
    assert ChangeTracker.hash_file(f) == ChangeTracker.hash_bytes(content)


# ---------------------------------------------------------------------------
# get_state / upsert  (tn-46g.1)
# ---------------------------------------------------------------------------

def test_get_state_unknown_path_returns_none(tracker):
    assert tracker.get_state("/nonexistent/file.py") is None


def test_upsert_and_get_state(tracker):
    tracker.upsert("/some/file.py", 1234.5, "abc123")
    state = tracker.get_state("/some/file.py")
    assert state is not None
    assert state["path"] == "/some/file.py"
    assert state["mtime"] == pytest.approx(1234.5)
    assert state["content_hash"] == "abc123"
    assert state["graph_indexed"] == 0
    assert state["vector_indexed"] == 0


def test_upsert_with_indexed_flags(tracker):
    tracker.upsert("/f.py", 0.0, "h", graph_indexed=True, vector_indexed=True)
    state = tracker.get_state("/f.py")
    assert state["graph_indexed"] == 1
    assert state["vector_indexed"] == 1


def test_upsert_replaces_existing(tracker):
    tracker.upsert("/f.py", 1.0, "old")
    tracker.upsert("/f.py", 2.0, "new")
    state = tracker.get_state("/f.py")
    assert state["mtime"] == pytest.approx(2.0)
    assert state["content_hash"] == "new"


def test_indexed_at_is_set(tracker):
    tracker.upsert("/f.py", 0.0, "h")
    state = tracker.get_state("/f.py")
    assert state["indexed_at"] is not None
    assert state["indexed_at"] > 0


# ---------------------------------------------------------------------------
# list_all_paths
# ---------------------------------------------------------------------------

def test_list_all_paths_empty(tracker):
    assert tracker.list_all_paths() == []


def test_list_all_paths(tracker):
    tracker.upsert("/a.py", 0.0, "ha")
    tracker.upsert("/b.py", 0.0, "hb")
    paths = tracker.list_all_paths()
    assert set(paths) == {"/a.py", "/b.py"}


# ---------------------------------------------------------------------------
# mark_graph_indexed / mark_vector_indexed
# ---------------------------------------------------------------------------

def test_mark_graph_indexed(tracker):
    tracker.upsert("/f.py", 0.0, "h")
    tracker.mark_graph_indexed("/f.py")
    assert tracker.get_state("/f.py")["graph_indexed"] == 1


def test_mark_vector_indexed(tracker):
    tracker.upsert("/f.py", 0.0, "h")
    tracker.mark_vector_indexed("/f.py")
    assert tracker.get_state("/f.py")["vector_indexed"] == 1


def test_mark_graph_does_not_change_vector(tracker):
    tracker.upsert("/f.py", 0.0, "h")
    tracker.mark_graph_indexed("/f.py")
    assert tracker.get_state("/f.py")["vector_indexed"] == 0


# ---------------------------------------------------------------------------
# remove_file
# ---------------------------------------------------------------------------

def test_remove_file(tracker):
    tracker.upsert("/f.py", 0.0, "h")
    tracker.remove_file("/f.py")
    assert tracker.get_state("/f.py") is None


def test_remove_file_noop_for_unknown(tracker):
    # Should not raise.
    tracker.remove_file("/nonexistent.py")
