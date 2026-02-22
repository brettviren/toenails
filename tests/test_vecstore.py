"""Tests for the sqlite-vec vector store."""

import pytest

from toenails.embedder import StubEmbedder
from toenails.extractor import extract
from toenails.fragmenter import fragment_file
from toenails.models import FileRecord, file_id as make_fid
from toenails.parser import SourceParser
from toenails.store import GraphStore
from toenails.vecstore import VectorStore

PARSER = SourceParser()
DIMS = 16  # small dims for fast tests
EMBEDDER = StubEmbedder(dims=DIMS)

_FIXTURE_SRC = b"""\
import os

class Engine:
    \"\"\"Manages engine lifecycle.\"\"\"
    speed = 0

    def start(self):
        self.speed = 100

    def stop(self):
        self.speed = 0
"""


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "toenails.db"


@pytest.fixture
def vstore(db_path):
    vs = VectorStore(db_path, dims=DIMS)
    yield vs
    vs.close()


@pytest.fixture
def populated(db_path, vstore):
    """VectorStore pre-loaded with the fixture source."""
    fake_path = str(db_path.parent / "engine.py")
    fid = make_fid(fake_path)

    # GraphStore must insert nodes_file first (foreign key).
    with GraphStore(db_path) as gs:
        tree = PARSER.parse_bytes(_FIXTURE_SRC, "python")
        classes, funcs, calls, reads, writes = extract(fid, tree, _FIXTURE_SRC, "python")
        rec = FileRecord(path=fake_path, rel_path="engine.py", language="python", mtime=0.0)
        gs.index_file(rec, classes, funcs, calls, reads, writes)

    # Fragment and embed.
    tree = PARSER.parse_bytes(_FIXTURE_SRC, "python")
    classes, funcs, *_ = extract(fid, tree, _FIXTURE_SRC, "python")
    frags = fragment_file(fid, _FIXTURE_SRC, "python", classes, funcs)
    vecs = EMBEDDER.embed_batch([f.text for f in frags])
    vstore.add_fragments(frags, vecs)
    return vstore, fid, frags


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def test_tables_created(vstore):
    tables = {
        r[0] for r in
        vstore._conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','shadow')"
        ).fetchall()
    }
    assert "fragments" in tables
    assert "vec_fragments" in tables


# ---------------------------------------------------------------------------
# Insert and count
# ---------------------------------------------------------------------------

def test_add_fragments_inserts_rows(populated):
    vstore, fid, frags = populated
    assert vstore.fragment_count() == len(frags)


def test_add_fragments_returns_ids(db_path, vstore):
    fake_path = str(db_path.parent / "simple.py")
    fid = make_fid(fake_path)
    src = b"def foo(): pass\n"

    with GraphStore(db_path) as gs:
        tree = PARSER.parse_bytes(src, "python")
        classes, funcs, calls, reads, writes = extract(fid, tree, src, "python")
        rec = FileRecord(path=fake_path, rel_path="simple.py", language="python", mtime=0.0)
        gs.index_file(rec, classes, funcs, calls, reads, writes)

    tree = PARSER.parse_bytes(src, "python")
    classes, funcs, *_ = extract(fid, tree, src, "python")
    frags = fragment_file(fid, src, "python", classes, funcs)
    vecs = EMBEDDER.embed_batch([f.text for f in frags])
    ids = vstore.add_fragments(frags, vecs)
    assert len(ids) == len(frags)
    assert all(isinstance(i, int) for i in ids)


def test_add_fragments_length_mismatch_raises(vstore):
    from toenails.fragmenter import Fragment
    frag = Fragment(
        file_id="x", start_line=1, end_line=1,
        kind="module", name=None, qualified_name=None,
        language="python", text="x = 1",
    )
    with pytest.raises(ValueError, match="mismatch"):
        vstore.add_fragments([frag], [])


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def test_search_returns_results(populated):
    vstore, fid, frags = populated
    query_vec = EMBEDDER.embed("engine lifecycle")
    results = vstore.search(query_vec, k=3)
    assert len(results) > 0


def test_search_result_fields(populated):
    vstore, fid, frags = populated
    query_vec = EMBEDDER.embed("start engine")
    results = vstore.search(query_vec, k=1)
    assert len(results) == 1
    r = results[0]
    for key in ("score", "file_id", "start_line", "end_line", "kind",
                "name", "qualified_name", "language", "snippet"):
        assert key in r


def test_search_score_between_0_and_1(populated):
    vstore, fid, frags = populated
    query_vec = EMBEDDER.embed("speed")
    results = vstore.search(query_vec, k=5)
    assert all(0.0 <= r["score"] <= 1.0 for r in results)


def test_search_kind_filter(populated):
    vstore, fid, frags = populated
    query_vec = EMBEDDER.embed("engine")
    results = vstore.search(query_vec, k=10, kind="function")
    assert all(r["kind"] == "function" for r in results)


def test_search_perfect_match_scores_highest(populated):
    vstore, fid, frags = populated
    # Embed the exact text of a known fragment — should score highest.
    target = next(f for f in frags if f.kind == "function" and f.name == "start")
    query_vec = EMBEDDER.embed(target.text)
    results = vstore.search(query_vec, k=len(frags))
    top = results[0]
    assert top["name"] == "start"


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------

def test_delete_by_file_removes_fragments(populated):
    vstore, fid, frags = populated
    deleted = vstore.delete_by_file(fid)
    assert deleted == len(frags)
    assert vstore.fragment_count() == 0


def test_delete_by_file_unknown_id_is_noop(vstore):
    deleted = vstore.delete_by_file("nonexistent-file-id")
    assert deleted == 0
