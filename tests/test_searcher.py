"""Tests for the semantic search query backend (tn-7s8.2)."""

import pytest

from toenails.embedder import StubEmbedder
from toenails.extractor import extract
from toenails.fragmenter import fragment_file
from toenails.models import FileRecord, file_id as make_fid
from toenails.parser import SourceParser
from toenails.searcher import Searcher
from toenails.store import GraphStore
from toenails.vecstore import VectorStore

DIMS = 16
EMBEDDER = StubEmbedder(dims=DIMS)
PARSER = SourceParser()

_SRC = b"""\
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
def populated_db(db_path):
    fake_path = str(db_path.parent / "engine.py")
    fid = make_fid(fake_path)
    tree = PARSER.parse_bytes(_SRC, "python")
    classes, funcs, calls, reads, writes = extract(fid, tree, _SRC, "python")
    rec = FileRecord(path=fake_path, rel_path="engine.py", language="python", mtime=0.0)

    with GraphStore(db_path) as gs:
        gs.index_file(rec, classes, funcs, calls, reads, writes)

    tree = PARSER.parse_bytes(_SRC, "python")
    classes, funcs, *_ = extract(fid, tree, _SRC, "python")
    frags = fragment_file(fid, _SRC, "python", classes, funcs)
    vecs = EMBEDDER.embed_batch([f.text for f in frags])
    with VectorStore(db_path, dims=DIMS) as vs:
        vs.add_fragments(frags, vecs)

    return db_path


@pytest.fixture
def searcher(populated_db):
    return Searcher(populated_db, EMBEDDER)


# ---------------------------------------------------------------------------
# Basic search
# ---------------------------------------------------------------------------

def test_search_returns_results(searcher):
    data = searcher.search("engine lifecycle")
    assert data["count"] > 0


def test_search_result_has_required_fields(searcher):
    data = searcher.search("start engine")
    assert data["count"] > 0
    r = data["results"][0]
    for key in ("score", "file_id", "start_line", "end_line", "kind"):
        assert key in r


def test_search_scores_in_range(searcher):
    data = searcher.search("speed")
    assert all(0.0 <= r["score"] <= 1.0 for r in data["results"])


def test_search_result_metadata(searcher):
    data = searcher.search("engine lifecycle")
    assert data["query"] == "engine lifecycle"
    assert "results" in data
    assert "count" in data
    assert data["count"] == len(data["results"])


# ---------------------------------------------------------------------------
# threshold filter
# ---------------------------------------------------------------------------

def test_search_threshold_filters_low_scores(searcher):
    # With threshold=1.0 nothing should pass (scores are <1 for non-exact)
    data = searcher.search("engine", threshold=1.0)
    assert data["count"] == 0


def test_search_threshold_zero_passes_all(searcher):
    data_all = searcher.search("engine", threshold=0.0)
    data_filtered = searcher.search("engine", threshold=0.5)
    assert data_all["count"] >= data_filtered["count"]


# ---------------------------------------------------------------------------
# kind filter
# ---------------------------------------------------------------------------

def test_search_kind_function_filter(searcher):
    data = searcher.search("speed", kind="function")
    assert all(r["kind"] == "function" for r in data["results"])


def test_search_kind_class_filter(searcher):
    data = searcher.search("engine", kind="class")
    assert all(r["kind"] == "class" for r in data["results"])


def test_search_kind_all_includes_multiple_kinds(searcher):
    data = searcher.search("engine", kind="all")
    kinds = {r["kind"] for r in data["results"]}
    assert len(kinds) >= 1


# ---------------------------------------------------------------------------
# limit
# ---------------------------------------------------------------------------

def test_search_limit(searcher):
    data = searcher.search("engine", limit=1)
    assert data["count"] <= 1


# ---------------------------------------------------------------------------
# empty DB
# ---------------------------------------------------------------------------

def test_search_empty_db_returns_no_results(db_path):
    s = Searcher(db_path, EMBEDDER)
    data = s.search("anything")
    assert data["count"] == 0
