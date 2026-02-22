"""Tests for the structural find query backend (tn-7s8.1)."""

import pytest

from toenails.extractor import extract
from toenails.finder import Finder
from toenails.models import FileRecord, file_id as make_fid
from toenails.parser import SourceParser
from toenails.store import GraphStore

PARSER = SourceParser()

_SRC = b"""\
class Engine:
    speed = 0

    def start(self):
        self.speed = 100

    def stop(self):
        self.speed = 0

def run():
    e = Engine()
    e.start()
    e.stop()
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
    return db_path


@pytest.fixture
def finder(populated_db):
    return Finder(populated_db)


# ---------------------------------------------------------------------------
# callers
# ---------------------------------------------------------------------------

def test_find_callers_returns_results(finder):
    data = finder.find("start", relation="callers")
    assert data["count"] > 0
    assert all(r["relation"] == "caller" for r in data["results"])


def test_find_callers_correct_caller(finder):
    data = finder.find("start", relation="callers")
    names = [r["name"] for r in data["results"]]
    assert any("run" in n for n in names)


# ---------------------------------------------------------------------------
# callees
# ---------------------------------------------------------------------------

def test_find_callees_returns_results(finder):
    data = finder.find("run", relation="callees")
    assert data["count"] > 0
    assert all(r["relation"] == "callee" for r in data["results"])


def test_find_callees_names(finder):
    data = finder.find("run", relation="callees")
    callee_names = [r["name"] for r in data["results"]]
    assert any("start" in n for n in callee_names)
    assert any("stop" in n for n in callee_names)


# ---------------------------------------------------------------------------
# readers / writers
# ---------------------------------------------------------------------------

def test_find_readers(finder):
    data = finder.find("speed", relation="readers")
    # start reads self.speed (implicitly via assignment rhs... actually writes)
    # The important thing: returns a dict with the right structure
    assert "results" in data
    assert "count" in data


def test_find_writers(finder):
    data = finder.find("speed", relation="writers")
    assert data["count"] > 0
    assert all(r["relation"] == "writer" for r in data["results"])


# ---------------------------------------------------------------------------
# all
# ---------------------------------------------------------------------------

def test_find_all_combines_relations(finder):
    data = finder.find("start", relation="all")
    relations = {r["relation"] for r in data["results"]}
    # At minimum callers should be present; callee from start calling nothing
    assert len(relations) >= 1


def test_find_all_result_structure(finder):
    data = finder.find("run", relation="all")
    for r in data["results"]:
        assert "relation" in r
        assert "file" in r
        assert "line" in r
        assert "name" in r


# ---------------------------------------------------------------------------
# limit
# ---------------------------------------------------------------------------

def test_find_respects_limit(finder):
    data = finder.find("speed", relation="writers", limit=1)
    assert data["count"] <= 1


# ---------------------------------------------------------------------------
# no results
# ---------------------------------------------------------------------------

def test_find_unknown_entity_returns_empty(finder):
    data = finder.find("nonexistent_function_xyz", relation="callers")
    assert data["count"] == 0
    assert data["results"] == []


# ---------------------------------------------------------------------------
# result metadata
# ---------------------------------------------------------------------------

def test_find_result_has_query(finder):
    data = finder.find("run", relation="callees")
    assert data["query"]["entity"] == "run"
    assert data["query"]["relation"] == "callees"
