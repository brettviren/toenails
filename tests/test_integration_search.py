"""Integration tests for search and find query layer (tn-zq2.2).

Indexes the same multi-file fixture as the indexing integration tests and
then exercises semantic search, structural find, and both output formatters
end-to-end against real indexed data.
"""

import json

import pytest

from toenails.embedder import StubEmbedder
from toenails.finder import Finder
from toenails.indexer import Indexer
from toenails.output import (
    format_find_json,
    format_find_text,
    format_search_json,
    format_search_text,
)
from toenails.searcher import Searcher
from toenails.store import GraphStore

DIMS = 16
EMBEDDER = StubEmbedder(dims=DIMS)

# ---------------------------------------------------------------------------
# Fixture codebase (same as indexing integration tests)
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


@pytest.fixture(scope="module")
def indexed_db(tmp_path_factory):
    """Build a fully-indexed fixture DB once for all tests in this module."""
    root = tmp_path_factory.mktemp("fixture")
    (root / "models.py").write_bytes(_MODELS_PY)
    (root / "service.py").write_bytes(_SERVICE_PY)
    (root / "main.py").write_bytes(_MAIN_PY)

    db_path = root / "toenails.db"
    Indexer(db_path, EMBEDDER).index_path(root)
    return db_path


# ---------------------------------------------------------------------------
# (a) Semantic search returns relevant results
# ---------------------------------------------------------------------------

def test_search_returns_results(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("user data model", limit=10)
    assert data["count"] > 0


def test_search_result_fields_complete(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("validate email", limit=5)
    assert data["count"] > 0
    r = data["results"][0]
    for key in ("score", "file_id", "start_line", "end_line", "kind",
                "name", "qualified_name", "snippet", "language"):
        assert key in r, f"missing field: {key}"


def test_search_scores_bounded(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("business logic", limit=10)
    assert all(0.0 <= r["score"] <= 1.0 for r in data["results"])


def test_search_kind_function_only(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("create user", kind="function", limit=10)
    assert data["count"] > 0
    assert all(r["kind"] == "function" for r in data["results"])


def test_search_kind_class_only(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("user model", kind="class", limit=10)
    assert data["count"] > 0
    assert all(r["kind"] == "class" for r in data["results"])


def test_search_threshold_filters(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data_no_filter = s.search("service", threshold=0.0)
    data_filtered   = s.search("service", threshold=0.9)
    assert data_no_filter["count"] >= data_filtered["count"]


def test_search_limit_respected(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("user", limit=2)
    assert data["count"] <= 2


def test_search_count_matches_results_length(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("user", limit=10)
    assert data["count"] == len(data["results"])


# ---------------------------------------------------------------------------
# (b) Structural find: callers / callees / readers / writers
# ---------------------------------------------------------------------------

def test_find_callers_of_create_user(indexed_db):
    f = Finder(indexed_db)
    data = f.find("create_user", relation="callers")
    assert data["count"] > 0
    callers = [r["name"] for r in data["results"]]
    assert any("run" in c for c in callers)


def test_find_callees_of_run(indexed_db):
    f = Finder(indexed_db)
    data = f.find("run", relation="callees")
    assert data["count"] > 0
    callees = [r["name"] for r in data["results"]]
    assert any("UserService" in c or "create_user" in c for c in callees)


def test_find_writers_of_name(indexed_db):
    f = Finder(indexed_db)
    data = f.find("name", relation="writers")
    assert data["count"] > 0
    writers = [r["name"] for r in data["results"]]
    # User.__init__ writes self.name
    assert any("__init__" in w or "User" in w for w in writers)


def test_find_readers_of_email(indexed_db):
    f = Finder(indexed_db)
    data = f.find("email", relation="readers")
    assert data["count"] > 0


def test_find_all_combines_relations(indexed_db):
    f = Finder(indexed_db)
    data = f.find("create_user", relation="all")
    assert data["count"] > 0
    relations = {r["relation"] for r in data["results"]}
    assert len(relations) >= 1


def test_find_unknown_entity_returns_empty(indexed_db):
    f = Finder(indexed_db)
    data = f.find("totally_nonexistent_fn_xyz")
    assert data["count"] == 0
    assert data["results"] == []


def test_find_result_fields_complete(indexed_db):
    f = Finder(indexed_db)
    data = f.find("create_user", relation="callers")
    assert data["count"] > 0
    r = data["results"][0]
    assert "relation" in r
    assert "file" in r
    assert "line" in r
    assert "name" in r


def test_find_limit_respected(indexed_db):
    f = Finder(indexed_db)
    # limit applies per relation; use a single relation to test capping
    data = f.find("name", relation="writers", limit=1)
    assert data["count"] <= 1


# ---------------------------------------------------------------------------
# (c) Output formatters produce valid output conforming to spec
# ---------------------------------------------------------------------------

# — find text output —

def test_find_text_output_contains_entity(indexed_db):
    f = Finder(indexed_db)
    data = f.find("create_user", relation="callers")
    text = format_find_text(data)
    assert "create_user" in text


def test_find_text_output_contains_file_and_line(indexed_db):
    f = Finder(indexed_db)
    data = f.find("create_user", relation="callers")
    text = format_find_text(data)
    assert ".py:" in text  # file:line pattern


def test_find_text_output_contains_count(indexed_db):
    f = Finder(indexed_db)
    data = f.find("run", relation="callees")
    text = format_find_text(data)
    assert "result" in text


def test_find_text_no_results_message(indexed_db):
    f = Finder(indexed_db)
    data = f.find("ghost_fn_xyz")
    text = format_find_text(data)
    assert "no results" in text


# — find JSON output —

def test_find_json_is_valid(indexed_db):
    f = Finder(indexed_db)
    data = f.find("create_user", relation="callers")
    text = format_find_json(data)
    parsed = json.loads(text)
    assert "query" in parsed
    assert "results" in parsed
    assert "count" in parsed


def test_find_json_query_fields(indexed_db):
    f = Finder(indexed_db)
    data = f.find("validate", relation="callers")
    parsed = json.loads(format_find_json(data))
    assert parsed["query"]["entity"] == "validate"
    assert parsed["query"]["relation"] == "callers"


def test_find_json_count_consistent(indexed_db):
    f = Finder(indexed_db)
    data = f.find("run", relation="all")
    parsed = json.loads(format_find_json(data))
    assert parsed["count"] == len(parsed["results"])


# — search text output —

def test_search_text_contains_score(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("validate email", limit=3)
    text = format_search_text(data)
    assert "[0." in text  # score like [0.83]


def test_search_text_contains_file_ref(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("user", limit=3)
    text = format_search_text(data)
    # VectorStore stores file_id (SHA-256 hash); search text includes it + line range
    assert data["count"] > 0
    assert str(data["results"][0]["start_line"]) in text


def test_search_text_no_results_message(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("anything", threshold=1.01)  # impossible threshold
    text = format_search_text(data)
    assert "no results" in text


# — search JSON output —

def test_search_json_is_valid(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("user model", limit=5)
    text = format_search_json(data)
    parsed = json.loads(text)
    assert "query" in parsed
    assert "results" in parsed
    assert "count" in parsed


def test_search_json_result_has_snippet(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("user model", limit=5)
    parsed = json.loads(format_search_json(data))
    if parsed["count"] > 0:
        assert "snippet" in parsed["results"][0]


def test_search_json_snippet_max_10_lines(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("user", limit=10)
    parsed = json.loads(format_search_json(data))
    for r in parsed["results"]:
        snippet = r.get("snippet", "")
        lines = snippet.splitlines()
        # Allow for the trailing "..." line
        non_ellipsis = [l for l in lines if l != "..."]
        assert len(non_ellipsis) <= 10


def test_search_json_count_consistent(indexed_db):
    s = Searcher(indexed_db, EMBEDDER)
    data = s.search("create user service", limit=10)
    parsed = json.loads(format_search_json(data))
    assert parsed["count"] == len(parsed["results"])
