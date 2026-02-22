"""Tests for the Flask web application (tn-vfw.1, tn-vfw.2, tn-vfw.3)."""

import json
from unittest.mock import patch

import pytest

from toenails.embedder import StubEmbedder
from toenails.extractor import extract
from toenails.fragmenter import fragment_file
from toenails.models import FileRecord, file_id as make_fid
from toenails.parser import SourceParser
from toenails.store import GraphStore
from toenails.vecstore import VectorStore
from toenails.webapp import create_app, _build_graph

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

    tree = PARSER.parse_bytes(_SRC, "python")
    classes, funcs, *_ = extract(fid, tree, _SRC, "python")
    frags = fragment_file(fid, _SRC, "python", classes, funcs)
    vecs = EMBEDDER.embed_batch([f.text for f in frags])
    with VectorStore(db_path, dims=DIMS) as vs:
        vs.add_fragments(frags, vecs)

    return db_path


def _stub_embedder():
    return EMBEDDER


@pytest.fixture
def client(populated_db):
    app = create_app(db_path=populated_db)
    app.config["TESTING"] = True
    with patch.object(app, "config", {**app.config, "EMBEDDER": EMBEDDER}):
        with app.test_client() as c:
            yield c, populated_db


@pytest.fixture
def empty_client(db_path):
    app = create_app(db_path=db_path)
    app.config["TESTING"] = True
    app.config["EMBEDDER"] = EMBEDDER
    with app.test_client() as c:
        yield c


# ---------------------------------------------------------------------------
# Frontend routes
# ---------------------------------------------------------------------------

def test_index_returns_html(client):
    c, _ = client
    resp = c.get("/")
    assert resp.status_code == 200
    assert b"toenails" in resp.data
    assert b"search" in resp.data.lower()


def test_graph_page_returns_html(client):
    c, _ = client
    resp = c.get("/graph")
    assert resp.status_code == 200
    assert b"cytoscape" in resp.data.lower()


# ---------------------------------------------------------------------------
# POST /api/search
# ---------------------------------------------------------------------------

def test_search_missing_query(empty_client):
    resp = empty_client.post("/api/search",
                             data=json.dumps({}),
                             content_type="application/json")
    assert resp.status_code == 400
    assert b"query" in resp.data


def test_search_returns_json(client):
    c, _ = client
    resp = c.post("/api/search",
                  data=json.dumps({"query": "engine lifecycle"}),
                  content_type="application/json")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "results" in data
    assert "count" in data


def test_search_count_matches_results(client):
    c, _ = client
    resp = c.post("/api/search",
                  data=json.dumps({"query": "engine"}),
                  content_type="application/json")
    data = resp.get_json()
    assert data["count"] == len(data["results"])


def test_search_kind_filter(client):
    c, _ = client
    resp = c.post("/api/search",
                  data=json.dumps({"query": "speed", "kind": "function"}),
                  content_type="application/json")
    data = resp.get_json()
    assert all(r["kind"] == "function" for r in data["results"])


def test_search_limit(client):
    c, _ = client
    resp = c.post("/api/search",
                  data=json.dumps({"query": "engine", "limit": 1}),
                  content_type="application/json")
    data = resp.get_json()
    assert data["count"] <= 1


def test_search_empty_db_returns_zero(empty_client):
    resp = empty_client.post("/api/search",
                             data=json.dumps({"query": "anything"}),
                             content_type="application/json")
    assert resp.status_code == 200
    assert resp.get_json()["count"] == 0


# ---------------------------------------------------------------------------
# POST /api/find
# ---------------------------------------------------------------------------

def test_find_missing_entity(empty_client):
    resp = empty_client.post("/api/find",
                             data=json.dumps({}),
                             content_type="application/json")
    assert resp.status_code == 400
    assert b"entity" in resp.data


def test_find_returns_json(client):
    c, _ = client
    resp = c.post("/api/find",
                  data=json.dumps({"entity": "start", "relation": "callers"}),
                  content_type="application/json")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "results" in data
    assert "count" in data
    assert data["count"] > 0


def test_find_callers_of_start(client):
    c, _ = client
    resp = c.post("/api/find",
                  data=json.dumps({"entity": "start", "relation": "callers"}),
                  content_type="application/json")
    data = resp.get_json()
    names = [r["name"] for r in data["results"]]
    assert any("run" in n for n in names)


def test_find_unknown_entity_empty(client):
    c, _ = client
    resp = c.post("/api/find",
                  data=json.dumps({"entity": "nonexistent_xyz"}),
                  content_type="application/json")
    assert resp.status_code == 200
    assert resp.get_json()["count"] == 0


def test_find_all_relations(client):
    c, _ = client
    resp = c.post("/api/find",
                  data=json.dumps({"entity": "run", "relation": "all"}),
                  content_type="application/json")
    data = resp.get_json()
    assert data["count"] >= 0  # just check it doesn't error


# ---------------------------------------------------------------------------
# GET /api/graph
# ---------------------------------------------------------------------------

def test_graph_returns_nodes_and_edges(client):
    c, _ = client
    resp = c.get("/api/graph")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "nodes" in data
    assert "edges" in data


def test_graph_full_has_nodes(client):
    c, _ = client
    resp = c.get("/api/graph")
    data = resp.get_json()
    assert len(data["nodes"]) > 0


def test_graph_entity_centred(client):
    c, _ = client
    resp = c.get("/api/graph?entity=run&depth=1")
    data = resp.get_json()
    node_labels = [n["data"]["label"] for n in data["nodes"]]
    assert any("run" in lbl for lbl in node_labels)


def test_graph_node_has_required_fields(client):
    c, _ = client
    resp = c.get("/api/graph")
    data = resp.get_json()
    if data["nodes"]:
        n = data["nodes"][0]["data"]
        assert "id" in n
        assert "label" in n
        assert "kind" in n


def test_graph_edge_has_required_fields(client):
    c, _ = client
    resp = c.get("/api/graph?entity=run")
    data = resp.get_json()
    if data["edges"]:
        e = data["edges"][0]["data"]
        assert "source" in e
        assert "target" in e
        assert "label" in e


def test_graph_empty_db_returns_empty(empty_client):
    resp = empty_client.get("/api/graph")
    data = resp.get_json()
    assert data["nodes"] == []
    assert data["edges"] == []


# ---------------------------------------------------------------------------
# CLI web command help
# ---------------------------------------------------------------------------

def test_web_help():
    from click.testing import CliRunner
    from toenails.cli import main
    result = CliRunner().invoke(main, ["web", "--help"])
    assert result.exit_code == 0
    assert "--port" in result.output
    assert "--host" in result.output
