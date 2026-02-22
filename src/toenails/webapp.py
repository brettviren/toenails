"""Flask web application — search, find, and graph visualization.

Covers:
  tn-vfw.1  Implement Flask web server and API

API endpoints
-------------
POST /api/search   Semantic similarity search
POST /api/find     Structural relationship query
GET  /api/graph    Graph data for Cytoscape.js (optional ?entity=NAME&depth=1)
GET  /             Serve the main UI page
"""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from toenails.embedder import SentenceTransformerEmbedder
from toenails.finder import Finder
from toenails.searcher import Searcher
from toenails.store import GraphStore


_DEFAULT_MODEL = "all-MiniLM-L6-v2"


def create_app(db_path: str | Path | None = None) -> Flask:
    """Create and configure the Flask application.

    Parameters
    ----------
    db_path:
        Path to ``toenails.db``.  Falls back to
        ``TOENAILS_INDEX_DIR/toenails.db`` then ``.toenails/toenails.db``.
    """
    app = Flask(__name__)

    # Resolve db_path once at startup.
    if db_path is None:
        index_dir = os.environ.get("TOENAILS_INDEX_DIR", ".toenails")
        db_path = Path(index_dir) / "toenails.db"
    app.config["DB_PATH"] = Path(db_path)

    # Embedder is heavy — lazy-init on first search request.
    app.config["EMBEDDER"] = None

    def _embedder() -> SentenceTransformerEmbedder:
        if app.config["EMBEDDER"] is None:
            app.config["EMBEDDER"] = SentenceTransformerEmbedder(_DEFAULT_MODEL)
        return app.config["EMBEDDER"]

    # ------------------------------------------------------------------
    # Frontend
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/graph")
    def graph_page():
        return render_template("graph.html")

    # ------------------------------------------------------------------
    # API — search
    # ------------------------------------------------------------------

    @app.route("/api/search", methods=["POST"])
    def api_search():
        body = request.get_json(force=True) or {}
        query = body.get("query", "")
        limit = int(body.get("limit", 10))
        threshold = float(body.get("threshold", 0.0))
        kind = body.get("kind", "all")

        if not query:
            return jsonify({"error": "query is required"}), 400

        try:
            searcher = Searcher(app.config["DB_PATH"], _embedder())
            data = searcher.search(query, limit=limit, threshold=threshold, kind=kind)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

        return jsonify(data)

    # ------------------------------------------------------------------
    # API — find
    # ------------------------------------------------------------------

    @app.route("/api/find", methods=["POST"])
    def api_find():
        body = request.get_json(force=True) or {}
        entity = body.get("entity", "")
        relation = body.get("relation", "all")
        limit = int(body.get("limit", 20))

        if not entity:
            return jsonify({"error": "entity is required"}), 400

        try:
            finder = Finder(app.config["DB_PATH"])
            data = finder.find(entity, relation=relation, limit=limit)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

        return jsonify(data)

    # ------------------------------------------------------------------
    # API — graph data
    # ------------------------------------------------------------------

    @app.route("/api/graph")
    def api_graph():
        entity = request.args.get("entity", "")
        depth = int(request.args.get("depth", 1))

        try:
            data = _build_graph(app.config["DB_PATH"], entity or None, depth)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

        return jsonify(data)

    return app


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def _build_graph(
    db_path: Path,
    entity: str | None,
    depth: int,
) -> dict:
    """Return Cytoscape.js ``elements`` (nodes + edges) for the graph.

    If *entity* is given, build a neighbourhood graph centred on that
    entity up to *depth* hops.  Otherwise return the full call graph
    (capped at 500 nodes to keep the browser responsive).
    """
    nodes: dict[str, dict] = {}   # id → cytoscape node dict
    edges: list[dict] = []
    seen_edges: set[tuple[str, str, str]] = set()

    _MAX_FULL = 500

    with GraphStore(db_path) as gs:
        if entity:
            _expand(gs, entity, depth, nodes, edges, seen_edges)
        else:
            # Full graph: dump all functions and call edges.
            rows = gs._conn.execute(
                "SELECT id, qualified_name, is_method FROM nodes_function LIMIT ?",
                (_MAX_FULL,)
            ).fetchall()
            for row in rows:
                _add_node(nodes, row["id"], row["qualified_name"],
                          "method" if row["is_method"] else "function")

            edge_rows = gs._conn.execute(
                "SELECT caller_id, callee_id, callee_name FROM edges_calls "
                "WHERE callee_id IS NOT NULL LIMIT ?",
                (_MAX_FULL,)
            ).fetchall()
            for row in edge_rows:
                _add_edge(edges, seen_edges,
                          row["caller_id"], row["callee_id"],
                          row["callee_name"], "calls")

    return {"nodes": list(nodes.values()), "edges": edges}


def _expand(
    gs: GraphStore,
    entity: str,
    depth: int,
    nodes: dict,
    edges: list,
    seen_edges: set,
) -> None:
    """Recursively expand callers/callees of *entity* up to *depth* hops."""
    if depth < 0:
        return

    # Callers
    for row in gs.callers(entity):
        src_id = _node_id(row["caller"])
        tgt_id = _node_id(entity)
        _add_node(nodes, src_id, row["caller"], "function")
        _add_node(nodes, tgt_id, entity, "function")
        _add_edge(edges, seen_edges, src_id, tgt_id, row["callee"], "calls")
        if depth > 0:
            _expand(gs, row["caller"], depth - 1, nodes, edges, seen_edges)

    # Callees
    for row in gs.callees(entity):
        src_id = _node_id(entity)
        tgt_id = _node_id(row["callee"])
        _add_node(nodes, src_id, entity, "function")
        _add_node(nodes, tgt_id, row["callee"], "function")
        _add_edge(edges, seen_edges, src_id, tgt_id, row["callee"], "calls")
        if depth > 0:
            _expand(gs, row["callee"], depth - 1, nodes, edges, seen_edges)


def _node_id(name: str) -> str:
    """Stable node ID: replace dots and spaces with underscores."""
    return name.replace(".", "_").replace(" ", "_")


def _add_node(nodes: dict, nid: str, label: str, kind: str) -> None:
    if nid not in nodes:
        nodes[nid] = {"data": {"id": nid, "label": label, "kind": kind}}


def _add_edge(
    edges: list,
    seen: set,
    src: str,
    tgt: str,
    label: str,
    kind: str,
) -> None:
    key = (src, tgt, kind)
    if key not in seen:
        seen.add(key)
        edges.append({"data": {
            "id": f"{src}__{tgt}__{kind}",
            "source": src,
            "target": tgt,
            "label": label,
            "kind": kind,
        }})
