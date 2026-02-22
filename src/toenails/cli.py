"""Toenails CLI — hybrid AST and semantic search tool."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import click

from toenails.embedder import SentenceTransformerEmbedder
from toenails.finder import Finder
from toenails.indexer import Indexer
from toenails.output import (
    format_find_json,
    format_find_text,
    format_search_json,
    format_search_text,
)
from toenails.searcher import Searcher
from toenails.tui import results_to_items, run_browser
from toenails.webapp import create_app


_DEFAULT_INDEX_DIR = ".toenails"
_DEFAULT_MODEL = "all-MiniLM-L6-v2"


def _resolve_db(index_dir: str | None) -> Path:
    base = Path(index_dir) if index_dir else Path(_DEFAULT_INDEX_DIR)
    base.mkdir(parents=True, exist_ok=True)
    return base / "toenails.db"


def _get_embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(_DEFAULT_MODEL)


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group()
@click.option(
    "--index-dir",
    envvar="TOENAILS_INDEX_DIR",
    default=None,
    metavar="PATH",
    help="Override the index storage directory.",
)
@click.pass_context
def main(ctx, index_dir):
    """Hybrid AST and semantic search tool for source code."""
    ctx.ensure_object(dict)
    ctx.obj["index_dir"] = index_dir


# ---------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------

@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--force", is_flag=True, help="Reindex all files.")
@click.option("--force-graph", is_flag=True, help="Reindex structural graph for all files.")
@click.option("--force-vector", is_flag=True, help="Reindex vector embeddings for all files.")
@click.option("--exclude", multiple=True, metavar="GLOB", help="Skip paths matching glob (repeatable).")
@click.option("--json", "json_output", is_flag=True, help="Emit progress as JSON lines.")
@click.pass_context
def index(ctx, path, force, force_graph, force_vector, exclude, json_output):
    """Walk PATH and update the index."""
    import json as _json

    db_path = _resolve_db(ctx.obj["index_dir"])
    embedder = _get_embedder()

    t0 = time.monotonic()

    if not json_output:
        click.echo(f"indexing {path} ...", err=True)

    def on_progress(result):
        if json_output:
            click.echo(_json.dumps({
                "event": "file",
                "path": result.path,
                "action": result.action,
                "reason": result.reason,
                "ok": result.ok,
                **({"error": result.error} if result.error else {}),
            }))
        else:
            tag = result.action if result.ok else "error"
            reason = result.reason if result.ok else result.error
            click.echo(f"  [{tag:<8}]  {result.path} ({reason})", err=True)

    idx = Indexer(db_path, embedder, on_progress=on_progress)
    try:
        summary = idx.index_path(
            path,
            force=force,
            force_graph=force_graph,
            force_vector=force_vector,
            exclude=tuple(exclude),
        )
    except Exception as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)

    elapsed = time.monotonic() - t0

    if json_output:
        click.echo(_json.dumps({
            "event": "summary",
            "indexed": summary.full + summary.graph + summary.vector,
            "skipped": summary.skipped,
            "deleted": summary.deleted,
            "errors": summary.errors,
            "elapsed_s": round(elapsed, 3),
        }))
    else:
        parts = []
        if summary.full:
            parts.append(f"{summary.full} full")
        if summary.graph:
            parts.append(f"{summary.graph} graph-only")
        if summary.vector:
            parts.append(f"{summary.vector} vector-only")
        if summary.skipped:
            parts.append(f"{summary.skipped} skipped")
        if summary.deleted:
            parts.append(f"{summary.deleted} removed")
        detail = ", ".join(parts) if parts else "nothing changed"
        click.echo(
            f"indexed {summary.total} file(s) ({detail}) in {elapsed:.1f}s"
        )

    if summary.errors:
        sys.exit(1)


# ---------------------------------------------------------------------------
# find
# ---------------------------------------------------------------------------

@main.command()
@click.argument("entity")
@click.option(
    "--relation",
    type=click.Choice(["callers", "callees", "readers", "writers", "all"]),
    default="all",
    show_default=True,
    help="Relationship direction to query.",
)
@click.option("--limit", default=20, show_default=True, help="Maximum number of results.")
@click.option("--json", "json_output", is_flag=True, help="Machine-readable output.")
@click.option("--tui", "tui_mode", is_flag=True, help="Browse results in interactive TUI.")
@click.pass_context
def find(ctx, entity, relation, limit, json_output, tui_mode):
    """Query structural relationships for ENTITY."""
    db_path = _resolve_db(ctx.obj["index_dir"])
    finder = Finder(db_path)

    try:
        data = finder.find(entity, relation=relation, limit=limit)
    except Exception as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)

    if tui_mode:
        items = results_to_items(data["results"], mode="find")
        if not items:
            click.echo("no results", err=True)
            sys.exit(2)
        run_browser(items, title=f"find: {entity}")
        return

    if json_output:
        click.echo(format_find_json(data))
    else:
        click.echo(format_find_text(data))

    if data["count"] == 0:
        sys.exit(2)


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

@main.command()
@click.argument("query")
@click.option("--limit", default=10, show_default=True, help="Maximum number of results.")
@click.option("--threshold", default=0.0, show_default=True, metavar="SCORE",
              help="Minimum similarity score (0.0–1.0).")
@click.option(
    "--kind",
    type=click.Choice(["function", "class", "module", "all"]),
    default="all",
    show_default=True,
    help="Restrict results to this fragment kind.",
)
@click.option("--json", "json_output", is_flag=True, help="Machine-readable output.")
@click.option("--tui", "tui_mode", is_flag=True, help="Browse results in interactive TUI.")
@click.pass_context
def search(ctx, query, limit, threshold, kind, json_output, tui_mode):
    """Semantic similarity search for QUERY."""
    db_path = _resolve_db(ctx.obj["index_dir"])
    embedder = _get_embedder()
    searcher = Searcher(db_path, embedder)

    try:
        data = searcher.search(query, limit=limit, threshold=threshold, kind=kind)
    except Exception as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)

    if tui_mode:
        items = results_to_items(data["results"], mode="search")
        if not items:
            click.echo("no results", err=True)
            sys.exit(2)
        run_browser(items, title=f"search: {query}")
        return

    if json_output:
        click.echo(format_search_json(data))
    else:
        click.echo(format_search_text(data))

    if data["count"] == 0:
        sys.exit(2)


# ---------------------------------------------------------------------------
# web
# ---------------------------------------------------------------------------

@main.command()
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host.")
@click.option("--port", default=5000, show_default=True, help="Bind port.")
@click.option("--debug", is_flag=True, help="Run Flask in debug mode.")
@click.pass_context
def web(ctx, host, port, debug):
    """Launch the web UI and API server."""
    db_path = _resolve_db(ctx.obj["index_dir"])
    app = create_app(db_path=db_path)
    click.echo(f"serving at http://{host}:{port}  (db: {db_path})")
    app.run(host=host, port=port, debug=debug)
