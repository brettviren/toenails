"""Incremental index orchestrator.

Covers:
  tn-46g.3  Implement incremental index orchestrator

The ``Indexer`` walks a directory tree, decides per-file whether a full,
graph-only, or vector-only (re)index is needed, and delegates to the
appropriate sub-components.  Progress is reported via an optional callback.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from toenails.embedder import Embedder
from toenails.extractor import extract
from toenails.fragmenter import fragment_file
from toenails.models import FileRecord, file_id as make_file_id
from toenails.parser import SourceParser
from toenails.store import GraphStore
from toenails.tracker import ChangeTracker
from toenails.vecstore import VectorStore


# ---------------------------------------------------------------------------
# Action constants
# ---------------------------------------------------------------------------

ACTION_FULL = "full"
ACTION_GRAPH = "graph"
ACTION_VECTOR = "vector"
ACTION_SKIP = "skip"


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class FileResult:
    """Outcome for a single file processed by the indexer."""

    path: str
    action: str          # one of the ACTION_* constants
    reason: str
    ok: bool = True
    error: Optional[str] = None


@dataclass
class IndexSummary:
    """Aggregate result of an index run."""

    total: int = 0
    full: int = 0
    graph: int = 0
    vector: int = 0
    skipped: int = 0
    deleted: int = 0
    errors: int = 0
    results: list[FileResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Decision function
# ---------------------------------------------------------------------------

def _decide(
    state: Optional[dict],
    current_hash: str,
    *,
    force: bool,
    force_graph: bool,
    force_vector: bool,
) -> tuple[str, str]:
    """Return ``(action, reason)`` for a file."""
    if state is None:
        return ACTION_FULL, "new_file"
    if force or (force_graph and force_vector):
        return ACTION_FULL, "forced"
    if force_graph:
        return ACTION_GRAPH, "forced_graph"
    if force_vector:
        return ACTION_VECTOR, "forced_vector"
    if current_hash != state["content_hash"]:
        return ACTION_FULL, "content_changed"
    return ACTION_SKIP, "content_unchanged"


# ---------------------------------------------------------------------------
# Indexer
# ---------------------------------------------------------------------------

class Indexer:
    """Orchestrates incremental indexing of a source tree.

    Parameters
    ----------
    db_path:
        Path to ``toenails.db`` (shared by all sub-components).
    embedder:
        An :class:`~toenails.embedder.Embedder` implementation.
    parser:
        A :class:`~toenails.parser.SourceParser` (shared across calls).
    on_progress:
        Optional callback receiving a :class:`FileResult` after each file.
    """

    def __init__(
        self,
        db_path: str | Path,
        embedder: Embedder,
        *,
        parser: Optional[SourceParser] = None,
        on_progress: Optional[Callable[[FileResult], None]] = None,
    ) -> None:
        self._db_path = Path(db_path)
        self._embedder = embedder
        self._parser = parser or SourceParser()
        self._on_progress = on_progress

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def index_path(
        self,
        root: str | Path,
        *,
        force: bool = False,
        force_graph: bool = False,
        force_vector: bool = False,
        exclude: tuple[str, ...] = (),
    ) -> IndexSummary:
        """Index *root* (file or directory) and return a summary."""
        root = Path(root).resolve()
        files = list(self._collect_files(root, exclude))

        summary = IndexSummary()

        with (
            ChangeTracker(self._db_path) as tracker,
            GraphStore(self._db_path) as gstore,
            VectorStore(self._db_path, dims=self._embedder.dimensions) as vstore,
        ):
            # Process live files.
            for path in files:
                result = self._process_file(
                    path, tracker, gstore, vstore,
                    force=force, force_graph=force_graph, force_vector=force_vector,
                )
                summary.total += 1
                if not result.ok:
                    summary.errors += 1
                elif result.action == ACTION_FULL:
                    summary.full += 1
                elif result.action == ACTION_GRAPH:
                    summary.graph += 1
                elif result.action == ACTION_VECTOR:
                    summary.vector += 1
                else:
                    summary.skipped += 1
                summary.results.append(result)
                if self._on_progress:
                    self._on_progress(result)

            # Remove stale entries (files that were tracked but no longer exist).
            live = {str(p) for p in files}
            for tracked_path in tracker.list_all_paths():
                if tracked_path not in live:
                    self._remove_file(tracked_path, tracker, gstore, vstore)
                    summary.deleted += 1
                    result = FileResult(path=tracked_path, action="deleted",
                                        reason="file_removed")
                    summary.results.append(result)
                    if self._on_progress:
                        self._on_progress(result)

        return summary

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _collect_files(
        self, root: Path, exclude: tuple[str, ...]
    ):
        """Yield paths of source files under *root* that should be indexed."""
        if root.is_file():
            lang = self._parser.detect_language(root)
            if lang != "unknown":
                yield root
            return

        exclude_set = set(exclude)
        for dirpath, dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            # Skip excluded directory names in-place.
            dirnames[:] = [
                d for d in dirnames
                if d not in exclude_set and not d.startswith(".")
            ]
            for fname in filenames:
                fpath = dp / fname
                lang = self._parser.detect_language(fpath)
                if lang != "unknown":
                    yield fpath

    def _process_file(
        self,
        path: Path,
        tracker: ChangeTracker,
        gstore: GraphStore,
        vstore: VectorStore,
        *,
        force: bool,
        force_graph: bool,
        force_vector: bool,
    ) -> FileResult:
        path_str = str(path)
        try:
            mtime = path.stat().st_mtime
            current_hash = ChangeTracker.hash_file(path)
            state = tracker.get_state(path_str)
            action, reason = _decide(
                state, current_hash,
                force=force, force_graph=force_graph, force_vector=force_vector,
            )

            if action == ACTION_SKIP:
                return FileResult(path=path_str, action=action, reason=reason)

            language, tree = self._parser.parse(path)
            if tree is None:
                return FileResult(
                    path=path_str, action=action, reason=reason,
                    ok=False, error="parse_failed",
                )

            fid = make_file_id(path_str)
            source = path.read_bytes()

            classes, funcs, calls, reads, writes = extract(
                fid, tree, source, language
            )

            if action == ACTION_FULL:
                file_rec = FileRecord(
                    path=path_str,
                    rel_path=path.name,
                    language=language,
                    mtime=mtime,
                )
                gstore.index_file(file_rec, classes, funcs, calls, reads, writes)
                # Re-embed everything.
                vstore.delete_by_file(fid)
                frags = fragment_file(fid, source, language, classes, funcs)
                if frags:
                    vecs = self._embedder.embed_batch([f.text for f in frags])
                    vstore.add_fragments(frags, vecs)
                tracker.upsert(
                    path_str, mtime, current_hash,
                    graph_indexed=True, vector_indexed=True,
                )

            elif action == ACTION_GRAPH:
                gstore.reindex_graph_only(fid, mtime, classes, funcs, calls, reads, writes)
                tracker.mark_graph_indexed(path_str)

            elif action == ACTION_VECTOR:
                vstore.delete_by_file(fid)
                frags = fragment_file(fid, source, language, classes, funcs)
                if frags:
                    vecs = self._embedder.embed_batch([f.text for f in frags])
                    vstore.add_fragments(frags, vecs)
                tracker.mark_vector_indexed(path_str)

            return FileResult(path=path_str, action=action, reason=reason)

        except Exception as exc:  # noqa: BLE001
            return FileResult(
                path=path_str, action="error", reason="exception",
                ok=False, error=str(exc),
            )

    @staticmethod
    def _remove_file(
        path_str: str,
        tracker: ChangeTracker,
        gstore: GraphStore,
        vstore: VectorStore,
    ) -> None:
        from toenails.models import file_id as make_fid
        fid = make_fid(path_str)
        gstore.delete_file(fid)
        vstore.delete_by_file(fid)
        tracker.remove_file(path_str)
