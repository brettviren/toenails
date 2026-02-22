"""Output formatters for find and search results.

Covers:
  tn-7s8.3  Text output formatter
  tn-7s8.4  JSON output formatter

Snippet truncation rules (per tn-k25.4 spec):
  Text mode: up to 3 lines, trailing '...' if truncated.
  JSON mode:  up to 10 lines, trailing '\\n...' if truncated.
"""

from __future__ import annotations

import json


# ---------------------------------------------------------------------------
# Snippet helpers
# ---------------------------------------------------------------------------

def _truncate_snippet(text: str, max_lines: int, ellipsis: str) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    return "\n".join(lines[:max_lines]) + ellipsis


def _text_snippet(text: str) -> str:
    return _truncate_snippet(text, 3, "\n    ...")


def _json_snippet(text: str) -> str:
    return _truncate_snippet(text, 10, "\n...")


# ---------------------------------------------------------------------------
# find — text
# ---------------------------------------------------------------------------

def format_find_text(data: dict) -> str:
    """Format find results as human-readable text.

    *data* is the dict returned by :meth:`~toenails.finder.Finder.find`.
    """
    entity = data["query"]["entity"]
    relation = data["query"]["relation"]
    results = data["results"]
    count = data["count"]

    lines: list[str] = []

    if not results:
        lines.append(f"no results for {entity!r} (relation={relation})")
        return "\n".join(lines)

    # Group by relation type for a cleaner display.
    groups: dict[str, list[dict]] = {}
    for r in results:
        groups.setdefault(r["relation"], []).append(r)

    for rel, rows in groups.items():
        lines.append(f"{rel}s of {entity}")
        for row in rows:
            lines.append(f"  {row['file']}:{row['line']:<6} {row['name']}")
        lines.append("")

    lines.append(f"{count} result(s)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# find — JSON
# ---------------------------------------------------------------------------

def format_find_json(data: dict) -> str:
    """Format find results as a JSON string."""
    return json.dumps(data, indent=2)


# ---------------------------------------------------------------------------
# search — text
# ---------------------------------------------------------------------------

def format_search_text(data: dict) -> str:
    """Format search results as human-readable text.

    *data* is the dict returned by :meth:`~toenails.searcher.Searcher.search`.
    """
    results = data["results"]
    count = data["count"]

    lines: list[str] = []

    if not results:
        lines.append(f"no results for {data['query']!r}")
        return "\n".join(lines)

    for r in results:
        score = r["score"]
        file_ = r["file_id"]   # VectorStore returns file_id; resolved by CLI
        start = r["start_line"]
        end = r["end_line"]
        kind = r["kind"]
        name = r.get("name") or ""
        snippet = r.get("snippet", "")

        header = f"[{score:.2f}] {file_}:{start}-{end}  {kind}  {name}"
        lines.append(header)
        if snippet:
            for sline in _text_snippet(snippet).splitlines():
                lines.append(f"       {sline}")
        lines.append("")

    lines.append(f"{count} result(s)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# search — JSON
# ---------------------------------------------------------------------------

def format_search_json(data: dict) -> str:
    """Format search results as a JSON string.

    Snippets are truncated to 10 lines in JSON mode.
    """
    out = dict(data)
    out["results"] = [
        {**r, "snippet": _json_snippet(r.get("snippet", ""))}
        for r in data["results"]
    ]
    return json.dumps(out, indent=2)
