"""Tests for text and JSON output formatters (tn-7s8.3, tn-7s8.4)."""

import json

import pytest

from toenails.output import (
    format_find_json,
    format_find_text,
    format_search_json,
    format_search_text,
    _text_snippet,
    _json_snippet,
)


# ---------------------------------------------------------------------------
# Snippet helpers
# ---------------------------------------------------------------------------

def test_text_snippet_short_unchanged():
    src = "line1\nline2"
    assert _text_snippet(src) == src


def test_text_snippet_truncates_at_3():
    src = "a\nb\nc\nd\ne"
    result = _text_snippet(src)
    assert "d" not in result
    assert "..." in result


def test_json_snippet_truncates_at_10():
    src = "\n".join(f"line{i}" for i in range(15))
    result = _json_snippet(src)
    assert "line10" not in result
    assert "..." in result


def test_json_snippet_short_unchanged():
    src = "a\nb"
    assert _json_snippet(src) == src


# ---------------------------------------------------------------------------
# format_find_text
# ---------------------------------------------------------------------------

_FIND_DATA_CALLERS = {
    "query": {"entity": "Engine.start", "relation": "callers"},
    "results": [
        {"relation": "caller", "file": "src/main.py", "line": 42, "name": "run"},
        {"relation": "caller", "file": "src/worker.py", "line": 17, "name": "Worker.execute"},
    ],
    "count": 2,
}

_FIND_DATA_EMPTY = {
    "query": {"entity": "ghost", "relation": "all"},
    "results": [],
    "count": 0,
}


def test_find_text_shows_entity(capsys):
    result = format_find_text(_FIND_DATA_CALLERS)
    assert "Engine.start" in result


def test_find_text_shows_file_and_line():
    result = format_find_text(_FIND_DATA_CALLERS)
    assert "src/main.py" in result
    assert "42" in result


def test_find_text_shows_caller_name():
    result = format_find_text(_FIND_DATA_CALLERS)
    assert "run" in result
    assert "Worker.execute" in result


def test_find_text_shows_count():
    result = format_find_text(_FIND_DATA_CALLERS)
    assert "2 result" in result


def test_find_text_empty_says_no_results():
    result = format_find_text(_FIND_DATA_EMPTY)
    assert "no results" in result


def test_find_text_groups_by_relation():
    data = {
        "query": {"entity": "foo", "relation": "all"},
        "results": [
            {"relation": "caller", "file": "a.py", "line": 1, "name": "bar"},
            {"relation": "callee", "file": "b.py", "line": 2, "name": "baz"},
        ],
        "count": 2,
    }
    result = format_find_text(data)
    assert "callers" in result
    assert "callees" in result


# ---------------------------------------------------------------------------
# format_find_json
# ---------------------------------------------------------------------------

def test_find_json_is_valid_json():
    result = format_find_json(_FIND_DATA_CALLERS)
    parsed = json.loads(result)
    assert parsed["count"] == 2


def test_find_json_contains_query():
    result = format_find_json(_FIND_DATA_CALLERS)
    parsed = json.loads(result)
    assert parsed["query"]["entity"] == "Engine.start"


def test_find_json_contains_results():
    result = format_find_json(_FIND_DATA_CALLERS)
    parsed = json.loads(result)
    assert len(parsed["results"]) == 2


# ---------------------------------------------------------------------------
# format_search_text
# ---------------------------------------------------------------------------

_SEARCH_DATA = {
    "query": "connection pool",
    "results": [
        {
            "score": 0.91,
            "file_id": "src/db.py",
            "start_line": 10,
            "end_line": 45,
            "kind": "function",
            "name": "connect_pool",
            "qualified_name": "connect_pool",
            "snippet": "def connect_pool():\n    pass",
            "language": "python",
        }
    ],
    "count": 1,
}

_SEARCH_DATA_EMPTY = {
    "query": "nothing",
    "results": [],
    "count": 0,
}


def test_search_text_shows_score():
    result = format_search_text(_SEARCH_DATA)
    assert "0.91" in result


def test_search_text_shows_file():
    result = format_search_text(_SEARCH_DATA)
    assert "src/db.py" in result


def test_search_text_shows_kind_and_name():
    result = format_search_text(_SEARCH_DATA)
    assert "function" in result
    assert "connect_pool" in result


def test_search_text_shows_snippet():
    result = format_search_text(_SEARCH_DATA)
    assert "def connect_pool" in result


def test_search_text_shows_count():
    result = format_search_text(_SEARCH_DATA)
    assert "1 result" in result


def test_search_text_empty_says_no_results():
    result = format_search_text(_SEARCH_DATA_EMPTY)
    assert "no results" in result


def test_search_text_snippet_truncated():
    long_snippet = "\n".join(f"line{i}" for i in range(20))
    data = {
        "query": "x",
        "results": [{
            **_SEARCH_DATA["results"][0],
            "snippet": long_snippet,
        }],
        "count": 1,
    }
    result = format_search_text(data)
    assert "..." in result
    assert "line10" not in result


# ---------------------------------------------------------------------------
# format_search_json
# ---------------------------------------------------------------------------

def test_search_json_is_valid_json():
    result = format_search_json(_SEARCH_DATA)
    parsed = json.loads(result)
    assert parsed["count"] == 1


def test_search_json_contains_query():
    result = format_search_json(_SEARCH_DATA)
    parsed = json.loads(result)
    assert parsed["query"] == "connection pool"


def test_search_json_snippet_in_result():
    result = format_search_json(_SEARCH_DATA)
    parsed = json.loads(result)
    assert "snippet" in parsed["results"][0]


def test_search_json_snippet_truncated_at_10():
    long_snippet = "\n".join(f"line{i}" for i in range(20))
    data = {
        "query": "x",
        "results": [{**_SEARCH_DATA["results"][0], "snippet": long_snippet}],
        "count": 1,
    }
    result = format_search_json(data)
    parsed = json.loads(result)
    snip = parsed["results"][0]["snippet"]
    assert "line10" not in snip
    assert "..." in snip
