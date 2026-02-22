"""CLI integration tests (tn-w2i.3, tn-7s8)."""

from unittest.mock import patch

import pytest
from click.testing import CliRunner

from toenails.cli import main
from toenails.embedder import StubEmbedder

DIMS = 16
_STUB = StubEmbedder(dims=DIMS)


def _stub_embedder():
    """Replacement for cli._get_embedder() that avoids loading the real model."""
    return _STUB


# ---------------------------------------------------------------------------
# Help output
# ---------------------------------------------------------------------------

def test_main_help():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "index" in result.output
    assert "find" in result.output
    assert "search" in result.output


def test_index_help():
    result = CliRunner().invoke(main, ["index", "--help"])
    assert result.exit_code == 0
    assert "--force" in result.output
    assert "--force-graph" in result.output
    assert "--force-vector" in result.output
    assert "--json" in result.output


def test_find_help():
    result = CliRunner().invoke(main, ["find", "--help"])
    assert result.exit_code == 0
    assert "--relation" in result.output
    assert "--limit" in result.output
    assert "--json" in result.output


def test_search_help():
    result = CliRunner().invoke(main, ["search", "--help"])
    assert result.exit_code == 0
    assert "--limit" in result.output
    assert "--threshold" in result.output
    assert "--kind" in result.output
    assert "--json" in result.output


# ---------------------------------------------------------------------------
# index command
# ---------------------------------------------------------------------------

def test_index_empty_dir(tmp_path):
    with patch("toenails.cli._get_embedder", _stub_embedder):
        result = CliRunner().invoke(
            main, ["--index-dir", str(tmp_path), "index", str(tmp_path)]
        )
    assert result.exit_code == 0


def test_index_python_file(tmp_path):
    src = tmp_path / "hello.py"
    src.write_bytes(b"def greet(): return 'hi'\n")
    with patch("toenails.cli._get_embedder", _stub_embedder):
        result = CliRunner().invoke(
            main, ["--index-dir", str(tmp_path), "index", str(src)]
        )
    assert result.exit_code == 0
    assert "1 file" in result.output


def test_index_json_output(tmp_path):
    import json
    src = tmp_path / "hi.py"
    src.write_bytes(b"x = 1\n")
    with patch("toenails.cli._get_embedder", _stub_embedder):
        result = CliRunner().invoke(
            main, ["--index-dir", str(tmp_path), "index", "--json", str(src)]
        )
    assert result.exit_code == 0
    lines = [l for l in result.output.strip().splitlines() if l]
    events = [json.loads(l) for l in lines]
    assert any(e["event"] == "summary" for e in events)
    assert any(e.get("event") == "file" for e in events)


def test_index_second_run_skips(tmp_path):
    src = tmp_path / "a.py"
    src.write_bytes(b"y = 2\n")
    with patch("toenails.cli._get_embedder", _stub_embedder):
        CliRunner().invoke(main, ["--index-dir", str(tmp_path), "index", str(src)])
        result = CliRunner().invoke(
            main, ["--index-dir", str(tmp_path), "index", str(src)]
        )
    assert result.exit_code == 0
    assert "skipped" in result.output


# ---------------------------------------------------------------------------
# find command
# ---------------------------------------------------------------------------

def test_find_no_results_exits_2(tmp_path):
    result = CliRunner().invoke(
        main, ["--index-dir", str(tmp_path), "find", "nonexistent_fn"]
    )
    assert result.exit_code == 2


def test_find_json_no_results(tmp_path):
    import json
    result = CliRunner().invoke(
        main, ["--index-dir", str(tmp_path), "find", "--json", "nothing"]
    )
    parsed = json.loads(result.output)
    assert parsed["count"] == 0


def test_find_after_index(tmp_path):
    src = tmp_path / "sample.py"
    src.write_bytes(
        b"def foo(): pass\ndef bar():\n    foo()\n"
    )
    with patch("toenails.cli._get_embedder", _stub_embedder):
        CliRunner().invoke(main, ["--index-dir", str(tmp_path), "index", str(src)])
    result = CliRunner().invoke(
        main, ["--index-dir", str(tmp_path), "find", "foo", "--relation", "callers"]
    )
    assert result.exit_code == 0
    assert "bar" in result.output


# ---------------------------------------------------------------------------
# search command
# ---------------------------------------------------------------------------

def test_search_no_results_exits_2(tmp_path):
    with patch("toenails.cli._get_embedder", _stub_embedder):
        result = CliRunner().invoke(
            main, ["--index-dir", str(tmp_path), "search", "anything"]
        )
    assert result.exit_code == 2


def test_search_json_no_results(tmp_path):
    import json
    with patch("toenails.cli._get_embedder", _stub_embedder):
        result = CliRunner().invoke(
            main, ["--index-dir", str(tmp_path), "search", "--json", "nothing"]
        )
    parsed = json.loads(result.output)
    assert parsed["count"] == 0


def test_search_after_index(tmp_path):
    src = tmp_path / "engine.py"
    src.write_bytes(
        b"class Engine:\n    \"\"\"Manages engine lifecycle.\"\"\"\n"
        b"    def start(self): pass\n"
    )
    with patch("toenails.cli._get_embedder", _stub_embedder):
        CliRunner().invoke(main, ["--index-dir", str(tmp_path), "index", str(src)])
        result = CliRunner().invoke(
            main, ["--index-dir", str(tmp_path), "search", "engine lifecycle"]
        )
    assert result.exit_code == 0
    assert "result" in result.output
