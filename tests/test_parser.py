from pathlib import Path

import pytest

from toenails.parser import SourceParser


@pytest.fixture(scope="module")
def parser():
    return SourceParser()


def test_detect_python(parser):
    assert parser.detect_language(Path("foo.py")) == "python"
    assert parser.detect_language(Path("foo.pyw")) == "python"


def test_detect_cpp(parser):
    assert parser.detect_language(Path("foo.cpp")) == "cpp"
    assert parser.detect_language(Path("foo.h")) == "cpp"
    assert parser.detect_language(Path("foo.cc")) == "cpp"


def test_detect_unknown(parser):
    assert parser.detect_language(Path("foo.js")) == "unknown"
    assert parser.detect_language(Path("foo.txt")) == "unknown"


def test_parse_python_returns_tree(parser):
    tree = parser.parse_bytes(b"def foo(): pass", "python")
    assert tree is not None
    assert tree.root_node.type == "module"


def test_parse_cpp_returns_tree(parser):
    tree = parser.parse_bytes(b"void foo() {}", "cpp")
    assert tree is not None
    assert tree.root_node.type == "translation_unit"


def test_parse_unknown_returns_none(parser):
    assert parser.parse_bytes(b"anything", "unknown") is None


def test_parse_file_python(parser, tmp_path):
    f = tmp_path / "sample.py"
    f.write_bytes(b"x = 1\n")
    lang, tree = parser.parse(f)
    assert lang == "python"
    assert tree is not None


def test_parse_file_unknown(parser, tmp_path):
    f = tmp_path / "data.json"
    f.write_bytes(b"{}")
    lang, tree = parser.parse(f)
    assert lang == "unknown"
    assert tree is None


def test_parse_tolerates_syntax_errors(parser):
    # tree-sitter always returns a partial tree even for broken code.
    tree = parser.parse_bytes(b"def (: pass", "python")
    assert tree is not None
