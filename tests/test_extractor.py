"""Tests for the AST entity and edge extractor."""

import pytest

from toenails.extractor import extract
from toenails.models import file_id as make_fid
from toenails.parser import SourceParser

PARSER = SourceParser()
FILE_ID = make_fid("/fake/test.py")


def _extract_py(src: bytes):
    tree = PARSER.parse_bytes(src, "python")
    return extract(FILE_ID, tree, src, "python")


# ---------------------------------------------------------------------------
# Class extraction
# ---------------------------------------------------------------------------

def test_extracts_class():
    classes, _, _, _, _ = _extract_py(b"class Foo:\n    pass\n")
    assert len(classes) == 1
    assert classes[0].name == "Foo"
    assert classes[0].qualified_name == "Foo"
    assert classes[0].start_line == 1


def test_extracts_multiple_classes():
    src = b"class A:\n    pass\nclass B:\n    pass\n"
    classes, _, _, _, _ = _extract_py(src)
    names = {c.name for c in classes}
    assert names == {"A", "B"}


# ---------------------------------------------------------------------------
# Function extraction
# ---------------------------------------------------------------------------

def test_extracts_top_level_function():
    _, funcs, _, _, _ = _extract_py(b"def foo(x, y):\n    return x + y\n")
    assert len(funcs) == 1
    assert funcs[0].name == "foo"
    assert funcs[0].qualified_name == "foo"
    assert funcs[0].is_method is False
    assert funcs[0].class_id is None


def test_extracts_method():
    src = b"class Bar:\n    def baz(self):\n        pass\n"
    classes, funcs, _, _, _ = _extract_py(src)
    assert len(funcs) == 1
    f = funcs[0]
    assert f.name == "baz"
    assert f.qualified_name == "Bar.baz"
    assert f.is_method is True
    assert f.class_id == classes[0].id


def test_extracts_decorated_function():
    src = b"@decorator\ndef foo():\n    pass\n"
    _, funcs, _, _, _ = _extract_py(src)
    assert any(f.name == "foo" for f in funcs)


def test_extracts_nested_function():
    src = b"def outer():\n    def inner():\n        pass\n"
    _, funcs, _, _, _ = _extract_py(src)
    names = {f.qualified_name for f in funcs}
    assert "outer" in names
    assert "outer.inner" in names


# ---------------------------------------------------------------------------
# Call edge extraction
# ---------------------------------------------------------------------------

def test_extracts_simple_call():
    src = b"def foo():\n    bar()\n"
    _, _, calls, _, _ = _extract_py(src)
    assert any(c.callee_name == "bar" for c in calls)


def test_call_edge_has_correct_caller():
    src = b"def foo():\n    bar()\n"
    _, funcs, calls, _, _ = _extract_py(src)
    foo = next(f for f in funcs if f.name == "foo")
    assert all(c.caller_id == foo.id for c in calls)


def test_extracts_method_call():
    src = b"def foo():\n    self.helper()\n"
    _, _, calls, _, _ = _extract_py(src)
    assert any("helper" in c.callee_name for c in calls)


def test_no_call_edges_outside_function():
    # Top-level calls are not inside any function — not recorded.
    src = b"bar()\n"
    _, _, calls, _, _ = _extract_py(src)
    assert len(calls) == 0


# ---------------------------------------------------------------------------
# Read / Write edge extraction
# ---------------------------------------------------------------------------

def test_extracts_attribute_read():
    src = b"def foo(self):\n    x = self.value\n"
    _, _, _, reads, _ = _extract_py(src)
    assert any(r.attr_name == "value" and r.object_expr == "self" for r in reads)


def test_extracts_attribute_write():
    src = b"def foo(self):\n    self.count = 0\n"
    _, _, _, _, writes = _extract_py(src)
    assert any(w.attr_name == "count" and w.object_expr == "self" for w in writes)


def test_method_call_not_recorded_as_read():
    # `self.helper()` should produce a call edge, NOT a read edge for `helper`.
    src = b"def foo(self):\n    self.helper()\n"
    _, _, calls, reads, _ = _extract_py(src)
    assert any("helper" in c.callee_name for c in calls)
    assert not any(r.attr_name == "helper" for r in reads)


# ---------------------------------------------------------------------------
# C++ (smoke tests)
# ---------------------------------------------------------------------------

FILE_ID_CPP = make_fid("/fake/test.cpp")


def _extract_cpp(src: bytes):
    tree = PARSER.parse_bytes(src, "cpp")
    return extract(FILE_ID_CPP, tree, src, "cpp")


def test_cpp_extracts_function():
    src = b"void foo() { bar(); }\n"
    _, funcs, _, _, _ = _extract_cpp(src)
    assert any(f.name == "foo" for f in funcs)


def test_cpp_extracts_class():
    src = b"class Baz { public: void method() {} };\n"
    classes, funcs, _, _, _ = _extract_cpp(src)
    assert any(c.name == "Baz" for c in classes)


def test_cpp_extracts_call():
    src = b"void foo() { bar(); }\n"
    _, _, calls, _, _ = _extract_cpp(src)
    assert any("bar" in c.callee_name for c in calls)
