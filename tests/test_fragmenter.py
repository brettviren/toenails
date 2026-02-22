"""Tests for the code fragment splitter."""

import pytest

from toenails.extractor import extract
from toenails.fragmenter import Fragment, fragment_file
from toenails.models import file_id as make_fid
from toenails.parser import SourceParser

PARSER = SourceParser()
FILE_ID = make_fid("/fake/test.py")


def _run(src: bytes):
    tree = PARSER.parse_bytes(src, "python")
    classes, funcs, _, _, _ = extract(FILE_ID, tree, src, "python")
    return fragment_file(FILE_ID, src, "python", classes, funcs)


# ---------------------------------------------------------------------------
# Function fragments
# ---------------------------------------------------------------------------

def test_function_fragment_kind():
    frags = _run(b"def foo():\n    pass\n")
    func_frags = [f for f in frags if f.kind == "function"]
    assert len(func_frags) == 1
    assert func_frags[0].name == "foo"
    assert func_frags[0].qualified_name == "foo"


def test_function_fragment_lines():
    src = b"# header\ndef foo():\n    return 1\n"
    frags = _run(src)
    f = next(f for f in frags if f.kind == "function")
    assert f.start_line == 2
    assert f.end_line == 3


def test_function_fragment_text_includes_body():
    src = b"def greet(name):\n    return f'hello {name}'\n"
    frags = _run(src)
    f = next(f for f in frags if f.kind == "function")
    assert "greet" in f.text
    assert "hello" in f.text


def test_method_fragment_qualified_name():
    src = b"class Greeter:\n    def greet(self):\n        pass\n"
    frags = _run(src)
    method = next(f for f in frags if f.kind == "function")
    assert method.qualified_name == "Greeter.greet"


# ---------------------------------------------------------------------------
# Class fragments
# ---------------------------------------------------------------------------

def test_class_fragment_kind():
    src = b"class Foo:\n    x = 1\n"
    frags = _run(src)
    cls_frags = [f for f in frags if f.kind == "class"]
    assert len(cls_frags) == 1
    assert cls_frags[0].name == "Foo"


def test_class_fragment_excludes_method_body():
    src = (
        b"class Engine:\n"
        b"    speed = 0\n"
        b"    def run(self):\n"
        b"        self.speed = 100\n"
    )
    frags = _run(src)
    cls_frag = next(f for f in frags if f.kind == "class")
    # Class fragment must not include the method body.
    assert "self.speed = 100" not in cls_frag.text
    # But the class-level assignment is included.
    assert "speed = 0" in cls_frag.text


def test_class_fragment_includes_docstring():
    src = (
        b"class Foo:\n"
        b"    \"\"\"A docstring.\"\"\"\n"
        b"    def bar(self): pass\n"
    )
    frags = _run(src)
    cls_frag = next(f for f in frags if f.kind == "class")
    assert "A docstring." in cls_frag.text


def test_class_without_methods_full_fragment():
    src = b"class Config:\n    X = 1\n    Y = 2\n"
    frags = _run(src)
    cls_frag = next(f for f in frags if f.kind == "class")
    assert "X = 1" in cls_frag.text
    assert "Y = 2" in cls_frag.text


# ---------------------------------------------------------------------------
# Module fragments
# ---------------------------------------------------------------------------

def test_module_fragment_for_imports():
    src = b"import os\nimport sys\n\ndef foo(): pass\n"
    frags = _run(src)
    mod_frags = [f for f in frags if f.kind == "module"]
    assert any("import os" in f.text for f in mod_frags)


def test_module_fragment_name_is_none():
    src = b"X = 42\n"
    frags = _run(src)
    mod_frags = [f for f in frags if f.kind == "module"]
    assert all(f.name is None for f in mod_frags)


def test_no_duplicate_lines_across_kinds():
    """Every source line should appear in at most one fragment per kind."""
    src = (
        b"import os\n"
        b"class Foo:\n"
        b"    x = 1\n"
        b"    def bar(self):\n"
        b"        return self.x\n"
    )
    frags = _run(src)
    # Collect all (kind, line) pairs and ensure no (kind, line) is counted twice.
    seen: set[tuple[str, int]] = set()
    for frag in frags:
        for ln in range(frag.start_line, frag.end_line + 1):
            key = (frag.kind, ln)
            assert key not in seen, f"Line {ln} appears twice in {frag.kind} fragments"
            seen.add(key)


# ---------------------------------------------------------------------------
# Module chunk splitting
# ---------------------------------------------------------------------------

def test_large_module_block_is_chunked():
    # Build a source with many top-level assignment lines (no functions/classes).
    lines = [f"VAR_{i} = {i}" for i in range(300)]
    src = "\n".join(lines).encode()
    frags = _run(src)
    mod_frags = [f for f in frags if f.kind == "module"]
    # With 300 short lines, the block text exceeds _MAX_CHARS, so multiple chunks.
    assert len(mod_frags) > 1
    # All chunks together should cover the whole line range (minus overlap).
    all_lines_covered = set()
    for f in mod_frags:
        all_lines_covered.update(range(f.start_line, f.end_line + 1))
    assert 1 in all_lines_covered
    assert 300 in all_lines_covered
