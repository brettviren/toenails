"""AST extraction of code entities and graph edges from tree-sitter parse trees.

Supports Python and C++ (the grammars bundled with the package).

Extraction results
------------------
- ClassRecord     – class definitions
- FunctionRecord  – function / method definitions
- CallEdge        – function calls (caller → callee)
- ReadEdge        – attribute reads  (reader → object.attr)
- WriteEdge       – attribute writes (writer → object.attr)
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from tree_sitter import Node, Tree

from toenails.models import (
    CallEdge,
    ClassRecord,
    FunctionRecord,
    ReadEdge,
    WriteEdge,
    class_id as make_class_id,
    function_id as make_function_id,
)


# ---------------------------------------------------------------------------
# Internal context threaded through the recursive walk
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class _Ctx:
    file_id: str
    source: bytes
    class_name: Optional[str] = None
    class_id: Optional[str] = None
    function_name: Optional[str] = None
    function_id: Optional[str] = None
    # True when descending into the *function expression* of a call node.
    # Suppresses attribute-read recording so that `obj.method()` is captured
    # only as a call edge, not also as a spurious read edge.
    in_call_func: bool = False


def _text(node: Node, source: bytes) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

ExtractionResult = tuple[
    list[ClassRecord],
    list[FunctionRecord],
    list[CallEdge],
    list[ReadEdge],
    list[WriteEdge],
]


def extract(file_id: str, tree: Tree, source: bytes, language: str) -> ExtractionResult:
    """Walk *tree* and return all entities and edges found in the file.

    Parameters
    ----------
    file_id:  stable identifier for the source file (SHA-256 of absolute path)
    tree:     tree-sitter parse tree
    source:   raw source bytes (used for text extraction)
    language: "python" | "cpp"
    """
    classes: list[ClassRecord] = []
    functions: list[FunctionRecord] = []
    calls: list[CallEdge] = []
    reads: list[ReadEdge] = []
    writes: list[WriteEdge] = []

    ctx = _Ctx(file_id=file_id, source=source)

    if language == "python":
        _walk_python(tree.root_node, ctx, classes, functions, calls, reads, writes)
    elif language == "cpp":
        _walk_cpp(tree.root_node, ctx, classes, functions, calls, reads, writes)

    return classes, functions, calls, reads, writes


# ---------------------------------------------------------------------------
# Python walker
# ---------------------------------------------------------------------------

def _walk_python(
    node: Node,
    ctx: _Ctx,
    classes: list[ClassRecord],
    functions: list[FunctionRecord],
    calls: list[CallEdge],
    reads: list[ReadEdge],
    writes: list[WriteEdge],
) -> None:
    src = ctx.source

    if node.type == "decorated_definition":
        # Unwrap the decoration – the last named child is the actual definition.
        for child in node.named_children:
            if child.type in ("function_definition", "class_definition"):
                _walk_python(child, ctx, classes, functions, calls, reads, writes)
        return

    if node.type == "function_definition":
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        name = _text(name_node, src)
        # Use the enclosing function scope (more specific) before the class scope.
        # is_method is only True when directly inside a class body, not inside
        # a nested function that happens to be inside a class.
        if ctx.function_name is not None:
            qualified = f"{ctx.function_name}.{name}"
            is_method = False
            class_id_ref = None
        elif ctx.class_name is not None:
            qualified = f"{ctx.class_name}.{name}"
            is_method = True
            class_id_ref = ctx.class_id
        else:
            qualified = name
            is_method = False
            class_id_ref = None
        start = node.start_point[0] + 1
        end = node.end_point[0] + 1
        fid = make_function_id(ctx.file_id, qualified, start)

        functions.append(FunctionRecord(
            file_id=ctx.file_id,
            name=name,
            qualified_name=qualified,
            start_line=start,
            end_line=end,
            is_method=is_method,
            class_id=class_id_ref,
        ))

        child_ctx = dataclasses.replace(
            ctx,
            function_name=qualified,
            function_id=fid,
            in_call_func=False,
        )
        for child in node.children:
            _walk_python(child, child_ctx, classes, functions, calls, reads, writes)
        return

    if node.type == "class_definition":
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        name = _text(name_node, src)
        start = node.start_point[0] + 1
        end = node.end_point[0] + 1
        cid = make_class_id(ctx.file_id, name, start)

        classes.append(ClassRecord(
            file_id=ctx.file_id,
            name=name,
            qualified_name=name,
            start_line=start,
            end_line=end,
        ))

        child_ctx = dataclasses.replace(
            ctx,
            class_name=name,
            class_id=cid,
            in_call_func=False,
        )
        for child in node.children:
            _walk_python(child, child_ctx, classes, functions, calls, reads, writes)
        return

    if node.type == "call":
        func_child = node.child_by_field_name("function")
        if ctx.function_id is not None and func_child is not None:
            calls.append(CallEdge(
                caller_id=ctx.function_id,
                callee_name=_text(func_child, src),
                call_site_line=node.start_point[0] + 1,
                file_id=ctx.file_id,
            ))
        # Walk function expression with in_call_func=True (suppress read recording).
        # Walk argument list normally so nested calls/reads inside args are captured.
        for child in node.children:
            if func_child is not None and child.id == func_child.id:
                _walk_python(
                    child,
                    dataclasses.replace(ctx, in_call_func=True),
                    classes, functions, calls, reads, writes,
                )
            else:
                _walk_python(child, ctx, classes, functions, calls, reads, writes)
        return

    if node.type == "assignment":
        left = node.child_by_field_name("left")
        if left is not None and left.type == "attribute" and ctx.function_id is not None:
            obj = left.child_by_field_name("object")
            attr = left.child_by_field_name("attribute")
            if obj is not None and attr is not None:
                writes.append(WriteEdge(
                    writer_id=ctx.function_id,
                    attr_name=_text(attr, src),
                    object_expr=_text(obj, src),
                    site_line=node.start_point[0] + 1,
                    file_id=ctx.file_id,
                ))
        # Walk all children (both LHS and RHS) to capture calls in RHS.
        # The LHS attribute is recorded above; walking it again is harmless
        # because `in_call_func` is False and attribute nodes inside an
        # assignment LHS are not attribute *reads*.
        for child in node.children:
            if left is not None and child.id == left.id:
                # Skip the LHS to avoid recording it as a read.
                continue
            _walk_python(child, ctx, classes, functions, calls, reads, writes)
        return

    if node.type == "attribute":
        obj = node.child_by_field_name("object")
        attr = node.child_by_field_name("attribute")
        if ctx.function_id is not None and not ctx.in_call_func:
            if obj is not None and attr is not None:
                reads.append(ReadEdge(
                    reader_id=ctx.function_id,
                    attr_name=_text(attr, src),
                    object_expr=_text(obj, src),
                    site_line=node.start_point[0] + 1,
                    file_id=ctx.file_id,
                ))
        # Always recurse into the object with in_call_func reset.
        # This ensures chained reads like `self._log.write()` still record
        # the `self._log` read even though `.write` is the call target.
        if obj is not None:
            _walk_python(
                obj,
                dataclasses.replace(ctx, in_call_func=False),
                classes, functions, calls, reads, writes,
            )
        return

    # Default: recurse into all children.
    for child in node.children:
        _walk_python(child, ctx, classes, functions, calls, reads, writes)


# ---------------------------------------------------------------------------
# C++ walker (best-effort, covers common patterns)
# ---------------------------------------------------------------------------

def _walk_cpp(
    node: Node,
    ctx: _Ctx,
    classes: list[ClassRecord],
    functions: list[FunctionRecord],
    calls: list[CallEdge],
    reads: list[ReadEdge],
    writes: list[WriteEdge],
) -> None:
    src = ctx.source

    if node.type in ("function_definition",):
        # C++ function_definition has a declarator child containing the name.
        declarator = node.child_by_field_name("declarator")
        name = _cpp_declarator_name(declarator, src) if declarator else None
        if name:
            qualified = f"{ctx.class_name}::{name}" if ctx.class_name else name
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            fid = make_function_id(ctx.file_id, qualified, start)

            functions.append(FunctionRecord(
                file_id=ctx.file_id,
                name=name,
                qualified_name=qualified,
                start_line=start,
                end_line=end,
                is_method=ctx.class_name is not None,
                class_id=ctx.class_id,
            ))

            child_ctx = dataclasses.replace(
                ctx,
                function_name=qualified,
                function_id=fid,
                in_call_func=False,
            )
            for child in node.children:
                _walk_cpp(child, child_ctx, classes, functions, calls, reads, writes)
            return

    if node.type in ("class_specifier", "struct_specifier"):
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            name = _text(name_node, src)
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            cid = make_class_id(ctx.file_id, name, start)
            classes.append(ClassRecord(
                file_id=ctx.file_id,
                name=name,
                qualified_name=name,
                start_line=start,
                end_line=end,
            ))
            child_ctx = dataclasses.replace(ctx, class_name=name, class_id=cid)
            for child in node.children:
                _walk_cpp(child, child_ctx, classes, functions, calls, reads, writes)
            return

    if node.type == "call_expression":
        func_child = node.child_by_field_name("function")
        if ctx.function_id is not None and func_child is not None:
            calls.append(CallEdge(
                caller_id=ctx.function_id,
                callee_name=_text(func_child, src),
                call_site_line=node.start_point[0] + 1,
                file_id=ctx.file_id,
            ))
        for child in node.children:
            if func_child is not None and child.id == func_child.id:
                _walk_cpp(
                    child,
                    dataclasses.replace(ctx, in_call_func=True),
                    classes, functions, calls, reads, writes,
                )
            else:
                _walk_cpp(child, ctx, classes, functions, calls, reads, writes)
        return

    if node.type == "field_expression":
        # obj.field or obj->field
        if ctx.function_id is not None and not ctx.in_call_func:
            obj = node.child_by_field_name("argument")
            field_node = node.child_by_field_name("field")
            if obj is not None and field_node is not None:
                reads.append(ReadEdge(
                    reader_id=ctx.function_id,
                    attr_name=_text(field_node, src),
                    object_expr=_text(obj, src),
                    site_line=node.start_point[0] + 1,
                    file_id=ctx.file_id,
                ))
        return

    if node.type == "assignment_expression":
        left = node.child_by_field_name("left")
        if left is not None and left.type == "field_expression" and ctx.function_id is not None:
            obj = left.child_by_field_name("argument")
            field_node = left.child_by_field_name("field")
            if obj is not None and field_node is not None:
                writes.append(WriteEdge(
                    writer_id=ctx.function_id,
                    attr_name=_text(field_node, src),
                    object_expr=_text(obj, src),
                    site_line=node.start_point[0] + 1,
                    file_id=ctx.file_id,
                ))
        for child in node.children:
            if left is not None and child.id == left.id:
                continue
            _walk_cpp(child, ctx, classes, functions, calls, reads, writes)
        return

    for child in node.children:
        _walk_cpp(child, ctx, classes, functions, calls, reads, writes)


def _cpp_declarator_name(node: Node, source: bytes) -> Optional[str]:
    """Recursively unwrap a C++ declarator to find the function name."""
    if node.type == "identifier":
        return _text(node, source)
    if node.type in ("function_declarator", "pointer_declarator",
                     "reference_declarator", "qualified_identifier"):
        inner = node.child_by_field_name("declarator")
        if inner:
            return _cpp_declarator_name(inner, source)
        # qualified_identifier: try the name field
        name_node = node.child_by_field_name("name")
        if name_node:
            return _text(name_node, source)
    return None
