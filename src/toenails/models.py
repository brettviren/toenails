"""Data classes for graph entities and edges exchanged between components."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def file_id(path: str | Path) -> str:
    """Stable identifier for a file: SHA-256 of its absolute path string."""
    return hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()


def function_id(fid: str, qualified_name: str, start_line: int) -> str:
    return f"{fid}:{qualified_name}:{start_line}"


def class_id(fid: str, qualified_name: str, start_line: int) -> str:
    return f"{fid}:{qualified_name}:{start_line}"


@dataclass
class FileRecord:
    path: str           # absolute path
    rel_path: str       # path relative to project root (set by caller)
    language: str       # "python" | "cpp" | "unknown"
    mtime: float


@dataclass
class ClassRecord:
    file_id: str
    name: str
    qualified_name: str
    start_line: int
    end_line: int

    @property
    def id(self) -> str:
        return class_id(self.file_id, self.qualified_name, self.start_line)


@dataclass
class FunctionRecord:
    file_id: str
    name: str
    qualified_name: str
    start_line: int
    end_line: int
    is_method: bool
    class_id: Optional[str] = None

    @property
    def id(self) -> str:
        return function_id(self.file_id, self.qualified_name, self.start_line)


@dataclass
class CallEdge:
    caller_id: str
    callee_name: str    # as written at the call site
    call_site_line: int
    file_id: str
    callee_id: Optional[str] = None   # resolved after name resolution pass


@dataclass
class ReadEdge:
    reader_id: str
    attr_name: str
    object_expr: str    # best-effort receiver text
    site_line: int
    file_id: str


@dataclass
class WriteEdge:
    writer_id: str
    attr_name: str
    object_expr: str
    site_line: int
    file_id: str
