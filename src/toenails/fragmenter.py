"""Code fragment splitter — divides source files into embeddable chunks.

Strategy (spec: tn-k25.1):

* **function** fragment — full source of one function/method (decorators through
  last line of body).  Nested functions each get their own fragment too.
* **class** fragment — class header, class-level docstring, and class-level
  variable assignments only.  Method bodies are excluded (they appear as
  function fragments).
* **module** fragment — any remaining top-level lines (imports, constants,
  module docstring, bare statements).  Split at ~2000 chars with ~2-line
  overlap between consecutive chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from toenails.models import ClassRecord, FunctionRecord

# Approximate character limit for a single embeddable fragment (~512 tokens).
_MAX_CHARS = 2000
# Number of lines of overlap between consecutive module chunks.
_OVERLAP_LINES = 2


@dataclass
class Fragment:
    file_id: str
    start_line: int         # 1-based, inclusive
    end_line: int           # 1-based, inclusive
    kind: str               # "function" | "class" | "module"
    name: Optional[str]     # None for anonymous module chunks
    qualified_name: Optional[str]
    language: str
    text: str               # raw source text of the fragment


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fragment_file(
    file_id: str,
    source: bytes,
    language: str,
    classes: list[ClassRecord],
    functions: list[FunctionRecord],
) -> list[Fragment]:
    """Return all fragments for a single source file.

    *classes* and *functions* should come directly from
    ``toenails.extractor.extract()``.
    """
    lines = source.decode("utf-8", errors="replace").splitlines()
    total_lines = len(lines)
    fragments: list[Fragment] = []
    covered: set[int] = set()   # 1-based line numbers already in a fragment

    # ------------------------------------------------------------------
    # 1. Function fragments
    # ------------------------------------------------------------------
    for func in functions:
        text = _join_lines(lines, func.start_line, func.end_line)
        fragments.append(Fragment(
            file_id=file_id,
            start_line=func.start_line,
            end_line=func.end_line,
            kind="function",
            name=func.name,
            qualified_name=func.qualified_name,
            language=language,
            text=text,
        ))
        covered.update(range(func.start_line, func.end_line + 1))

    # ------------------------------------------------------------------
    # 2. Class fragments (header + docstring + class-level vars only)
    # ------------------------------------------------------------------
    for cls in classes:
        # End the class fragment just before its first direct method so that
        # method bodies are not duplicated (they appear in function fragments).
        direct_methods = [
            f for f in functions
            if f.class_id == cls.id and f.is_method
        ]
        if direct_methods:
            first_method_start = min(f.start_line for f in direct_methods)
            cls_end = first_method_start - 1
        else:
            cls_end = cls.end_line

        text = _join_lines(lines, cls.start_line, cls_end)
        if text.strip():
            fragments.append(Fragment(
                file_id=file_id,
                start_line=cls.start_line,
                end_line=cls_end,
                kind="class",
                name=cls.name,
                qualified_name=cls.qualified_name,
                language=language,
                text=text,
            ))
        covered.update(range(cls.start_line, cls_end + 1))

    # ------------------------------------------------------------------
    # 3. Module fragments — lines not covered by any function/class fragment
    # ------------------------------------------------------------------
    uncovered = [ln for ln in range(1, total_lines + 1) if ln not in covered]
    for block_start, block_end in _contiguous_blocks(uncovered):
        block_lines = lines[block_start - 1 : block_end]
        for frag_lines, frag_start in _chunk_lines(block_lines, block_start):
            text = "\n".join(frag_lines)
            if not text.strip():
                continue
            fragments.append(Fragment(
                file_id=file_id,
                start_line=frag_start,
                end_line=frag_start + len(frag_lines) - 1,
                kind="module",
                name=None,
                qualified_name=None,
                language=language,
                text=text,
            ))

    return fragments


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _join_lines(lines: list[str], start: int, end: int) -> str:
    """Return source text for 1-based line range [start, end]."""
    return "\n".join(lines[start - 1 : end])


def _contiguous_blocks(line_nos: list[int]) -> list[tuple[int, int]]:
    """Group a sorted list of line numbers into (start, end) contiguous runs."""
    if not line_nos:
        return []
    blocks: list[tuple[int, int]] = []
    start = prev = line_nos[0]
    for ln in line_nos[1:]:
        if ln == prev + 1:
            prev = ln
        else:
            blocks.append((start, prev))
            start = prev = ln
    blocks.append((start, prev))
    return blocks


def _chunk_lines(
    lines: list[str],
    first_line_no: int,
) -> list[tuple[list[str], int]]:
    """Split *lines* into chunks of at most _MAX_CHARS.

    Returns a list of ``(chunk_lines, start_line_no)`` pairs.
    Consecutive chunks share up to _OVERLAP_LINES lines of context.
    """
    chunks: list[tuple[list[str], int]] = []
    chunk: list[str] = []
    chunk_start = first_line_no

    for i, line in enumerate(lines):
        chunk.append(line)
        if len("\n".join(chunk)) >= _MAX_CHARS:
            chunks.append((list(chunk), chunk_start))
            # Start the next chunk with a small overlap.
            overlap = chunk[-_OVERLAP_LINES:] if len(chunk) >= _OVERLAP_LINES else chunk[:]
            chunk_start = first_line_no + i - len(overlap) + 1
            chunk = list(overlap)

    if chunk:
        chunks.append((chunk, chunk_start))

    return chunks
