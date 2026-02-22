"""Language detection and tree-sitter parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import tree_sitter_cpp
import tree_sitter_python
from tree_sitter import Language, Parser as _TSParser, Tree

_LANG_OBJECTS: dict[str, Language] = {
    "python": Language(tree_sitter_python.language()),
    "cpp": Language(tree_sitter_cpp.language()),
}

_EXT_MAP: dict[str, str] = {
    ".py": "python",
    ".pyw": "python",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".c": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
}


class SourceParser:
    """Parse source files using tree-sitter. One instance per process is sufficient."""

    def __init__(self) -> None:
        self._parsers: dict[str, _TSParser] = {
            lang: _TSParser(lang_obj)
            for lang, lang_obj in _LANG_OBJECTS.items()
        }

    @staticmethod
    def detect_language(path: Path) -> str:
        """Return the language name for *path*, or 'unknown'."""
        return _EXT_MAP.get(path.suffix.lower(), "unknown")

    def parse(self, path: Path) -> tuple[str, Optional[Tree]]:
        """Return ``(language, tree)``. *tree* is ``None`` for unknown languages.

        Parse errors are tolerated: tree-sitter always returns a partial tree
        even when ``tree.root_node.has_error`` is True.
        """
        language = self.detect_language(path)
        if language == "unknown":
            return language, None
        source = path.read_bytes()
        tree = self._parsers[language].parse(source)
        return language, tree

    def parse_bytes(self, source: bytes, language: str) -> Optional[Tree]:
        """Parse *source* bytes directly (useful for tests)."""
        parser = self._parsers.get(language)
        if parser is None:
            return None
        return parser.parse(source)
