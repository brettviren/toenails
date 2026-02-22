"""Interactive TUI result browser using Textual.

Covers:
  tn-1kg.1  Implement TUI result browser
  tn-1kg.2  Integrate TUI with search and find backends

Layout
------
┌─ toenails ──────────────────────────────────────────────────┐
│ Filter: [_________________________]                          │
├──────────────────────────┬──────────────────────────────────┤
│  src/foo.py:42   run()   │ 40: def run():                   │
│  src/bar.py:17   Worker  │ 41:   ...                        │
│  ...                     │ 42:   self.loop.start()  ←       │
│                          │                                  │
├──────────────────────────┴──────────────────────────────────┤
│ ↑/↓ navigate   Enter open in $EDITOR   Esc quit             │
└─────────────────────────────────────────────────────────────┘

Data model
----------
Results from Finder and Searcher are normalised into ``TuiItem`` before
being handed to the app so the browser stays decoupled from the backends.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Input, Label, ListItem, ListView, Static


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class TuiItem:
    """Normalised result row shown in the browser."""

    label: str       # text shown in the list
    file: str        # absolute or relative file path
    line: int        # line number (1-based) for editor jump
    preview: str     # text shown in the preview pane


def results_to_items(results: list[dict], mode: str = "search") -> list[TuiItem]:
    """Convert Finder or Searcher result dicts to ``TuiItem`` objects.

    Parameters
    ----------
    results:
        The ``data["results"]`` list from :class:`~toenails.finder.Finder`
        or :class:`~toenails.searcher.Searcher`.
    mode:
        ``"search"`` (Searcher output) or ``"find"`` (Finder output).
    """
    items: list[TuiItem] = []
    for r in results:
        if mode == "search":
            file_ = r.get("file_id", "")
            start = r.get("start_line", 1)
            name = r.get("name") or r.get("kind", "")
            score = r.get("score", 0.0)
            snippet = r.get("snippet", "")
            label = f"[{score:.2f}] {file_}:{start}  {name}"
            items.append(TuiItem(label=label, file=file_, line=start,
                                 preview=snippet or label))
        else:  # find
            file_ = r.get("file", "")
            line = r.get("line", 1)
            name = r.get("name", "")
            rel = r.get("relation", "")
            label = f"[{rel}] {file_}:{line}  {name}"
            items.append(TuiItem(label=label, file=file_, line=line,
                                 preview=label))
    return items


# ---------------------------------------------------------------------------
# Fuzzy match helper
# ---------------------------------------------------------------------------

def _fuzzy_match(pattern: str, text: str) -> bool:
    """Return True if every character of *pattern* appears in order in *text*.

    Case-insensitive.  Empty pattern matches everything.
    """
    if not pattern:
        return True
    it = iter(text.lower())
    return all(ch in it for ch in pattern.lower())


# ---------------------------------------------------------------------------
# Textual App
# ---------------------------------------------------------------------------

class ResultBrowser(App[Optional[TuiItem]]):
    """Textual TUI app for browsing search/find results.

    Returns the selected :class:`TuiItem` (or ``None`` if the user quit
    without selecting) when the app exits.
    """

    CSS = """
    Screen {
        layout: vertical;
    }

    #filter-input {
        dock: top;
        height: 3;
        border: solid $accent;
    }

    #main {
        height: 1fr;
    }

    #result-list {
        width: 1fr;
        border: solid $primary;
    }

    #preview {
        width: 1fr;
        border: solid $secondary;
        padding: 0 1;
        overflow-y: auto;
    }

    Footer {
        dock: bottom;
    }
    """

    BINDINGS = [
        Binding("escape", "quit", "Quit"),
        Binding("enter", "open_in_editor", "Open in $EDITOR", show=True),
        Binding("ctrl+c", "quit", "Quit", show=False),
    ]

    def __init__(self, items: list[TuiItem], title: str = "toenails") -> None:
        super().__init__()
        self._all_items = items
        self._visible: list[TuiItem] = list(items)
        self._selected: Optional[TuiItem] = None
        self.title = title

    # ------------------------------------------------------------------
    # Composition
    # ------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Input(placeholder="Filter results…", id="filter-input")
        with Horizontal(id="main"):
            yield ListView(id="result-list")
            yield Static("", id="preview", markup=False)
        yield Footer()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_mount(self) -> None:
        self._repopulate(self._all_items)
        # Focus the filter input on start.
        self.query_one("#filter-input", Input).focus()

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def on_input_changed(self, event: Input.Changed) -> None:
        pattern = event.value
        filtered = [it for it in self._all_items if _fuzzy_match(pattern, it.label)]
        self._repopulate(filtered)

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.item is None:
            return
        idx = getattr(event.item, "_tui_index", None)
        if idx is None or idx >= len(self._visible):
            return
        item = self._visible[idx]
        self._selected = item
        self.query_one("#preview", Static).update(item.preview)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def action_quit(self) -> None:
        self.exit(None)

    def action_open_in_editor(self) -> None:
        if self._selected is None:
            return
        editor = os.environ.get("EDITOR", "vi")
        file_ = self._selected.file
        line = self._selected.line
        # Build editor command; most editors support +<line> syntax.
        with self.suspend():
            subprocess.run([editor, f"+{line}", file_], check=False)  # noqa: S603

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _repopulate(self, items: list[TuiItem]) -> None:
        """Replace the list contents with *items*."""
        self._visible = items
        lv = self.query_one("#result-list", ListView)
        lv.clear()
        for idx, item in enumerate(items):
            li = ListItem(Label(item.label, markup=False))
            li._tui_index = idx  # type: ignore[attr-defined]
            lv.append(li)
        # Clear preview when list is repopulated.
        self.query_one("#preview", Static).update(
            items[0].preview if items else ""
        )
        self._selected = items[0] if items else None


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def run_browser(
    items: list[TuiItem],
    title: str = "toenails",
) -> Optional[TuiItem]:
    """Launch the TUI browser and return the selected item (or None)."""
    app = ResultBrowser(items, title=title)
    return app.run()
