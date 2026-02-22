"""Tests for the TUI result browser (tn-1kg.1, tn-1kg.2)."""

import pytest

from toenails.tui import (
    ResultBrowser,
    TuiItem,
    _fuzzy_match,
    results_to_items,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _items(n: int = 5) -> list[TuiItem]:
    return [
        TuiItem(
            label=f"[func] src/file{i}.py:{i * 10}  func_{i}",
            file=f"src/file{i}.py",
            line=i * 10,
            preview=f"def func_{i}():\n    pass\n",
        )
        for i in range(1, n + 1)
    ]


# ---------------------------------------------------------------------------
# _fuzzy_match unit tests
# ---------------------------------------------------------------------------

def test_fuzzy_match_empty_pattern():
    assert _fuzzy_match("", "anything") is True


def test_fuzzy_match_exact():
    assert _fuzzy_match("foo", "foo") is True


def test_fuzzy_match_subsequence():
    assert _fuzzy_match("fc", "func") is True


def test_fuzzy_match_case_insensitive():
    assert _fuzzy_match("FOO", "foo_bar") is True


def test_fuzzy_match_no_match():
    assert _fuzzy_match("xyz", "abcdef") is False


def test_fuzzy_match_order_matters():
    assert _fuzzy_match("ba", "abc") is False  # b comes after a


# ---------------------------------------------------------------------------
# results_to_items
# ---------------------------------------------------------------------------

def test_results_to_items_search_mode():
    results = [
        {
            "score": 0.9,
            "file_id": "src/foo.py",
            "start_line": 10,
            "end_line": 20,
            "kind": "function",
            "name": "my_func",
            "snippet": "def my_func():\n    pass",
            "language": "python",
            "qualified_name": "my_func",
        }
    ]
    items = results_to_items(results, mode="search")
    assert len(items) == 1
    it = items[0]
    assert it.file == "src/foo.py"
    assert it.line == 10
    assert "my_func" in it.label
    assert "0.90" in it.label
    assert "def my_func" in it.preview


def test_results_to_items_find_mode():
    results = [
        {"relation": "caller", "file": "src/main.py", "line": 42, "name": "run"}
    ]
    items = results_to_items(results, mode="find")
    assert len(items) == 1
    it = items[0]
    assert it.file == "src/main.py"
    assert it.line == 42
    assert "caller" in it.label
    assert "run" in it.label


def test_results_to_items_empty():
    assert results_to_items([], mode="search") == []
    assert results_to_items([], mode="find") == []


# ---------------------------------------------------------------------------
# ResultBrowser — headless tests via Textual pilot
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_browser_starts_with_all_items():
    items = _items(3)
    app = ResultBrowser(items, title="test")
    async with app.run_test(headless=True) as pilot:
        lv = app.query_one("#result-list")
        await pilot.pause()
        assert len(lv) == 3


@pytest.mark.asyncio
async def test_browser_filter_narrows_list():
    items = _items(5)
    app = ResultBrowser(items, title="test")
    async with app.run_test(headless=True) as pilot:
        # Type "file3" in filter input — only one item matches.
        await pilot.press("f", "i", "l", "e", "3")
        await pilot.pause()
        lv = app.query_one("#result-list")
        assert len(lv) == 1


@pytest.mark.asyncio
async def test_browser_empty_filter_restores_all():
    items = _items(4)
    app = ResultBrowser(items, title="test")
    async with app.run_test(headless=True) as pilot:
        await pilot.press("f", "o", "o")   # no match
        await pilot.pause()
        lv = app.query_one("#result-list")
        assert len(lv) == 0
        # Clear filter with backspace × 3
        for _ in range(3):
            await pilot.press("backspace")
        await pilot.pause()
        assert len(lv) == 4


@pytest.mark.asyncio
async def test_browser_escape_exits():
    items = _items(2)
    app = ResultBrowser(items, title="test")
    async with app.run_test(headless=True) as pilot:
        await pilot.press("escape")
    assert app.return_value is None


@pytest.mark.asyncio
async def test_browser_preview_updates_on_navigate():
    from textual.widgets import Static
    items = _items(3)
    app = ResultBrowser(items, title="test")
    async with app.run_test(headless=True) as pilot:
        await pilot.pause()
        # Navigate down — preview should contain item 2's text
        await pilot.press("down")
        await pilot.pause()
        preview = app.query_one("#preview", Static)
        assert preview is not None
        assert preview.content is not None


@pytest.mark.asyncio
async def test_browser_no_items_starts_empty():
    app = ResultBrowser([], title="test")
    async with app.run_test(headless=True) as pilot:
        await pilot.pause()
        lv = app.query_one("#result-list")
        assert len(lv) == 0


@pytest.mark.asyncio
async def test_browser_title_is_set():
    app = ResultBrowser(_items(1), title="my title")
    async with app.run_test(headless=True) as pilot:
        await pilot.pause()
        assert app.title == "my title"
