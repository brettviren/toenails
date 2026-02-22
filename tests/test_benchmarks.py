"""Performance benchmarks (tn-zq2.3).

Skipped unless run with ``-m slow``:

    uv run pytest -m slow tests/test_benchmarks.py -v

Generates a synthetic codebase of configurable size, measures:
  (a) full index time
  (b) incremental reindex time for a 1-file change
  (c) search latency (p50, p95 over 20 queries)
  (d) fragment count and memory footprint (RSS)
"""

import statistics
import time

import pytest

from toenails.embedder import StubEmbedder
from toenails.indexer import Indexer
from toenails.searcher import Searcher

DIMS = 16
EMBEDDER = StubEmbedder(dims=DIMS)

# Number of files in the synthetic codebase.
_N_FILES = 50
# Number of functions per file.
_FUNCS_PER_FILE = 10


def _make_file_src(file_idx: int, n_funcs: int) -> bytes:
    """Generate a realistic-looking Python source file."""
    lines = [f'"""Module {file_idx} — synthetic benchmark fixture."""', ""]
    lines.append(f"class Module{file_idx}:")
    lines.append(f'    """Class for module {file_idx}."""')
    lines.append(f"    value_{file_idx} = {file_idx}")
    lines.append("")
    for fn in range(n_funcs):
        prev = f"func_{file_idx}_{fn - 1}" if fn > 0 else "None"
        lines += [
            f"    def func_{file_idx}_{fn}(self, x):",
            f'        """Function {fn} in module {file_idx}."""',
            f"        self.value_{file_idx} = x + {fn}",
            f"        return self.value_{file_idx}",
            "",
        ]
    # A few top-level functions that call into the class.
    lines += [
        f"def run_{file_idx}():",
        f'    """Top-level runner for module {file_idx}."""',
        f"    obj = Module{file_idx}()",
        f"    obj.func_{file_idx}_0(0)",
        f"    return obj.value_{file_idx}",
        "",
    ]
    return "\n".join(lines).encode()


@pytest.fixture(scope="module")
def bench_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("bench")
    for i in range(_N_FILES):
        (root / f"module_{i:03d}.py").write_bytes(
            _make_file_src(i, _FUNCS_PER_FILE)
        )
    return root


@pytest.fixture(scope="module")
def bench_db(tmp_path_factory):
    return tmp_path_factory.mktemp("benchdb") / "toenails.db"


# ---------------------------------------------------------------------------
# (a) Full index time
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_bench_full_index_time(bench_dir, bench_db):
    idx = Indexer(bench_db, EMBEDDER)
    t0 = time.perf_counter()
    summary = idx.index_path(bench_dir)
    elapsed = time.perf_counter() - t0

    assert summary.full == _N_FILES
    assert summary.errors == 0

    # Report (not a hard assertion — just surface the number).
    print(f"\n[bench] full index: {_N_FILES} files in {elapsed:.3f}s "
          f"({elapsed / _N_FILES * 1000:.1f} ms/file)")

    # Sanity guard: should finish in reasonable time even on slow CI.
    assert elapsed < 60.0, f"full index took {elapsed:.1f}s — too slow"


# ---------------------------------------------------------------------------
# (b) Incremental reindex (1-file change)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_bench_incremental_reindex(bench_dir, bench_db):
    idx = Indexer(bench_db, EMBEDDER)
    # Ensure DB is populated first.
    idx.index_path(bench_dir)

    # Modify exactly one file.
    target = bench_dir / "module_000.py"
    target.write_bytes(_make_file_src(0, _FUNCS_PER_FILE) + b"\n# touched\n")

    t0 = time.perf_counter()
    summary = idx.index_path(bench_dir)
    elapsed = time.perf_counter() - t0

    assert summary.full == 1
    assert summary.skipped == _N_FILES - 1

    print(f"\n[bench] incremental reindex (1/{_N_FILES} changed): "
          f"{elapsed * 1000:.1f} ms")

    assert elapsed < 10.0, f"incremental reindex took {elapsed:.1f}s — too slow"


# ---------------------------------------------------------------------------
# (c) Search latency (p50, p95 over 20 queries)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_bench_search_latency(bench_dir, bench_db):
    idx = Indexer(bench_db, EMBEDDER)
    idx.index_path(bench_dir)

    searcher = Searcher(bench_db, EMBEDDER)
    queries = [f"module {i} function value" for i in range(20)]

    latencies = []
    for q in queries:
        t0 = time.perf_counter()
        searcher.search(q, limit=10)
        latencies.append(time.perf_counter() - t0)

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[int(len(latencies) * 0.95)]

    print(f"\n[bench] search latency over {len(queries)} queries: "
          f"p50={p50 * 1000:.1f}ms  p95={p95 * 1000:.1f}ms")

    # Sanity guard.
    assert p95 < 5.0, f"search p95={p95:.3f}s — too slow"


# ---------------------------------------------------------------------------
# (d) Fragment count
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_bench_fragment_count(bench_dir, bench_db):
    from toenails.vecstore import VectorStore
    idx = Indexer(bench_db, EMBEDDER)
    idx.index_path(bench_dir)

    with VectorStore(bench_db, dims=DIMS) as vs:
        count = vs.fragment_count()

    # Each file has 1 class fragment + _FUNCS_PER_FILE function fragments
    # + 1 top-level function + possible module fragments.
    min_expected = _N_FILES * (_FUNCS_PER_FILE + 1)
    assert count >= min_expected, (
        f"expected >= {min_expected} fragments, got {count}"
    )
    print(f"\n[bench] total fragments: {count} "
          f"({count / _N_FILES:.1f} per file)")
