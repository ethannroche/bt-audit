"""Compare the installed sizing function to the original full-matrix calculation.
Run with python benchmarks/sizing.py after pip install -e .
"""

import tracemalloc
from statistics import median
from time import perf_counter

import numpy as np

from bt_audit.stress import SizingRow, sizing_stress, stationary_bootstrap_indices


def reference(r):
    n = 5000
    idx = stationary_bootstrap_indices(len(r), n, np.sqrt(len(r)), np.random.default_rng(7))
    paths = r[idx]
    rows = []
    for level in (1, 2, 3):
        growth = 1 + level * paths
        ruined = growth <= 0
        growth = np.where(ruined, 0, growth)
        wealth = np.cumprod(growth, axis=1)
        peak = np.maximum.accumulate(np.column_stack([np.ones(n), wealth]), axis=1)[:, 1:]
        dd = 1 - wealth / peak
        mdd = dd.max(axis=1)
        rows.append(
            SizingRow(
                level,
                float(np.median(mdd)),
                float(np.quantile(mdd, 0.95)),
                float(np.mean(mdd >= 0.5)),
                float(np.mean(ruined.any(axis=1))),
            )
        )
    return rows


def measure(fn, r):
    tracemalloc.start()
    result = fn(r)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    times = []
    for _ in range(5):
        start = perf_counter()
        fn(r)
        times.append(perf_counter() - start)
    print(f"{fn.__name__}: {peak:,} peak traced bytes, {median(times):.4f} s median without tracing")
    return result


if __name__ == "__main__":
    data = np.random.default_rng(122).normal(0.0005, 0.01, 1000)
    before, after = measure(reference, data), measure(sizing_stress, data)
    if before != after:
        raise SystemExit("sizing summaries differ")
    print("All three leverage summaries match exactly.")
