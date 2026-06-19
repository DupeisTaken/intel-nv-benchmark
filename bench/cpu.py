"""CPU benchmarks for Intel processors (numpy BLAS + pure-Python scalar tests).

This module deliberately avoids importing cupy so that multiprocessing worker
children stay lightweight and fast to spawn.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .progress import ProgressBar


# --------------------------------------------------------------------------- #
# Worker for the multi-core test. Must be a module-level function so that the
# Windows "spawn" start method can pickle/re-import it.
# --------------------------------------------------------------------------- #
def _scalar_worker(iterations: int) -> float:
    """A tight integer/float arithmetic loop. Returns ops performed."""
    acc = 0.0
    x = 1.000001
    for i in range(iterations):
        acc += x * x - x + (i & 0xFF)
        x = acc * 1e-9 + 1.000001
    # 4 float ops + 1 int op per iteration, roughly.
    return acc if acc != 12345.6789 else acc  # prevent the loop being optimized away


def _time_scalar(iterations: int) -> tuple[float, float]:
    """Run the scalar loop, returning (seconds, mops)."""
    t0 = time.perf_counter()
    _scalar_worker(iterations)
    dt = time.perf_counter() - t0
    ops = iterations * 5  # ~5 arithmetic ops per iteration
    return dt, (ops / dt) / 1e6


def bench_single_core(quick: bool) -> dict:
    iters = 4_000_000 if quick else 16_000_000
    reps = 3 if quick else 5
    best_mops = 0.0
    with ProgressBar(reps, "Single-core scalar") as bar:
        for _ in range(reps):
            _, mops = _time_scalar(iters)
            best_mops = max(best_mops, mops)
            bar.update()
        bar.finish(f"{best_mops:7.1f} Mops/s (1 thread)")
    return {"metric": "single_core_mops", "value": round(best_mops, 1), "unit": "Mops/s"}


def bench_multi_core(quick: bool, logical_cores: int) -> dict:
    iters = 4_000_000 if quick else 16_000_000
    workers = max(1, logical_cores)
    # Establish a single-thread baseline (best of a couple of runs).
    base = max(_time_scalar(iters)[1] for _ in range(2))

    with ProgressBar(workers + 1, f"Multi-core ({workers} threads)") as bar:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            # Warm up: force every worker process to spawn before we time, so
            # process-creation cost is excluded from the throughput measurement.
            list(ex.map(_scalar_worker, [50_000] * workers))
            bar.update()
            t0 = time.perf_counter()
            futures = [ex.submit(_time_scalar, iters) for _ in range(workers)]
            for fut in futures:
                fut.result()
                bar.update()
            wall = time.perf_counter() - t0
        # Aggregate throughput: total ops across all workers / wall-clock time.
        agg_mops = (workers * iters * 5 / wall) / 1e6
        scaling = agg_mops / base if base else 0.0
        bar.finish(f"{agg_mops:7.1f} Mops/s  ({scaling:4.1f}x scaling)")
    return {
        "metric": "multi_core_mops",
        "value": round(agg_mops, 1),
        "unit": "Mops/s",
        "scaling": round(scaling, 2),
        "threads": workers,
    }


def _bench_gemm(dtype, n: int, reps: int, label: str) -> dict:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n)).astype(dtype)
    b = rng.standard_normal((n, n)).astype(dtype)
    flop = 2.0 * n * n * n
    best_gflops = 0.0
    with ProgressBar(reps + 1, label) as bar:
        np.dot(a, b)  # warmup (BLAS thread spin-up, cache priming)
        bar.update()
        for _ in range(reps):
            t0 = time.perf_counter()
            np.dot(a, b)
            dt = time.perf_counter() - t0
            best_gflops = max(best_gflops, (flop / dt) / 1e9)
            bar.update()
        bar.finish(f"{best_gflops:7.1f} GFLOPS  (n={n})")
    return {
        "metric": label.lower().replace(" ", "_"),
        "value": round(best_gflops, 1),
        "unit": "GFLOPS",
        "n": n,
    }


def bench_gemm_fp64(quick: bool) -> dict:
    n = 2048 if quick else 3072
    return _bench_gemm(np.float64, n, 3 if quick else 5, "FP64 matmul")


def bench_gemm_fp32(quick: bool) -> dict:
    n = 3072 if quick else 4096
    return _bench_gemm(np.float32, n, 3 if quick else 5, "FP32 matmul")


def bench_memory_bw(quick: bool) -> dict:
    # STREAM-like triad: a = b * s + c on large float64 arrays.
    n = 16_000_000 if quick else 48_000_000
    a = np.empty(n, dtype=np.float64)
    b = np.random.default_rng(1).standard_normal(n)
    c = np.random.default_rng(2).standard_normal(n)
    s = np.float64(1.000001)
    bytes_moved = 3 * n * 8  # 2 reads + 1 write
    reps = 5 if quick else 10
    best_gbs = 0.0
    with ProgressBar(reps + 1, "Memory bandwidth") as bar:
        np.multiply(b, s, out=a)
        np.add(a, c, out=a)  # warmup
        bar.update()
        for _ in range(reps):
            t0 = time.perf_counter()
            np.multiply(b, s, out=a)
            np.add(a, c, out=a)
            dt = time.perf_counter() - t0
            best_gbs = max(best_gbs, (bytes_moved / dt) / 1e9)
            bar.update()
        bar.finish(f"{best_gbs:7.1f} GB/s")
    return {"metric": "memory_bandwidth", "value": round(best_gbs, 1), "unit": "GB/s"}


def run_all(quick: bool, logical_cores: int) -> list[dict]:
    results = [
        bench_single_core(quick),
        bench_multi_core(quick, logical_cores),
        bench_gemm_fp32(quick),
        bench_gemm_fp64(quick),
        bench_memory_bw(quick),
    ]
    return results
