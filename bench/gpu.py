"""GPU benchmarks for NVIDIA cards via CuPy (real CUDA kernels)."""

from __future__ import annotations

import warnings

# CuPy emits a harmless warning when CUDA_PATH is unset but the runtime is
# bundled with the wheel; silence it so it doesn't break progress-bar output.
warnings.filterwarnings("ignore", message=".*CUDA path could not be detected.*")

from .progress import ProgressBar


def _import_cupy():
    import cupy as cp  # noqa: PLC0415  (lazy import keeps CPU-only runs clean)

    return cp


def gpu_available() -> tuple[bool, str]:
    """Return (ok, message). Confirms CuPy can actually launch a kernel."""
    try:
        cp = _import_cupy()
        cp.arange(8).sum().get()
        cp.cuda.Stream.null.synchronize()
        return True, ""
    except Exception as exc:  # ImportError or CUDARuntimeError
        return False, str(exc)


def _event_time(cp, fn, reps: int, bar: ProgressBar) -> float:
    """Run fn() reps times timed with CUDA events; return best seconds."""
    start = cp.cuda.Event()
    end = cp.cuda.Event()
    best = float("inf")
    for _ in range(reps):
        start.record()
        fn()
        end.record()
        end.synchronize()
        best = min(best, cp.cuda.get_elapsed_time(start, end) / 1000.0)
        bar.update()
    return best


def _bench_gemm(cp, dtype, n: int, reps: int, label: str) -> dict:
    a = cp.random.standard_normal((n, n), dtype=cp.float32).astype(dtype)
    b = cp.random.standard_normal((n, n), dtype=cp.float32).astype(dtype)
    flop = 2.0 * n * n * n
    with ProgressBar(reps + 2, label) as bar:
        cp.matmul(a, b)
        cp.cuda.Stream.null.synchronize()
        bar.update(2)  # warmup
        best = _event_time(cp, lambda: cp.matmul(a, b), reps, bar)
        gflops = (flop / best) / 1e9
        if gflops >= 1000:
            bar.finish(f"{gflops / 1000:7.2f} TFLOPS (n={n})")
        else:
            bar.finish(f"{gflops:7.1f} GFLOPS (n={n})")
    del a, b
    cp.get_default_memory_pool().free_all_blocks()
    return {
        "metric": label.lower().replace(" ", "_"),
        "value": round(gflops, 1),
        "unit": "GFLOPS",
        "n": n,
    }


def bench_gemm_fp32(cp, quick: bool) -> dict:
    n = 6144 if quick else 8192
    return _bench_gemm(cp, cp.float32, n, 20 if quick else 40, "FP32 matmul")


def bench_gemm_fp64(cp, quick: bool) -> dict:
    n = 3072 if quick else 4096
    return _bench_gemm(cp, cp.float64, n, 10 if quick else 20, "FP64 matmul")


def bench_device_bw(cp, quick: bool) -> dict:
    # Triad a = b * s + c on large float32 arrays (device memory bandwidth).
    n = 32_000_000 if quick else 96_000_000
    a = cp.empty(n, dtype=cp.float32)
    b = cp.random.standard_normal(n, dtype=cp.float32)
    c = cp.random.standard_normal(n, dtype=cp.float32)
    s = cp.float32(1.000001)
    bytes_moved = 3 * n * 4  # 2 reads + 1 write
    reps = 20 if quick else 40

    # A single fused kernel reads b and c and writes a in one pass — no
    # temporary array, so the byte accounting (3 arrays) is accurate.
    triad_kernel = cp.ElementwiseKernel(
        "float32 b, float32 c, float32 s", "float32 a", "a = b * s + c", "triad"
    )

    def triad():
        triad_kernel(b, c, s, a)

    with ProgressBar(reps + 2, "Device mem bandwidth") as bar:
        triad()
        cp.cuda.Stream.null.synchronize()
        bar.update(2)
        best = _event_time(cp, triad, reps, bar)
        gbs = (bytes_moved / best) / 1e9
        bar.finish(f"{gbs:7.1f} GB/s")
    del a, b, c
    cp.get_default_memory_pool().free_all_blocks()
    return {"metric": "device_bandwidth", "value": round(gbs, 1), "unit": "GB/s"}


def bench_pcie_bw(cp, quick: bool) -> dict:
    import numpy as np

    n = 32_000_000 if quick else 64_000_000  # float32 -> 128 / 256 MiB
    nbytes = n * 4
    # Pinned host memory gives the true achievable PCIe rate.
    host = cp.cuda.alloc_pinned_memory(nbytes)
    h = np.frombuffer(host, dtype=np.float32, count=n)
    h[:] = np.random.default_rng(3).standard_normal(n).astype(np.float32)
    d = cp.empty(n, dtype=cp.float32)
    reps = 15 if quick else 30

    with ProgressBar((reps + 1) * 2, "PCIe H<->D transfer") as bar:
        d.set(h)
        cp.cuda.Stream.null.synchronize()
        bar.update(2)
        up = _event_time(cp, lambda: d.set(h), reps, bar)
        down = _event_time(cp, lambda: d.get(out=h), reps, bar)
        up_gbs = (nbytes / up) / 1e9
        down_gbs = (nbytes / down) / 1e9
        bar.finish(f"H2D {up_gbs:5.1f} / D2H {down_gbs:5.1f} GB/s")
    del d
    cp.get_default_memory_pool().free_all_blocks()
    return {
        "metric": "pcie_bandwidth",
        "value": round(up_gbs, 1),
        "unit": "GB/s",
        "host_to_device": round(up_gbs, 1),
        "device_to_host": round(down_gbs, 1),
    }


def run_all(quick: bool) -> list[dict]:
    cp = _import_cupy()
    results = [
        bench_gemm_fp32(cp, quick),
        bench_gemm_fp64(cp, quick),
        bench_device_bw(cp, quick),
        bench_pcie_bw(cp, quick),
    ]
    cp.get_default_memory_pool().free_all_blocks()
    return results
