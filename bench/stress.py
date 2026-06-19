"""Sustained stress test: pegs every CPU core and the GPU for a tunable time.

CPU load is one single-threaded BLAS matmul loop per logical core (so all cores
saturate without oversubscription). GPU load is a continuous stream of large
matmuls. A live dashboard reports elapsed/remaining time, sustained throughput,
and real-time nvidia-smi telemetry (utilization, temperature, power, clocks).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np

from . import progress as P
from . import system


# --------------------------------------------------------------------------- #
# CPU worker (module-level so Windows "spawn" can import it).
# --------------------------------------------------------------------------- #
def _cpu_stress_worker(idx: int, counters, stop_flag, n: int, duration: float) -> None:
    rng = np.random.default_rng(1000 + idx)
    a = rng.standard_normal((n, n)).astype(np.float32)
    b = rng.standard_normal((n, n)).astype(np.float32)
    c = np.empty((n, n), dtype=np.float32)
    flop_per = 2.0 * n * n * n
    local = 0.0
    # Self-stop on time as a safety net in case the parent dies.
    hard_deadline = time.perf_counter() + duration + 2.0
    while not stop_flag.value and time.perf_counter() < hard_deadline:
        np.matmul(a, b, out=c)
        # Feed a tiny bit of the result back so the work can't be elided.
        a[0, 0] = c[0, 0] * 1e-30 + 1.0
        local += flop_per
        counters[idx] = local


def _poll_nvidia_smi() -> dict:
    raw = system._run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,temperature.gpu,power.draw,clocks.sm,memory.used",
            "--format=csv,noheader,nounits",
        ],
        timeout=4.0,
    )
    line = raw.splitlines()[0] if raw else ""
    parts = [p.strip() for p in line.split(",")] if line else []
    if len(parts) >= 5:
        return {
            "util": system._to_int(parts[0]),
            "temp": system._to_int(parts[1]),
            "power": _to_float(parts[2]),
            "clock": system._to_int(parts[3]),
            "mem_used": system._to_int(parts[4]),
        }
    return {}


def _to_float(s: str) -> float:
    try:
        return float(s)
    except (ValueError, TypeError):
        return 0.0


def _fmt_mmss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60:d}:{seconds % 60:02d}"


def _time_bar(frac: float, width: int = 28) -> str:
    filled = int(round(width * frac))
    bar = "#" * filled + "-" * (width - filled)
    return f"{P.C.GRAY}[{P.C.GREEN}{bar}{P.C.GRAY}]{P.C.RESET}"


def _setup_gpu(gpu_info):
    """Allocate GPU stress buffers; return (cp, a, b, c, n, flop_per) or None."""
    import cupy as cp

    # Pick the largest square FP32 GEMM that comfortably fits in VRAM.
    mem_mib = gpu_info.memory_total_mib or 4096
    n = 8192
    while n > 1024 and (3 * n * n * 4) / (1024 * 1024) > mem_mib * 0.5:
        n //= 2
    a = cp.random.standard_normal((n, n), dtype=cp.float32)
    b = cp.random.standard_normal((n, n), dtype=cp.float32)
    c = cp.empty((n, n), dtype=cp.float32)
    cp.matmul(a, b, out=c)
    cp.cuda.Stream.null.synchronize()
    return cp, a, b, c, n, 2.0 * n * n * n


def run_stress(duration_s: float, do_cpu: bool, do_gpu: bool, cpu_info, gpu_info) -> dict:
    workers = max(1, cpu_info.logical_cores) if do_cpu else 0
    # When stressing the GPU too, reserve one logical core to feed it — otherwise
    # the CPU workers starve the process issuing CUDA kernels and GPU util tanks.
    if do_cpu and do_gpu and workers > 1:
        workers -= 1

    # Force one BLAS thread per process so N workers map to N cores cleanly.
    # Children spawned below inherit this environment.
    if do_cpu:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[var] = "1"

    cpu_n = 1024
    counters = mp.Array("d", workers) if workers else None
    stop_flag = mp.Value("i", 0)
    procs: list[mp.Process] = []

    gpu = None
    if do_gpu:
        try:
            gpu = _setup_gpu(gpu_info)
        except Exception as exc:
            P.warn(f"GPU stress setup failed, running CPU-only: {exc}")
            gpu = None
            do_gpu = False

    P.section(f"Stress test — {_fmt_mmss(duration_s)} target")
    targets = []
    if do_cpu:
        targets.append(f"{workers} CPU threads (n={cpu_n} GEMM)")
    if gpu is not None:
        targets.append(f"GPU (n={gpu[4]} GEMM)")
    P.info("Load", "  +  ".join(targets) if targets else "nothing selected")
    P.warn("This drives hardware to 100% and raises temperatures. Ctrl+C to stop early.")
    print()

    start = time.perf_counter()
    deadline = start + duration_s

    # Launch CPU workers (they run autonomously until the stop flag / deadline).
    for i in range(workers):
        p = mp.Process(
            target=_cpu_stress_worker,
            args=(i, counters, stop_flag, cpu_n, duration_s),
            daemon=True,
        )
        p.start()
        procs.append(p)

    gpu_flop = 0.0
    peak_temp = 0
    peak_power = 0.0
    smi: dict = {}
    last_smi = 0.0
    live = P.LiveDisplay()
    interrupted = False

    # Bounded async backlog for GPU work: keep up to MAX_INFLIGHT matmuls queued
    # so the GPU stays saturated even when this feeder process is descheduled
    # under CPU contention, while capping how far ahead we count (for accuracy).
    MAX_INFLIGHT = 16
    event_ring: list = []
    ring_i = 0
    inflight = 0
    if gpu is not None:
        event_ring = [gpu[0].cuda.Event() for _ in range(MAX_INFLIGHT)]

    try:
        while True:
            now = time.perf_counter()
            if now >= deadline:
                break

            if gpu is not None:
                cp, a, b, c, n, flop_per = gpu
                # Launch matmuls for ~0.4s, keeping a bounded backlog in flight.
                # We only block when MAX_INFLIGHT kernels are already queued, so
                # the GPU never drains while we're off-CPU.
                ui_deadline = now + 0.4
                while time.perf_counter() < ui_deadline and time.perf_counter() < deadline:
                    cp.matmul(a, b, out=c)
                    if inflight == MAX_INFLIGHT:
                        event_ring[ring_i].synchronize()  # wait for slot to free
                    else:
                        inflight += 1
                    event_ring[ring_i].record()
                    ring_i = (ring_i + 1) % MAX_INFLIGHT
                    gpu_flop += flop_per
            else:
                time.sleep(0.2)

            if now - last_smi >= 1.0 and gpu is not None:
                smi = _poll_nvidia_smi()
                last_smi = now
                peak_temp = max(peak_temp, smi.get("temp", 0))
                peak_power = max(peak_power, smi.get("power", 0.0))

            elapsed = now - start
            frac = min(1.0, elapsed / duration_s)
            lines = [
                f"  {P.C.BOLD}Stress{P.C.RESET}  {_time_bar(frac)} "
                f"{frac * 100:5.1f}%   {P.C.CYAN}{_fmt_mmss(elapsed)}{P.C.RESET}"
                f" / {_fmt_mmss(duration_s)}"
                f"   {P.C.DIM}{_fmt_mmss(deadline - now)} left{P.C.RESET}"
            ]
            if do_cpu:
                cpu_gflops = (sum(counters[:]) / elapsed / 1e9) if elapsed > 0 else 0.0
                lines.append(
                    f"  {P.C.CYAN}CPU{P.C.RESET}  {workers} threads"
                    f"   {P.C.BOLD}{cpu_gflops:7.0f}{P.C.RESET} GFLOP/s sustained"
                )
            if gpu is not None:
                gpu_tflops = (gpu_flop / elapsed / 1e12) if elapsed > 0 else 0.0
                tele = ""
                if smi:
                    tele = (
                        f"   util {smi.get('util', 0):3d}%"
                        f"  {smi.get('temp', 0):3d}°C"
                        f"  {smi.get('power', 0):5.1f}W"
                        f"  {smi.get('clock', 0):5d}MHz"
                    )
                # The first ~2s overcounts (kernels queued, not yet drained).
                rate = f"{gpu_tflops:7.2f}" if elapsed >= 2.0 else "  ....."
                lines.append(
                    f"  {P.C.CYAN}GPU{P.C.RESET}  {P.C.BOLD}{rate}{P.C.RESET}"
                    f" TFLOP/s sustained{tele}"
                )
            live.render(lines)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        stop_flag.value = 1
        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        if gpu is not None:
            gpu[0].cuda.Stream.null.synchronize()
            gpu[0].get_default_memory_pool().free_all_blocks()

    elapsed = time.perf_counter() - start
    cpu_gflops = (sum(counters[:]) / elapsed / 1e9) if (do_cpu and elapsed > 0) else 0.0
    gpu_tflops = (gpu_flop / elapsed / 1e12) if (gpu is not None and elapsed > 0) else 0.0

    P.section("Stress test summary")
    P.info("Duration", f"{_fmt_mmss(elapsed)}" + (" (stopped early)" if interrupted else ""))
    if do_cpu:
        P.info("CPU sustained", f"{cpu_gflops:,.0f} GFLOP/s across {workers} threads")
    if gpu is not None:
        P.info("GPU sustained", f"{gpu_tflops:,.2f} TFLOP/s")
        if peak_temp:
            P.info("GPU peak temp", f"{peak_temp} °C")
        if peak_power:
            P.info("GPU peak power", f"{peak_power:.1f} W")
    print()

    return {
        "duration_s": round(elapsed, 1),
        "interrupted": interrupted,
        "cpu_sustained_gflops": round(cpu_gflops, 1) if do_cpu else None,
        "cpu_threads": workers if do_cpu else None,
        "gpu_sustained_tflops": round(gpu_tflops, 2) if gpu is not None else None,
        "gpu_peak_temp_c": peak_temp or None,
        "gpu_peak_power_w": round(peak_power, 1) if peak_power else None,
    }
