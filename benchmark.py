#!/usr/bin/env python3
"""IntelNV Bench — CPU/GPU benchmarking for Intel CPUs and NVIDIA GPUs.

Usage:
    python benchmark.py                 # run CPU + GPU benchmarks
    python benchmark.py --cpu           # CPU only
    python benchmark.py --gpu           # GPU only
    python benchmark.py --quick         # smaller/faster run
    python benchmark.py --json out.json # also write machine-readable results
    python benchmark.py --no-color      # disable ANSI color
"""

from __future__ import annotations

import argparse
import sys

from bench import __version__, cpu as cpu_bench, gpu as gpu_bench, report, stress, system
from bench import progress as P


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="benchmark.py",
        description="Benchmark Intel CPU and NVIDIA GPU performance.",
    )
    ap.add_argument("--cpu", action="store_true", help="run CPU benchmarks only")
    ap.add_argument("--gpu", action="store_true", help="run GPU benchmarks only")
    ap.add_argument("--quick", action="store_true", help="faster run with smaller workloads")
    ap.add_argument(
        "--stress",
        nargs="?",
        const=5.0,
        type=float,
        default=None,
        metavar="MINUTES",
        help="run a sustained stress test for MINUTES (default 5) instead of benchmarks",
    )
    ap.add_argument("--json", metavar="PATH", help="write results to a JSON file")
    ap.add_argument("--no-color", action="store_true", help="disable colored output")
    ap.add_argument("--version", action="version", version=f"IntelNV Bench {__version__}")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    # Ensure non-ASCII output (em dashes, etc.) renders on Windows consoles.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    P.init_color(use_color=not args.no_color)

    run_cpu = args.cpu or not args.gpu
    run_gpu = args.gpu or not args.cpu

    P.header(f"IntelNV Bench {__version__}")

    cpu_info = system.detect_cpu()
    gpu_info = system.detect_gpu()

    P.section("Detected hardware")
    P.info("CPU", f"{cpu_info.name}")
    P.info(
        "  cores / threads",
        f"{cpu_info.physical_cores} cores / {cpu_info.logical_cores} threads"
        + (f" @ {cpu_info.max_clock_mhz} MHz" if cpu_info.max_clock_mhz else ""),
    )
    if gpu_info.available:
        P.info("GPU", gpu_info.name)
        P.info(
            "  memory / driver",
            f"{gpu_info.memory_total_mib / 1024:.0f} GiB / driver {gpu_info.driver_version}"
            + (f" / CC {gpu_info.cuda_capability}" if gpu_info.cuda_capability else ""),
        )
    else:
        P.info("GPU", "none detected")

    # --------------------------- Stress --------------------------- #
    if args.stress is not None:
        duration_s = max(1.0, args.stress * 60.0)
        do_cpu = run_cpu and cpu_info.is_intel
        if run_cpu and not cpu_info.is_intel:
            P.warn(f"CPU vendor is '{cpu_info.vendor}', not Intel — excluding CPU from stress.")
        do_gpu = run_gpu and gpu_info.is_nvidia
        if run_gpu and gpu_info.is_nvidia:
            ok, msg = gpu_bench.gpu_available()
            if not ok:
                P.warn(f"NVIDIA GPU found but CuPy/CUDA is not usable: {msg}")
                do_gpu = False
        elif run_gpu and not gpu_info.is_nvidia:
            P.warn("No NVIDIA GPU detected — excluding GPU from stress.")

        if not do_cpu and not do_gpu:
            P.error("Nothing to stress (no Intel CPU and no usable NVIDIA GPU).")
            return 1

        P.header(f"Stress test ({args.stress:g} min)")
        result = stress.run_stress(duration_s, do_cpu, do_gpu, cpu_info, gpu_info)

        if args.json:
            payload = report.build_payload(
                cpu_info if do_cpu else None,
                gpu_info if do_gpu else None,
                None, None, 0.0, 0.0,
            )
            payload["stress"] = result
            report.save_json(args.json, payload)
            P.info("Saved JSON", args.json)
        return 0

    cpu_results = gpu_results = None
    cpu_score = gpu_score = 0.0

    # ---------------------------- CPU ---------------------------- #
    if run_cpu:
        if not cpu_info.is_intel:
            P.warn(
                f"CPU vendor is '{cpu_info.vendor}', not Intel. "
                "This tool is limited to Intel CPUs; skipping CPU benchmarks."
            )
        else:
            P.header("CPU benchmarks")
            try:
                cpu_results = cpu_bench.run_all(args.quick, cpu_info.logical_cores)
            except Exception as exc:
                P.error(f"CPU benchmark failed: {exc}")

    # ---------------------------- GPU ---------------------------- #
    if run_gpu:
        if not gpu_info.is_nvidia:
            P.warn(
                "No NVIDIA GPU detected. This tool is limited to NVIDIA GPUs; "
                "skipping GPU benchmarks."
            )
        else:
            ok, msg = gpu_bench.gpu_available()
            if not ok:
                P.warn(f"NVIDIA GPU found but CuPy/CUDA is not usable: {msg}")
                P.warn("Install with:  python -m pip install cupy-cuda12x")
            else:
                P.header("GPU benchmarks")
                try:
                    gpu_results = gpu_bench.run_all(args.quick)
                except Exception as exc:
                    P.error(f"GPU benchmark failed: {exc}")

    # --------------------------- Results --------------------------- #
    if cpu_results or gpu_results:
        P.header("Results")
        if cpu_results:
            cpu_score = report.print_results(
                f"CPU — {cpu_info.name}", cpu_results, report.CPU_REFERENCES
            )
        if gpu_results:
            gpu_score = report.print_results(
                f"GPU — {gpu_info.name}", gpu_results, report.GPU_REFERENCES
            )
        print()
    else:
        P.warn("No benchmarks were run.")
        return 1

    if args.json:
        payload = report.build_payload(
            cpu_info if cpu_results else None,
            gpu_info if gpu_results else None,
            cpu_results,
            gpu_results,
            cpu_score,
            gpu_score,
        )
        report.save_json(args.json, payload)
        P.info("Saved JSON", args.json)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)
