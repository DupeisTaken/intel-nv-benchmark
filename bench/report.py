"""Result formatting, composite scoring, and JSON export."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from . import progress as P

# Reference baselines for the composite index. A score of 1000 == reference.
# These are rough "solid modern part" anchors, not records; the index is a
# transparent ratio against them, documented in the README.
CPU_REFERENCES = {
    "single_core_mops": 60.0,      # Mops/s, one thread
    "multi_core_mops": 600.0,      # Mops/s, all threads
    "fp32_matmul": 400.0,          # GFLOPS
    "fp64_matmul": 200.0,          # GFLOPS
    "memory_bandwidth": 12.0,      # GB/s, single-threaded STREAM-triad
}
GPU_REFERENCES = {
    "fp32_matmul": 15000.0,        # GFLOPS
    "fp64_matmul": 400.0,          # GFLOPS
    "device_bandwidth": 400.0,     # GB/s
    "pcie_bandwidth": 12.0,        # GB/s
}


def _geomean_index(results: list[dict], refs: dict[str, float]) -> float:
    ratios = []
    for r in results:
        ref = refs.get(r["metric"])
        if ref and r["value"] > 0:
            ratios.append(r["value"] / ref)
    if not ratios:
        return 0.0
    prod = 1.0
    for x in ratios:
        prod *= x
    geo = prod ** (1.0 / len(ratios))
    return geo * 1000.0


def print_results(title: str, results: list[dict], refs: dict[str, float]) -> float:
    P.section(title)
    for r in results:
        val = r["value"]
        unit = r["unit"]
        line = f"{val:>10,.1f} {unit}"
        extra = ""
        if "scaling" in r:
            extra = f"{P.C.GRAY}  ({r['scaling']}x over 1 thread){P.C.RESET}"
        elif "host_to_device" in r:
            extra = (
                f"{P.C.GRAY}  (H2D {r['host_to_device']} / "
                f"D2H {r['device_to_host']} GB/s){P.C.RESET}"
            )
        elif "n" in r:
            extra = f"{P.C.GRAY}  (matrix n={r['n']}){P.C.RESET}"
        label = _pretty(r["metric"])
        print(f"  {P.C.CYAN}{label:<22}{P.C.RESET}{P.C.BOLD}{line}{P.C.RESET}{extra}")
    score = _geomean_index(results, refs)
    print(f"  {P.C.GRAY}{'-' * 44}{P.C.RESET}")
    print(f"  {P.C.BOLD}{'Composite score':<22}{P.C.YELLOW}{score:>10,.0f}{P.C.RESET}")
    return score


def _pretty(metric: str) -> str:
    names = {
        "single_core_mops": "Single-core",
        "multi_core_mops": "Multi-core",
        "fp32_matmul": "FP32 matmul",
        "fp64_matmul": "FP64 matmul",
        "memory_bandwidth": "Memory BW (1T)",
        "device_bandwidth": "Device mem BW",
        "pcie_bandwidth": "PCIe transfer",
    }
    return names.get(metric, metric.replace("_", " ").title())


def build_payload(cpu_info, gpu_info, cpu_results, gpu_results, cpu_score, gpu_score) -> dict:
    payload = {
        "tool": "IntelNV Bench",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "system": {},
        "cpu": None,
        "gpu": None,
    }
    if cpu_info is not None:
        payload["system"]["cpu"] = {
            "name": cpu_info.name,
            "vendor": cpu_info.vendor,
            "physical_cores": cpu_info.physical_cores,
            "logical_cores": cpu_info.logical_cores,
            "max_clock_mhz": cpu_info.max_clock_mhz,
        }
    if gpu_info is not None:
        payload["system"]["gpu"] = {
            "name": gpu_info.name,
            "memory_total_mib": gpu_info.memory_total_mib,
            "driver_version": gpu_info.driver_version,
            "cuda_capability": gpu_info.cuda_capability,
        }
    if cpu_results is not None:
        payload["cpu"] = {"score": round(cpu_score), "results": cpu_results}
    if gpu_results is not None:
        payload["gpu"] = {"score": round(gpu_score), "results": gpu_results}
    return payload


def save_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
