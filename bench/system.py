"""System detection and vendor enforcement (Intel CPU + NVIDIA GPU only)."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field


@dataclass
class CPUInfo:
    name: str
    vendor: str
    physical_cores: int
    logical_cores: int
    max_clock_mhz: int
    is_intel: bool


@dataclass
class GPUInfo:
    name: str
    memory_total_mib: int
    driver_version: str
    cuda_capability: str
    is_nvidia: bool
    available: bool = True
    detail: dict = field(default_factory=dict)


def _run(cmd: list[str], timeout: float = 15.0) -> str:
    try:
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return out.stdout.strip()
    except Exception:
        return ""


def detect_cpu() -> CPUInfo:
    name = platform.processor() or "Unknown CPU"
    vendor = ""
    physical = 0
    logical = os.cpu_count() or 0
    max_clock = 0

    if os.name == "nt":
        ps = (
            "Get-CimInstance Win32_Processor | "
            "ForEach-Object { $_.Name; $_.Manufacturer; $_.NumberOfCores; "
            "$_.NumberOfLogicalProcessors; $_.MaxClockSpeed }"
        )
        raw = _run(["powershell", "-NoProfile", "-Command", ps])
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        if len(lines) >= 5:
            name = lines[0]
            vendor = lines[1]
            physical = _to_int(lines[2])
            logical = _to_int(lines[3]) or logical
            max_clock = _to_int(lines[4])
    else:
        # Linux/other fallback via /proc/cpuinfo.
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
            m = re.search(r"model name\s*:\s*(.+)", text)
            if m:
                name = m.group(1).strip()
            m = re.search(r"vendor_id\s*:\s*(\S+)", text)
            if m:
                vendor = m.group(1).strip()
            cores = set(re.findall(r"core id\s*:\s*(\d+)", text))
            physical = len(cores) or 0
        except Exception:
            pass

    is_intel = ("intel" in vendor.lower()) or ("genuineintel" in vendor.lower()) or (
        not vendor and "intel" in name.lower()
    )
    return CPUInfo(
        name=name,
        vendor=vendor or "Unknown",
        physical_cores=physical or (logical // 2 if logical else 0),
        logical_cores=logical,
        max_clock_mhz=max_clock,
        is_intel=is_intel,
    )


def detect_gpu() -> GPUInfo:
    if shutil.which("nvidia-smi") is None:
        return GPUInfo("No NVIDIA GPU detected", 0, "", "", is_nvidia=False, available=False)

    raw = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    first = raw.splitlines()[0] if raw else ""
    parts = [p.strip() for p in first.split(",")] if first else []
    if len(parts) >= 4:
        return GPUInfo(
            name=parts[0],
            memory_total_mib=_to_int(parts[1]),
            driver_version=parts[2],
            cuda_capability=parts[3],
            is_nvidia=True,
            available=True,
        )
    return GPUInfo("Unknown NVIDIA GPU", 0, "", "", is_nvidia=True, available=True)


def _to_int(s: str) -> int:
    try:
        return int(float(re.sub(r"[^\d.]", "", s)))
    except (ValueError, TypeError):
        return 0
