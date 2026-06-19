# IntelNV Bench

A terminal CPU/GPU benchmarking tool **scoped to Intel CPUs and NVIDIA GPUs**.
It runs real compute and memory workloads, shows live progress bars, and prints
per-device metrics plus a transparent composite score.

```
python benchmark.py
```

## What it measures

### CPU (Intel only)
| Metric            | Workload                                              | Unit    |
|-------------------|-------------------------------------------------------|---------|
| Single-core       | Tight scalar arithmetic loop, 1 thread                | Mops/s  |
| Multi-core        | Same loop across all logical cores (+ scaling factor) | Mops/s  |
| FP32 matmul       | numpy/BLAS dense GEMM, single precision               | GFLOPS  |
| FP64 matmul       | numpy/BLAS dense GEMM, double precision               | GFLOPS  |
| Memory BW (1T)    | STREAM-style triad `a = b*s + c`, single-threaded     | GB/s    |

### GPU (NVIDIA only)
| Metric            | Workload                                              | Unit    |
|-------------------|-------------------------------------------------------|---------|
| FP32 matmul       | CuPy/cuBLAS dense GEMM, single precision              | GFLOPS  |
| FP64 matmul       | CuPy/cuBLAS dense GEMM, double precision              | GFLOPS  |
| Device mem BW     | Fused triad kernel over device memory                 | GB/s    |
| PCIe transfer     | Pinned host↔device copy (H2D and D2H)                 | GB/s    |

GPU timings use CUDA events with warmup; the best (fastest) of N timed
repetitions is reported. CPU GEMM/memory tests likewise report the best run.

## Usage

```
python benchmark.py              # CPU + GPU, full run
python benchmark.py --cpu        # CPU only
python benchmark.py --gpu        # GPU only
python benchmark.py --quick      # smaller workloads, faster
python benchmark.py --json out.json   # also write machine-readable results
python benchmark.py --no-color   # plain output (good for logging/piping)
```

## Stress test

A sustained load mode that drives the CPU and GPU to ~100% for a tunable
duration — useful for thermal/stability testing and checking sustained clocks.

```
python benchmark.py --stress           # 5 minutes (default), CPU + GPU
python benchmark.py --stress 10        # 10 minutes
python benchmark.py --stress 0.5       # 30 seconds
python benchmark.py --stress --gpu     # GPU only
python benchmark.py --stress --cpu     # CPU only
python benchmark.py --stress 10 --json run.json   # record results
```

- **CPU load**: one single-threaded BLAS matmul loop per logical core, so every
  core saturates without oversubscription. When the GPU is also stressed, one
  core is reserved to feed the GPU.
- **GPU load**: a continuous stream of large matmuls kept saturated via a
  bounded async backlog (so GPU utilization stays at 100% even while all CPU
  cores are busy).
- A **live dashboard** shows elapsed/remaining time, sustained CPU GFLOP/s and
  GPU TFLOP/s, and real-time `nvidia-smi` telemetry (utilization, temperature,
  power draw, SM clock). Peak temperature and power are reported at the end.
- Press **Ctrl+C** to stop early; workers shut down cleanly.

## Requirements

- **Python 3.x** with `numpy` (CPU) and `cupy-cuda12x` (GPU).
- An **Intel** CPU for the CPU suite; CPU tests are skipped on non-Intel parts.
- An **NVIDIA** GPU with a CUDA 12.x-capable driver for the GPU suite; GPU tests
  are skipped if no NVIDIA GPU or working CuPy is found.

Install deps (if needed):

```
python -m pip install -r requirements.txt
```

## Composite score

The composite is a geometric mean of each metric divided by a fixed reference
baseline, scaled so that **a result matching every baseline scores 1000**.
Higher is better; it is a relative index, not an absolute unit. Baselines live
in `bench/report.py` (`CPU_REFERENCES` / `GPU_REFERENCES`) — adjust them if you
want to anchor the index to a different reference part.

## Notes

- "Memory BW (1T)" is intentionally single-threaded (numpy elementwise ops are
  not parallel), so it reflects per-thread streaming bandwidth, well below the
  platform's aggregate peak.
- Multi-core throughput excludes process-spawn cost (the worker pool is warmed
  up before timing).
- Workload sizes adapt to `--quick`; the matrix dimension `n` used for each GEMM
  is shown next to the result and recorded in the JSON output.

## Project layout

```
benchmark.py        CLI entry point
bench/
  system.py         hardware detection + Intel/NVIDIA enforcement
  cpu.py            CPU benchmarks (numpy + multiprocessing)
  gpu.py            GPU benchmarks (CuPy / CUDA)
  progress.py       terminal progress bars + colored output
  report.py         scoring, formatting, JSON export
```
