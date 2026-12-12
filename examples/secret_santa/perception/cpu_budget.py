"""How many CPU threads each camera's perception may use, so two cameras on one PC share its cores instead of fighting.

Every library brings its own thread pool: OpenVINO, OpenCV, MediaPipe's TFLite, BLAS under numpy, and torch if a
``.pt`` model is used. Left alone, each sizes itself to the whole machine, so two cameras run 2 x 4 pools over the same
cores. The budget gives each camera ``threads`` threads: OpenVINO and torch get exactly that, BLAS-style pools are
capped through the environment, and OpenCV (resizes and colour conversions only, here) gets one. On Linux each
camera's process is also pinned to its own block of cores, leaving the first ``RESERVED_CORES`` to the browser UI and
the system; the ffmpeg decoder it starts inherits the same block.
"""

import os
import sys
from dataclasses import dataclass
from typing import List, Optional

RESERVED_CORES = 2
"""Cores left out of every camera's budget: the UI, the link, the system."""
THREAD_POOL_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


@dataclass
class CpuOptions:
    threads_per_camera: Optional[int] = None
    """Threads each camera's detectors may use. None: (cores - 2) / cameras, at least 1."""
    pin_cores: bool = True
    """On Linux, pin each camera's process (and its ffmpeg) to its own cores."""


def threads_per_camera(camera_count: int, cpu_count: Optional[int] = None, requested: Optional[int] = None) -> int:
    if requested is not None:
        if requested < 1:
            raise ValueError(f"--cpu.threads-per-camera must be at least 1, got {requested}")
        return requested
    cores = cpu_count or os.cpu_count() or 1
    return max(1, (cores - RESERVED_CORES) // max(1, camera_count))


def cores_for_camera(camera_index: int, threads: int, cpu_count: Optional[int] = None) -> List[int]:
    """The block of cores camera ``camera_index`` is pinned to. Past the last core, blocks wrap around (a budget
    larger than the machine still runs, sharing cores)."""
    cores = cpu_count or os.cpu_count() or 1
    usable = list(range(RESERVED_CORES, cores)) or list(range(cores))
    start = camera_index * threads
    return sorted({usable[(start + offset) % len(usable)] for offset in range(threads)})


def apply_budget(threads: int, cores: Optional[List[int]] = None) -> str:
    """Cap this process's thread pools at ``threads`` and, on Linux, pin it to ``cores``. Call it before the detectors
    are built. Returns a line saying what was done."""
    for variable in THREAD_POOL_VARIABLES:
        os.environ[variable] = str(threads)
    try:
        import cv2

        cv2.setNumThreads(0)  # 0 = run sequentially on every backend; the macOS (GCD) build ignores 1
    except ImportError:
        pass
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(threads)
    pinned = ""
    if cores and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cores)
        pinned = f", pinned to cores {cores[0]}-{cores[-1]}"
    return f"CPU budget: {threads} thread(s) for the detectors, OpenCV sequential{pinned}"
