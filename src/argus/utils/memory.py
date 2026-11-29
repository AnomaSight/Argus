"""Peak memory of one call, per device (benchmarks only; nothing in the pipeline needs it)."""

from __future__ import annotations

import platform
import resource
import threading
from collections.abc import Callable
from pathlib import Path

import torch


def _linux_status(field: str) -> int:
    """``VmRSS`` (current) or ``VmHWM`` (high-water) of this process in bytes."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1]) * 1024  # reported in kB
    raise OSError(f"{field} not in /proc/self/status")


def cpu_peak(fn: Callable[[], object]) -> tuple[int, int, str]:
    """(resident bytes before, peak resident bytes during ``fn()``, method).

    macOS: ``ru_maxrss`` (bytes), so only meaningful when ``fn`` goes above every earlier peak
    of the process (run it first, in a fresh process). Linux: ``ru_maxrss`` already holds the
    high-water mark of loading torch and the weights, so reset the mark with
    ``/proc/self/clear_refs`` and read ``VmHWM`` after the call; if the reset is not allowed,
    sample ``VmRSS`` every 2 ms.
    """
    if platform.system() != "Linux":
        base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        fn()
        return base, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "ru_maxrss"
    base = _linux_status("VmRSS")
    try:
        Path("/proc/self/clear_refs").write_text("5")  # 5: reset VmHWM to the current RSS
        reset = _linux_status("VmHWM") <= base * 1.05
    except OSError:
        reset = False
    if reset:
        fn()
        return base, _linux_status("VmHWM"), "VmHWM after clear_refs"
    peak, done = base, threading.Event()

    def watch():
        nonlocal peak
        while not done.is_set():
            peak = max(peak, _linux_status("VmRSS"))
            done.wait(0.002)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        fn()
    finally:
        done.set()
        watcher.join()
    return base, max(peak, _linux_status("VmRSS")), "VmRSS sampled every 2 ms"


def sync(device: torch.device) -> None:
    """Wait for queued work: CUDA and MPS run asynchronously, so timings need this."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def peak_of(fn: Callable[[], object], device: torch.device) -> dict:
    """Extra memory one ``fn()`` call needs on ``device``, in MiB, and how it was measured.

    CUDA: ``max_memory_allocated`` (exact). MPS: growth of ``driver_allocated_memory`` from an
    emptied cache (the caching allocator keeps what the call needed; rounded up to heaps). CPU:
    ``cpu_peak``. Call it on the first use of a size in the process, so caches do not hide it.
    """
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
        fn()
        sync(device)
        peak, api = torch.cuda.max_memory_allocated(device), "torch.cuda.max_memory_allocated"
    elif device.type == "mps":
        torch.mps.empty_cache()
        base = torch.mps.driver_allocated_memory()
        fn()
        sync(device)
        peak, api = torch.mps.driver_allocated_memory(), "torch.mps.driver_allocated_memory"
    else:
        base, peak, api = cpu_peak(fn)
    return {"api": api, "base_mb": base / 2**20, "peak_mb": peak / 2**20,
            "extra_mb": (peak - base) / 2**20}  # fmt: skip
