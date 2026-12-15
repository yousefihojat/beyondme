"""What this computer can run: memory, the GPU memory limit, free disk, chip speed."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

GB = 1e9  # disk sizes, like Finder and the Ollama registry
GIB = 2**30  # memory sizes, like "32 GB" in About This Mac

# Memory read speed in GB/s, which decides how fast a model writes. Apple's
# published figures; for chips with several versions the common one is used.
BANDWIDTH_GBS = {
    "Apple M1": 68, "Apple M1 Pro": 200, "Apple M1 Max": 400, "Apple M1 Ultra": 800,
    "Apple M2": 100, "Apple M2 Pro": 200, "Apple M2 Max": 400, "Apple M2 Ultra": 800,
    "Apple M3": 100, "Apple M3 Pro": 150, "Apple M3 Max": 400, "Apple M3 Ultra": 819,
    "Apple M4": 120, "Apple M4 Pro": 273, "Apple M4 Max": 546,
    "Apple M5": 153,
}


@dataclass(frozen=True)
class Machine:
    chip: str
    memory_gb: float  # GiB, as macOS shows it
    gpu_limit_gb: float  # GiB the GPU may use for models
    gpu_limit_raised: bool  # the user changed macOS's default limit
    free_disk_gb: float
    bandwidth_gbs: float | None
    apple_silicon: bool
    os: str

    @property
    def raisable_gb(self) -> float:
        """How far the GPU limit can be raised safely (macOS keeps some memory for itself)."""
        return max(self.memory_gb - 6, self.memory_gb * 0.75)

    def describe(self) -> str:
        speed = f", memory speed about {self.bandwidth_gbs:.0f} GB/s" if self.bandwidth_gbs else ""
        limit = " (raised)" if self.gpu_limit_raised else ""
        return (f"{self.chip}, {self.memory_gb:.0f} GB memory, {self.gpu_limit_gb:.1f} GB usable for models{limit}, "
                f"{self.free_disk_gb:.0f} GB free disk{speed}")


def _sysctl(key: str, run: Callable[..., subprocess.CompletedProcess]) -> str:
    try:
        return run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def default_gpu_limit(memory_gb: float) -> float:
    """macOS lets the GPU use about two thirds of memory up to 36 GB, about three quarters above."""
    return memory_gb * (2 / 3 if memory_gb <= 36 else 0.75)


def free_disk_gb(models_dir: Path | None = None) -> float:
    """Free space (GB) on the disk where Ollama keeps its models."""
    path = models_dir or Path(os.environ.get("OLLAMA_MODELS", "~/.ollama/models")).expanduser()
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free / GB


def detect(models_dir: Path | None = None, run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
           system: str | None = None) -> Machine:
    system = system or platform.system()
    free_disk = free_disk_gb(models_dir)

    if system == "Darwin":
        chip = _sysctl("machdep.cpu.brand_string", run) or platform.processor() or "Mac"
        memsize = _sysctl("hw.memsize", run)
        memory = int(memsize) / GIB if memsize.isdigit() else 0.0
        wired = _sysctl("iogpu.wired_limit_mb", run)
        raised = wired.isdigit() and int(wired) > 0
        limit = int(wired) / 1024 if raised else default_gpu_limit(memory)
        apple = chip.startswith("Apple")
        bandwidth = BANDWIDTH_GBS.get(chip) if apple else None
        os_name = f"macOS {platform.mac_ver()[0]}"
    else:
        chip = platform.processor() or platform.machine()
        pages, page_size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        memory = pages * page_size / GIB
        # Without a big GPU the model runs in normal memory; keep room for the system.
        limit, raised, apple, bandwidth = max(memory - 6, memory * 0.7), False, False, None
        os_name = f"{system} {platform.release()}"
    return Machine(chip=chip, memory_gb=round(memory, 1), gpu_limit_gb=round(limit, 1), gpu_limit_raised=raised,
                   free_disk_gb=round(free_disk, 1), bandwidth_gbs=bandwidth, apple_silicon=apple, os=os_name)
