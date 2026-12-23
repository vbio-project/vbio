"""Pure-stdlib GPU and host hardware detection across CUDA, ROCm, and Apple Silicon Metal."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class GpuInfo:
    """Normalized GPU descriptor across NVIDIA CUDA, AMD ROCm, and Apple Silicon Metal."""

    name: str
    backend: str  # "cuda" | "rocm" | "metal"
    arch: str
    memory_mib: int
    driver_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_cuda_gpus() -> list[GpuInfo]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except Exception:
        return []
    out: list[GpuInfo] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            try:
                mem = int(float(parts[2]))
            except ValueError:
                mem = 0
            arch = f"sm_{parts[1].replace('.', '')}" if parts[1] else "cuda"
            out.append(
                GpuInfo(
                    name=parts[0],
                    backend="cuda",
                    arch=arch,
                    memory_mib=mem,
                    driver_version=parts[3],
                )
            )
    return out


def _detect_rocm_gpus() -> list[GpuInfo]:
    if shutil.which("amd-smi") is not None:
        try:
            proc = subprocess.run(
                ["amd-smi", "static", "--json"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            parsed = json.loads(proc.stdout)
            entries = parsed.get("gpu_data", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
            out: list[GpuInfo] = []
            for item in entries:
                if not isinstance(item, dict):
                    continue
                asic = item.get("asic", {}) if isinstance(item.get("asic"), dict) else {}
                vram = item.get("vram", {}) if isinstance(item.get("vram"), dict) else {}
                driver = item.get("driver", {}) if isinstance(item.get("driver"), dict) else {}
                name = str(asic.get("market_name") or asic.get("name") or "AMD ROCm GPU")
                arch = str(asic.get("target_graphics_version") or "rocm")
                raw_mem = vram.get("size", {})
                if isinstance(raw_mem, dict):
                    mem = int(float(raw_mem.get("value", 0)))
                else:
                    mem = int(float(raw_mem or 0))
                drv = str(driver.get("version") or "rocm")
                out.append(GpuInfo(name=name, backend="rocm", arch=arch, memory_mib=mem, driver_version=drv))
            if out:
                return out
        except Exception:
            pass

    if shutil.which("rocm-smi") is not None:
        try:
            proc = subprocess.run(
                ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, dict):
                out = []
                for card_key, card in parsed.items():
                    if not isinstance(card, dict) or not str(card_key).startswith("card"):
                        continue
                    name = str(card.get("Card Series") or card.get("Card Model") or "AMD ROCm GPU")
                    total_b = card.get("VRAM Total Memory (B)")
                    try:
                        mem = int(int(total_b) // (1024 * 1024)) if total_b is not None else 0
                    except (TypeError, ValueError):
                        mem = 0
                    out.append(GpuInfo(name=name, backend="rocm", arch="rocm", memory_mib=mem, driver_version="rocm"))
                if out:
                    return out
        except Exception:
            pass

    return []


def _detect_apple_metal_gpus() -> list[GpuInfo]:
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        return []
    try:
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        mem_bytes = int(
            subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            ).stdout.strip()
        )
    except Exception:
        return []
    mem_mib = mem_bytes // (1024 * 1024)
    mac_ver = platform.mac_ver()[0] or "macOS"
    return [
        GpuInfo(
            name=brand or "Apple Silicon GPU",
            backend="metal",
            arch="metal",
            memory_mib=mem_mib,
            driver_version=f"macOS {mac_ver}",
        )
    ]


def detect_gpus() -> list[GpuInfo]:
    """Detect local GPUs across NVIDIA CUDA, AMD ROCm, and Apple Silicon Metal."""
    gpus = _detect_cuda_gpus()
    if gpus:
        return gpus
    gpus = _detect_rocm_gpus()
    if gpus:
        return gpus
    return _detect_apple_metal_gpus()


def system_info() -> dict[str, Any]:
    """Return host platform and GPU diagnostics."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "gpus": [g.to_dict() for g in detect_gpus()],
    }
