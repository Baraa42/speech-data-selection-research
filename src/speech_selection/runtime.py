"""Accelerator timing, allocation metrics and campaign hardware identity."""

import json
import os
import platform
import subprocess

import torch


def synchronize(device: torch.device) -> None:
    """Finish submitted accelerator work at a timing boundary."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def accelerator_memory(device: torch.device) -> dict[str, int]:
    """Read allocator metrics without treating MPS snapshots as peaks."""
    if device.type == "cuda":
        return {"cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)}
    if device.type == "mps":
        return {
            "mps_current_allocated_bytes": torch.mps.current_allocated_memory(),
            "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
        }
    return {}


def hardware_signature(device: torch.device) -> dict:
    """Identify the accelerator SKU and host architecture independently of device index."""
    system = platform.system()
    signature = {
        "backend": device.type,
        "architecture": platform.machine(),
        "system": system,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        return {
            **signature,
            "accelerator": properties.name,
            "accelerator_memory_bytes": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
            "multiprocessors": properties.multi_processor_count,
        }
    processor = platform.processor()
    if system == "Darwin":
        query = subprocess.run(
            ["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"],
            capture_output=True,
            text=True,
            check=True,
        )
        hardware = json.loads(query.stdout)["SPHardwareDataType"][0]
        processor = hardware.get("chip_type") or hardware.get("cpu_type")
        signature["machine_model"] = hardware["machine_model"]
        signature["physical_memory_bytes"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf(
            "SC_PAGE_SIZE"
        )
    elif system == "Linux" and not processor:
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as info:
                for line in info:
                    key, _, value = line.partition(":")
                    if key.strip() == "model name":
                        processor = value.strip()
                        break
        except OSError:
            pass
    if not processor:
        raise RuntimeError(f"Could not identify {device.type} hardware")
    return {**signature, "processor": processor, "logical_cpu_count": os.cpu_count()}
