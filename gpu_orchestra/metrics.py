"""Read-only host and NVIDIA GPU telemetry."""

import csv
import io
import os
import socket
import subprocess
import time


GPU_FIELDS = (
    "index", "uuid", "name", "utilization.gpu", "memory.total",
    "memory.used", "temperature.gpu", "power.draw",
)


def _number(value):
    value = value.strip()
    if value in ("", "N/A", "[Not Supported]", "Not Supported"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def collect_gpus():
    command = ["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS),
               "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=5, check=True)
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        return [], str(exc)
    rows = []
    for row in csv.reader(io.StringIO(result.stdout)):
        if len(row) != len(GPU_FIELDS):
            return [], "Unexpected nvidia-smi output"
        index, uuid, name, utilization, total, used, temperature, power = row
        try:
            gpu_index = int(index.strip())
        except ValueError:
            return [], "Unexpected GPU index in nvidia-smi output"
        rows.append({
            "index": gpu_index, "uuid": uuid.strip(), "name": name.strip(),
            "utilization_percent": _number(utilization),
            "memory_total_mib": _number(total), "memory_used_mib": _number(used),
            "temperature_c": _number(temperature), "power_w": _number(power),
        })
    return rows, None


def _memory():
    try:
        with open("/proc/meminfo", encoding="utf-8") as stream:
            values = {parts[0].rstrip(":"): int(parts[1])
                      for line in stream if len(parts := line.split()) >= 2}
        return {"total_mib": round(values["MemTotal"] / 1024),
                "available_mib": round(values["MemAvailable"] / 1024)}
    except (OSError, KeyError, ValueError):
        return None


def collect_snapshot():
    gpus, gpu_error = collect_gpus()
    try:
        load = list(os.getloadavg())
    except OSError:
        load = None
    return {
        "hostname": socket.gethostname(), "timestamp": time.time(),
        "cpu_load_1m_5m_15m": load, "memory": _memory(),
        "gpus": gpus, "gpu_error": gpu_error,
    }
