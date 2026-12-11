"""Read-only host and comprehensive NVIDIA GPU telemetry."""

import csv
import io
import os
import re
import socket
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

from .nvml import collect_gpus_nvml


GPU_FIELDS = (
    "index", "uuid", "name", "utilization.gpu", "memory.total",
    "memory.used", "temperature.gpu", "power.draw",
)

_MISSING_STRINGS = frozenset({"", "N/A", "[N/A]", "[Not Supported]", "Not Supported", "Unknown Error"})
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")

_host_lock = threading.Lock()
_prev_cpu = None
_prev_net = None


def _number(value):
    if value is None:
        return None
    text = value.strip()
    if text in _MISSING_STRINGS:
        return None
    match = _NUM_RE.search(text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _int(value):
    num = _number(value)
    return int(round(num)) if num is not None else None


def _clean_text(value):
    if value is None:
        return None
    text = value.strip()
    return None if text in _MISSING_STRINGS else text


def _find_text(element, *paths):
    for path in paths:
        node = element.find(path)
        if node is not None:
            text = _clean_text(node.text)
            if text is not None:
                return text
    return None


def _find_number(element, *paths):
    for path in paths:
        node = element.find(path)
        if node is not None:
            num = _number(node.text)
            if num is not None:
                return num
    return None


def _find_int(element, *paths):
    num = _find_number(element, *paths)
    return int(round(num)) if num is not None else None


def _parse_throttle_reasons(gpu_elem):
    reasons = []
    for container_name in ("clocks_event_reasons", "clocks_throttle_reasons"):
        container = gpu_elem.find(container_name)
        if container is None:
            continue
        for child in container:
            if _clean_text(child.text) == "Active":
                name = child.tag
                for prefix in ("clocks_event_reason_", "clocks_throttle_reason_"):
                    if name.startswith(prefix):
                        name = name[len(prefix):]
                        break
                if name not in reasons:
                    reasons.append(name)
        if container is not None:
            break
    return reasons


def _parse_processes(gpu_elem):
    processes = []
    proc_container = gpu_elem.find("processes")
    if proc_container is None:
        return processes
    for info in proc_container.findall("process_info"):
        pid = _find_int(info, "pid")
        proc_name = _find_text(info, "process_name")
        proc_type = _find_text(info, "type")
        used_mem = _find_number(info, "used_memory")
        if pid is not None or proc_name is not None:
            processes.append({
                "pid": pid,
                "type": proc_type,
                "name": proc_name,
                "used_memory_mib": used_mem,
            })
    return processes


def parse_nvidia_xml(xml_text):
    """Parse ``nvidia-smi -q -x`` XML output into rich per-GPU dictionaries."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        return [], f"Invalid nvidia-smi XML output: {exc}", None, None

    driver_version = _find_text(root, "driver_version")
    cuda_version = _find_text(root, "cuda_version")
    gpus = []

    for idx, gpu in enumerate(root.findall("gpu")):
        gpu_index = _find_int(gpu, "minor_number")
        if gpu_index is None:
            gpu_index = idx

        power_w = _find_number(
            gpu,
            "gpu_power_readings/average_power_draw",
            "gpu_power_readings/instant_power_draw",
            "gpu_power_readings/power_draw",
            "power_readings/power_draw",
            "module_power_readings/power_draw",
        )
        power_limit_w = _find_number(
            gpu,
            "gpu_power_readings/current_power_limit",
            "gpu_power_readings/enforced_power_limit",
            "gpu_power_readings/power_limit",
            "power_readings/power_limit",
            "power_readings/enforced_power_limit",
        )
        power_default_w = _find_number(
            gpu,
            "gpu_power_readings/default_power_limit",
            "power_readings/default_power_limit",
        )
        power_min_w = _find_number(
            gpu,
            "gpu_power_readings/min_power_limit",
            "power_readings/min_power_limit",
        )
        power_max_w = _find_number(
            gpu,
            "gpu_power_readings/max_power_limit",
            "power_readings/max_power_limit",
        )
        power_state = _find_text(
            gpu,
            "gpu_power_readings/power_state",
            "power_readings/power_state",
            "performance_state",
        )

        ecc = {
            "volatile_single": _find_int(gpu, "ecc_errors/volatile/single_bit/total",
                                         "ecc_errors/volatile/sram_correctable"),
            "volatile_double": _find_int(gpu, "ecc_errors/volatile/double_bit/total",
                                         "ecc_errors/volatile/sram_uncorrectable"),
            "aggregate_single": _find_int(gpu, "ecc_errors/aggregate/single_bit/total",
                                          "ecc_errors/aggregate/sram_correctable"),
            "aggregate_double": _find_int(gpu, "ecc_errors/aggregate/double_bit/total",
                                          "ecc_errors/aggregate/sram_uncorrectable"),
        }
        ecc_clean = {k: v for k, v in ecc.items() if v is not None}

        gpus.append({
            # Core backwards-compatible keys
            "index": gpu_index,
            "uuid": _find_text(gpu, "uuid"),
            "name": _find_text(gpu, "product_name") or f"GPU {gpu_index}",
            "utilization_percent": _find_number(gpu, "utilization/gpu_util"),
            "memory_total_mib": _find_number(gpu, "fb_memory_usage/total"),
            "memory_used_mib": _find_number(gpu, "fb_memory_usage/used"),
            "temperature_c": _find_number(gpu, "temperature/gpu_temp"),
            "power_w": power_w,

            # Identity & hardware
            "brand": _find_text(gpu, "product_brand"),
            "architecture": _find_text(gpu, "product_architecture"),
            "serial": _find_text(gpu, "serial"),
            "vbios_version": _find_text(gpu, "vbios_version"),
            "pci_bus_id": _find_text(gpu, "pci/pci_bus_id") or gpu.attrib.get("id"),
            "driver_version": driver_version,
            "cuda_version": cuda_version,

            # Expanded utilization
            "memory_util_percent": _find_number(gpu, "utilization/memory_util"),
            "encoder_util_percent": _find_number(gpu, "utilization/encoder_util"),
            "decoder_util_percent": _find_number(gpu, "utilization/decoder_util"),
            "jpeg_util_percent": _find_number(gpu, "utilization/jpeg_util"),
            "ofa_util_percent": _find_number(gpu, "utilization/ofa_util"),

            # Expanded memory
            "memory_free_mib": _find_number(gpu, "fb_memory_usage/free"),
            "memory_reserved_mib": _find_number(gpu, "fb_memory_usage/reserved"),
            "bar1_total_mib": _find_number(gpu, "bar1_memory_usage/total"),
            "bar1_used_mib": _find_number(gpu, "bar1_memory_usage/used"),
            "bar1_free_mib": _find_number(gpu, "bar1_memory_usage/free"),

            # Thermal & fan
            "memory_temperature_c": _find_number(gpu, "temperature/memory_temp"),
            "temp_slowdown_c": _find_number(gpu, "temperature/gpu_temp_slow_threshold"),
            "temp_max_c": _find_number(gpu, "temperature/gpu_temp_max_threshold"),
            "temp_target_c": _find_number(gpu, "temperature/gpu_target_temperature"),
            "fan_speed_percent": _find_number(gpu, "fan_speed"),

            # Power
            "power_limit_w": power_limit_w,
            "power_default_limit_w": power_default_w,
            "power_min_limit_w": power_min_w,
            "power_max_limit_w": power_max_w,
            "power_state": power_state,

            # Performance & clocks
            "pstate": _find_text(gpu, "performance_state"),
            "throttle_reasons": _parse_throttle_reasons(gpu),
            "clocks_mhz": {
                "graphics": _find_number(gpu, "clocks/graphics_clock"),
                "sm": _find_number(gpu, "clocks/sm_clock"),
                "memory": _find_number(gpu, "clocks/mem_clock"),
                "video": _find_number(gpu, "clocks/video_clock"),
            },
            "max_clocks_mhz": {
                "graphics": _find_number(gpu, "max_clocks/graphics_clock"),
                "sm": _find_number(gpu, "max_clocks/sm_clock"),
                "memory": _find_number(gpu, "max_clocks/mem_clock"),
                "video": _find_number(gpu, "max_clocks/video_clock"),
            },

            # PCIe link & throughput
            "pcie": {
                "gen_current": _find_int(gpu, "pci/pci_gpu_link_info/pcie_gen/current_link_gen"),
                "gen_max": _find_int(gpu, "pci/pci_gpu_link_info/pcie_gen/max_link_gen"),
                "width_current": _find_int(gpu, "pci/pci_gpu_link_info/link_widths/current_link_width"),
                "width_max": _find_int(gpu, "pci/pci_gpu_link_info/link_widths/max_link_width"),
                "tx_kbps": _find_number(gpu, "pci/tx_util"),
                "rx_kbps": _find_number(gpu, "pci/rx_util"),
                "replay_counter": _find_int(gpu, "pci/replay_counter"),
            },

            # Modes, encoder, ECC & active processes
            "modes": {
                "compute_mode": _find_text(gpu, "compute_mode"),
                "persistence_mode": _find_text(gpu, "persistence_mode"),
                "display_active": _find_text(gpu, "display_active"),
                "mig_mode": _find_text(gpu, "mig_mode/current_mig"),
            },
            "encoder_stats": {
                "sessions": _find_int(gpu, "encoder_stats/session_count"),
                "avg_fps": _find_number(gpu, "encoder_stats/average_fps"),
                "avg_latency_us": _find_number(gpu, "encoder_stats/average_latency"),
            },
            "ecc_errors": ecc_clean or None,
            "processes": _parse_processes(gpu),
        })

    return gpus, None, driver_version, cuda_version


def _parse_nvidia_csv(csv_text):
    rows = []
    for row in csv.reader(io.StringIO(csv_text)):
        if not row:
            continue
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


def _collect_gpus_with_meta():
    forced = os.environ.get("GPU_ORCHESTRA_BACKEND", "").strip().lower()
    if forced != "nvidia-smi":
        available, gpus, error, driver_version, cuda_version = collect_gpus_nvml()
        if available:
            return gpus, error, driver_version, cuda_version, "nvml"

    command = ["nvidia-smi", "-q", "-x"]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=5, check=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        return [], (detail if detail else str(exc)), None, None, "nvidia-smi"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return [], str(exc), None, None, "nvidia-smi"

    stdout = result.stdout or ""
    if stdout.lstrip().startswith("<"):
        gpus, error, driver_version, cuda_version = parse_nvidia_xml(stdout)
        return gpus, error, driver_version, cuda_version, "nvidia-smi"
    gpus, error = _parse_nvidia_csv(stdout)
    return gpus, error, None, None, "nvidia-smi"


def collect_gpus():
    """Return ``(gpus, error)`` from Direct NVML or ``nvidia-smi`` fallback."""
    gpus, error, _, _, _ = _collect_gpus_with_meta()
    return gpus, error


def _memory():
    try:
        with open("/proc/meminfo", encoding="utf-8") as stream:
            values = {parts[0].rstrip(":"): int(parts[1])
                      for line in stream if len(parts := line.split()) >= 2}
        total = round(values["MemTotal"] / 1024)
        available = round(values["MemAvailable"] / 1024)
        swap_total = round(values.get("SwapTotal", 0) / 1024)
        swap_free = round(values.get("SwapFree", 0) / 1024)
        return {
            "total_mib": total,
            "available_mib": available,
            "used_mib": max(0, total - available),
            "swap_total_mib": swap_total,
            "swap_used_mib": max(0, swap_total - swap_free),
        }
    except (OSError, KeyError, ValueError):
        return None


def _cpu_percent():
    global _prev_cpu
    try:
        with open("/proc/stat", encoding="utf-8") as stream:
            first = stream.readline().split()
        if not first or first[0] != "cpu":
            return None
        nums = [int(x) for x in first[1:]]
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        total = sum(nums)
    except (OSError, ValueError, IndexError):
        return None
    with _host_lock:
        prev = _prev_cpu
        _prev_cpu = (idle, total)
    if prev is None:
        return None
    delta_total = total - prev[1]
    if delta_total <= 0:
        return None
    delta_idle = idle - prev[0]
    return round(max(0.0, min(100.0, 100.0 * (1.0 - delta_idle / delta_total))), 1)


def _uptime():
    try:
        with open("/proc/uptime", encoding="utf-8") as stream:
            return round(float(stream.read().split()[0]))
    except (OSError, ValueError, IndexError):
        return None


def _net_rates():
    global _prev_net
    try:
        rx_bytes = 0
        tx_bytes = 0
        with open("/proc/net/dev", encoding="utf-8") as stream:
            for line in stream.readlines()[2:]:
                if ":" not in line:
                    continue
                iface, rest = line.split(":", 1)
                iface = iface.strip()
                if iface == "lo":
                    continue
                cols = rest.split()
                if len(cols) >= 9:
                    rx_bytes += int(cols[0])
                    tx_bytes += int(cols[8])
        now = time.monotonic()
    except (OSError, ValueError):
        return None
    with _host_lock:
        prev = _prev_net
        _prev_net = (now, rx_bytes, tx_bytes)
    if prev is None:
        return None
    dt = now - prev[0]
    if dt <= 0:
        return None
    return {
        "rx_kbps": round(max(0.0, (rx_bytes - prev[1]) / dt / 1024.0), 1),
        "tx_kbps": round(max(0.0, (tx_bytes - prev[2]) / dt / 1024.0), 1),
    }


def collect_snapshot():
    started = time.perf_counter()
    gpus, gpu_error, driver_version, cuda_version, backend = _collect_gpus_with_meta()
    collect_ms = round((time.perf_counter() - started) * 1000.0, 2)
    try:
        load = [round(v, 2) for v in os.getloadavg()]
    except OSError:
        load = None
    return {
        "hostname": socket.gethostname(),
        "timestamp": time.time(),
        "telemetry_backend": backend,
        "collect_ms": collect_ms,
        "cpu_count": os.cpu_count(),
        "cpu_percent": _cpu_percent(),
        "cpu_load_1m_5m_15m": load,
        "memory": _memory(),
        "uptime_seconds": _uptime(),
        "network": _net_rates(),
        "driver_version": driver_version,
        "cuda_version": cuda_version,
        "gpus": gpus,
        "gpu_error": gpu_error,
    }
