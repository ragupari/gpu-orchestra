"""Zero-dependency Direct NVML telemetry via Python ctypes (libnvidia-ml.so.1)."""

import atexit
import ctypes
import ctypes.util
import threading

NVML_SUCCESS = 0
NVML_ERROR_INSUFFICIENT_SIZE = 7
NVML_VALUE_NOT_AVAILABLE = 0xFFFFFFFFFFFFFFFF

# Clock types
NVML_CLOCK_GRAPHICS = 0
NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_CLOCK_VIDEO = 3

# Temperature sensors & thresholds
NVML_TEMPERATURE_GPU = 0
NVML_TEMPERATURE_THRESHOLD_SHUTDOWN = 0
NVML_TEMPERATURE_THRESHOLD_SLOWDOWN = 1
NVML_TEMPERATURE_THRESHOLD_MEM_MAX = 2
NVML_TEMPERATURE_THRESHOLD_GPU_MAX = 3
NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_CURR = 5

# PCIe throughput counters
NVML_PCIE_UTIL_TX_BYTES = 0
NVML_PCIE_UTIL_RX_BYTES = 1

# ECC error types & counters
NVML_MEMORY_ERROR_TYPE_CORRECTED = 0
NVML_MEMORY_ERROR_TYPE_UNCORRECTED = 1
NVML_VOLATILE_ECC = 0
NVML_AGGREGATE_ECC = 1

_ARCH_NAMES = {
    2: "Kepler",
    3: "Maxwell",
    4: "Pascal",
    5: "Volta",
    6: "Turing",
    7: "Ampere",
    8: "Ada Lovelace",
    9: "Hopper",
    10: "Blackwell",
}

_BRAND_NAMES = {
    0: "Unknown",
    1: "Quadro",
    2: "Tesla",
    3: "NVS",
    4: "GRID",
    5: "GeForce",
    6: "Titan",
    7: "NVIDIA vApps",
    8: "NVIDIA VPC",
    9: "NVIDIA VCS",
    10: "NVIDIA vWS",
    11: "NVIDIA Cloud Gaming",
    13: "Quadro RTX",
    14: "NVIDIA RTX",
    15: "NVIDIA",
    16: "GeForce RTX",
    17: "Titan RTX",
}

_COMPUTE_MODES = {
    0: "Default",
    1: "Exclusive Thread",
    2: "Prohibited",
    3: "Exclusive Process",
}

_THROTTLE_BITS = (
    (0x0000000000000001, "gpu_idle"),
    (0x0000000000000002, "applications_clocks_setting"),
    (0x0000000000000004, "sw_power_cap"),
    (0x0000000000000008, "hw_slowdown"),
    (0x0000000000000010, "sync_boost"),
    (0x0000000000000020, "sw_thermal_slowdown"),
    (0x0000000000000040, "hw_thermal_slowdown"),
    (0x0000000000000080, "hw_power_brake_slowdown"),
    (0x0000000000000100, "display_clock_setting"),
)


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _NvmlMemoryV1(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


_NVML_MEMORY_V2_VERSION = ctypes.sizeof(_NvmlMemoryV2) | (2 << 24)


class _NvmlBAR1Memory(ctypes.Structure):
    _fields_ = [
        ("bar1Total", ctypes.c_ulonglong),
        ("bar1Free", ctypes.c_ulonglong),
        ("bar1Used", ctypes.c_ulonglong),
    ]


class _NvmlPciInfo(ctypes.Structure):
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


class _NvmlProcessInfoV3(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint32),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint32),
        ("computeInstanceId", ctypes.c_uint32),
    ]


class _NvmlProcessInfoV1(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint32),
        ("usedGpuMemory", ctypes.c_ulonglong),
    ]


def _load_library():
    candidates = [
        "libnvidia-ml.so.1",
        "libnvidia-ml.so",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib64/libnvidia-ml.so.1",
        "/usr/local/nvidia/lib64/libnvidia-ml.so.1",
    ]
    found = ctypes.util.find_library("nvidia-ml")
    if found and found not in candidates:
        candidates.insert(0, found)
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def _mib(bytes_val):
    if bytes_val is None or bytes_val == NVML_VALUE_NOT_AVAILABLE:
        return None
    return round(bytes_val / (1024.0 * 1024.0), 1)


def _proc_name_from_procfs(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as stream:
            raw = stream.read().split(b"\x00")[0]
        if raw:
            return raw.decode("utf-8", errors="replace")
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/comm", encoding="utf-8") as stream:
            return stream.read().strip() or None
    except OSError:
        return None


class DirectNVML:
    """Thread-safe direct NVML reader with lazy initialization."""

    def __init__(self, lib=None):
        self._lock = threading.Lock()
        self._lib = lib
        self._load_attempted = lib is not None
        self._initialized = False

    def _get_func(self, *names):
        if self._lib is None:
            return None
        for name in names:
            fn = getattr(self._lib, name, None)
            if fn is not None:
                return fn
        return None

    def _error_string(self, code):
        fn = self._get_func("nvmlErrorString")
        if fn is not None:
            try:
                fn.restype = ctypes.c_char_p
                fn.argtypes = [ctypes.c_uint]
                text = fn(code)
                if text:
                    return text.decode("utf-8", errors="replace")
            except Exception:
                pass
        return f"NVML error code {code}"

    def _ensure_init(self):
        if not self._load_attempted:
            self._lib = _load_library()
            self._load_attempted = True
        if self._lib is None:
            return False, None
        if self._initialized:
            return True, None
        init_fn = self._get_func("nvmlInit_v2", "nvmlInit")
        if init_fn is None:
            return False, None
        init_fn.restype = ctypes.c_uint
        init_fn.argtypes = []
        rc = init_fn()
        if rc != NVML_SUCCESS:
            return True, f"Failed to initialize NVML: {self._error_string(rc)}"
        self._initialized = True
        atexit.register(self.shutdown)
        return True, None

    def shutdown(self):
        with self._lock:
            if self._initialized and self._lib is not None:
                fn = self._get_func("nvmlShutdown")
                if fn is not None:
                    try:
                        fn.restype = ctypes.c_uint
                        fn.argtypes = []
                        fn()
                    except Exception:
                        pass
                self._initialized = False

    def _call_string(self, fn_names, handle=None, size=96):
        fn = self._get_func(*fn_names)
        if fn is None:
            return None
        buf = ctypes.create_string_buffer(size)
        try:
            fn.restype = ctypes.c_uint
            if handle is None:
                fn.argtypes = [ctypes.c_char_p, ctypes.c_uint]
                rc = fn(buf, size)
            else:
                fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
                rc = fn(handle, buf, size)
        except Exception:
            return None
        if rc != NVML_SUCCESS:
            return None
        text = buf.value.decode("utf-8", errors="replace").strip()
        return text or None

    def _call_uint(self, fn_names, handle, *extra_args):
        fn = self._get_func(*fn_names)
        if fn is None:
            return None
        out = ctypes.c_uint(0)
        try:
            fn.restype = ctypes.c_uint
            fn.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * len(extra_args) + [ctypes.POINTER(ctypes.c_uint)]
            rc = fn(handle, *extra_args, ctypes.byref(out))
        except Exception:
            return None
        return out.value if rc == NVML_SUCCESS else None

    def _call_ulonglong(self, fn_names, handle, *extra_args):
        fn = self._get_func(*fn_names)
        if fn is None:
            return None
        out = ctypes.c_ulonglong(0)
        try:
            fn.restype = ctypes.c_uint
            fn.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * len(extra_args) + [ctypes.POINTER(ctypes.c_ulonglong)]
            rc = fn(handle, *extra_args, ctypes.byref(out))
        except Exception:
            return None
        return out.value if rc == NVML_SUCCESS else None

    def _read_processes(self, handle, fn_names, proc_type):
        for fn_name, struct_cls in fn_names:
            fn = self._get_func(fn_name)
            if fn is None:
                continue
            try:
                fn.restype = ctypes.c_uint
                fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(struct_cls)]
                count = ctypes.c_uint(0)
                rc = fn(handle, ctypes.byref(count), None)
                if rc == NVML_SUCCESS and count.value == 0:
                    return []
                if rc not in (NVML_SUCCESS, NVML_ERROR_INSUFFICIENT_SIZE):
                    continue
                size = max(count.value + 4, 8)
                buf = (struct_cls * size)()
                count = ctypes.c_uint(size)
                rc = fn(handle, ctypes.byref(count), buf)
                if rc != NVML_SUCCESS:
                    continue
                out = []
                for idx in range(count.value):
                    item = buf[idx]
                    name = self._process_name(item.pid)
                    out.append({
                        "pid": int(item.pid),
                        "type": proc_type,
                        "name": name,
                        "used_memory_mib": _mib(item.usedGpuMemory),
                    })
                return out
            except Exception:
                continue
        return []

    def _process_name(self, pid):
        fn = self._get_func("nvmlSystemGetProcessName")
        if fn is not None:
            buf = ctypes.create_string_buffer(256)
            try:
                fn.restype = ctypes.c_uint
                fn.argtypes = [ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]
                if fn(pid, buf, 256) == NVML_SUCCESS:
                    text = buf.value.decode("utf-8", errors="replace").strip()
                    if text:
                        return text
            except Exception:
                pass
        return _proc_name_from_procfs(pid)

    def _read_device(self, idx, handle, driver_version, cuda_version):
        minor = self._call_uint(("nvmlDeviceGetMinorNumber",), handle)
        gpu_index = minor if minor is not None else idx
        name = self._call_string(("nvmlDeviceGetName",), handle, 96) or f"GPU {gpu_index}"
        uuid = self._call_string(("nvmlDeviceGetUUID",), handle, 96)
        serial = self._call_string(("nvmlDeviceGetSerial",), handle, 64)
        vbios = self._call_string(("nvmlDeviceGetVbiosVersion",), handle, 64)

        arch_id = self._call_uint(("nvmlDeviceGetArchitecture",), handle)
        brand_id = self._call_uint(("nvmlDeviceGetBrand",), handle)

        # Compute capability
        compute_cap = None
        cc_fn = self._get_func("nvmlDeviceGetCudaComputeCapability")
        if cc_fn is not None:
            major, cminor = ctypes.c_int(0), ctypes.c_int(0)
            try:
                cc_fn.restype = ctypes.c_uint
                cc_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
                if cc_fn(handle, ctypes.byref(major), ctypes.byref(cminor)) == NVML_SUCCESS:
                    compute_cap = f"{major.value}.{cminor.value}"
            except Exception:
                pass

        # Utilization (GPU + Memory Controller + Encoder + Decoder)
        gpu_util = mem_util = enc_util = dec_util = None
        util_fn = self._get_func("nvmlDeviceGetUtilizationRates")
        if util_fn is not None:
            util = _NvmlUtilization()
            try:
                util_fn.restype = ctypes.c_uint
                util_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilization)]
                if util_fn(handle, ctypes.byref(util)) == NVML_SUCCESS:
                    gpu_util = float(util.gpu)
                    mem_util = float(util.memory)
            except Exception:
                pass

        for target, fn_name in (("enc", "nvmlDeviceGetEncoderUtilization"), ("dec", "nvmlDeviceGetDecoderUtilization")):
            fn = self._get_func(fn_name)
            if fn is not None:
                val, period = ctypes.c_uint(0), ctypes.c_uint(0)
                try:
                    fn.restype = ctypes.c_uint
                    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
                    if fn(handle, ctypes.byref(val), ctypes.byref(period)) == NVML_SUCCESS:
                        if target == "enc":
                            enc_util = float(val.value)
                        else:
                            dec_util = float(val.value)
                except Exception:
                    pass

        # Memory (v2 includes reserved; fallback to v1)
        mem_total = mem_used = mem_free = mem_reserved = None
        mem_v2_fn = self._get_func("nvmlDeviceGetMemoryInfo_v2")
        got_mem = False
        if mem_v2_fn is not None:
            mem2 = _NvmlMemoryV2()
            mem2.version = _NVML_MEMORY_V2_VERSION
            try:
                mem_v2_fn.restype = ctypes.c_uint
                mem_v2_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV2)]
                if mem_v2_fn(handle, ctypes.byref(mem2)) == NVML_SUCCESS:
                    mem_total = _mib(mem2.total)
                    mem_used = _mib(mem2.used)
                    mem_free = _mib(mem2.free)
                    mem_reserved = _mib(mem2.reserved)
                    got_mem = True
            except Exception:
                pass
        if not got_mem:
            mem_v1_fn = self._get_func("nvmlDeviceGetMemoryInfo")
            if mem_v1_fn is not None:
                mem1 = _NvmlMemoryV1()
                try:
                    mem_v1_fn.restype = ctypes.c_uint
                    mem_v1_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV1)]
                    if mem_v1_fn(handle, ctypes.byref(mem1)) == NVML_SUCCESS:
                        mem_total = _mib(mem1.total)
                        mem_used = _mib(mem1.used)
                        mem_free = _mib(mem1.free)
                except Exception:
                    pass

        # BAR1 Memory
        bar1_total = bar1_used = bar1_free = None
        bar1_fn = self._get_func("nvmlDeviceGetBAR1MemoryInfo")
        if bar1_fn is not None:
            bar1 = _NvmlBAR1Memory()
            try:
                bar1_fn.restype = ctypes.c_uint
                bar1_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlBAR1Memory)]
                if bar1_fn(handle, ctypes.byref(bar1)) == NVML_SUCCESS:
                    bar1_total = _mib(bar1.bar1Total)
                    bar1_used = _mib(bar1.bar1Used)
                    bar1_free = _mib(bar1.bar1Free)
            except Exception:
                pass

        # Thermal & Fan
        temp_gpu = self._call_uint(("nvmlDeviceGetTemperature",), handle, NVML_TEMPERATURE_GPU)
        temp_slow = self._call_uint(("nvmlDeviceGetTemperatureThreshold",), handle, NVML_TEMPERATURE_THRESHOLD_SLOWDOWN)
        temp_max = self._call_uint(("nvmlDeviceGetTemperatureThreshold",), handle, NVML_TEMPERATURE_THRESHOLD_GPU_MAX)
        if temp_max is None:
            temp_max = self._call_uint(("nvmlDeviceGetTemperatureThreshold",), handle, NVML_TEMPERATURE_THRESHOLD_SHUTDOWN)
        temp_target = self._call_uint(("nvmlDeviceGetTemperatureThreshold",), handle, NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_CURR)
        fan_speed = self._call_uint(("nvmlDeviceGetFanSpeed",), handle)

        # Power (NVML returns milliwatts)
        power_mw = self._call_uint(("nvmlDeviceGetPowerUsage",), handle)
        limit_mw = self._call_uint(("nvmlDeviceGetEnforcedPowerLimit", "nvmlDeviceGetPowerManagementLimit"), handle)
        default_mw = self._call_uint(("nvmlDeviceGetPowerManagementDefaultLimit",), handle)
        min_w = max_w = None
        constraints_fn = self._get_func("nvmlDeviceGetPowerManagementLimitConstraints")
        if constraints_fn is not None:
            lo, hi = ctypes.c_uint(0), ctypes.c_uint(0)
            try:
                constraints_fn.restype = ctypes.c_uint
                constraints_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
                if constraints_fn(handle, ctypes.byref(lo), ctypes.byref(hi)) == NVML_SUCCESS:
                    min_w = round(lo.value / 1000.0, 1)
                    max_w = round(hi.value / 1000.0, 1)
            except Exception:
                pass

        # Clocks
        def _clk(fn_name, kind):
            v = self._call_uint((fn_name,), handle, kind)
            return float(v) if v is not None else None

        clocks_mhz = {
            "graphics": _clk("nvmlDeviceGetClockInfo", NVML_CLOCK_GRAPHICS),
            "sm": _clk("nvmlDeviceGetClockInfo", NVML_CLOCK_SM),
            "memory": _clk("nvmlDeviceGetClockInfo", NVML_CLOCK_MEM),
            "video": _clk("nvmlDeviceGetClockInfo", NVML_CLOCK_VIDEO),
        }
        max_clocks_mhz = {
            "graphics": _clk("nvmlDeviceGetMaxClockInfo", NVML_CLOCK_GRAPHICS),
            "sm": _clk("nvmlDeviceGetMaxClockInfo", NVML_CLOCK_SM),
            "memory": _clk("nvmlDeviceGetMaxClockInfo", NVML_CLOCK_MEM),
            "video": _clk("nvmlDeviceGetMaxClockInfo", NVML_CLOCK_VIDEO),
        }

        # P-state & throttle/event reasons
        pstate_val = self._call_uint(("nvmlDeviceGetPerformanceState",), handle)
        pstate = f"P{pstate_val}" if pstate_val is not None and pstate_val <= 15 else None
        reasons_mask = self._call_ulonglong(
            ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"),
            handle,
        )
        throttle_reasons = []
        if reasons_mask is not None:
            for bit, label in _THROTTLE_BITS:
                if reasons_mask & bit:
                    throttle_reasons.append(label)

        # PCIe info & throughput
        pci_bus_id = None
        pci_fn = self._get_func("nvmlDeviceGetPciInfo_v3", "nvmlDeviceGetPciInfo_v2", "nvmlDeviceGetPciInfo")
        if pci_fn is not None:
            pci_info = _NvmlPciInfo()
            try:
                pci_fn.restype = ctypes.c_uint
                pci_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlPciInfo)]
                if pci_fn(handle, ctypes.byref(pci_info)) == NVML_SUCCESS:
                    raw_bus = pci_info.busId or pci_info.busIdLegacy
                    pci_bus_id = raw_bus.decode("utf-8", errors="replace").strip() or None
            except Exception:
                pass

        pcie_tx = self._call_uint(("nvmlDeviceGetPcieThroughput",), handle, NVML_PCIE_UTIL_TX_BYTES)
        pcie_rx = self._call_uint(("nvmlDeviceGetPcieThroughput",), handle, NVML_PCIE_UTIL_RX_BYTES)
        pcie = {
            "gen_current": self._call_uint(("nvmlDeviceGetCurrPcieLinkGeneration",), handle),
            "gen_max": self._call_uint(("nvmlDeviceGetMaxPcieLinkGeneration",), handle),
            "width_current": self._call_uint(("nvmlDeviceGetCurrPcieLinkWidth",), handle),
            "width_max": self._call_uint(("nvmlDeviceGetMaxPcieLinkWidth",), handle),
            "tx_kbps": float(pcie_tx) if pcie_tx is not None else None,
            "rx_kbps": float(pcie_rx) if pcie_rx is not None else None,
            "replay_counter": self._call_uint(("nvmlDeviceGetPcieReplayCounter",), handle),
        }

        # Modes
        cmode = self._call_uint(("nvmlDeviceGetComputeMode",), handle)
        pmode = self._call_uint(("nvmlDeviceGetPersistenceMode",), handle)
        dmode = self._call_uint(("nvmlDeviceGetDisplayActive",), handle)
        mig_cur = None
        mig_fn = self._get_func("nvmlDeviceGetMigMode")
        if mig_fn is not None:
            cur, pend = ctypes.c_uint(0), ctypes.c_uint(0)
            try:
                mig_fn.restype = ctypes.c_uint
                mig_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
                if mig_fn(handle, ctypes.byref(cur), ctypes.byref(pend)) == NVML_SUCCESS:
                    mig_cur = "Enabled" if cur.value else "Disabled"
            except Exception:
                pass

        # Encoder stats
        enc_sessions = enc_fps = enc_lat = None
        enc_fn = self._get_func("nvmlDeviceGetEncoderStats")
        if enc_fn is not None:
            s_cnt, fps, lat = ctypes.c_uint(0), ctypes.c_uint(0), ctypes.c_uint(0)
            try:
                enc_fn.restype = ctypes.c_uint
                enc_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
                                   ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
                if enc_fn(handle, ctypes.byref(s_cnt), ctypes.byref(fps), ctypes.byref(lat)) == NVML_SUCCESS:
                    enc_sessions = int(s_cnt.value)
                    enc_fps = float(fps.value)
                    enc_lat = float(lat.value)
            except Exception:
                pass

        # ECC errors
        ecc_raw = {
            "volatile_single": self._call_ulonglong(("nvmlDeviceGetTotalEccErrors",), handle,
                                                    NVML_MEMORY_ERROR_TYPE_CORRECTED, NVML_VOLATILE_ECC),
            "volatile_double": self._call_ulonglong(("nvmlDeviceGetTotalEccErrors",), handle,
                                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED, NVML_VOLATILE_ECC),
            "aggregate_single": self._call_ulonglong(("nvmlDeviceGetTotalEccErrors",), handle,
                                                     NVML_MEMORY_ERROR_TYPE_CORRECTED, NVML_AGGREGATE_ECC),
            "aggregate_double": self._call_ulonglong(("nvmlDeviceGetTotalEccErrors",), handle,
                                                     NVML_MEMORY_ERROR_TYPE_UNCORRECTED, NVML_AGGREGATE_ECC),
        }
        ecc_clean = {k: int(v) for k, v in ecc_raw.items() if v is not None}

        # Processes (merge compute + graphics by PID)
        compute_procs = self._read_processes(handle, (
            ("nvmlDeviceGetComputeRunningProcesses_v3", _NvmlProcessInfoV3),
            ("nvmlDeviceGetComputeRunningProcesses_v2", _NvmlProcessInfoV3),
            ("nvmlDeviceGetComputeRunningProcesses", _NvmlProcessInfoV1),
        ), "C")
        graphics_procs = self._read_processes(handle, (
            ("nvmlDeviceGetGraphicsRunningProcesses_v3", _NvmlProcessInfoV3),
            ("nvmlDeviceGetGraphicsRunningProcesses_v2", _NvmlProcessInfoV3),
            ("nvmlDeviceGetGraphicsRunningProcesses", _NvmlProcessInfoV1),
        ), "G")
        merged_procs = {}
        for p in compute_procs + graphics_procs:
            pid = p["pid"]
            if pid in merged_procs:
                existing = merged_procs[pid]
                if p["type"] not in existing["type"]:
                    existing["type"] = "C+G"
                if existing["used_memory_mib"] is None:
                    existing["used_memory_mib"] = p["used_memory_mib"]
            else:
                merged_procs[pid] = p

        return {
            "index": int(gpu_index),
            "uuid": uuid,
            "name": name,
            "utilization_percent": gpu_util,
            "memory_total_mib": mem_total,
            "memory_used_mib": mem_used,
            "temperature_c": float(temp_gpu) if temp_gpu is not None else None,
            "power_w": round(power_mw / 1000.0, 2) if power_mw is not None else None,

            "brand": _BRAND_NAMES.get(brand_id),
            "architecture": _ARCH_NAMES.get(arch_id),
            "compute_cap": compute_cap,
            "serial": serial,
            "vbios_version": vbios,
            "pci_bus_id": pci_bus_id,
            "driver_version": driver_version,
            "cuda_version": cuda_version,

            "memory_util_percent": mem_util,
            "encoder_util_percent": enc_util,
            "decoder_util_percent": dec_util,
            "jpeg_util_percent": None,
            "ofa_util_percent": None,

            "memory_free_mib": mem_free,
            "memory_reserved_mib": mem_reserved,
            "bar1_total_mib": bar1_total,
            "bar1_used_mib": bar1_used,
            "bar1_free_mib": bar1_free,

            "memory_temperature_c": None,
            "temp_slowdown_c": float(temp_slow) if temp_slow is not None else None,
            "temp_max_c": float(temp_max) if temp_max is not None else None,
            "temp_target_c": float(temp_target) if temp_target is not None else None,
            "fan_speed_percent": float(fan_speed) if fan_speed is not None else None,

            "power_limit_w": round(limit_mw / 1000.0, 1) if limit_mw is not None else None,
            "power_default_limit_w": round(default_mw / 1000.0, 1) if default_mw is not None else None,
            "power_min_limit_w": min_w,
            "power_max_limit_w": max_w,
            "power_state": pstate,

            "pstate": pstate,
            "throttle_reasons": throttle_reasons,
            "clocks_mhz": clocks_mhz,
            "max_clocks_mhz": max_clocks_mhz,
            "pcie": pcie,
            "modes": {
                "compute_mode": _COMPUTE_MODES.get(cmode),
                "persistence_mode": None if pmode is None else ("Enabled" if pmode else "Disabled"),
                "display_active": None if dmode is None else ("Enabled" if dmode else "Disabled"),
                "mig_mode": mig_cur,
            },
            "encoder_stats": {
                "sessions": enc_sessions,
                "avg_fps": enc_fps,
                "avg_latency_us": enc_lat,
            },
            "ecc_errors": ecc_clean or None,
            "processes": list(merged_procs.values()),
        }

    def collect(self):
        """Return ``(available, gpus, error, driver_version, cuda_version)``.

        When ``available`` is False, NVML library is not installed on this host
        so the caller should fall back to ``nvidia-smi``.
        """
        with self._lock:
            available, init_error = self._ensure_init()
            if not available:
                return False, [], None, None, None
            if init_error:
                return True, [], init_error, None, None

            count_fn = self._get_func("nvmlDeviceGetCount_v2", "nvmlDeviceGetCount")
            handle_fn = self._get_func("nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex")
            if count_fn is None or handle_fn is None:
                return False, [], None, None, None

            count = ctypes.c_uint(0)
            count_fn.restype = ctypes.c_uint
            count_fn.argtypes = [ctypes.POINTER(ctypes.c_uint)]
            rc = count_fn(ctypes.byref(count))
            if rc != NVML_SUCCESS:
                self._initialized = False
                return True, [], f"nvmlDeviceGetCount failed: {self._error_string(rc)}", None, None

            driver_version = self._call_string(("nvmlSystemGetDriverVersion",), None, 80)
            cuda_version = None
            cuda_fn = self._get_func("nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion")
            if cuda_fn is not None:
                cval = ctypes.c_int(0)
                try:
                    cuda_fn.restype = ctypes.c_uint
                    cuda_fn.argtypes = [ctypes.POINTER(ctypes.c_int)]
                    if cuda_fn(ctypes.byref(cval)) == NVML_SUCCESS and cval.value > 0:
                        cuda_version = f"{cval.value // 1000}.{(cval.value % 1000) // 10}"
                except Exception:
                    pass

            handle_fn.restype = ctypes.c_uint
            handle_fn.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            gpus = []
            for idx in range(count.value):
                handle = ctypes.c_void_p()
                rc = handle_fn(idx, ctypes.byref(handle))
                if rc != NVML_SUCCESS:
                    continue
                gpus.append(self._read_device(idx, handle, driver_version, cuda_version))

            return True, gpus, None, driver_version, cuda_version


_nvml_reader = DirectNVML()


def collect_gpus_nvml():
    """Collect GPU metrics directly from ``libnvidia-ml.so.1`` if available."""
    return _nvml_reader.collect()
