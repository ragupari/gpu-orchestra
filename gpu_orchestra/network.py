"""Port range enforcement (7000-7999) and local IP address detection."""

import ipaddress
import os
import re
import socket
import subprocess

PORT_MIN = 7000
PORT_MAX = 7999
DEFAULT_AGENT_PORT = 7765
DEFAULT_COORDINATOR_PORT = 7080

_VIRTUAL_IFACE_PREFIXES = ("lo", "docker", "br-", "veth", "virbr", "cni", "flannel", "kube")


def validate_port(port):
    """Ensure *port* is an integer within the allowed 7000-7999 range."""
    if isinstance(port, bool) or not isinstance(port, int):
        raise ValueError(f"Port must be an integer between {PORT_MIN} and {PORT_MAX}")
    if not PORT_MIN <= port <= PORT_MAX:
        raise ValueError(f"Port must be between {PORT_MIN} and {PORT_MAX}, got {port}")
    return port


def _is_usable_ipv4(value):
    try:
        addr = ipaddress.IPv4Address(value)
    except ValueError:
        return False
    return not (addr.is_loopback or addr.is_unspecified or addr.is_link_local or addr.is_multicast)


def _udp_probe_ip(target_host, target_port=1):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((target_host, target_port))
            candidate = sock.getsockname()[0]
            if _is_usable_ipv4(candidate):
                return candidate
    except OSError:
        return None
    return None


def _interface_ips_linux():
    try:
        result = subprocess.run(
            ["ip", "-4", "-o", "addr", "show", "scope", "global", "up"],
            capture_output=True, text=True, timeout=3, check=True,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return []
    preferred, fallback = [], []
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        iface = parts[1]
        ip_str = parts[3].split("/")[0]
        if not _is_usable_ipv4(ip_str):
            continue
        if iface.startswith(_VIRTUAL_IFACE_PREFIXES):
            fallback.append(ip_str)
        else:
            preferred.append(ip_str)
    return preferred + fallback


def _interface_ips_ifconfig():
    try:
        result = subprocess.run(
            ["ifconfig"], capture_output=True, text=True, timeout=3, check=True,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return []
    preferred, fallback = [], []
    current_iface = ""
    for line in result.stdout.splitlines():
        if line and not line[0].isspace():
            current_iface = line.split(":", 1)[0]
            continue
        match = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\b", line)
        if not match:
            continue
        ip_str = match.group(1)
        if not _is_usable_ipv4(ip_str):
            continue
        if current_iface.startswith(_VIRTUAL_IFACE_PREFIXES) or current_iface.startswith("utun"):
            fallback.append(ip_str)
        else:
            preferred.append(ip_str)
    return preferred + fallback


def detect_local_ip(peer_host=None):
    """Detect the primary non-loopback IPv4 address of this machine.

    Respects ``GPU_ORCHESTRA_IP`` if explicitly set in the environment.
    """
    override = os.environ.get("GPU_ORCHESTRA_IP", "").strip()
    if override:
        return override

    if peer_host and _is_usable_ipv4(peer_host):
        probed = _udp_probe_ip(peer_host, DEFAULT_AGENT_PORT)
        if probed:
            return probed

    for target in ("10.255.255.255", "1.1.1.1"):
        probed = _udp_probe_ip(target, 80)
        if probed:
            return probed

    for candidates in (_interface_ips_linux(), _interface_ips_ifconfig()):
        if candidates:
            return candidates[0]

    try:
        host_ip = socket.gethostbyname(socket.gethostname())
        if _is_usable_ipv4(host_ip):
            return host_ip
    except OSError:
        pass

    return "127.0.0.1"


def resolve_bind_address(bind, peer_host=None):
    """Resolve ``'auto'`` or empty bind addresses to the detected local IP."""
    if not bind or bind == "auto":
        return detect_local_ip(peer_host=peer_host)
    return bind


def find_available_port(bind, start_port=DEFAULT_COORDINATOR_PORT):
    """Return the first bindable TCP port in 7000-7999 starting at *start_port*."""
    start_port = validate_port(start_port)
    candidates = list(range(start_port, PORT_MAX + 1)) + list(range(PORT_MIN, start_port))
    for port in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((bind, port))
                return port
            except OSError:
                continue
    raise OSError(f"No available TCP port in range {PORT_MIN}-{PORT_MAX} on {bind}")
