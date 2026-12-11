"""Stream/poll an explicit set of agents and serve a real-time status dashboard."""

import errno
import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .network import find_available_port, resolve_bind_address, validate_port

logger = logging.getLogger(__name__)


class _DaemonHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    servers = config.get("servers")
    if not isinstance(servers, list) or not servers:
        raise ValueError("Config must contain a nonempty servers list")
    names = set()
    for server in servers:
        if not isinstance(server, dict) or not isinstance(server.get("name"), str):
            raise ValueError("Each server needs a name and URL")
        if server["name"] in names or not server["name"].strip():
            raise ValueError("Server names must be unique and nonempty")
        names.add(server["name"])
        url = urllib.parse.urlsplit(server.get("url", ""))
        if (url.scheme != "http" or not url.hostname or url.username or url.password
                or url.path not in ("", "/") or url.query or url.fragment):
            raise ValueError("Server URL must be an HTTP origin, e.g. http://10.0.0.2:7765")
        if url.port is None:
            raise ValueError("Server URL must include an explicit port in 7000-7999, e.g. http://10.0.0.2:7765")
        validate_port(url.port)
    interval = config.get("poll_interval_seconds", 10)
    if not isinstance(interval, (int, float)) or not 0.5 <= interval <= 3600:
        raise ValueError("poll_interval_seconds must be between 0.5 and 3600")
    return servers, interval


class Monitor:
    def __init__(self, servers, token, interval):
        self.servers = servers
        self.token = token
        self.interval = interval
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.version = 0
        self.stop_event = threading.Event()
        self.state = {s["name"]: {"name": s["name"], "url": s["url"],
                                   "status": "waiting", "mode": "connecting",
                                   "last_seen": None, "snapshot": None,
                                   "error": None} for s in servers}

    def _apply_snapshot(self, name, snapshot, mode):
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("gpus"), list):
            raise ValueError("Invalid metrics response")
        with self.condition:
            prev_status = self.state[name]["status"]
            prev_err = (self.state[name]["snapshot"] or {}).get("gpu_error")
            self.state[name].update({
                "status": "online",
                "mode": mode,
                "last_seen": time.time(),
                "snapshot": snapshot,
                "error": None,
            })
            self.version += 1
            self.condition.notify_all()
        if prev_status != "online" or snapshot.get("gpu_error") != prev_err:
            logger.info("%s online (%s): %d GPU(s)%s", name, mode, len(snapshot["gpus"]),
                        "; GPU metrics error: " + snapshot["gpu_error"]
                        if snapshot.get("gpu_error") else "")

    def _mark_offline(self, name, error_text):
        with self.condition:
            prev_status = self.state[name]["status"]
            prev_err = self.state[name]["error"]
            self.state[name].update({
                "status": "offline",
                "error": error_text,
            })
            self.version += 1
            self.condition.notify_all()
        if prev_status != "offline" or error_text != prev_err:
            logger.warning("%s offline: %s", name, error_text)

    def poll_one(self, server):
        name = server["name"]
        request = urllib.request.Request(server["url"].rstrip("/") + "/metrics",
                                         headers={"Authorization": "Bearer " + self.token})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                snapshot = json.load(response)
            self._apply_snapshot(name, snapshot, mode="poll")
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            self._mark_offline(name, str(exc))

    def _stream_server(self, server):
        """Consume an agent's SSE /stream endpoint. Returns False if unsupported (HTTP 404)."""
        name = server["name"]
        request = urllib.request.Request(
            server["url"].rstrip("/") + "/stream",
            headers={"Authorization": "Bearer " + self.token, "Accept": "text/event-stream"},
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                while not self.stop_event.is_set():
                    raw = response.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        payload = line[5:].strip()
                        if payload:
                            self._apply_snapshot(name, json.loads(payload), mode="stream")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            self._mark_offline(name, str(exc))
        except (OSError, ValueError) as exc:
            if not self.stop_event.is_set():
                self._mark_offline(name, str(exc))
        return True

    def _watch_server(self, server):
        backoff = 1.0
        stream_supported = True
        while not self.stop_event.is_set():
            if stream_supported:
                started = time.monotonic()
                stream_supported = self._stream_server(server)
                if not stream_supported:
                    logger.info("%s does not support /stream; falling back to HTTP polling", server["name"])
                    continue
                if time.monotonic() - started > 5.0:
                    backoff = 1.0
                self.stop_event.wait(backoff)
                backoff = min(backoff * 1.5, 5.0)
            else:
                self.poll_one(server)
                self.stop_event.wait(self.interval)

    def start_watchers(self):
        threads = []
        for server in self.servers:
            thread = threading.Thread(target=self._watch_server, args=(server,), daemon=True)
            thread.start()
            threads.append(thread)
        return threads

    def run(self):
        threads = self.start_watchers()
        self.stop_event.wait()
        for thread in threads:
            thread.join(timeout=2)

    def stop(self):
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()

    def snapshot(self):
        with self.lock:
            return {
                "generated_at": time.time(),
                "poll_interval_seconds": self.interval,
                "servers": list(json.loads(json.dumps(self.state)).values()),
            }

    def wait_for_update(self, last_version, timeout=15.0):
        with self.condition:
            self.condition.wait_for(
                lambda: self.version != last_version or self.stop_event.is_set(),
                timeout=timeout,
            )
            return self.version, self.stop_event.is_set()


def make_dashboard_handler(monitor):
    dashboard = (Path(__file__).parent / "dashboard.html").read_bytes()

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Browser refreshes are routine; server transitions are logged separately.
            pass

        def do_GET(self):
            if self.path == "/":
                body, content_type = dashboard, "text/html; charset=utf-8"
            elif self.path == "/api/servers":
                body = json.dumps(monitor.snapshot()).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            elif self.path == "/api/stream":
                self._serve_stream()
                return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            last_version = -1
            try:
                while not monitor.stop_event.is_set():
                    if last_version != -1:
                        version, stopped = monitor.wait_for_update(last_version, timeout=15.0)
                        if stopped:
                            break
                        if version == last_version:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        last_version = version
                    else:
                        with monitor.lock:
                            last_version = monitor.version
                    payload = ("data: " + json.dumps(monitor.snapshot()) + "\n\n").encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    return DashboardHandler


def serve_coordinator(config_path, token, bind, port, auto_port=False):
    validate_port(port)
    servers, interval = load_config(config_path)
    first_host = urllib.parse.urlsplit(servers[0]["url"]).hostname
    bind = resolve_bind_address(bind, peer_host=first_host)
    monitor = Monitor(servers, token, interval)
    handler = make_dashboard_handler(monitor)
    try:
        server = _DaemonHTTPServer((bind, port), handler)
    except OSError as exc:
        if not auto_port or exc.errno != errno.EADDRINUSE:
            raise
        fallback_port = find_available_port(bind, port)
        logger.warning("Port %d is in use on %s; using %d instead", port, bind, fallback_port)
        port = fallback_port
        server = _DaemonHTTPServer((bind, port), handler)
    logger.info("Coordinator listening on http://%s:%d with %d server(s) (real-time SSE + /api/servers)",
                bind, port, len(servers))
    watchers = monitor.start_watchers()
    try:
        server.serve_forever()
    finally:
        monitor.stop()
        server.server_close()
        for thread in watchers:
            thread.join(timeout=2)
        logger.info("Coordinator stopped")
