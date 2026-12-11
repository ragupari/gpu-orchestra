"""Small HTTP/SSE agent installed on each monitored Linux GPU host."""

import hmac
import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .metrics import collect_snapshot
from .network import resolve_bind_address, validate_port
from .tasks import execute_shard

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_INTERVAL = 1.0
MAX_TASK_BODY_BYTES = 16 * 1024 * 1024


class _DaemonHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


class TelemetryCollector:
    """Continuously samples host & GPU metrics in a background thread."""

    def __init__(self, interval=DEFAULT_SAMPLE_INTERVAL):
        if not isinstance(interval, (int, float)) or not 0.25 <= interval <= 60:
            raise ValueError("Sample interval must be between 0.25 and 60 seconds")
        self.interval = float(interval)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._version = 0
        self._snapshot = collect_snapshot()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=3)

    def _run(self):
        while not self._stop.wait(self.interval):
            snap = collect_snapshot()
            with self._cond:
                self._snapshot = snap
                self._version += 1
                self._cond.notify_all()

    def latest(self):
        with self._lock:
            return self._snapshot, self._version

    def wait_next(self, last_version, timeout=15.0):
        with self._cond:
            self._cond.wait_for(
                lambda: self._version != last_version or self._stop.is_set(),
                timeout=timeout,
            )
            return self._snapshot, self._version, self._stop.is_set()


def make_agent_handler(token, collector=None):
    class AgentHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Routine HTTP noise is suppressed; stream/metrics status is logged explicitly.
            pass

        def _authorized(self):
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied, "Bearer " + token):
                logger.warning("Rejected request from %s: invalid token",
                               self.client_address[0])
                self.send_response(401)
                self.send_header("WWW-Authenticate", "Bearer")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
            return True

        def do_GET(self):
            if self.path not in ("/metrics", "/stream"):
                self.send_error(404)
                return
            if not self._authorized():
                return
            if self.path == "/metrics":
                snapshot = collector.latest()[0] if collector else collect_snapshot()
                body = json.dumps(snapshot).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                logger.info("Served metrics to %s: %d GPU(s)%s",
                            self.client_address[0], len(snapshot["gpus"]),
                            "; GPU metrics error: " + snapshot["gpu_error"]
                            if snapshot.get("gpu_error") else "")
                return

            # Real-time Server-Sent Events stream
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            logger.info("Streaming real-time metrics to %s", self.client_address[0])
            last_version = -1
            try:
                while True:
                    if collector is not None:
                        if last_version == -1:
                            snapshot, version = collector.latest()
                            stopped = False
                        else:
                            snapshot, version, stopped = collector.wait_next(last_version, timeout=15.0)
                        if stopped:
                            break
                        if version == last_version:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        last_version = version
                    else:
                        snapshot = collect_snapshot()
                    payload = ("data: " + json.dumps(snapshot) + "\n\n").encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
                    if collector is None:
                        time.sleep(DEFAULT_SAMPLE_INTERVAL)
            except (BrokenPipeError, ConnectionResetError, OSError):
                logger.info("Stream disconnected for %s", self.client_address[0])

        def do_POST(self):
            if self.path != "/tasks/run":
                self.send_error(404)
                return
            if not self._authorized():
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_error(400, "Invalid Content-Length")
                return
            if length <= 0 or length > MAX_TASK_BODY_BYTES:
                self.send_error(413 if length > MAX_TASK_BODY_BYTES else 400, "Invalid body size")
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                task_name = payload.get("task", "unknown")
                logger.info("Running data-parallel shard '%s' from %s", task_name, self.client_address[0])
                result = execute_shard(payload)
                body = json.dumps({"ok": True, "result": result}).encode("utf-8")
                status = 200
                logger.info("Completed shard '%s' (%s) in %.1f ms",
                            task_name, result.get("backend", "?"), result.get("compute_ms", 0.0))
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                body = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                status = 400
            except Exception as exc:
                logger.exception("Shard execution failed")
                body = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                status = 500
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return AgentHandler


def serve_agent(bind, port, interval=None):
    validate_port(port)
    bind = resolve_bind_address(bind)
    if interval is None:
        env_interval = os.environ.get("GPU_ORCHESTRA_SAMPLE_INTERVAL", "").strip()
        interval = float(env_interval) if env_interval else DEFAULT_SAMPLE_INTERVAL
    token = os.environ.get("GPU_ORCHESTRA_TOKEN")
    if not token:
        raise ValueError("GPU_ORCHESTRA_TOKEN must be set on every agent")
    collector = TelemetryCollector(interval=interval)
    collector.start()
    server = _DaemonHTTPServer((bind, port), make_agent_handler(token, collector))
    logger.info("Agent listening on http://%s:%d (/metrics, /stream; sample interval %.2fs)",
                bind, port, collector.interval)
    try:
        server.serve_forever()
    finally:
        collector.stop()
        server.server_close()
        logger.info("Agent stopped")
