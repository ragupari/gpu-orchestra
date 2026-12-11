"""Poll an explicit set of agents and serve a local status dashboard."""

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
    if not isinstance(interval, (int, float)) or not 2 <= interval <= 3600:
        raise ValueError("poll_interval_seconds must be between 2 and 3600")
    return servers, interval


class Monitor:
    def __init__(self, servers, token, interval):
        self.servers = servers
        self.token = token
        self.interval = interval
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.state = {s["name"]: {"name": s["name"], "url": s["url"],
                                   "status": "waiting", "last_seen": None,
                                   "snapshot": None, "error": None} for s in servers}

    def poll_one(self, server):
        name = server["name"]
        request = urllib.request.Request(server["url"].rstrip("/") + "/metrics",
                                         headers={"Authorization": "Bearer " + self.token})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                snapshot = json.load(response)
            if not isinstance(snapshot, dict) or not isinstance(snapshot.get("gpus"), list):
                raise ValueError("Invalid metrics response")
            update = {"status": "online", "last_seen": time.time(),
                      "snapshot": snapshot, "error": None}
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            update = {"status": "offline", "error": str(exc)}
        with self.lock:
            self.state[name].update(update)
        if update["status"] == "online":
            logger.info("%s online: %d GPU(s)%s", name, len(snapshot["gpus"]),
                        "; GPU metrics error: " + snapshot["gpu_error"]
                        if snapshot.get("gpu_error") else "")
        else:
            logger.warning("%s offline: %s", name, update["error"])

    def run(self):
        while not self.stop_event.is_set():
            for number, server in enumerate(self.servers, start=1):
                if self.stop_event.is_set():
                    break
                logger.info("Polling %s (%d/%d)", server["name"], number,
                            len(self.servers))
                self.poll_one(server)
            logger.info("Poll cycle complete; next cycle in %s seconds", self.interval)
            self.stop_event.wait(self.interval)

    def snapshot(self):
        with self.lock:
            return {"generated_at": time.time(), "poll_interval_seconds": self.interval,
                    "servers": list(json.loads(json.dumps(self.state)).values())}


def make_dashboard_handler(monitor):
    dashboard = (Path(__file__).parent / "dashboard.html").read_bytes()

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Browser refreshes are routine; poll results are logged separately.
            pass

        def do_GET(self):
            if self.path == "/":
                body, content_type = dashboard, "text/html; charset=utf-8"
            elif self.path == "/api/servers":
                body = json.dumps(monitor.snapshot()).encode("utf-8")
                content_type = "application/json; charset=utf-8"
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

    return DashboardHandler


def serve_coordinator(config_path, token, bind, port, auto_port=False):
    validate_port(port)
    servers, interval = load_config(config_path)
    first_host = urllib.parse.urlsplit(servers[0]["url"]).hostname
    bind = resolve_bind_address(bind, peer_host=first_host)
    monitor = Monitor(servers, token, interval)
    worker = threading.Thread(target=monitor.run, daemon=True)
    handler = make_dashboard_handler(monitor)
    try:
        server = ThreadingHTTPServer((bind, port), handler)
    except OSError as exc:
        if not auto_port or exc.errno != errno.EADDRINUSE:
            raise
        fallback_port = find_available_port(bind, port)
        logger.warning("Port %d is in use on %s; using %d instead", port, bind, fallback_port)
        port = fallback_port
        server = ThreadingHTTPServer((bind, port), handler)
    logger.info("Coordinator listening on http://%s:%d with %d server(s); poll interval %s seconds",
                bind, port, len(servers), interval)
    worker.start()
    try:
        server.serve_forever()
    finally:
        monitor.stop_event.set()
        server.server_close()
        worker.join(timeout=6)
        logger.info("Coordinator stopped")
