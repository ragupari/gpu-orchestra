"""Small HTTP agent installed on each monitored Linux GPU host."""

import hmac
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .metrics import collect_snapshot
from .network import resolve_bind_address, validate_port

logger = logging.getLogger(__name__)


def make_agent_handler(token):
    class AgentHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # The useful request status is logged below without routine HTTP noise.
            pass

        def do_GET(self):
            if self.path != "/metrics":
                self.send_error(404)
                return
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied, "Bearer " + token):
                logger.warning("Rejected metrics request from %s: invalid token",
                               self.client_address[0])
                self.send_response(401)
                self.send_header("WWW-Authenticate", "Bearer")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            snapshot = collect_snapshot()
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
                        if snapshot["gpu_error"] else "")

    return AgentHandler


def serve_agent(bind, port):
    validate_port(port)
    bind = resolve_bind_address(bind)
    token = os.environ.get("GPU_ORCHESTRA_TOKEN")
    if not token:
        raise ValueError("GPU_ORCHESTRA_TOKEN must be set on every agent")
    server = ThreadingHTTPServer((bind, port), make_agent_handler(token))
    logger.info("Agent listening on http://%s:%d/metrics", bind, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        logger.info("Agent stopped")
