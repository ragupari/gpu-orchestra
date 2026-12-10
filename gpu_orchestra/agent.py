"""Small HTTP agent installed on each monitored Linux GPU host."""

import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .metrics import collect_snapshot


def make_agent_handler(token):
    class AgentHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/metrics":
                self.send_error(404)
                return
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied, "Bearer " + token):
                self.send_response(401)
                self.send_header("WWW-Authenticate", "Bearer")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = json.dumps(collect_snapshot()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return AgentHandler


def serve_agent(bind, port):
    token = os.environ.get("GPU_ORCHESTRA_TOKEN")
    if not token:
        raise ValueError("GPU_ORCHESTRA_TOKEN must be set on every agent")
    server = ThreadingHTTPServer((bind, port), make_agent_handler(token))
    try:
        server.serve_forever()
    finally:
        server.server_close()
