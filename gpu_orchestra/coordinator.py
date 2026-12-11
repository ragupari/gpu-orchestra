"""Stream/poll an explicit set of agents, run data-parallel jobs, and serve the dashboard."""

import concurrent.futures
import errno
import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .network import find_available_port, resolve_bind_address, validate_port
from .tasks import (
    SUPPORTED_STRATEGIES,
    SUPPORTED_TASKS,
    average_nn_weights,
    compute_shards,
    init_nn_weights,
    merge_gemm_results,
    merge_monte_carlo_results,
)

logger = logging.getLogger(__name__)

MAX_JOB_HISTORY = 50
MAX_API_BODY_BYTES = 1 * 1024 * 1024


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


class JobManager:
    """Dispatches data-parallel tasks across online GPU agents and merges results."""

    def __init__(self, monitor):
        self.monitor = monitor
        self._lock = threading.Lock()
        self._jobs = {}
        self._order = []

    def _notify(self):
        with self.monitor.condition:
            self.monitor.version += 1
            self.monitor.condition.notify_all()

    def list_jobs(self):
        with self._lock:
            return [json.loads(json.dumps(self._jobs[jid])) for jid in reversed(self._order)]

    def get_job(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            return json.loads(json.dumps(job)) if job is not None else None

    def _send_shard(self, url, payload, timeout):
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url.rstrip("/") + "/tasks/run",
            data=body,
            headers={
                "Authorization": "Bearer " + self.monitor.token,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(data.get("error") or "Worker returned failure")
        return data["result"]

    def submit(self, spec):
        if not isinstance(spec, dict):
            raise ValueError("Job payload must be a JSON object")
        task = spec.get("task")
        if task not in SUPPORTED_TASKS:
            raise ValueError(f"Unsupported task {task!r}; choose from {SUPPORTED_TASKS}")
        strategy = spec.get("strategy", "adaptive")
        if strategy not in SUPPORTED_STRATEGIES:
            raise ValueError(f"Unsupported strategy {strategy!r}; choose from {SUPPORTED_STRATEGIES}")
        deadline = spec.get("deadline_seconds")
        if deadline is not None:
            deadline = float(deadline)
            if not 1.0 <= deadline <= 3600.0:
                raise ValueError("deadline_seconds must be between 1 and 3600")
        params = dict(spec.get("params") or {})
        selected_nodes = spec.get("nodes") or None
        if selected_nodes is not None and not isinstance(selected_nodes, list):
            raise ValueError("nodes must be a list of server names")

        # Determine total shardable units for the chosen workload
        if task == "gemm":
            size = int(params.get("size", 4096))
            repeats = int(params.get("repeats", 3))
            if not 16 <= size <= 16384 or not 1 <= repeats <= 50:
                raise ValueError("GEMM requires size in 16..16384 and repeats in 1..50")
            params["size"] = size
            params["repeats"] = repeats
            params["seed"] = int(params.get("seed", 42))
            total_units = size
            unit_label = "rows"
        elif task == "monte_carlo":
            samples = int(params.get("samples", 100_000_000))
            if not 1000 <= samples <= 2_000_000_000:
                raise ValueError("Monte Carlo requires samples in 1,000..2,000,000,000")
            params["samples"] = samples
            params["seed"] = int(params.get("seed", 42))
            total_units = samples
            unit_label = "samples"
        else:  # nn_train
            samples = int(params.get("samples", 90_000))
            features = int(params.get("features", 128))
            hidden = int(params.get("hidden", 256))
            classes = int(params.get("classes", 10))
            epochs = int(params.get("epochs", 4))
            batch_size = int(params.get("batch_size", 512))
            lr = float(params.get("lr", 0.05))
            if not 100 <= samples <= 5_000_000 or not 1 <= epochs <= 30:
                raise ValueError("NN training requires samples in 100..5,000,000 and epochs in 1..30")
            if not 1 <= batch_size <= 65536 or not 0.0 < lr <= 10.0:
                raise ValueError("NN training requires batch_size in 1..65536 and lr in (0, 10]")
            params.update({
                "samples": samples, "features": features, "hidden": hidden,
                "classes": classes, "epochs": epochs, "batch_size": batch_size,
                "lr": lr, "seed": int(params.get("seed", 42)),
            })
            total_units = samples
            unit_label = "samples"

        server_states = self.monitor.snapshot(include_jobs=False)["servers"]
        shards = compute_shards(server_states, total_units, strategy=strategy, selected_names=selected_nodes)

        job_id = "job-" + uuid.uuid4().hex[:8]
        now = time.time()
        job = {
            "id": job_id,
            "task": task,
            "strategy": strategy,
            "params": params,
            "unit_label": unit_label,
            "total_units": total_units,
            "deadline_seconds": deadline,
            "status": "running",
            "progress_pct": 0.0,
            "stage": "Dispatching shards",
            "created_at": now,
            "finished_at": None,
            "wall_ms": None,
            "met_deadline": None,
            "speedup": None,
            "result": None,
            "epoch_history": [],
            "error": None,
            "shards": [
                {
                    "name": sh["name"],
                    "url": sh["url"],
                    "start": sh["start"],
                    "end": sh["end"],
                    "units": sh["units"],
                    "weight_pct": sh["weight_pct"],
                    "status": "running",
                    "backend": None,
                    "device_name": None,
                    "compute_ms": None,
                    "throughput": None,
                    "error": None,
                }
                for sh in shards
            ],
        }

        with self._lock:
            self._jobs[job_id] = job
            self._order.append(job_id)
            while len(self._order) > MAX_JOB_HISTORY:
                evict = self._order.pop(0)
                self._jobs.pop(evict, None)
        self._notify()

        logger.info("Submitted data-parallel %s '%s' (%s split) across %d node(s): %s",
                    job_id, task, strategy, len(shards),
                    ", ".join(f"{s['name']}({s['weight_pct']}%)" for s in shards))

        worker = threading.Thread(target=self._execute_job, args=(job_id,), daemon=True)
        worker.start()
        return self.get_job(job_id)

    def _execute_job(self, job_id):
        job = self.get_job(job_id)
        if not job:
            return
        task = job["task"]
        params = job["params"]
        shards = job["shards"]
        deadline = job["deadline_seconds"]
        rpc_timeout = max(30.0, (deadline * 2.0) if deadline else 180.0)
        t_start = time.perf_counter()

        try:
            if task in ("gemm", "monte_carlo"):
                self._run_single_round(job_id, task, params, shards, rpc_timeout, t_start)
            else:
                self._run_nn_epochs(job_id, params, shards, rpc_timeout, t_start)
        except Exception as exc:
            wall_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["status"] = "failed"
                    j["stage"] = "Failed"
                    j["error"] = str(exc)
                    j["wall_ms"] = wall_ms
                    j["finished_at"] = time.time()
            logger.error("Job %s failed: %s", job_id, exc)
            self._notify()

    def _run_single_round(self, job_id, task, params, shards, timeout, t_start):
        results_by_idx = {}
        completed_count = 0

        def _dispatch(idx, sh):
            payload = dict(params)
            payload.update({"task": task, "shard_start": sh["start"], "shard_end": sh["end"]})
            return idx, self._send_shard(sh["url"], payload, timeout)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as pool:
            future_to_idx = {pool.submit(_dispatch, i, sh): i for i, sh in enumerate(shards)}
            for fut in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[fut]
                try:
                    _, res = fut.result()
                except Exception as exc:
                    with self._lock:
                        j = self._jobs[job_id]
                        j["shards"][idx]["status"] = "failed"
                        j["shards"][idx]["error"] = str(exc)
                    raise RuntimeError(f"Shard {shards[idx]['name']} failed: {exc}") from exc
                results_by_idx[idx] = res
                completed_count += 1
                with self._lock:
                    j = self._jobs[job_id]
                    sh_entry = j["shards"][idx]
                    sh_entry["status"] = "completed"
                    sh_entry["backend"] = res.get("backend")
                    sh_entry["device_name"] = res.get("device_name")
                    sh_entry["compute_ms"] = res.get("compute_ms")
                    if task == "gemm":
                        sh_entry["throughput"] = f"{res.get('gflops', 0)} GFLOPS"
                    else:
                        sh_entry["throughput"] = f"{res.get('msamples_per_sec', 0)} M/s"
                    j["progress_pct"] = round(100.0 * completed_count / len(shards), 1)
                    j["stage"] = f"Completed {completed_count}/{len(shards)} shards"
                self._notify()

        ordered = [results_by_idx[i] for i in range(len(shards))]
        wall_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        sum_compute = sum(r.get("compute_ms", 0.0) for r in ordered)
        speedup = round(sum_compute / wall_ms, 2) if wall_ms > 0 else 1.0
        merged = merge_gemm_results(ordered, wall_ms) if task == "gemm" else merge_monte_carlo_results(ordered, wall_ms)

        with self._lock:
            j = self._jobs[job_id]
            deadline = j["deadline_seconds"]
            met = True if deadline is None else ((wall_ms / 1000.0) <= deadline)
            j["status"] = "completed"
            j["progress_pct"] = 100.0
            j["stage"] = "Completed" if met else "Completed (over deadline)"
            j["wall_ms"] = wall_ms
            j["finished_at"] = time.time()
            j["met_deadline"] = met
            j["speedup"] = speedup
            j["result"] = merged
        logger.info("Job %s (%s) completed in %.1f ms (speedup %.2fx)", job_id, task, wall_ms, speedup)
        self._notify()

    def _run_nn_epochs(self, job_id, params, shards, timeout, t_start):
        epochs = params["epochs"]
        weights_b64 = init_nn_weights(params["features"], params["hidden"], params["classes"], params["seed"])
        total_compute_by_idx = [0.0] * len(shards)
        epoch_history = []

        for epoch in range(1, epochs + 1):
            with self._lock:
                j = self._jobs[job_id]
                j["stage"] = f"Epoch {epoch}/{epochs}: training on {len(shards)} node(s)"
            self._notify()

            def _dispatch(idx, sh):
                payload = dict(params)
                payload.update({
                    "task": "nn_train_epoch",
                    "epoch": epoch,
                    "shard_start": sh["start"],
                    "shard_end": sh["end"],
                    "weights_b64": weights_b64,
                })
                return idx, self._send_shard(sh["url"], payload, timeout)

            round_results = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as pool:
                future_to_idx = {pool.submit(_dispatch, i, sh): i for i, sh in enumerate(shards)}
                for fut in concurrent.futures.as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    try:
                        _, res = fut.result()
                    except Exception as exc:
                        with self._lock:
                            j = self._jobs[job_id]
                            j["shards"][idx]["status"] = "failed"
                            j["shards"][idx]["error"] = str(exc)
                        raise RuntimeError(f"Shard {shards[idx]['name']} failed on epoch {epoch}: {exc}") from exc
                    round_results[idx] = res

            ordered = [round_results[i] for i in range(len(shards))]
            total_samples = sum(r["samples"] for r in ordered)
            avg_loss = sum(r["loss"] * r["samples"] for r in ordered) / max(1, total_samples)
            avg_acc = sum(r["accuracy"] * r["samples"] for r in ordered) / max(1, total_samples)
            weights_b64 = average_nn_weights([(r["samples"], r["weights_b64"]) for r in ordered])

            epoch_summary = {
                "epoch": epoch,
                "loss": round(avg_loss, 4),
                "accuracy": round(avg_acc, 2),
                "max_node_ms": round(max(r["compute_ms"] for r in ordered), 2),
            }
            epoch_history.append(epoch_summary)

            with self._lock:
                j = self._jobs[job_id]
                for i, r in enumerate(ordered):
                    total_compute_by_idx[i] += r.get("compute_ms", 0.0)
                    sh_entry = j["shards"][i]
                    sh_entry["backend"] = r.get("backend")
                    sh_entry["device_name"] = r.get("device_name")
                    sh_entry["compute_ms"] = round(total_compute_by_idx[i], 2)
                    sh_entry["throughput"] = f"{r.get('samples_per_sec', 0)} samp/s"
                    sh_entry["status"] = "completed" if epoch == epochs else f"epoch {epoch}/{epochs}"
                j["epoch_history"] = list(epoch_history)
                j["progress_pct"] = round(100.0 * epoch / epochs, 1)
                j["stage"] = f"Epoch {epoch}/{epochs} synced (loss {epoch_summary['loss']}, acc {epoch_summary['accuracy']}%)"
            self._notify()

        wall_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        sum_compute = sum(total_compute_by_idx)
        speedup = round(sum_compute / wall_ms, 2) if wall_ms > 0 else 1.0
        total_processed = params["samples"] * epochs
        cluster_rate = round(total_processed / (wall_ms / 1000.0), 1) if wall_ms > 0 else 0.0

        with self._lock:
            j = self._jobs[job_id]
            deadline = j["deadline_seconds"]
            met = True if deadline is None else ((wall_ms / 1000.0) <= deadline)
            j["status"] = "completed"
            j["progress_pct"] = 100.0
            j["stage"] = "Completed" if met else "Completed (over deadline)"
            j["wall_ms"] = wall_ms
            j["finished_at"] = time.time()
            j["met_deadline"] = met
            j["speedup"] = speedup
            j["result"] = {
                "epochs": epochs,
                "total_samples_processed": total_processed,
                "final_loss": epoch_history[-1]["loss"],
                "final_accuracy": epoch_history[-1]["accuracy"],
                "cluster_samples_per_sec": cluster_rate,
            }
        logger.info("Job %s (nn_train) completed %d epochs in %.1f ms (speedup %.2fx, acc %.2f%%)",
                    job_id, epochs, wall_ms, speedup, epoch_history[-1]["accuracy"])
        self._notify()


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
        self.job_manager = JobManager(self)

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

    def snapshot(self, include_jobs=True):
        with self.lock:
            payload = {
                "generated_at": time.time(),
                "poll_interval_seconds": self.interval,
                "servers": list(json.loads(json.dumps(self.state)).values()),
            }
        if include_jobs:
            payload["jobs"] = self.job_manager.list_jobs()
        return payload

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
            pass

        def _send_json(self, status, data):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                body = dashboard
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/servers":
                self._send_json(200, monitor.snapshot())
                return
            if self.path == "/api/jobs":
                self._send_json(200, {"jobs": monitor.job_manager.list_jobs()})
                return
            if self.path.startswith("/api/jobs/"):
                job_id = self.path[len("/api/jobs/"):]
                job = monitor.job_manager.get_job(job_id)
                if job is None:
                    self._send_json(404, {"error": f"Unknown job {job_id}"})
                else:
                    self._send_json(200, job)
                return
            if self.path == "/api/stream":
                self._serve_stream()
                return
            self.send_error(404)

        def do_POST(self):
            if self.path != "/api/jobs":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return
            if length <= 0 or length > MAX_API_BODY_BYTES:
                self._send_json(400, {"error": "Invalid request body size"})
                return
            raw = self.rfile.read(length)
            try:
                spec = json.loads(raw.decode("utf-8"))
                job = monitor.job_manager.submit(spec)
                self._send_json(202, job)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                logger.exception("Job submission failed")
                self._send_json(500, {"error": str(exc)})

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
    logger.info("Coordinator listening on http://%s:%d with %d server(s) (real-time SSE + data-parallel /api/jobs)",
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
