import argparse
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from .agent import serve_agent
from .coordinator import load_config, serve_coordinator
from .network import DEFAULT_AGENT_PORT, DEFAULT_COORDINATOR_PORT, detect_local_ip
from .tasks import SUPPORTED_STRATEGIES, SUPPORTED_TASKS


def _submit_cli(args):
    url = args.url
    if not url:
        peer = None
        if os.path.exists(args.config):
            servers, _ = load_config(args.config)
            peer = urllib.parse.urlsplit(servers[0]["url"]).hostname
        host = detect_local_ip(peer_host=peer)
        url = f"http://{host}:{args.port}"
    url = url.rstrip("/")

    params = {"seed": args.seed}
    if args.task == "gemm":
        params["size"] = args.size
        params["repeats"] = args.repeats
    elif args.task == "monte_carlo":
        params["samples"] = args.samples
    elif args.task == "nn_train":
        params["samples"] = args.samples
        params["epochs"] = args.epochs
        params["batch_size"] = args.batch_size
        params["features"] = args.features
        params["hidden"] = args.hidden
        params["classes"] = args.classes
        params["lr"] = args.lr

    payload = {
        "task": args.task,
        "strategy": args.strategy,
        "deadline_seconds": args.deadline,
        "params": params,
    }
    if args.nodes:
        payload["nodes"] = [n.strip() for n in args.nodes.split(",") if n.strip()]

    req = urllib.request.Request(
        url + "/api/jobs",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            job = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"Submission failed (HTTP {exc.code}): {detail}", file=sys.stderr)
        sys.exit(1)

    job_id = job["id"]
    print(f"Submitted {job_id} ({job['task']}, strategy={job['strategy']}) to {url}")
    for sh in job["shards"]:
        print(f"  - {sh['name']}: {sh['units']:,} {job['unit_label']} ({sh['weight_pct']}%)")

    if args.no_wait:
        return

    last_stage = ""
    while True:
        time.sleep(0.5)
        with urllib.request.urlopen(f"{url}/api/jobs/{job_id}", timeout=10) as resp:
            job = json.loads(resp.read().decode("utf-8"))
        stage = f"[{job['progress_pct']:5.1f}%] {job['stage']}"
        if stage != last_stage:
            print(stage)
            last_stage = stage
        if job["status"] in ("completed", "failed"):
            break

    print("\n--- Summary ---")
    print(f"Status   : {job['status']}")
    print(f"Wall time: {job['wall_ms']} ms" + (
        f" (deadline {job['deadline_seconds']}s: {'MET' if job['met_deadline'] else 'MISSED'})"
        if job.get("deadline_seconds") else ""
    ))
    if job.get("speedup") is not None:
        print(f"Speedup  : {job['speedup']}x")
    if job.get("error"):
        print(f"Error    : {job['error']}", file=sys.stderr)
        sys.exit(1)
    for sh in job["shards"]:
        print(f"  {sh['name']:<14} {sh['weight_pct']:5.1f}% | {sh.get('backend') or '-':<13} | "
              f"{sh.get('compute_ms') or 0:7.1f} ms | {sh.get('throughput') or '-'}")
    print("Result   :", json.dumps(job.get("result")))


def main():
    parser = argparse.ArgumentParser(description="Monitor GPU servers and run data-parallel GPU workloads")
    commands = parser.add_subparsers(dest="command", required=True)

    agent = commands.add_parser("agent", help="Run on each GPU server")
    agent.add_argument("--bind", default="auto", help="Bind IP address or 'auto' to detect local IP")
    agent.add_argument("--port", type=int, default=DEFAULT_AGENT_PORT, help="TCP port in 7000-7999 (default: 7765)")
    agent.add_argument("--interval", type=float, default=None, help="Sample interval in seconds (default: 1.0)")

    coordinator = commands.add_parser("coordinator", help="Run the dashboard, stream agents, and dispatch jobs")
    coordinator.add_argument("--config", default="servers.json")
    coordinator.add_argument("--bind", default="auto", help="Bind IP address or 'auto' to detect local IP")
    coordinator.add_argument("--port", type=int, default=DEFAULT_COORDINATOR_PORT, help="TCP port in 7000-7999 (default: 7080)")
    coordinator.add_argument("--auto-port", action="store_true", help="Pick next free port in 7000-7999 if default port is busy")

    detect = commands.add_parser("detect-ip", help="Print the auto-detected IP address of this machine")
    detect.add_argument("--peer", default=None, help="Optional peer IP to guide interface selection")
    detect.add_argument("--config", default=None, help="Optional servers.json to extract a peer IP from")

    submit = commands.add_parser("submit", help="Submit a data-parallel GPU task to the coordinator")
    submit.add_argument("task", choices=SUPPORTED_TASKS, help="Workload type")
    submit.add_argument("--strategy", choices=SUPPORTED_STRATEGIES, default="adaptive", help="Shard strategy (default: adaptive)")
    submit.add_argument("--deadline", type=float, default=30.0, help="Target completion deadline in seconds")
    submit.add_argument("--nodes", default="", help="Optional comma-separated subset of node names")
    submit.add_argument("--url", default=None, help="Coordinator URL (e.g. http://192.168.240.41:7080)")
    submit.add_argument("--config", default="servers.json", help="servers.json used to auto-detect coordinator IP")
    submit.add_argument("--port", type=int, default=DEFAULT_COORDINATOR_PORT, help="Coordinator port if --url omitted")
    submit.add_argument("--size", type=int, default=4096, help="GEMM matrix size N (NxN)")
    submit.add_argument("--repeats", type=int, default=5, help="GEMM multiplication passes")
    submit.add_argument("--samples", type=int, default=120_000, help="Total samples (nn_train or monte_carlo)")
    submit.add_argument("--epochs", type=int, default=4, help="Training epochs (nn_train)")
    submit.add_argument("--batch-size", type=int, default=512, help="Mini-batch size (nn_train)")
    submit.add_argument("--features", type=int, default=128, help="Input features (nn_train)")
    submit.add_argument("--hidden", type=int, default=256, help="Hidden layer width (nn_train)")
    submit.add_argument("--classes", type=int, default=10, help="Output classes (nn_train)")
    submit.add_argument("--lr", type=float, default=0.05, help="Learning rate (nn_train)")
    submit.add_argument("--seed", type=int, default=42, help="Random seed")
    submit.add_argument("--no-wait", action="store_true", help="Return immediately without waiting for completion")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "detect-ip":
            peer = args.peer
            if not peer and args.config:
                servers, _ = load_config(args.config)
                peer = urllib.parse.urlsplit(servers[0]["url"]).hostname
            print(detect_local_ip(peer_host=peer))
        elif args.command == "submit":
            _submit_cli(args)
        elif args.command == "agent":
            serve_agent(args.bind, args.port, interval=args.interval)
        else:
            token = os.environ.get("GPU_ORCHESTRA_TOKEN")
            if not token:
                parser.error("GPU_ORCHESTRA_TOKEN must be set")
            serve_coordinator(args.config, token, args.bind, args.port, auto_port=args.auto_port)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
