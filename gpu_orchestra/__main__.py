import argparse
import logging
import os

from .agent import serve_agent
from .coordinator import serve_coordinator
from .network import DEFAULT_AGENT_PORT, DEFAULT_COORDINATOR_PORT, detect_local_ip


def main():
    parser = argparse.ArgumentParser(description="Monitor GPU servers over a private Ethernet network")
    commands = parser.add_subparsers(dest="command", required=True)
    agent = commands.add_parser("agent", help="Run on each GPU server")
    agent.add_argument("--bind", default="auto", help="Bind IP address or 'auto' to detect local IP")
    agent.add_argument("--port", type=int, default=DEFAULT_AGENT_PORT, help="TCP port in 7000-7999 (default: 7765)")
    agent.add_argument("--interval", type=float, default=None, help="Sample interval in seconds for real-time stream (default: 1.0)")
    coordinator = commands.add_parser("coordinator", help="Run the dashboard and poll agents")
    coordinator.add_argument("--config", default="servers.json")
    coordinator.add_argument("--bind", default="auto", help="Bind IP address or 'auto' to detect local IP")
    coordinator.add_argument("--port", type=int, default=DEFAULT_COORDINATOR_PORT, help="TCP port in 7000-7999 (default: 7080)")
    coordinator.add_argument("--auto-port", action="store_true", help="Pick next free port in 7000-7999 if default port is busy")
    detect = commands.add_parser("detect-ip", help="Print the auto-detected IP address of this machine")
    detect.add_argument("--peer", default=None, help="Optional peer IP to guide interface selection")
    detect.add_argument("--config", default=None, help="Optional servers.json to extract a peer IP from")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "detect-ip":
            peer = args.peer
            if not peer and args.config:
                import urllib.parse
                from .coordinator import load_config
                servers, _ = load_config(args.config)
                peer = urllib.parse.urlsplit(servers[0]["url"]).hostname
            print(detect_local_ip(peer_host=peer))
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
