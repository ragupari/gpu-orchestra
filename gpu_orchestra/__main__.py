import argparse
import logging
import os

from .agent import serve_agent
from .coordinator import serve_coordinator


def main():
    parser = argparse.ArgumentParser(description="Monitor GPU servers over a private Ethernet network")
    commands = parser.add_subparsers(dest="command", required=True)
    agent = commands.add_parser("agent", help="Run on each GPU server")
    agent.add_argument("--bind", default="127.0.0.1")
    agent.add_argument("--port", type=int, default=8765)
    coordinator = commands.add_parser("coordinator", help="Run the dashboard and poll agents")
    coordinator.add_argument("--config", default="servers.json")
    coordinator.add_argument("--bind", default="127.0.0.1")
    coordinator.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "agent":
            serve_agent(args.bind, args.port)
        else:
            token = os.environ.get("GPU_ORCHESTRA_TOKEN")
            if not token:
                parser.error("GPU_ORCHESTRA_TOKEN must be set")
            serve_coordinator(args.config, token, args.bind, args.port)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
