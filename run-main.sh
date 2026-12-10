#!/bin/sh
# Start this on the management computer; dashboard defaults to localhost.
set -eu

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    echo "Usage: $0 [servers.json] [dashboard-bind] [dashboard-port]"
    echo "Example: $0 servers.json 127.0.0.1 8080"
    exit 0
fi
if [ "$#" -gt 3 ]; then
    echo "Usage: $0 [servers.json] [dashboard-bind] [dashboard-port]" >&2
    echo "Example: $0 servers.json 127.0.0.1 8080" >&2
    exit 2
fi

project_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
config_file=${1:-servers.json}
dashboard_bind=${2:-127.0.0.1}
dashboard_port=${3:-8080}
python_bin=${PYTHON_BIN:-python3}
token_file=${GPU_ORCHESTRA_TOKEN_FILE:-"$HOME/.config/gpu-orchestra/token"}

if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Python not found: $python_bin" >&2
    exit 1
fi
cd "$project_dir"
if [ ! -r "$config_file" ]; then
    echo "Server config is missing or unreadable: $config_file" >&2
    echo "Copy servers.example.json to servers.json and edit the server IPs." >&2
    exit 1
fi
if [ -z "${GPU_ORCHESTRA_TOKEN:-}" ]; then
    if [ ! -r "$token_file" ]; then
        echo "Token file is missing or unreadable: $token_file" >&2
        exit 1
    fi
    GPU_ORCHESTRA_TOKEN=$(cat "$token_file")
fi
if [ -z "$GPU_ORCHESTRA_TOKEN" ]; then
    echo "GPU_ORCHESTRA_TOKEN is empty" >&2
    exit 1
fi
export GPU_ORCHESTRA_TOKEN

echo "Starting coordinator with $config_file at http://$dashboard_bind:$dashboard_port (Ctrl+C to stop)"
exec "$python_bin" -m gpu_orchestra coordinator \
    --config "$config_file" --bind "$dashboard_bind" --port "$dashboard_port"
