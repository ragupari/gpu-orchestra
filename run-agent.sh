#!/bin/sh
# Start this on a Linux GPU server, bound to its private Ethernet address.
set -eu

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    echo "Usage: $0 <private-ip> [port]"
    echo "Example: $0 10.10.0.11 8765"
    exit 0
fi
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: $0 <private-ip> [port]" >&2
    echo "Example: $0 10.10.0.11 8765" >&2
    exit 2
fi

agent_bind=$1
agent_port=${2:-8765}
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python_bin=${PYTHON_BIN:-python3}
token_file=${GPU_ORCHESTRA_TOKEN_FILE:-"$HOME/.config/gpu-orchestra/token"}

if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Python not found: $python_bin" >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "Warning: nvidia-smi is unavailable; GPU readings will show an error." >&2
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

cd "$project_dir"
echo "Starting GPU agent on $agent_bind:$agent_port (Ctrl+C to stop)"
exec "$python_bin" -m gpu_orchestra agent --bind "$agent_bind" --port "$agent_port"
