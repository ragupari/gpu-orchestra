#!/bin/sh
# Start this on a Linux GPU server; automatically detects this machine's IP if omitted.
set -eu

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    echo "Usage: $0 [bind-ip|auto] [port]"
    echo "Example: $0                (auto-detects IP, port 7765)"
    echo "Example: $0 auto 7766      (auto-detects IP, port 7766)"
    echo "Example: $0 10.10.0.11 7765"
    echo "Port must be in range 7000-7999."
    exit 0
fi
if [ "$#" -gt 2 ]; then
    echo "Usage: $0 [bind-ip|auto] [port]" >&2
    exit 2
fi

project_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python_bin=${PYTHON_BIN:-python3}
token_file=${GPU_ORCHESTRA_TOKEN_FILE:-"$HOME/.config/gpu-orchestra/token"}

if [ "$#" -eq 1 ]; then
    case "$1" in
        [0-9][0-9][0-9][0-9])
            agent_bind=auto
            agent_port=$1
            ;;
        *)
            agent_bind=$1
            agent_port=7765
            ;;
    esac
else
    agent_bind=${1:-auto}
    agent_port=${2:-7765}
fi

case "$agent_port" in
    ''|*[!0-9]*)
        echo "Port must be an integer between 7000 and 7999, got: $agent_port" >&2
        exit 2
        ;;
esac
if [ "$agent_port" -lt 7000 ] || [ "$agent_port" -gt 7999 ]; then
    echo "Port must be between 7000 and 7999, got: $agent_port" >&2
    exit 2
fi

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
if [ "$agent_bind" = "auto" ]; then
    agent_bind=$("$python_bin" -m gpu_orchestra detect-ip)
fi
echo "Starting GPU agent on http://$agent_bind:$agent_port/metrics (Ctrl+C to stop)"
exec "$python_bin" -m gpu_orchestra agent --bind "$agent_bind" --port "$agent_port"
