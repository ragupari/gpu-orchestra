#!/bin/sh
# Start all GPU agents listed in servers.json over SSH, then start the coordinator.
# Usage:
#   ./start-cluster.sh [servers.json] [dashboard-port] [dashboard-bind]
#   ./start-cluster.sh stop [servers.json]
#
# Environment overrides:
#   GPU_ORCHESTRA_SSH_USER   SSH username on GPU servers (default: cse_g1)
#   GPU_ORCHESTRA_REMOTE_DIR Remote repo path on GPU servers (default: ~/gpu-orchestra)
#   GPU_ORCHESTRA_IP         Override auto-detected local IP
set -eu

usage() {
    cat <<EOF
Usage:
  $0 [servers.json] [dashboard-port] [dashboard-bind]   Start remote agents via SSH + coordinator
  $0 stop [servers.json]                                Stop all agents listed in servers.json

Environment variables:
  GPU_ORCHESTRA_SSH_USER    Remote SSH user (default: cse_g1)
  GPU_ORCHESTRA_REMOTE_DIR  Remote project directory (default: ~/gpu-orchestra)
  GPU_ORCHESTRA_IP          Override automatic local IP detection
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
    exit 0
fi

project_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python_bin=${PYTHON_BIN:-python3}
ssh_user=${GPU_ORCHESTRA_SSH_USER:-cse_g1}
remote_dir=${GPU_ORCHESTRA_REMOTE_DIR:-~/gpu-orchestra}

if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Python not found: $python_bin" >&2
    exit 1
fi

cd "$project_dir"

action="start"
if [ "${1:-}" = "stop" ]; then
    action="stop"
    shift
fi

config_file=${1:-servers.json}
dashboard_port=${2:-}
dashboard_bind=${3:-auto}

if [ ! -r "$config_file" ]; then
    echo "Server config is missing or unreadable: $config_file" >&2
    echo "Copy servers.example.json to servers.json and edit the server IPs." >&2
    exit 1
fi

# Extract validated "<name> <host> <port>" lines from servers.json
targets=$("$python_bin" - "$config_file" <<'PY'
import sys, urllib.parse
from gpu_orchestra.coordinator import load_config

servers, _ = load_config(sys.argv[1])
for s in servers:
    u = urllib.parse.urlsplit(s["url"])
    print(f"{s['name']} {u.hostname} {u.port}")
PY
)

local_ip=$("$python_bin" -m gpu_orchestra detect-ip --config "$config_file")

is_local_host() {
    [ "$1" = "127.0.0.1" ] || [ "$1" = "localhost" ] || [ "$1" = "$local_ip" ]
}

if [ "$action" = "stop" ]; then
    printf '%s\n' "$targets" | while read -r name host port; do
        [ -n "$host" ] || continue
        if is_local_host "$host"; then
            echo "Stopping local agent ($name on $host:$port)..."
            pkill -f '[g]pu_orchestra agent' 2>/dev/null || true
        else
            echo "Stopping remote agent ($name on $ssh_user@$host:$port)..."
            ssh -n -o ConnectTimeout=5 "$ssh_user@$host" \
                "pkill -f '[g]pu_orchestra agent' 2>/dev/null || true" \
                || echo "Warning: could not reach $ssh_user@$host" >&2
        fi
    done
    echo "Done."
    exit 0
fi

local_agent_pid=""
main_pid=""
cleanup() {
    if [ -n "$main_pid" ]; then
        kill "$main_pid" 2>/dev/null || true
        wait "$main_pid" 2>/dev/null || true
    fi
    if [ -n "$local_agent_pid" ]; then
        kill "$local_agent_pid" 2>/dev/null || true
        wait "$local_agent_pid" 2>/dev/null || true
    fi
}
trap 'cleanup; exit 0' INT TERM
trap cleanup EXIT

# Start agents (using temp file so local_agent_pid persists outside a subshell)
targets_tmp=$(mktemp)
printf '%s\n' "$targets" > "$targets_tmp"

while read -r name host port; do
    [ -n "$host" ] || continue
    if is_local_host "$host"; then
        echo "Starting local agent ($name on $host:$port)..."
        "$project_dir/run.sh" agent "$port" "$host" > "$project_dir/agent-local.log" 2>&1 &
        local_agent_pid=$!
    else
        echo "Starting remote agent ($name on $ssh_user@$host:$port)..."
        ssh -n -o ConnectTimeout=5 "$ssh_user@$host" \
            "cd $remote_dir && { pkill -f '[g]pu_orchestra agent' 2>/dev/null || true; sleep 0.2; nohup ./run.sh agent $port > agent.log 2>&1 < /dev/null & }" \
            || echo "Warning: failed to start agent on $ssh_user@$host" >&2
    fi
done < "$targets_tmp"
rm -f "$targets_tmp"

sleep 1
echo "Starting coordinator on $local_ip..."
if [ -n "$dashboard_port" ]; then
    "$project_dir/run.sh" main "$config_file" "$dashboard_port" "$dashboard_bind" &
else
    "$project_dir/run.sh" main "$config_file" "" "$dashboard_bind" &
fi
main_pid=$!
wait "$main_pid"
