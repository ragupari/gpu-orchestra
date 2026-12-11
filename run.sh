#!/bin/sh
# Auto-detect this machine's IP and run GPU Orchestra using ports 7000-7999.
set -eu

usage() {
    cat <<EOF
Usage:
  $0                                             Auto mode (coordinator if servers.json exists, else agent)
  $0 agent [port] [bind-ip]                      Start GPU agent (default port: 7765, IP auto-detected)
  $0 main [servers.json] [port] [bind-ip]        Start coordinator (default port: 7080, IP auto-detected)
  $0 both [servers.json] [dash-port] [agent-port] Start both local agent and coordinator on this machine

All ports must be in the range 7000-7999.
Set GPU_ORCHESTRA_IP to override automatic IP detection.
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
    exit 0
fi

project_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python_bin=${PYTHON_BIN:-python3}

if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Python not found: $python_bin" >&2
    exit 1
fi

cd "$project_dir"

validate_port() {
    case "$1" in
        ''|*[!0-9]*)
            echo "Port must be an integer between 7000 and 7999, got: $1" >&2
            exit 2
            ;;
    esac
    if [ "$1" -lt 7000 ] || [ "$1" -gt 7999 ]; then
        echo "Port must be between 7000 and 7999, got: $1" >&2
        exit 2
    fi
}

mode=${1:-auto}
if [ "$mode" = "auto" ]; then
    if [ -r "servers.json" ]; then
        mode="main"
        echo "Auto mode: found servers.json -> starting coordinator"
    else
        mode="agent"
        echo "Auto mode: no servers.json -> starting GPU agent"
    fi
else
    shift
fi

case "$mode" in
    agent)
        agent_port=${1:-7765}
        agent_bind=${2:-auto}
        validate_port "$agent_port"
        if [ "$agent_bind" = "auto" ]; then
            agent_bind=$("$python_bin" -m gpu_orchestra detect-ip)
        fi
        exec "$project_dir/run-agent.sh" "$agent_bind" "$agent_port"
        ;;
    main|coordinator)
        config_file=${1:-servers.json}
        dashboard_port=${2:-}
        dashboard_bind=${3:-auto}
        if [ -n "$dashboard_port" ]; then
            validate_port "$dashboard_port"
            exec "$project_dir/run-main.sh" "$config_file" "$dashboard_bind" "$dashboard_port"
        else
            exec "$project_dir/run-main.sh" "$config_file" "$dashboard_bind"
        fi
        ;;
    both)
        config_file=${1:-servers.json}
        dashboard_port=${2:-}
        agent_port=${3:-7765}
        if [ -n "$dashboard_port" ]; then
            validate_port "$dashboard_port"
        fi
        validate_port "$agent_port"
        detected_ip=$("$python_bin" -m gpu_orchestra detect-ip --config "$config_file" 2>/dev/null || "$python_bin" -m gpu_orchestra detect-ip)
        echo "Detected IP: $detected_ip"
        "$project_dir/run-agent.sh" "$detected_ip" "$agent_port" &
        agent_pid=$!
        main_pid=""
        cleanup_both() {
            [ -n "$main_pid" ] && kill "$main_pid" 2>/dev/null || true
            kill "$agent_pid" 2>/dev/null || true
            [ -n "$main_pid" ] && wait "$main_pid" 2>/dev/null || true
            wait "$agent_pid" 2>/dev/null || true
        }
        trap 'cleanup_both; exit 0' INT TERM
        trap cleanup_both EXIT
        if [ -n "$dashboard_port" ]; then
            "$project_dir/run-main.sh" "$config_file" "$detected_ip" "$dashboard_port" &
        else
            "$project_dir/run-main.sh" "$config_file" "$detected_ip" &
        fi
        main_pid=$!
        wait "$main_pid"
        ;;
    *)
        echo "Unknown mode: $mode" >&2
        usage >&2
        exit 2
        ;;
esac
