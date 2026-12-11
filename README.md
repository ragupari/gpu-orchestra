# GPU Orchestra

Monitor several NVIDIA GPU servers connected over a private Ethernet network. Run an agent on each Linux GPU server and one coordinator on your workstation or management server. The coordinator polls only the addresses in `servers.json`; it does not scan the network. Python 3.9+ is required. There are no third-party Python dependencies.

All agent and coordinator ports are restricted to the range **7000–7999** (defaults: agent `7765`, coordinator `7080`).

## Setup

1. Copy this project to each GPU server and the coordinator. Install the NVIDIA driver and verify `nvidia-smi` runs on each GPU server.
2. Generate a long random token on the coordinator and securely copy the **same token file** to each GPU server:

   ```sh
   mkdir -p ~/.config/gpu-orchestra
   openssl rand -hex 32 > ~/.config/gpu-orchestra/token
   chmod 600 ~/.config/gpu-orchestra/token
   ```

   Place that file at `~/.config/gpu-orchestra/token` on every GPU server and run `chmod 600` there too. Alternatively, set `GPU_ORCHESTRA_TOKEN_FILE` to its path on every host.

3. On each GPU server, run `./run.sh` (it automatically detects the machine's IP and starts the agent on port `7765`):

   ```sh
   ./run.sh
   ```

   You can also force agent mode or choose another port in `7000–7999`:

   ```sh
   ./run.sh agent 7766
   # or ./run-agent.sh [bind-ip|auto] [port]
   ```

4. On the coordinator, copy `servers.example.json` to `servers.json` and replace the names and private IP addresses (using ports in `7000–7999`). Then run `./run.sh` (when `servers.json` is present, it automatically detects this machine's IP and starts the coordinator on port `7080`, stepping to the next free port in `7000–7999` if `7080` is busy):

   ```sh
   cp servers.example.json servers.json
   # Edit servers.json with your server names and private IPs.
   ./run.sh
   ```

   Explicit modes are also available:

   ```sh
   ./run.sh main servers.json 7081
   ./run.sh both                       # Run both local agent and coordinator on one machine
   ./start-cluster.sh                  # Start all agents in servers.json over SSH + coordinator
   ./start-cluster.sh stop             # Stop all agents listed in servers.json
   ```

   Set `GPU_ORCHESTRA_IP` to override automatic IP detection on multi-interface hosts.

5. Open the printed dashboard URL (for example `http://<detected-ip>:7080`). The JSON status API is at `/api/servers`.

Both launch scripts stay in the foreground and print timestamped progress. The coordinator reports each poll and online/offline result; agents report metrics requests. Press Ctrl+C to stop them.

To add a server, install and start its agent, add its name and URL to `servers.json`, then restart the coordinator. Names must be unique.

## Data-Parallel Task Execution

Submit built-in data-parallel GPU workloads across all online servers from the dashboard (`+ Submit Task` / **Data-Parallel Jobs**) or from the CLI on the coordinator:

```sh
python3 -m gpu_orchestra submit gemm --size 6144 --repeats 8 --strategy adaptive --deadline 30
python3 -m gpu_orchestra submit nn_train --samples 150000 --epochs 5 --strategy adaptive
python3 -m gpu_orchestra submit monte_carlo --samples 200000000 --strategy equal
```

The coordinator splits work using live Direct NVML telemetry (`adaptive`) or evenly (`equal`), dispatches shards concurrently over authenticated `POST /tasks/run` (running on PyTorch CUDA if installed, with NumPy/Python fallback), tracks deadlines and speedup, and merges results in real time.

## Network and security

All ports must be in **7000–7999**. Allow TCP port `7765` (or your chosen agent port) only from the coordinator in the host firewall. The bearer token protects agent metrics and allow-listed data-parallel task endpoints (no arbitrary shell commands are executed), but plain HTTP does **not** encrypt the token or payloads; use an isolated trusted network or a VPN/TLS tunnel if the network is shared.

Offline servers retain their last successful snapshot internally while the dashboard marks them offline and hides old GPU values. A working agent without `nvidia-smi` stays online and reports a GPU metrics error. CPU load and RAM readings come from Linux `/proc` and `os.getloadavg()`.

## Check

```sh
python3 -m unittest discover -s tests -v
```
