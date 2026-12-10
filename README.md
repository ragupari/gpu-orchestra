# GPU Orchestra

Monitor several NVIDIA GPU servers connected over a private Ethernet network. Run an agent on each Linux GPU server and one coordinator on your workstation or management server. The coordinator polls only the addresses in `servers.json`; it does not scan the network. Python 3.9+ is required. There are no third-party Python dependencies.

## Setup

1. Copy this project to each GPU server and the coordinator. Install the NVIDIA driver and verify `nvidia-smi` runs on each GPU server.
2. Generate a long random token, for example with `openssl rand -hex 32 > /secure/path/gpu-orchestra-token` and `chmod 600 /secure/path/gpu-orchestra-token`. Copy it securely to each host and set the **same** `GPU_ORCHESTRA_TOKEN` environment variable on every agent and the coordinator. Keep it out of the JSON config and shell history.
3. On each GPU server, bind the agent to its private Ethernet IP (example):

   ```sh
   GPU_ORCHESTRA_TOKEN="$(cat /secure/path/gpu-orchestra-token)" python3 -m gpu_orchestra agent --bind 10.10.0.11 --port 8765
   ```

4. On the coordinator, copy `servers.example.json` to `servers.json` and replace the names and private IP addresses with your servers. Start it:

   ```sh
   GPU_ORCHESTRA_TOKEN="$(cat /secure/path/gpu-orchestra-token)" python3 -m gpu_orchestra coordinator --config servers.json
   ```

5. Open <http://127.0.0.1:8080>. The JSON status API is at <http://127.0.0.1:8080/api/servers>.

To add a server, install and start its agent, add its name and URL to `servers.json`, then restart the coordinator. Names must be unique.

## Network and security

The agent listens on `127.0.0.1` unless `--bind` is specified. Bind it only to the private Ethernet interface and allow TCP port 8765 only from the coordinator in the host firewall. The coordinator dashboard also defaults to localhost. The bearer token protects agent metrics, but plain HTTP does **not** encrypt the token or readings; use an isolated trusted network or a VPN/TLS tunnel if the network is shared. The agent exposes read-only metrics and runs no remote commands.

Offline servers retain their last successful snapshot internally while the dashboard marks them offline and hides old GPU values. A working agent without `nvidia-smi` stays online and reports a GPU metrics error. CPU load and RAM readings come from Linux `/proc` and `os.getloadavg()`.

## Check

```sh
python3 -m unittest discover -s tests -v
```
