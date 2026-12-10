# GPU Orchestra

Monitor several NVIDIA GPU servers connected over a private Ethernet network. Run an agent on each Linux GPU server and one coordinator on your workstation or management server. The coordinator polls only the addresses in `servers.json`; it does not scan the network. Python 3.9+ is required. There are no third-party Python dependencies.

## Setup

1. Copy this project to each GPU server and the coordinator. Install the NVIDIA driver and verify `nvidia-smi` runs on each GPU server.
2. Generate a long random token on the coordinator and securely copy the **same token file** to each GPU server:

   ```sh
   mkdir -p ~/.config/gpu-orchestra
   openssl rand -hex 32 > ~/.config/gpu-orchestra/token
   chmod 600 ~/.config/gpu-orchestra/token
   ```

   Place that file at `~/.config/gpu-orchestra/token` on every GPU server and run `chmod 600` there too. Alternatively, set `GPU_ORCHESTRA_TOKEN_FILE` to its path on every host.

3. On each GPU server, run the agent with **that server's private Ethernet IP** (example):

   ```sh
   ./run-agent.sh 10.10.0.11
   ```

   You can set a different port as the second argument, for example `./run-agent.sh 10.10.0.11 9000`. The agent process stays in the foreground; press Ctrl+C to stop it.

4. On the coordinator, copy `servers.example.json` to `servers.json` and replace the names and private IP addresses with your servers. Start it:

   ```sh
   cp servers.example.json servers.json
   # Edit servers.json with your server names and private IPs.
   ./run-main.sh
   ```

   To use a different config, bind address, or dashboard port: `./run-main.sh my-servers.json 127.0.0.1 8081`.

5. Open <http://127.0.0.1:8080>. The JSON status API is at <http://127.0.0.1:8080/api/servers>.

Both launch scripts stay in the foreground and print timestamped progress. The coordinator reports each poll and online/offline result; agents report metrics requests. Press Ctrl+C to stop them.

To add a server, install and start its agent, add its name and URL to `servers.json`, then restart the coordinator. Names must be unique.

## Network and security

The agent listens on `127.0.0.1` unless `--bind` is specified. Bind it only to the private Ethernet interface and allow TCP port 8765 only from the coordinator in the host firewall. The coordinator dashboard also defaults to localhost. The bearer token protects agent metrics, but plain HTTP does **not** encrypt the token or readings; use an isolated trusted network or a VPN/TLS tunnel if the network is shared. The agent exposes read-only metrics and runs no remote commands.

Offline servers retain their last successful snapshot internally while the dashboard marks them offline and hides old GPU values. A working agent without `nvidia-smi` stays online and reports a GPU metrics error. CPU load and RAM readings come from Linux `/proc` and `os.getloadavg()`.

## Check

```sh
python3 -m unittest discover -s tests -v
```
