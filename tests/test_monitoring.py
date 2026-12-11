import ctypes
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from gpu_orchestra.agent import TelemetryCollector, _DaemonHTTPServer, make_agent_handler, serve_agent
from gpu_orchestra.coordinator import Monitor, load_config, make_dashboard_handler
from gpu_orchestra.metrics import collect_gpus, collect_snapshot, parse_nvidia_xml
from gpu_orchestra.nvml import DirectNVML, NVML_ERROR_INSUFFICIENT_SIZE, NVML_SUCCESS
from gpu_orchestra.tasks import compute_shards
from gpu_orchestra.network import (
    PORT_MAX,
    PORT_MIN,
    detect_local_ip,
    find_available_port,
    resolve_bind_address,
    validate_port,
)

SAMPLE_NVIDIA_XML = """<?xml version="1.0" ?>
<nvidia_smi_log>
  <driver_version>595.112</driver_version>
  <cuda_version>12.8</cuda_version>
  <gpu id="00000000:01:00.0">
    <product_name>NVIDIA GeForce RTX 4070 Ti SUPER</product_name>
    <product_brand>GeForce</product_brand>
    <product_architecture>Ada Lovelace</product_architecture>
    <uuid>GPU-abcdef-1234</uuid>
    <serial>N/A</serial>
    <vbios_version>95.03.45.00.10</vbios_version>
    <minor_number>0</minor_number>
    <fan_speed>34 %</fan_speed>
    <performance_state>P2</performance_state>
    <persistence_mode>Enabled</persistence_mode>
    <compute_mode>Default</compute_mode>
    <display_active>Disabled</display_active>
    <mig_mode><current_mig>N/A</current_mig></mig_mode>
    <pci>
      <pci_bus_id>00000000:01:00.0</pci_bus_id>
      <pci_gpu_link_info>
        <pcie_gen>
          <max_link_gen>4</max_link_gen>
          <current_link_gen>4</current_link_gen>
        </pcie_gen>
        <link_widths>
          <max_link_width>16x</max_link_width>
          <current_link_width>16x</current_link_width>
        </link_widths>
      </pci_gpu_link_info>
      <tx_util>128000 KB/s</tx_util>
      <rx_util>64000 KB/s</rx_util>
      <replay_counter>0</replay_counter>
    </pci>
    <clocks_event_reasons>
      <clocks_event_reason_gpu_idle>Not Active</clocks_event_reason_gpu_idle>
      <clocks_event_reason_sw_power_cap>Active</clocks_event_reason_sw_power_cap>
      <clocks_event_reason_hw_thermal_slowdown>Not Active</clocks_event_reason_hw_thermal_slowdown>
    </clocks_event_reasons>
    <fb_memory_usage>
      <total>16376 MiB</total>
      <reserved>450 MiB</reserved>
      <used>8192 MiB</used>
      <free>7734 MiB</free>
    </fb_memory_usage>
    <bar1_memory_usage>
      <total>16384 MiB</total>
      <used>12 MiB</used>
      <free>16372 MiB</free>
    </bar1_memory_usage>
    <utilization>
      <gpu_util>88 %</gpu_util>
      <memory_util>62 %</memory_util>
      <encoder_util>5 %</encoder_util>
      <decoder_util>0 %</decoder_util>
      <jpeg_util>0 %</jpeg_util>
      <ofa_util>0 %</ofa_util>
    </utilization>
    <encoder_stats>
      <session_count>1</session_count>
      <average_fps>60</average_fps>
      <average_latency>1200</average_latency>
    </encoder_stats>
    <temperature>
      <gpu_temp>64 C</gpu_temp>
      <gpu_temp_slow_threshold>83 C</gpu_temp_slow_threshold>
      <gpu_temp_max_threshold>88 C</gpu_temp_max_threshold>
      <memory_temp>N/A</memory_temp>
    </temperature>
    <gpu_power_readings>
      <power_state>P2</power_state>
      <average_power_draw>241.50 W</average_power_draw>
      <current_power_limit>285.00 W</current_power_limit>
      <default_power_limit>285.00 W</default_power_limit>
      <min_power_limit>100.00 W</min_power_limit>
      <max_power_limit>320.00 W</max_power_limit>
    </gpu_power_readings>
    <clocks>
      <graphics_clock>2610 MHz</graphics_clock>
      <sm_clock>2610 MHz</sm_clock>
      <mem_clock>10501 MHz</mem_clock>
      <video_clock>2205 MHz</video_clock>
    </clocks>
    <max_clocks>
      <graphics_clock>3105 MHz</graphics_clock>
      <sm_clock>3105 MHz</sm_clock>
      <mem_clock>10501 MHz</mem_clock>
      <video_clock>2415 MHz</video_clock>
    </max_clocks>
    <processes>
      <process_info>
        <pid>4242</pid>
        <type>C</type>
        <process_name>/usr/bin/python3</process_name>
        <used_memory>8100 MiB</used_memory>
      </process_info>
    </processes>
  </gpu>
</nvidia_smi_log>
"""


class MonitoringTests(unittest.TestCase):
    def test_gpu_csv_and_missing_values(self):
        output = '0,GPU-123,"NVIDIA A100, 80GB",52,81920,4096,61,[Not Supported]\n'
        with patch('gpu_orchestra.metrics.subprocess.run') as run:
            run.return_value.stdout = output
            gpus, error = collect_gpus()
        self.assertIsNone(error)
        self.assertEqual(gpus[0]['name'], 'NVIDIA A100, 80GB')
        self.assertEqual(gpus[0]['utilization_percent'], 52)
        self.assertIsNone(gpus[0]['power_w'])

    def test_nvidia_xml_full_telemetry(self):
        gpus, error, driver, cuda = parse_nvidia_xml(SAMPLE_NVIDIA_XML)
        self.assertIsNone(error)
        self.assertEqual(driver, '595.112')
        self.assertEqual(cuda, '12.8')
        self.assertEqual(len(gpus), 1)
        g = gpus[0]
        self.assertEqual(g['index'], 0)
        self.assertEqual(g['name'], 'NVIDIA GeForce RTX 4070 Ti SUPER')
        self.assertEqual(g['architecture'], 'Ada Lovelace')
        self.assertEqual(g['utilization_percent'], 88.0)
        self.assertEqual(g['memory_util_percent'], 62.0)
        self.assertEqual(g['encoder_util_percent'], 5.0)
        self.assertEqual(g['memory_total_mib'], 16376.0)
        self.assertEqual(g['memory_used_mib'], 8192.0)
        self.assertEqual(g['memory_free_mib'], 7734.0)
        self.assertEqual(g['memory_reserved_mib'], 450.0)
        self.assertEqual(g['bar1_total_mib'], 16384.0)
        self.assertEqual(g['temperature_c'], 64.0)
        self.assertIsNone(g['memory_temperature_c'])
        self.assertEqual(g['fan_speed_percent'], 34.0)
        self.assertEqual(g['power_w'], 241.5)
        self.assertEqual(g['power_limit_w'], 285.0)
        self.assertEqual(g['clocks_mhz']['graphics'], 2610.0)
        self.assertEqual(g['max_clocks_mhz']['graphics'], 3105.0)
        self.assertEqual(g['pcie']['gen_current'], 4)
        self.assertEqual(g['pcie']['width_current'], 16)
        self.assertEqual(g['pcie']['tx_kbps'], 128000.0)
        self.assertEqual(g['throttle_reasons'], ['sw_power_cap'])
        self.assertEqual(len(g['processes']), 1)
        self.assertEqual(g['processes'][0]['pid'], 4242)
        self.assertEqual(g['processes'][0]['used_memory_mib'], 8100.0)

    def test_nvidia_smi_error_includes_stderr(self):
        err = subprocess.CalledProcessError(
            18, ['nvidia-smi', '-q', '-x'],
            stderr='Failed to initialize NVML: Driver/library version mismatch\n',
        )
        with patch('gpu_orchestra.metrics.subprocess.run', side_effect=err):
            gpus, error = collect_gpus()
        self.assertEqual(gpus, [])
        self.assertIn('Driver/library version mismatch', error)

    def test_port_range_validation(self):
        self.assertEqual(validate_port(PORT_MIN), 7000)
        self.assertEqual(validate_port(PORT_MAX), 7999)
        self.assertEqual(validate_port(7765), 7765)
        for bad in (0, 80, 6999, 8000, 8080, 8765, True, '7080'):
            with self.assertRaises(ValueError):
                validate_port(bad)
        with self.assertRaises(ValueError):
            serve_agent('127.0.0.1', 8765)

    def test_config_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'servers.json'
            path.write_text(json.dumps({'servers': [
                {'name': 'one', 'url': 'http://10.0.0.1:7765'},
                {'name': 'two', 'url': 'http://10.0.0.2:7766'}]}))
            servers, interval = load_config(path)
            self.assertEqual(len(servers), 2)
            self.assertEqual(interval, 10)

            for bad_url in (
                'http://example.com/metrics',
                'http://10.0.0.1',
                'http://10.0.0.1:8765',
                'http://10.0.0.1:6999',
                'http://10.0.0.1:8000',
            ):
                path.write_text(json.dumps({'servers': [{'name': 'bad', 'url': bad_url}]}))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_detect_local_ip_and_override(self):
        with patch.dict(os.environ, {'GPU_ORCHESTRA_IP': '10.8.100.15'}):
            self.assertEqual(detect_local_ip(), '10.8.100.15')
            self.assertEqual(resolve_bind_address('auto'), '10.8.100.15')
            self.assertEqual(resolve_bind_address('127.0.0.1'), '127.0.0.1')

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('GPU_ORCHESTRA_IP', None)
            detected = detect_local_ip()
            socket.inet_aton(detected)

    def test_find_available_port_skips_busy_port(self):
        start = find_available_port('127.0.0.1', 7900)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
            blocker.bind(('127.0.0.1', start))
            blocker.listen(1)
            picked = find_available_port('127.0.0.1', start)
            self.assertNotEqual(picked, start)
            self.assertTrue(PORT_MIN <= picked <= PORT_MAX)

    def test_coordinator_poll_and_offline_state(self):
        monitor = Monitor([{'name': 'node', 'url': 'http://10.0.0.1:7765'}], 'test-secret', 10)

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self, *_):
                return b'{"hostname":"node","gpus":[{"index":0}]}'

        with patch('gpu_orchestra.coordinator.urllib.request.urlopen', return_value=Response()) as open_url:
            monitor.poll_one(monitor.servers[0])
        self.assertEqual(open_url.call_args.args[0].get_header('Authorization'), 'Bearer test-secret')
        state = monitor.snapshot()['servers'][0]
        self.assertEqual(state['status'], 'online')
        self.assertEqual(len(state['snapshot']['gpus']), 1)
        self.assertIsNotNone(state['last_seen'])

        with patch('gpu_orchestra.coordinator.urllib.request.urlopen', side_effect=OSError('unreachable')):
            monitor.poll_one(monitor.servers[0])
        state = monitor.snapshot()['servers'][0]
        self.assertEqual(state['status'], 'offline')
        self.assertIsNotNone(state['last_seen'])

    def test_direct_nvml_reader_and_error_handling(self):
        class FakeNVML:
            def nvmlInit_v2(self):
                return NVML_SUCCESS

            def nvmlShutdown(self):
                return NVML_SUCCESS

            def nvmlErrorString(self, code):
                return f"error-{code}".encode()

            def nvmlDeviceGetCount_v2(self, out_ptr):
                out_ptr._obj.value = 1
                return NVML_SUCCESS

            def nvmlDeviceGetHandleByIndex_v2(self, idx, out_ptr):
                out_ptr._obj.value = 0x1000 + idx
                return NVML_SUCCESS

            def nvmlSystemGetDriverVersion(self, buf, size):
                ctypes.memmove(buf, b"595.112\x00", 8)
                return NVML_SUCCESS

            def nvmlSystemGetCudaDriverVersion_v2(self, out_ptr):
                out_ptr._obj.value = 12080
                return NVML_SUCCESS

            def nvmlDeviceGetMinorNumber(self, h, out_ptr):
                out_ptr._obj.value = 0
                return NVML_SUCCESS

            def nvmlDeviceGetName(self, h, buf, size):
                data = b"NVIDIA GeForce RTX 4070 Ti SUPER\x00"
                ctypes.memmove(buf, data, len(data))
                return NVML_SUCCESS

            def nvmlDeviceGetUUID(self, h, buf, size):
                data = b"GPU-nvml-0001\x00"
                ctypes.memmove(buf, data, len(data))
                return NVML_SUCCESS

            def nvmlDeviceGetArchitecture(self, h, out_ptr):
                out_ptr._obj.value = 8  # Ada Lovelace
                return NVML_SUCCESS

            def nvmlDeviceGetCudaComputeCapability(self, h, maj_ptr, min_ptr):
                maj_ptr._obj.value = 8
                min_ptr._obj.value = 9
                return NVML_SUCCESS

            def nvmlDeviceGetUtilizationRates(self, h, util_ptr):
                util_ptr._obj.gpu = 74
                util_ptr._obj.memory = 41
                return NVML_SUCCESS

            def nvmlDeviceGetMemoryInfo_v2(self, h, mem_ptr):
                mem_ptr._obj.total = 16376 * 1024 * 1024
                mem_ptr._obj.used = 6144 * 1024 * 1024
                mem_ptr._obj.free = 9782 * 1024 * 1024
                mem_ptr._obj.reserved = 450 * 1024 * 1024
                return NVML_SUCCESS

            def nvmlDeviceGetTemperature(self, h, sensor, out_ptr):
                out_ptr._obj.value = 58
                return NVML_SUCCESS

            def nvmlDeviceGetFanSpeed(self, h, out_ptr):
                out_ptr._obj.value = 39
                return NVML_SUCCESS

            def nvmlDeviceGetPowerUsage(self, h, out_ptr):
                out_ptr._obj.value = 185400
                return NVML_SUCCESS

            def nvmlDeviceGetEnforcedPowerLimit(self, h, out_ptr):
                out_ptr._obj.value = 285000
                return NVML_SUCCESS

            def nvmlDeviceGetClockInfo(self, h, kind, out_ptr):
                out_ptr._obj.value = {0: 2640, 1: 2640, 2: 10501, 3: 2205}[kind]
                return NVML_SUCCESS

            def nvmlDeviceGetPerformanceState(self, h, out_ptr):
                out_ptr._obj.value = 2
                return NVML_SUCCESS

            def nvmlDeviceGetCurrentClocksEventReasons(self, h, out_ptr):
                out_ptr._obj.value = 0x4  # sw_power_cap
                return NVML_SUCCESS

            def nvmlDeviceGetPcieThroughput(self, h, counter, out_ptr):
                out_ptr._obj.value = 92000 if counter == 0 else 41000
                return NVML_SUCCESS

            def nvmlDeviceGetComputeRunningProcesses_v3(self, h, cnt_ptr, arr):
                if arr is None:
                    cnt_ptr._obj.value = 1
                    return NVML_ERROR_INSUFFICIENT_SIZE
                cnt_ptr._obj.value = 1
                arr[0].pid = 7777
                arr[0].usedGpuMemory = 4096 * 1024 * 1024
                return NVML_SUCCESS

            def nvmlSystemGetProcessName(self, pid, buf, size):
                data = b"/usr/bin/python3\x00"
                ctypes.memmove(buf, data, len(data))
                return NVML_SUCCESS

        def _wrap_lib(obj):
            ns = type("FakeLib", (), {})()
            for attr in dir(obj):
                if attr.startswith("nvml"):
                    fn = getattr(obj, attr)
                    # Plain function wrapper allows setting .argtypes/.restype like ctypes._FuncPtr
                    def _make(f):
                        def _wrapped(*args):
                            return f(*args)
                        return _wrapped
                    setattr(ns, attr, _make(fn))
            return ns

        reader = DirectNVML(lib=_wrap_lib(FakeNVML()))
        avail, gpus, err, driver, cuda = reader.collect()
        self.assertTrue(avail)
        self.assertIsNone(err)
        self.assertEqual(driver, '595.112')
        self.assertEqual(cuda, '12.8')
        self.assertEqual(len(gpus), 1)
        g = gpus[0]
        self.assertEqual(g['name'], 'NVIDIA GeForce RTX 4070 Ti SUPER')
        self.assertEqual(g['architecture'], 'Ada Lovelace')
        self.assertEqual(g['compute_cap'], '8.9')
        self.assertEqual(g['utilization_percent'], 74.0)
        self.assertEqual(g['memory_used_mib'], 6144.0)
        self.assertEqual(g['memory_reserved_mib'], 450.0)
        self.assertEqual(g['temperature_c'], 58.0)
        self.assertEqual(g['fan_speed_percent'], 39.0)
        self.assertEqual(g['power_w'], 185.4)
        self.assertEqual(g['power_limit_w'], 285.0)
        self.assertEqual(g['pstate'], 'P2')
        self.assertEqual(g['throttle_reasons'], ['sw_power_cap'])
        self.assertEqual(g['pcie']['tx_kbps'], 92000.0)
        self.assertEqual(g['processes'][0]['pid'], 7777)
        self.assertEqual(g['processes'][0]['used_memory_mib'], 4096.0)
        reader.shutdown()

        # Verify NVML init error surfaces human-readable string
        class BrokenNVML:
            def nvmlInit_v2(self):
                return 18

            def nvmlErrorString(self, code):
                return b"Driver/library version mismatch"

        broken = DirectNVML(lib=_wrap_lib(BrokenNVML()))
        avail, gpus, err, _, _ = broken.collect()
        self.assertTrue(avail)
        self.assertEqual(gpus, [])
        self.assertIn("Driver/library version mismatch", err)

        # Verify snapshot records telemetry_backend="nvml" and collect_ms
        with patch('gpu_orchestra.metrics.collect_gpus_nvml', return_value=(True, [g], None, '595.112', '12.8')):
            snap = collect_snapshot()
        self.assertEqual(snap['telemetry_backend'], 'nvml')
        self.assertIsInstance(snap['collect_ms'], float)
        self.assertEqual(snap['gpus'][0]['uuid'], 'GPU-nvml-0001')

    def test_realtime_sse_agent_to_coordinator_to_browser(self):
        agent_port = find_available_port('127.0.0.1', 7910)
        dash_port = find_available_port('127.0.0.1', agent_port + 1)
        token = 'stream-secret'

        with patch('gpu_orchestra.metrics.subprocess.run') as run:
            run.return_value.stdout = SAMPLE_NVIDIA_XML
            collector = TelemetryCollector(interval=0.25)
            collector.start()
            agent_srv = _DaemonHTTPServer(('127.0.0.1', agent_port), make_agent_handler(token, collector))
            agent_thread = threading.Thread(target=agent_srv.serve_forever, daemon=True)
            agent_thread.start()

            monitor = Monitor([{'name': 'gpu-01', 'url': f'http://127.0.0.1:{agent_port}'}], token, 10)
            watchers = monitor.start_watchers()
            dash_srv = _DaemonHTTPServer(('127.0.0.1', dash_port), make_dashboard_handler(monitor))
            dash_thread = threading.Thread(target=dash_srv.serve_forever, daemon=True)
            dash_thread.start()

            try:
                # Read live SSE events from coordinator /api/stream
                seen_online = None
                with urllib.request.urlopen(f'http://127.0.0.1:{dash_port}/api/stream', timeout=5) as resp:
                    for _ in range(10):
                        line = resp.readline().decode('utf-8').strip()
                        if line.startswith('data:'):
                            payload = json.loads(line[5:].strip())
                            srv = payload['servers'][0]
                            if srv['status'] == 'online':
                                seen_online = srv
                                break
                self.assertIsNotNone(seen_online)
                self.assertEqual(seen_online['mode'], 'stream')
                self.assertEqual(seen_online['snapshot']['gpus'][0]['name'], 'NVIDIA GeForce RTX 4070 Ti SUPER')
                self.assertEqual(seen_online['snapshot']['gpus'][0]['power_w'], 241.5)
                self.assertEqual(seen_online['snapshot']['gpus'][0]['processes'][0]['pid'], 4242)
            finally:
                monitor.stop()
                dash_srv.shutdown()
                dash_srv.server_close()
                agent_srv.shutdown()
                agent_srv.server_close()
                collector.stop()
                for w in watchers:
                    w.join(timeout=2)

    def test_adaptive_vs_equal_sharding(self):
        states = [
            {
                'name': 'idle-node', 'url': 'http://10.0.0.1:7765', 'status': 'online',
                'snapshot': {'gpus': [{'utilization_percent': 0, 'memory_total_mib': 16384, 'memory_free_mib': 16000}]},
            },
            {
                'name': 'busy-node', 'url': 'http://10.0.0.2:7765', 'status': 'online',
                'snapshot': {'gpus': [{'utilization_percent': 90, 'memory_total_mib': 16384, 'memory_free_mib': 2000}]},
            },
            {
                'name': 'offline-node', 'url': 'http://10.0.0.3:7765', 'status': 'offline',
                'snapshot': None,
            },
        ]
        adaptive = compute_shards(states, 1000, strategy='adaptive')
        self.assertEqual(len(adaptive), 2)
        self.assertEqual(sum(s['units'] for s in adaptive), 1000)
        self.assertGreater(adaptive[0]['units'], adaptive[1]['units'])

        equal = compute_shards(states, 1000, strategy='equal')
        self.assertEqual([s['units'] for s in equal], [500, 500])

    def test_three_node_data_parallel_jobs_e2e(self):
        token = 'dp-secret'
        agent_ports = []
        p = 7930
        for _ in range(3):
            p = find_available_port('127.0.0.1', p)
            agent_ports.append(p)
            p += 1
        dash_port = find_available_port('127.0.0.1', p)

        agent_srvs = []
        servers_cfg = []
        for idx, port in enumerate(agent_ports, start=1):
            srv = _DaemonHTTPServer(('127.0.0.1', port), make_agent_handler(token))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            agent_srvs.append(srv)
            servers_cfg.append({'name': f'gpu-0{idx}', 'url': f'http://127.0.0.1:{port}'})

        monitor = Monitor(servers_cfg, token, 10)
        # Seed live NVML-like state so all 3 nodes are immediately online
        for idx, sc in enumerate(servers_cfg):
            monitor._apply_snapshot(sc['name'], {
                'hostname': sc['name'], 'timestamp': time.time(),
                'gpus': [{'index': 0, 'name': 'RTX 4070 Ti SUPER',
                          'utilization_percent': idx * 20,
                          'memory_total_mib': 16376, 'memory_free_mib': 15000 - idx * 2000}],
                'gpu_error': None,
            }, mode='stream')

        dash_srv = _DaemonHTTPServer(('127.0.0.1', dash_port), make_dashboard_handler(monitor))
        threading.Thread(target=dash_srv.serve_forever, daemon=True).start()

        def submit_and_wait(spec):
            req = urllib.request.Request(
                f'http://127.0.0.1:{dash_port}/api/jobs',
                data=json.dumps(spec).encode('utf-8'),
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 202)
                job = json.loads(resp.read().decode('utf-8'))
            jid = job['id']
            for _ in range(80):
                time.sleep(0.05)
                with urllib.request.urlopen(f'http://127.0.0.1:{dash_port}/api/jobs/{jid}', timeout=5) as r:
                    job = json.loads(r.read().decode('utf-8'))
                if job['status'] in ('completed', 'failed'):
                    return job
            self.fail(f'Job {jid} timed out')

        try:
            # 1. Distributed GEMM (adaptive split)
            j_gemm = submit_and_wait({
                'task': 'gemm', 'strategy': 'adaptive', 'deadline_seconds': 30,
                'params': {'size': 64, 'repeats': 2, 'seed': 7},
            })
            self.assertEqual(j_gemm['status'], 'completed', j_gemm.get('error'))
            self.assertTrue(j_gemm['met_deadline'])
            self.assertEqual(len(j_gemm['shards']), 3)
            self.assertEqual(sum(s['units'] for s in j_gemm['shards']), 64)
            self.assertGreater(j_gemm['shards'][0]['units'], j_gemm['shards'][2]['units'])
            self.assertEqual(j_gemm['result']['matrix_shape'], '64 x 64')

            # 2. Distributed Monte Carlo Pi (equal split)
            j_mc = submit_and_wait({
                'task': 'monte_carlo', 'strategy': 'equal', 'deadline_seconds': 30,
                'params': {'samples': 60000, 'seed': 11},
            })
            self.assertEqual(j_mc['status'], 'completed', j_mc.get('error'))
            self.assertEqual([s['units'] for s in j_mc['shards']], [20000, 20000, 20000])
            self.assertAlmostEqual(j_mc['result']['pi_estimate'], 3.14, delta=0.1)

            # 3. Synchronous Data-Parallel NN Training (2 epochs across all 3 nodes)
            j_nn = submit_and_wait({
                'task': 'nn_train', 'strategy': 'adaptive', 'deadline_seconds': 30,
                'params': {'samples': 600, 'features': 16, 'hidden': 32, 'classes': 4, 'epochs': 2, 'batch_size': 64},
            })
            self.assertEqual(j_nn['status'], 'completed', j_nn.get('error'))
            self.assertEqual(len(j_nn['epoch_history']), 2)
            self.assertEqual(j_nn['result']['total_samples_processed'], 1200)
        finally:
            monitor.stop()
            dash_srv.shutdown()
            dash_srv.server_close()
            for srv in agent_srvs:
                srv.shutdown()
                srv.server_close()


if __name__ == '__main__':
    unittest.main()
