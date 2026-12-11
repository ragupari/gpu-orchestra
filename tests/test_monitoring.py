import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpu_orchestra.agent import serve_agent
from gpu_orchestra.coordinator import Monitor, load_config
from gpu_orchestra.metrics import collect_gpus
from gpu_orchestra.network import (
    PORT_MAX,
    PORT_MIN,
    detect_local_ip,
    find_available_port,
    resolve_bind_address,
    validate_port,
)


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
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
            blocker.bind(('127.0.0.1', 0))
            # Pick a port inside 7000-7999 to block explicitly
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


if __name__ == '__main__':
    unittest.main()
