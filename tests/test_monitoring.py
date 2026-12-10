import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpu_orchestra.coordinator import Monitor, load_config
from gpu_orchestra.metrics import collect_gpus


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

    def test_config_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'servers.json'
            path.write_text(json.dumps({'servers': [
                {'name': 'one', 'url': 'http://10.0.0.1:8765'},
                {'name': 'two', 'url': 'http://10.0.0.2:8765'}]}))
            servers, interval = load_config(path)
            self.assertEqual(len(servers), 2)
            self.assertEqual(interval, 10)
            path.write_text(json.dumps({'servers': [
                {'name': 'bad', 'url': 'http://example.com/metrics'}]}))
            with self.assertRaises(ValueError):
                load_config(path)

    def test_coordinator_poll_and_offline_state(self):
        monitor = Monitor([{'name': 'node', 'url': 'http://10.0.0.1:8765'}], 'test-secret', 10)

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
