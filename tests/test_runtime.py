"""Compose startup metrics must describe this run and wait for provisioning."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dreambank.runtime import build_runtime_dashboard, prepare_stack, publish_latest


def run_metadata():
    return {'run_id': 'current-run', 'started_at': '2026-12-02T10:00:10+00:00',
            'finished_at': '2026-12-02T10:01:00+00:00', 'duration_seconds': 50.0,
            'workers': 2, 'counts': {'series': 97, 'records': 45246, 'unique_texts': 35026},
            'stages_seconds': {'Парсинг HTML': 12.5, 'Пул экспериментов': 35.0},
            'system': {'cpu': 'test CPU', 'logical_cpus': 4, 'host_ram_gib': 8.0,
                       'python': '3.12.3', 'platform': 'Linux', 'cpu_max': 'max 100000',
                       'memory_max': 'max', 'pipeline_sha256': 'test-code-digest'}}


class RuntimeTests(unittest.TestCase):
    def test_metrics_keep_startup_analysis_and_readiness_distinct(self):
        run = run_metadata()
        startup = {'started_at': '2026-12-02T10:00:00+00:00', 'prepare_seconds': 8.0}
        metrics, dashboard = build_runtime_dashboard(run, startup, '2026-12-02T10:01:15+00:00')
        self.assertEqual(metrics['analysis_seconds'], 50)
        self.assertEqual(metrics['startup_to_ready_seconds'], 75)
        self.assertEqual(metrics['after_analysis_to_grafana_ready_seconds'], 15)
        self.assertEqual(metrics['prepare_seconds'], 8)
        self.assertIn('current-run', dashboard['description'])
        self.assertEqual(dashboard['uid'], 'dreambank-runtime')
        frames = [json.loads(p['targets'][0]['rawFrameContent'])[0]
                  for p in dashboard['panels'] if 'targets' in p]
        self.assertEqual(frames[0]['data']['values'][1], [50.0])
        self.assertEqual(frames[-1]['data']['values'][1], [12.5, 35.0])
        self.assertEqual(run, run_metadata())

    def test_no_startup_time_is_invented_for_cli_run(self):
        for startup in (None, {'started_at': '2026-12-02T11:00:00+00:00', 'prepare_seconds': 3}):
            metrics, dashboard = build_runtime_dashboard(run_metadata(), startup, '2026-12-02T10:01:15+00:00')
            self.assertNotIn('startup_to_ready_seconds', metrics)
            self.assertFalse(any(p['title'] == 'От начала prepare до Grafana ready'
                                 for p in dashboard['panels']))

    def test_stale_dashboard_is_not_marked_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / 'run.json').write_text(json.dumps(run_metadata()))
            def response(url):
                if url.endswith('/api/health'):
                    return {'database': 'ok'}
                if response.calls == 0:
                    response.calls += 1
                    self.assertFalse((output / 'runtime-ready.json').exists())
                    return {'dashboard': {'panels': []}}
                return {'dashboard': json.loads((output / 'grafana/runtime.json').read_text())}
            response.calls = 0
            with patch('dreambank.runtime.fetch_json', side_effect=response), patch('dreambank.runtime.time.sleep'):
                self.assertEqual(publish_latest(output, 'http://grafana:3000'), 'current-run')
            self.assertEqual(json.loads((output / 'runtime-ready.json').read_text()), {'run_id': 'current-run'})

    def test_unhealthy_grafana_does_not_claim_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / 'run.json').write_text(json.dumps(run_metadata()))
            with patch('dreambank.runtime.fetch_json', return_value={'database': 'error'}):
                with self.assertRaisesRegex(ValueError, 'not ready'):
                    publish_latest(output, 'http://grafana:3000')
            self.assertFalse((output / 'runtime-ready.json').exists())

    def test_failed_preparation_clears_previous_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'results'
            output.mkdir()
            for name in ['run.json', 'startup.json', 'runtime-ready.json']:
                (output / name).write_text('{}')
            html = root / 'data/html'
            html.mkdir(parents=True)
            # An incomplete snapshot is rejected, never silently re-downloaded.
            with self.assertRaisesRegex(ValueError, 'file set differs'):
                prepare_stack(html, output, os.getuid(), os.getgid())
            self.assertFalse((output / 'startup.json').exists())
            self.assertFalse((output / 'runtime-ready.json').exists())
            self.assertFalse((output / 'run.json').exists())
