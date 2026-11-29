"""Dashboard data must represent existing aggregates without rerunning analysis."""
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from dreambank.analytics.config import DEFAULT_AGES
from dreambank.analytics.constants import EMOTIONS, TOPIC_LABELS
from dreambank.dashboard import build_dashboard, raw_query
from dreambank.reporting import export_results, write_json


def write_inputs(root):
    """Small explicit aggregates with known values; no DreamBank text required."""
    ages = [band.label for band in DEFAULT_AGES]
    metrics = ['token_count', 'mattr_50', 'vader', *EMOTIONS]
    ext = root / 'extended'
    ext.mkdir()

    def save(name, rows):
        pd.DataFrame(rows).to_csv(root / name, index=False)

    save('izzy_by_age.csv', [dict(age_group=age, token_count=100 + i,
         mattr_50=0.75, vader=-0.2, **{emotion: 10 + i for emotion in EMOTIONS})
         for i, age in enumerate(ages)])
    save('topics_by_age.csv', [dict(age_group=age, **{topic: 0.125 for topic in TOPIC_LABELS})
                             for age in ages])
    save('gender_comparison.csv', [dict(metric=metric, female_mean=i + 1, male_mean=i + 11)
                                   for i, metric in enumerate(metrics)])
    save('words_by_gender.csv', [dict(word=f'word{i}', female=i + 30, male=30 - i,
         shared=30 - i, difference=i * 2) for i in range(30)])
    save('extended/aggression_lexical_markers_by_series.csv', [
         dict(series_id=series, dictionary=dictionary, prevalence=0.2,
              ci_low=0.1, ci_high=0.3)
         for series in ['miami-home', 'miami-lab'] for dictionary in ['broad', 'strict']])
    save('extended/barb_sanders_b_vs_b2.csv', [dict(metric=emotion,
         diff_b_minus_a=2.0, boot_ci_low=1.0, boot_ci_high=3.0) for emotion in EMOTIONS])
    save('extended/nrc_emotion_cooccurrence.csv', [dict(series_id=series,
         emotion_a=a, emotion_b=b, mh_odds_ratio=2.5)
         for series in ['norms-f', 'norms-m'] for i, a in enumerate(EMOTIONS)
         for b in EMOTIONS[i + 1:]])
    save('extended/izzy_anger_null_slopes.csv', {'slope': np.linspace(-1, 1, 200)})
    save('extended/izzy_anger_observed_slope.csv', {'observed_slope': [0.123]})
    save('extended/izzy_anger_by_age_and_length_bin.csv', [dict(age_group=age,
         length_bin=length, n_dreams=n, rate_per_1000=rate)
         for age in ages for length, n, rate in [('50–99', 30, 7), ('100–199', 29, 99)]])
    save('extended/minimum_detectable_difference.csv', [dict(design=design,
         deff=effect, base_rate=base, mde=0.08)
         for design in ['college-f / college-m', 'norms-f / norms-m']
         for effect in [1.0, 1.5, 2.0] for base in [0.05, 0.10]])
    save('extended/school_topic_share_by_age.csv', [dict(group=age,
         school_topic_base=0.25, school_topic_no_names=0.2) for age in ages])


class ReportingTests(unittest.TestCase):
    def test_csv_export_uses_existing_aggregates_and_embeds_real_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_inputs(root)
            with patch('dreambank.analytics.extended.simulate_null_logit_slope',
                       side_effect=AssertionError('analysis must not run')):
                charts, dashboard = export_results(root, 'fixed-test-corpus')
            snapshot = json.loads(charts.read_text())
            result = json.loads(dashboard.read_text())
            self.assertEqual(charts, root / 'charts.json')
            self.assertEqual(dashboard, root / 'grafana/dreambank.json')
            self.assertEqual(snapshot['corpus'], 'fixed-test-corpus')
            self.assertEqual(snapshot['source'], 'dreambank.pipeline')
            self.assertIn(snapshot['run_id'], result['description'])
            self.assertIn(snapshot['corpus'], result['description'])
            self.assertEqual(len(snapshot['tables']), 20)
            self.assertEqual(snapshot['observed_slope'], 0.123)
            tables = snapshot['tables']
            self.assertEqual(tables['age_length']['data'][0], [12, 100])
            self.assertEqual(tables['age_emotions']['data'][0][1:], list(range(10, 18)))
            self.assertEqual(tables['gender_length']['data'], [['Женщины', 1], ['Мужчины', 11]])
            self.assertEqual(tables['miami']['data'][0], ['miami-home', 20, 10, 30])
            self.assertEqual(tables['barb']['data'][0], ['anger', 2, 1, 3])
            self.assertEqual(tables['school']['data'][0], [12, 0.25, 0.2])
            self.assertEqual(tables['anger_length']['columns'], ['Возраст (начало интервала)', '50–99 токенов'])
            self.assertEqual(tables['anger_length']['data'][0], [12, 7])
            self.assertEqual(sum(row[1] for row in tables['anger_null']['data']), 200)
            self.assertEqual(tables['words_common']['data'][0][0], 'word0')
            self.assertEqual(len(tables['words_common']['data']), 15)
            self.assertEqual(tables['words_female']['data'][0], ['word29', 58])
            self.assertEqual(tables['words_male']['data'][0], ['word0', 0])
            self.assertEqual(len(tables['words_male']['data']), 12)
            self.assertEqual(tables['norms-f']['data'][0][2], 2.5)
            self.assertIsNone(tables['norms-f']['data'][0][1])
            self.assertEqual(tables['mde_1']['data'][0], [5, 8, 8])
            panels = [panel for panel in result['panels'] if panel['type'] != 'row']
            self.assertEqual(len(panels), 20)
            frame = json.loads(panels[2]['targets'][0]['rawFrameContent'])[0]
            self.assertEqual(frame['data']['values'][1], list(range(100, 108)))
            self.assertTrue(all(panel['targets'][0]['scenarioId'] == 'raw_frame' for panel in panels))
            self.assertEqual(stat.S_IMODE(dashboard.stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(dashboard.parent.stat().st_mode), 0o755)

    def test_missing_input_fails_before_publishing_dashboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_inputs(root)
            (root / 'extended/izzy_anger_null_slopes.csv').unlink()
            with self.assertRaisesRegex(ValueError, 'Dashboard input is missing'):
                export_results(root, 'test')
            self.assertFalse((root / 'charts.json').exists())
            self.assertFalse((root / 'grafana/dreambank.json').exists())

    def test_nonfinite_or_wrong_simulation_data_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_inputs(root)
            for slopes in ([0.1], [float('inf')] * 200):
                pd.DataFrame({'slope': slopes}).to_csv(root / 'extended/izzy_anger_null_slopes.csv', index=False)
                with self.assertRaisesRegex(ValueError, '200 finite'):
                    export_results(root, 'test')

    def test_missing_age_group_is_not_silently_exported_as_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_inputs(root)
            table = pd.read_csv(root / 'izzy_by_age.csv').iloc[:-1]
            table.to_csv(root / 'izzy_by_age.csv', index=False)
            with self.assertRaisesRegex(ValueError, 'age groups'):
                export_results(root, 'test')

    def test_failed_json_write_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / 'dashboard.json'
            destination.write_text('{"previous": true}')
            with self.assertRaises(ValueError):
                write_json(destination, {'invalid': float('nan')})
            self.assertEqual(json.loads(destination.read_text()), {'previous': True})
            self.assertEqual(list(Path(tmp).iterdir()), [destination])

    def test_legacy_adapters_use_shared_export_and_builder(self):
        from grafana.dashboard import build_dashboard as legacy_builder
        from grafana.export_notebook import export as legacy_export
        from dreambank.reporting import export
        self.assertIs(legacy_builder, build_dashboard)
        self.assertIs(legacy_export, export)
        with self.assertRaisesRegex(ValueError, 'version'):
            legacy_builder({'schema': 99})
        with self.assertRaisesRegex(ValueError, 'malformed'):
            raw_query({'columns': ['metric'], 'types': ['number'], 'data': [[1, 2]]})
