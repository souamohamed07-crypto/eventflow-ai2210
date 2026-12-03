from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from eventflow import data

baseline = import_module('02_baselines')
final_test = import_module('13_final_test')


def test_score_once_on_reordered_labels_without_rereading_prefixes(monkeypatch):
    supplied = pd.DataFrame({'sequence_id': ['m2', 'm1', 'm2', 'm1']})
    targets = pd.DataFrame({'sequence_id': ['m1', 'm2'], 'next_event': data.CLASSES[:2]})
    reads = []

    def read_labels(path):
        reads.append(Path(path).name)
        return targets

    def unexpected_read(*args, **kwargs):
        raise AssertionError('Supplied prefixes must be reused')

    monkeypatch.setattr(data.pd, 'read_csv', read_labels)
    monkeypatch.setattr(data, 'load_events', unexpected_read)
    matrix = pd.DataFrame(np.eye(len(data.CLASSES))[:2], index=['m1', 'm2'])

    def predictor(endpoints):
        assert endpoints.index.to_list() == ['m1', 'm2']
        return matrix.loc[endpoints.index].to_numpy()

    result, _ = data.evaluate_on_test({'frozen': predictor}, test_events=supplied, with_accuracy=True)
    assert result['frozen'][0] < 1e-12
    assert result['frozen'][1] == 1
    assert reads == ['eventflow_test_labels.csv']


def test_test_accuracy_migrates_existing_ledger_and_remains_optional(tmp_path):
    baseline.append_run('historical', 'events', 'settings', (1.2, 1.1), test_score=1.0,
                        results_dir=tmp_path)
    baseline.append_run('final', 'events', 'settings', (1.2, 1.1), test_score=0.9,
                        test_accuracy=0.6, results_dir=tmp_path)
    baseline.append_run('later validation', 'events', 'settings', (1.1, 1.0), results_dir=tmp_path)
    ledger = pd.read_csv(tmp_path / 'experiments.csv')
    assert ledger.test_logloss[:2].tolist() == [1.0, 0.9]
    assert pd.isna(ledger.test_accuracy.iloc[0])
    assert ledger.test_accuracy.iloc[1] == 0.6
    assert pd.isna(ledger.test_accuracy.iloc[2])


def test_readme_updates_all_four_results_and_preserves_the_approved_disclosure(tmp_path, monkeypatch):
    readme = tmp_path / 'README.md'
    original = (final_test.ROOT / 'README.md').read_text()
    readme.write_text(original)
    monkeypatch.setattr(final_test, 'ROOT', tmp_path)
    final_test.update_readme({family: (1.5, 0.5) for family in final_test.MODELS})
    revised = readme.read_text()
    final_test.update_readme({family: (1.5, 0.5) for family in final_test.MODELS})
    assert readme.read_text() == revised
    assert revised.count('50.000%') == 4
    assert revised.split('## AI use')[1] == original.split('## AI use')[1]
