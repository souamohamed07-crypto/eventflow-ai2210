from importlib import import_module
import numpy as np
import pandas as pd
import pytest

baselines = import_module("02_baselines")
eda = import_module("01_eda")
from eventflow.data import CLASSES, READINGS


def training_rows():
    rows = []
    for machine in ('fit-a', 'fit-b', 'validation'):
        for index, event in enumerate(CLASSES * 2):
            row = dict(sequence_id=machine, event_index=index, event_type=event,
                       timestamp=index ** 2, subsystem=event, severity=index % 4,
                       shift_code=index % 3, operator_group='A', device_family='B',
                       firmware_channel='C')
            row.update({column: float((index + offset) % (offset + 5))
                        for offset, column in enumerate(READINGS)})
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize('module,report', [
    (baselines, 'baseline_summary.md'),
    (eda, 'eda_summary.md'),
])
def test_validation_only_does_not_access_test_files(module, report, tmp_path, monkeypatch):
    events = training_rows()
    paths = tmp_path / 'splits'
    paths.mkdir()
    reports = tmp_path / 'reports'
    (reports / 'figures').mkdir(parents=True)
    fits = ['fit-a', 'fit-b']
    vals = ['validation']
    cuts = pd.DataFrame({'sequence_id': vals * 3, 'prefix_length': [2, 3, 4]})
    pd.DataFrame({'sequence_id': fits}).to_csv(paths / 'train_ids.csv', index=False)
    pd.DataFrame({'sequence_id': vals}).to_csv(paths / 'val_ids.csv', index=False)
    cuts.to_csv(paths / 'testlike_cuts.csv', index=False)

    def load_events(part='train'):
        assert part == 'train', 'validation-only opened the test features'
        return events

    def no_test(*args, **kwargs):
        pytest.fail('validation-only called the test evaluator')

    real_read_csv = pd.read_csv

    def read_csv(path, *args, **kwargs):
        if str(path).endswith('eventflow_train.csv'):
            return events[kwargs['usecols']]
        assert 'eventflow_test' not in str(path), 'validation-only opened a test CSV'
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'load_events', load_events)
    monkeypatch.setattr(module, 'evaluate_on_test', no_test)
    monkeypatch.setattr(module, 'append_run', lambda *args, **kwargs: None)
    from eventflow.split import load_or_create_splits
    monkeypatch.setattr(module, 'load_or_create_splits',
                        lambda train, test: load_or_create_splits(train, test, directory=paths))
    monkeypatch.setattr(pd, 'read_csv', read_csv)

    if module is baselines:
        class UniformLogistic:
            classes_ = CLASSES

            def fit(self, frame, targets):
                return self

            def predict_proba(self, frame):
                return np.full((len(frame), len(CLASSES)), 1 / len(CLASSES))

        monkeypatch.setattr(baselines, 'logistic', lambda frame: UniformLogistic())

    module.main(['--validation-only'])
    text = (reports / report).read_text()
    assert 'Final descriptive test-label frequencies' not in text
    expected = 'Test results are TBD.' if module is baselines else 'saved_validation_prefix'
    assert expected in text
