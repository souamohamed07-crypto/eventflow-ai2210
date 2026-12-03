"""Independent toy checks for causal time features, accuracy and log compatibility."""
from importlib import import_module
import csv

import numpy as np
import pandas as pd
import pytest

baselines = import_module("02_baselines")
from eventflow.data import CLASSES, accuracy, next_event_examples
from eventflow.features import add_recent_gaps, add_time_since
from eventflow.split import testlike_examples as select_cuts


def toy():
    frame = pd.DataFrame({'sequence_id': ['x'] * 25 + ['y'] * 4,
                          'event_index': list(range(25)) + list(range(4)),
                          'timestamp': list(np.cumsum(np.arange(1, 26))) + [10, 12, 20, 23],
                          'event_type': [CLASSES[i % 3] for i in range(29)]})
    # Nontrivial index and interleaving verify restoration of input row order.
    frame.index = np.arange(len(frame)) * 3 + 7
    return frame.sample(frac=1, random_state=2210)


def test_time_values_windows_starts_and_input_preserved():
    frame = toy()
    original = frame.copy(deep=True)
    result = add_time_since(add_recent_gaps(frame))
    for index, row in frame.iterrows():
        history = frame[(frame.sequence_id == row.sequence_id)
                        & (frame.event_index <= row.event_index)].sort_values('event_index')
        gaps = history.timestamp.diff()
        expected = [gaps.iloc[-1], gaps.tail(20).mean(), gaps.tail(20).max()]
        np.testing.assert_allclose(result.loc[index, ['gap_1', 'gap_mean_20', 'gap_max_20']]
                                   .to_numpy(dtype=float), expected, equal_nan=True)
        for event in CLASSES:
            observed = history[history.event_type == event]
            expected_since = (row.timestamp - observed.timestamp.iloc[-1]
                              if len(observed) else np.nan)
            np.testing.assert_allclose(result.loc[index, f'time_since_{event}'],
                                       expected_since, equal_nan=True)
    pd.testing.assert_frame_equal(frame, original)
    assert result.index.equals(frame.index)


@pytest.mark.parametrize('builder', [add_recent_gaps, add_time_since])
def test_time_prefixes_and_future_independence(builder):
    events = toy().sort_values(['sequence_id', 'event_index'])
    full = builder(next_event_examples(events))
    columns = [c for c in full if c not in events.columns and c != 'target']
    cuts = pd.DataFrame([('x', n) for n in (1, 2, 20, 21, 24)] + [('y', 1), ('y', 3)],
                        columns=['sequence_id', 'prefix_length'])
    for _, row in select_cuts(full, cuts).iterrows():
        prefix = events[events.sequence_id == row.sequence_id].iloc[:row.prefix_length]
        pd.testing.assert_series_equal(row[columns], builder(prefix).iloc[-1][columns],
                                       check_names=False)
    changed = events.copy()
    future = changed.event_index >= 22
    changed.loc[future, 'timestamp'] += 1000
    changed.loc[future, 'event_type'] = CLASSES[-1]
    earlier = events.event_index < 22
    pd.testing.assert_frame_equal(builder(events).loc[earlier, columns],
                                  builder(changed).loc[earlier, columns])
    with pytest.raises(ValueError, match='unique'):
        builder(pd.concat([events, events.iloc[:1]], ignore_index=True))


def test_accuracy_uses_fixed_probability_order():
    probabilities = np.zeros((3, len(CLASSES)))
    probabilities[np.arange(3), [13, 0, 5]] = 1
    assert accuracy([CLASSES[13], CLASSES[1], CLASSES[5]], probabilities) == 2 / 3
    with pytest.raises(ValueError, match='fixed class'):
        accuracy([CLASSES[0]], [[1]])


def test_old_and_new_logger_calls_keep_column_alignment(tmp_path, monkeypatch):
    monkeypatch.setattr(baselines, 'ROOT', tmp_path)
    # These are the legacy positional signatures, including the final-test call.
    baselines.append_run('old', 'features', 'settings', (1.2, 1.1))
    baselines.append_run('old-final', 'features', 'settings', (1.2, 1.1), 1.0, 'note')
    baselines.append_run('new', 'features', 'settings', (1.2, 1.1),
                         notes='time features', accuracies=(.4, .5))
    with (tmp_path / 'results/experiments.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert all(None not in row for row in rows)
    assert rows[0]['val_acc_all'] == rows[1]['val_acc_testlike'] == ''
    assert rows[1]['test_logloss'] == '1.0'
    assert rows[1]['notes'] == 'note'
    assert (rows[2]['val_acc_all'], rows[2]['val_acc_testlike']) == ('0.4', '0.5')
