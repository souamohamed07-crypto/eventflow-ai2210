"""Guard the event-only experiment's input boundary and prefix handling."""
from importlib import import_module
import pandas as pd
import pytest

event_order = import_module("04d_event_order")
event_only_features = event_order.event_only_features
from eventflow.data import next_event_examples
from eventflow.split import testlike_examples as select_cuts


@pytest.mark.parametrize('k', [1, 3, 5, 10, 20, 30, 50, 100])
def test_event_only_frame_excludes_every_other_column(k):
    events = pd.DataFrame({
        'sequence_id': ['x'] * 125 + ['y'] * 125,
        'event_index': list(range(125)) * 2,
        'event_type': list('ABCDE' * 50),
        'timestamp': range(250), 'severity': 2, 'load_reading': 0.5,
        'subsystem': 's', 'shift_code': 'a', 'operator_group': 'g',
        'device_family': 'd', 'firmware_channel': 'f',
        'count_20_A': 10, 'gap_1': 1,
    })
    examples = next_event_examples(events)
    original = examples.copy(deep=True)
    features = event_only_features(examples, k)
    columns = ['event_type'] + [f'event_lag_{lag}' for lag in range(1, k)]
    assert features.columns.tolist() == columns
    assert features.index.equals(examples.index)
    pd.testing.assert_frame_equal(examples, original)
    cuts = pd.DataFrame([(seq, length) for seq in ('x', 'y')
                         for length in (1, 3, 23, 101, 124)],
                        columns=['sequence_id', 'prefix_length'])
    selected = select_cuts(examples[['sequence_id', 'target']].join(features), cuts)
    for _, row in selected.iterrows():
        prefix = events[events.sequence_id == row.sequence_id].iloc[:row.prefix_length]
        expected = [prefix.event_type.iloc[-1]] + [
            prefix.event_type.iloc[-1 - lag] if lag < len(prefix) else 'NONE'
            for lag in range(1, k)]
        assert row[columns].tolist() == expected
