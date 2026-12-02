"""History features must agree with features built from observed prefixes."""
import pandas as pd
import pytest

from eventflow.features import add_event_lags
from eventflow.data import next_event_examples
import eventflow.split as split


def test_lags_use_only_earlier_rows_within_each_sequence():
    frame = pd.DataFrame({'sequence_id': ['x', 'x', 'y', 'x', 'x'],
                          'event_index': [3, 0, 0, 2, 1],
                          'event_type': ['D', 'A', 'Y', 'C', 'B']})
    original = frame.copy(deep=True)
    lagged = add_event_lags(frame, 3)
    assert lagged.event_lag_1.tolist() == ['C', 'NONE', 'NONE', 'B', 'A']
    assert lagged.event_lag_2.tolist() == ['B', 'NONE', 'NONE', 'A', 'NONE']
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(add_event_lags(frame, 1), frame)
    frame.loc[0, 'event_type'] = 'CHANGED_FUTURE'
    pd.testing.assert_frame_equal(add_event_lags(frame, 3), lagged.assign(
        event_type=frame.event_type))


@pytest.mark.parametrize('k', [1, 2, 3])
def test_testlike_features_equal_independently_computed_prefixes(k):
    events = pd.DataFrame({'sequence_id': ['x'] * 5 + ['y'] * 4,
                           'event_index': [10, 20, 30, 40, 50, 2, 4, 6, 8],
                           'event_type': list('ABCDEWXYZ')})
    cuts = pd.DataFrame({'sequence_id': ['x', 'x', 'x', 'y', 'y'],
                         'prefix_length': [1, 2, 4, 1, 3]})
    # This is the script's causal full-history path before selecting cut rows.
    selected = split.testlike_examples(add_event_lags(next_event_examples(events), k), cuts)
    for row in selected.itertuples():
        prefix = events[events.sequence_id == row.sequence_id].iloc[:row.prefix_length]
        last = add_event_lags(prefix, k).iloc[-1]
        for lag in range(1, k):
            assert getattr(row, f'event_lag_{lag}') == last[f'event_lag_{lag}']
