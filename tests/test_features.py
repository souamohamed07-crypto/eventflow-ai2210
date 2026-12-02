"""History features must agree with features built from observed prefixes."""
import pandas as pd
import pytest

from eventflow.features import add_event_lags, add_recent_counts, add_run_length
from eventflow.data import CLASSES, next_event_examples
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


def history_toy():
    # Interleave machines and scramble time order to catch accidental row-order use.
    return pd.DataFrame({'sequence_id': ['x', 'y', 'x', 'x', 'y', 'x', 'x'],
                         'event_index': [30, 4, 10, 50, 2, 20, 40],
                         'event_type': [CLASSES[1], CLASSES[0], CLASSES[0],
                                        CLASSES[1], CLASSES[0], CLASSES[0], CLASSES[1]]},
                        index=[8, 3, 9, 1, 7, 5, 2])


def test_run_length_values_and_sequence_starts():
    frame = history_toy()
    original = frame.copy(deep=True)
    result = add_run_length(frame)
    assert result.run_length.tolist() == [1, 2, 1, 3, 1, 2, 2]
    pd.testing.assert_frame_equal(frame, original)
    assert result.index.equals(frame.index)


@pytest.mark.parametrize('n', [1, 2, 5, 10, 20, 50])
def test_recent_counts_values_and_sequence_starts(n):
    frame = history_toy()
    original = frame.copy(deep=True)
    result = add_recent_counts(frame, n)
    columns = [f'count_{n}_{event}' for event in CLASSES]
    assert list(result.columns[-14:]) == columns
    # A simple independent row-wise oracle is appropriate for this tiny test.
    for index, row in frame.iterrows():
        history = frame[(frame.sequence_id == row.sequence_id)
                        & (frame.event_index <= row.event_index)]
        window = history.sort_values('event_index').tail(n)
        assert result.loc[index, columns].tolist() == [
            int((window.event_type == event).sum()) for event in CLASSES]
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize('n', [5, 10, 20, 50])
def test_history_counts_testlike_prefixes_and_future_independence(n):
    # Longer histories exercise subtraction as well as short machine starts.
    events = pd.DataFrame({'sequence_id': ['x'] * 60 + ['y'] * 60,
                           'event_index': list(range(0, 120, 2)) * 2,
                           'event_type': [CLASSES[(i // 3) % 14] for i in range(120)]})
    cuts = pd.DataFrame([(seq, length) for seq in ('x', 'y')
                         for length in (1, 2, 5, 11, 21, 51, 59)],
                        columns=['sequence_id', 'prefix_length'])
    columns = ['run_length'] + [f'count_{n}_{event}' for event in CLASSES]
    full = add_recent_counts(add_run_length(next_event_examples(events)), n)
    selected = split.testlike_examples(full, cuts)
    for _, row in selected.iterrows():
        prefix = events[events.sequence_id == row.sequence_id].iloc[:row.prefix_length]
        last = add_recent_counts(add_run_length(prefix), n).iloc[-1]
        pd.testing.assert_series_equal(row[columns], last[columns], check_names=False)
    changed = events.copy()
    changed.loc[changed.event_index >= 100, 'event_type'] = CLASSES[-1]
    changed_features = add_recent_counts(add_run_length(next_event_examples(changed)), n)
    earlier = full.event_index < 100
    pd.testing.assert_frame_equal(full.loc[earlier, columns],
                                  changed_features.loc[earlier, columns])


@pytest.mark.parametrize('n', [0, -1, 1.5])
def test_recent_counts_reject_invalid_windows(n):
    with pytest.raises(ValueError, match='positive integer'):
        add_recent_counts(history_toy(), n)


@pytest.mark.parametrize('builder', [add_run_length, lambda frame: add_recent_counts(frame, 5)])
def test_history_features_reject_ambiguous_order(builder):
    frame = history_toy()
    with pytest.raises(ValueError, match='unique'):
        builder(pd.concat([frame, frame.iloc[:1]], ignore_index=True))
