"""Check causal histories, padding and prefix equivalence."""
import numpy as np
import pandas as pd
import pytest

from eventflow.data import CLASSES, next_event_examples
from eventflow.sequences import event_windows, sequence_examples
from eventflow.split import testlike_examples as select_cuts


@pytest.mark.parametrize('k', [1, 3, 30, 60, 100])
def test_causal_windows_and_prefixes(k):
    events = pd.DataFrame({
        'sequence_id': ['a'] * 5 + ['b'] * 4,
        'event_index': [10, 20, 30, 40, 50, 0, 2, 4, 6],
        'event_type': [CLASSES[i] for i in range(9)],
    })
    examples = next_event_examples(events)
    windows, targets = sequence_examples(examples, k)
    np.testing.assert_array_equal(targets, [1, 2, 3, 4, 6, 7, 8])
    assert windows.shape == (7, k)
    for i, row in examples.iterrows():
        prefix = events[(events.sequence_id == row.sequence_id) &
                        (events.event_index <= row.event_index)]
        ids = [CLASSES.index(value) + 1 for value in prefix.event_type][-k:]
        np.testing.assert_array_equal(windows[i], [0] * (k - len(ids)) + ids)
    cuts = pd.DataFrame({'sequence_id': ['a', 'b'], 'prefix_length': [3, 1]})
    positioned = examples.assign(window_row=np.arange(len(examples)))
    for row in select_cuts(positioned, cuts).itertuples():
        prefix = events[events.sequence_id == row.sequence_id].iloc[:row.prefix_length]
        np.testing.assert_array_equal(event_windows(prefix, k)[-1], windows[row.window_row])
    # Altering an event in the future must leave all earlier windows unchanged.
    changed = events.copy()
    changed.loc[3, 'event_type'] = CLASSES[-1]
    np.testing.assert_array_equal(event_windows(changed, k)[:3], event_windows(events, k)[:3])
