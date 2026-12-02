"""Check causal history and separation of training and validation medians."""
import numpy as np
import pandas as pd
from eventflow.impute import SensorImputer


def test_forward_fill_uses_only_earlier_observed_rows():
    train = pd.DataFrame({'event_type': ['A', 'A'], 'sensor': [8., 12.]})
    imputer = SensorImputer(['sensor']).fit(train)
    # Deliberately shuffled: neither row order nor another machine is history.
    frame = pd.DataFrame({'sequence_id': ['x', 'x', 'y', 'x', 'x'],
                          'event_index': [3, 0, 0, 2, 1],
                          'event_type': ['A'] * 5,
                          'sensor': [99., np.nan, np.nan, np.nan, 4.]})
    filled, fallback = imputer.transform(frame, 'C')
    assert filled.sensor.tolist() == [99., 10., 10., 4., 4.]
    assert fallback.sensor.tolist() == [False, True, True, False, False]
    # Changing the future cannot change any earlier prediction.
    frame.loc[0, 'sensor'] = -1000.
    changed, _ = imputer.transform(frame, 'C')
    pd.testing.assert_series_equal(filled.sensor.iloc[1:], changed.sensor.iloc[1:])


def test_medians_and_indicators_are_fitted_on_train_only():
    train = pd.DataFrame({'event_type': ['A', 'A', 'B', 'B'],
                          'sensor': [2., 4., 20., np.nan]})
    imputer = SensorImputer(['sensor']).fit(train)
    validation = pd.DataFrame({'sequence_id': ['v'] * 5, 'event_index': range(5),
                               'event_type': ['A', 'A', 'B', 'B', 'unseen'],
                               'sensor': [1000., np.nan, 2000., np.nan, np.nan]})
    a, _ = imputer.transform(validation, 'A')
    b, _ = imputer.transform(validation, 'B')
    d, _ = imputer.transform(validation, 'D')
    assert a.sensor.tolist() == [1000., 4., 2000., 4., 4.]
    assert b.sensor.tolist() == [1000., 3., 2000., 20., 4.]
    assert imputer.global_medians.sensor == 4.
    assert imputer.event_medians.sensor.to_dict() == {'A': 3., 'B': 20.}
    assert d.sensor_missing.tolist() == [0, 1, 0, 1, 1]


def test_hidden_values_are_not_history():
    imputer = SensorImputer(['sensor']).fit(
        pd.DataFrame({'event_type': ['A'], 'sensor': [10.]}))
    masked = pd.DataFrame({'sequence_id': ['v'] * 4, 'event_index': range(4),
                           'event_type': ['A'] * 4,
                           'sensor': [2., np.nan, np.nan, 100.]})
    filled, _ = imputer.transform(masked, 'C')
    assert filled.sensor.tolist() == [2., 2., 2., 100.]
