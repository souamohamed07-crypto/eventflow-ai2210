"""Data access and the single probability-column convention."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[2]
CLASSES = (
    'COMPONENT_REPLACED', 'CONTROL_ALERT', 'COOLING_ACTIVATED',
    'COOLING_FAULT', 'EMERGENCY_STOP', 'LOAD_DECREASE', 'LOAD_INCREASE',
    'MAINTENANCE_CHECK', 'PRESSURE_WARNING', 'RECOVERY', 'ROUTINE_CHECK',
    'SENSOR_RESET', 'TEMP_WARNING', 'VIBRATION_WARNING',
)
READINGS = [
    'load_reading', 'temperature_reading', 'temp_probe_b', 'vibration_reading',
    'vibration_probe_b', 'pressure_reading', 'power_draw', 'coolant_flow',
    'control_signal', 'ambient_index', 'efficiency_estimate', 'acoustic_level',
    'telemetry_ch_1', 'telemetry_ch_2', 'telemetry_ch_3', 'telemetry_ch_4',
]


def data_dir():
    return Path(os.environ.get('EVENTFLOW_DATA_DIR', ROOT / 'data'))


def load_events(part='train'):
    if part not in ('train', 'test'):
        raise ValueError('part must be train or test')
    frame = pd.read_csv(data_dir() / f'eventflow_{part}.csv')
    if not set(frame.event_type).issubset(CLASSES):
        raise ValueError('Unknown event class')
    return frame.sort_values(['sequence_id', 'event_index']).reset_index(drop=True)


def next_event_examples(events):
    # Shift within each machine only; the final row has no observed target.
    frame = events.sort_values(['sequence_id', 'event_index']).copy()
    frame['target'] = frame.groupby('sequence_id').event_type.shift(-1)
    return frame.dropna(subset=['target']).reset_index(drop=True)


def _checked_probabilities(target, probabilities):
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(target), len(CLASSES)):
        raise ValueError('Expected one probability per fixed class and example')
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError('Probabilities must be finite and nonnegative')
    if not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError('Probability rows must sum to one')
    return probabilities


def loss(target, probabilities):
    return log_loss(target, _checked_probabilities(target, probabilities), labels=list(CLASSES))


def accuracy(target, probabilities):
    """Top-1 accuracy; probability columns must follow the fixed CLASSES order."""
    probabilities = _checked_probabilities(target, probabilities)
    predicted = np.asarray(CLASSES)[probabilities.argmax(axis=1)]
    return float(np.mean(predicted == np.asarray(target)))


def evaluate_on_test(predictors=None):
    """Final check only. This is the sole reader of held-out labels.

    EDA requests only aggregate label frequencies here, never training targets.
    Predictors must already have been fitted and selected using training data.
    """
    labels = pd.read_csv(data_dir() / 'eventflow_test_labels.csv')
    events = load_events('test')
    last = events.groupby('sequence_id').tail(1).set_index('sequence_id')
    if not labels.sequence_id.is_unique or set(labels.sequence_id) != set(last.index):
        raise ValueError('Test sequences and labels do not match')
    last = last.loc[labels.sequence_id]
    scores = {name: loss(labels.next_event, predict(last))
              for name, predict in (predictors or {}).items()}
    frequencies = labels.next_event.value_counts().reindex(CLASSES, fill_value=0)
    return scores, frequencies
