"""Causal integer event windows; zero is padding, classes use IDs 1..14."""
import numpy as np
import pandas as pd

from .data import CLASSES


def event_windows(frame, k=30):
    """Return one oldest-to-current window per row of a sorted event frame.

    Callers sort by sequence_id and event_index before selecting examples.
    Broadcasting builds all windows without a Python loop over event rows.
    """
    if k < 1:
        raise ValueError('k must be positive')
    order = frame.sort_values(['sequence_id', 'event_index']).index
    if not order.equals(frame.index):
        raise ValueError('Events must be sorted by sequence_id and event_index')
    ids = pd.Categorical(frame.event_type, categories=CLASSES).codes.astype(np.int64) + 1
    if (ids == 0).any():
        raise ValueError('Unknown event class')
    positions = np.arange(len(frame))
    starts = positions - frame.groupby('sequence_id', sort=False).cumcount().to_numpy()
    indices = positions[:, None] - np.arange(k - 1, -1, -1)
    # A leading zero also makes empty input safe; mask prevents cross-machine history.
    padded = np.concatenate(([0], ids))
    return np.where(indices >= starts[:, None], padded[np.maximum(indices + 1, 0)], 0)


def sequence_examples(examples, k=30):
    """Encode next_event_examples rows and targets in the fixed class order."""
    targets = pd.Categorical(examples.target, categories=CLASSES).codes.astype(np.int64)
    if (targets < 0).any():
        raise ValueError('Unknown target class')
    return event_windows(examples, k), targets
