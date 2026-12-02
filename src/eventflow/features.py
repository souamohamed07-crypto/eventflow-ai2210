"""Causal event-history features, ordered within each machine history."""
import pandas as pd

from .data import CLASSES


def add_event_lags(frame, k):
    """Return a copy with k-1 earlier event types, preserving input row order."""
    if not isinstance(k, int) or k < 1:
        raise ValueError('k must be a positive integer')
    if frame.duplicated(['sequence_id', 'event_index']).any():
        raise ValueError('Event order must be unique within each machine')
    ordered = frame.sort_values(['sequence_id', 'event_index'])
    result = frame.copy()
    for lag in range(1, k):
        # Positive shift reads only earlier rows and resets at each machine.
        previous = ordered.groupby('sequence_id').event_type.shift(lag)
        result[f'event_lag_{lag}'] = previous.fillna('NONE').reindex(frame.index)
    return result


def add_run_length(frame):
    """Count consecutive equal events ending at each row, within each machine."""
    if frame.duplicated(['sequence_id', 'event_index']).any():
        raise ValueError('Event order must be unique within each machine')
    ordered = frame.sort_values(['sequence_id', 'event_index'])
    previous = ordered.groupby('sequence_id').event_type.shift(1)
    # Every change (including each machine start) begins a new run.
    runs = ordered.event_type.ne(previous).cumsum()
    lengths = ordered.groupby(['sequence_id', runs]).cumcount() + 1
    result = frame.copy()
    result['run_length'] = lengths.reindex(frame.index)
    return result


def add_recent_counts(frame, n):
    """Count each fixed event class in the last n rows, including this row."""
    if not isinstance(n, int) or n < 1:
        raise ValueError('n must be a positive integer')
    if frame.duplicated(['sequence_id', 'event_index']).any():
        raise ValueError('Event order must be unique within each machine')
    ordered = frame.sort_values(['sequence_id', 'event_index'])
    if not ordered.event_type.isin(CLASSES).all():
        raise ValueError('Unknown event class')
    indicators = pd.get_dummies(ordered.event_type).reindex(columns=CLASSES, fill_value=0)
    cumulative = indicators.groupby(ordered.sequence_id).cumsum()
    # Subtract observations before the window; shifts reset at machine starts.
    before = cumulative.groupby(ordered.sequence_id).shift(n, fill_value=0)
    counts = (cumulative - before).astype(int)
    counts.columns = [f'count_{n}_{event}' for event in CLASSES]
    return frame.join(counts.reindex(frame.index))
