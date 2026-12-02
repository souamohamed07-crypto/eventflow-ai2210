"""Past event types, ordered within each machine history."""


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
