"""Train-fitted sensor medians and causal filling within each machine."""
import pandas as pd


class SensorImputer:
    def __init__(self, sensors):
        self.sensors = list(sensors)

    def fit(self, train):
        self.global_medians = train[self.sensors].median()
        if self.global_medians.isna().any():
            raise ValueError('A sensor has no known training values')
        self.event_medians = train.groupby('event_type')[self.sensors].median()
        # Choose indicator columns from training data, never validation data.
        self.indicators = [c for c in self.sensors if train[c].isna().any()]
        return self

    def transform(self, frame, method):
        if method not in 'ABCD' or len(method) != 1:
            raise ValueError('Expected method A, B, C or D')
        result = frame.copy()
        missing = frame[self.sensors].isna()
        fallback = missing & False
        state = pd.DataFrame({c: frame.event_type.map(self.event_medians[c])
                              for c in self.sensors}, index=frame.index)
        # Unseen states or empty state/sensor groups use the training global median.
        state = state.fillna(self.global_medians)
        if method == 'A':
            result[self.sensors] = frame[self.sensors].fillna(self.global_medians)
        elif method == 'B':
            result[self.sensors] = frame[self.sensors].fillna(state)
        else:
            if frame.duplicated(['sequence_id', 'event_index']).any():
                raise ValueError('Event order must be unique within each machine')
            ordered = frame.sort_values(['sequence_id', 'event_index'])
            # Shift excludes the current row; ffill sees only observed earlier values.
            previous = ordered.groupby('sequence_id')[self.sensors].ffill()
            previous = previous.groupby(ordered.sequence_id).shift(1)
            previous = previous.reindex(frame.index)
            fallback = missing & previous.isna()
            result[self.sensors] = frame[self.sensors].fillna(previous).fillna(state)
            if method == 'D':
                for sensor in self.indicators:
                    result[sensor + '_missing'] = missing[sensor].astype(int)
        return result, fallback
