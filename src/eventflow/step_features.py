"""Train-fitted, causal per-event values gathered into oldest-to-current windows."""
import numpy as np
import pandas as pd

from .data import CLASSES, READINGS
from .features import add_time_since
from .impute import SensorImputer

CATEGORIES = ['subsystem', 'shift_code', 'operator_group', 'device_family', 'firmware_channel']
SENSORS = ['severity', *READINGS]
TIME_SINCE = [f'time_since_{event}' for event in CLASSES]
NEVER_SEEN = [f'never_seen_{event}' for event in CLASSES]
INPUTS = ('events', 'gap', 'sensors', 'categories', 'timesince')


def parse_inputs(value):
    """Use a fixed order so equivalent command lines share an output name."""
    selected = {part.strip() for part in value.split(',')}
    if not selected or not selected <= set(INPUTS):
        raise ValueError('inputs must be a comma list of ' + ', '.join(INPUTS))
    return tuple(name for name in INPUTS
                 if name == 'events' or name in selected)


class StepFeatures:
    def __init__(self, inputs):
        self.inputs = tuple(inputs)
        self.numeric_columns = (['gap'] if 'gap' in inputs else []) + (
            SENSORS if 'sensors' in inputs else [])
        if 'timesince' in inputs:
            self.numeric_columns.extend(TIME_SINCE + NEVER_SEEN)
        self.category_columns = CATEGORIES if 'categories' in inputs else []

    def _numeric(self, frame):
        columns = []
        if 'gap' in self.inputs:
            # Sort before diff: only the preceding event in this machine is visible.
            ordered = frame.sort_values(['sequence_id', 'event_index'])
            gaps = ordered.groupby('sequence_id').timestamp.diff().fillna(0)
            if (gaps < 0).any():
                raise ValueError('Timestamps must not decrease within a machine')
            columns.append(np.log1p(gaps).reindex(frame.index).to_numpy()[:, None])
        if 'sensors' in self.inputs:
            filled, _ = self.imputer.transform(frame, 'C')
            columns.append(filled[SENSORS].to_numpy(dtype=np.float64))
        if 'timesince' in self.inputs:
            # B-005's forward fill resets at machine boundaries and includes this row.
            history = frame[['sequence_id', 'event_index', 'timestamp', 'event_type']]
            if history.timestamp.isna().any():
                raise ValueError('Time-since inputs require observed timestamps')
            elapsed = add_time_since(history)[TIME_SINCE]
            if (elapsed < 0).any().any():
                raise ValueError('Timestamps must not decrease within a machine')
            unseen = elapsed.isna().to_numpy(dtype=np.float64)
            columns.extend((np.log1p(elapsed.fillna(0).to_numpy()), unseen))
        return np.concatenate(columns, axis=1) if columns else np.empty((len(frame), 0))

    def fit(self, train):
        """Call with inner-train machines only, before transforming any holdout."""
        if 'sensors' in self.inputs:
            self.imputer = SensorImputer(SENSORS).fit(train)
        numeric = self._numeric(train)
        self.mean = numeric.mean(axis=0)
        self.std = numeric.std(axis=0)
        self.std[self.std == 0] = 1  # Constant columns stay finite and become zero.
        self.vocabularies = {
            column: {value: i + 1 for i, value in enumerate(sorted(train[column].dropna().unique()))}
            for column in self.category_columns}
        self.category_sizes = [len(self.vocabularies[c]) + 1 for c in self.category_columns]
        return self

    def transform(self, frame, k):
        """Vectorised gather uses the same positions and machine boundaries as events."""
        if k < 1:
            raise ValueError('k must be positive')
        if not frame.sort_values(['sequence_id', 'event_index']).index.equals(frame.index):
            raise ValueError('Events must be sorted by sequence_id and event_index')
        if frame.duplicated(['sequence_id', 'event_index']).any():
            raise ValueError('Event order must be unique within each machine')
        numeric = ((self._numeric(frame) - self.mean) / self.std).astype(np.float32)
        categorical = np.column_stack([
            frame[c].map(self.vocabularies[c]).fillna(0).to_numpy(dtype=np.int64)
            for c in self.category_columns]) if self.category_columns else np.empty((len(frame), 0), dtype=np.int64)
        positions = np.arange(len(frame))
        starts = positions - frame.groupby('sequence_id', sort=False).cumcount().to_numpy()
        indices = positions[:, None] - np.arange(k - 1, -1, -1)
        # Row zero is PAD. Invalid positions map there, never to another machine.
        gather = np.where(indices >= starts[:, None], indices + 1, 0)
        numeric = np.concatenate((np.zeros((1, numeric.shape[1]), dtype=np.float32), numeric))
        categorical = np.concatenate((np.zeros((1, categorical.shape[1]), dtype=np.int64), categorical))
        return numeric[gather], categorical[gather]

    def state_dict(self):
        """Save fitted preprocessing beside weights for reproducible later predictions."""
        state = dict(inputs=self.inputs, mean=self.mean.tolist(), std=self.std.tolist(),
                     vocabularies=self.vocabularies, category_sizes=self.category_sizes)
        if 'sensors' in self.inputs:
            state['global_medians'] = self.imputer.global_medians.to_dict()
            state['event_medians'] = self.imputer.event_medians.to_dict()
        return state

    @classmethod
    def from_state_dict(cls, state):
        """Restore training-fitted statistics and vocabularies without refitting."""
        features = cls(state['inputs'])
        features.mean = np.asarray(state['mean'], dtype=np.float64)
        features.std = np.asarray(state['std'], dtype=np.float64)
        features.vocabularies = state['vocabularies']
        features.category_sizes = state['category_sizes']
        if 'sensors' in features.inputs:
            features.imputer = SensorImputer(SENSORS)
            features.imputer.global_medians = pd.Series(state['global_medians'], dtype=float)
            features.imputer.event_medians = pd.DataFrame(state['event_medians'], dtype=float)
        return features
