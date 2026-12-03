import numpy as np
import pandas as pd

from eventflow.data import CLASSES
from eventflow.gru_model import EventGRU
from eventflow.split import testlike_examples as select_testlike
from eventflow.step_features import NEVER_SEEN, TIME_SINCE, StepFeatures, parse_inputs
from eventflow.transformer_model import EventTransformer


def example_machines():
    return pd.DataFrame({
        'sequence_id': ['a'] * 4 + ['b'] * 3,
        'event_index': [0, 1, 2, 3, 0, 1, 2],
        'timestamp': [0, 2, 7, 10, 30, 40, 60],
        'event_type': [CLASSES[i] for i in (0, 1, 0, 2, 1, 0, 2)],
        'target': [CLASSES[i] for i in (1, 0, 2, 0, 0, 2, 0)],
    })


def test_time_since_uses_only_observed_rows_and_distinguishes_unseen_events():
    frame = example_machines()
    fitted = StepFeatures(parse_inputs('timesince')).fit(frame.iloc[:4])
    assert fitted.numeric_columns == TIME_SINCE + NEVER_SEEN
    numeric, _ = fitted.transform(frame, k=1)
    original = numeric[:, 0] * fitted.std + fitted.mean
    np.testing.assert_allclose(original[1, :3], [np.log1p(2), 0, 0], atol=1e-6)
    np.testing.assert_allclose(original[1, 14:17], [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(original[4, 14:17], [1, 0, 1], atol=1e-6)
    np.testing.assert_allclose(original[2, :3], [0, np.log1p(5), 0], atol=1e-6)

    changed = frame.copy()
    changed.loc[3, ['timestamp', 'event_type']] = [10_000, CLASSES[-1]]
    other, _ = fitted.transform(changed, k=1)
    np.testing.assert_array_equal(numeric[:3], other[:3])
    # Future and other-machine observations did not enter fitted statistics.
    np.testing.assert_allclose(fitted.mean[0], np.log1p([0, 2, 0, 3]).mean())
    assert fitted.mean[14] == 0


def test_testlike_cut_equals_window_from_the_observed_prefix():
    frame = example_machines()
    fitted = StepFeatures(parse_inputs('timesince,gap')).fit(frame.iloc[:4])
    full, _ = fitted.transform(frame, k=4)
    cuts = pd.DataFrame({'sequence_id': ['b'], 'prefix_length': [2]})
    cut = select_testlike(frame.assign(row=range(len(frame))), cuts).iloc[0]
    prefix = frame[frame.sequence_id == 'b'].iloc[:cut.prefix_length]
    observed, _ = fitted.transform(prefix, k=4)
    np.testing.assert_array_equal(observed[-1], full[cut.row])
    assert (observed[-1, :2] == 0).all()


def test_events_only_defaults_keep_original_parameter_counts():
    inputs = parse_inputs('events')
    assert StepFeatures(inputs).numeric_columns == []
    for model, count in [(EventGRU(), 16_894), (EventTransformer(), 70_862)]:
        assert sum(parameter.numel() for parameter in model.parameters()) == count
