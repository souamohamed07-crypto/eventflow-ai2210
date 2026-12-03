"""Small synthetic tests for task boundaries, plus saved-split integrity."""
from importlib import import_module
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from eventflow.data import CLASSES, ROOT, next_event_examples
from eventflow.split import load_or_create_splits
import eventflow.split as split
baseline_tools = import_module("02_baselines")
Transition = baseline_tools.Transition
uniform = baseline_tools.uniform
logistic = baseline_tools.logistic
logistic_probabilities = baseline_tools.logistic_probabilities


def synthetic():
    return pd.DataFrame([
        {'sequence_id': f'S{s}', 'event_index': i, 'timestamp': i * 2,
         'event_type': CLASSES[(i + s) % 14], 'subsystem': 'A', 'shift_code': 0,
         'operator_group': 'G', 'device_family': 'F', 'firmware_channel': 'FW',
         'severity': i % 3, 'reading': float(i)}
        for s in range(10) for i in range(30)])


def test_split_and_persistence(tmp_path):
    events = synthetic()
    test = events[events.event_index < events.sequence_id.str[1:].astype(int) + 10]
    a, b, cuts = load_or_create_splits(events, test, tmp_path)
    assert not set(a) & set(b)
    assert set(a + b) == set(events.sequence_id)
    assert cuts.groupby('sequence_id').size().between(3, 5).all()
    a2, b2, cuts2 = load_or_create_splits(events, test, tmp_path)
    assert (a, b) == (a2, b2)
    pd.testing.assert_frame_equal(cuts, cuts2)
    view = split.testlike_examples(next_event_examples(events), cuts)
    for row in view.itertuples():
        sequence = events[events.sequence_id == row.sequence_id]
        prefix = sequence.iloc[:row.prefix_length]
        target = sequence.iloc[row.prefix_length]
        assert prefix.event_index.max() < target.event_index
        assert row.event_index == prefix.event_index.iloc[-1]
        assert row.target == target.event_type


def test_next_targets_never_cross_sequences():
    events = synthetic()
    examples = next_event_examples(events)
    assert len(examples) == len(events) - events.sequence_id.nunique()
    assert (examples.event_index < 29).all()


def test_probability_order_and_normalization():
    frame = next_event_examples(synthetic())
    transition = Transition(1).fit(frame)
    model = logistic(frame).fit(frame, frame.target)
    for probabilities in [uniform(frame), transition.predict_proba(frame),
                          logistic_probabilities(model, frame)]:
        assert probabilities.shape == (len(frame), 14)
        assert np.isfinite(probabilities).all()
        assert (probabilities >= 0).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert tuple(transition.table.columns) == CLASSES
    expected = model.predict_proba(frame)
    for i, name in enumerate(CLASSES):
        np.testing.assert_allclose(logistic_probabilities(model, frame)[:, i],
                                   expected[:, list(model.classes_).index(name)])
    counts = pd.crosstab(frame.event_type, frame.target).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    np.testing.assert_allclose(transition.table, (counts + 1).div(counts.sum(axis=1) + 14, axis=0))


def test_committed_split_has_no_overlap():
    a = pd.read_csv(ROOT / 'splits/train_ids.csv').sequence_id
    b = pd.read_csv(ROOT / 'splits/val_ids.csv').sequence_id
    cuts = pd.read_csv(ROOT / 'splits/testlike_cuts.csv')
    assert not set(a) & set(b)
    assert set(cuts.sequence_id) == set(b)
    assert cuts.groupby('sequence_id').size().between(3, 5).all()
    assert not cuts.duplicated().any()


def test_only_final_evaluation_reads_test_labels():
    readers = []
    for folder in ['src', 'scripts']:
        for path in (ROOT / folder).rglob('*.py'):
            tree = ast.parse(path.read_text())
            parents = {}
            for parent in ast.walk(tree):
                for child in ast.iter_child_nodes(parent):
                    parents[child] = parent
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and node.value == 'eventflow_test_labels.csv':
                    current = node
                    while current in parents and not isinstance(current, ast.FunctionDef):
                        current = parents[current]
                    assert isinstance(current, ast.FunctionDef)
                    assert current.name == 'evaluate_on_test'
                    readers.append(path)
    assert readers == [ROOT / 'src/eventflow/data.py']
