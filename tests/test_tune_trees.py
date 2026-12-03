"""Protect the tuning holdout and train-only category boundary."""
from importlib import import_module
import numpy as np
import pandas as pd
import pytest

tree_tuning = import_module("05_tune_trees")
inner_split = tree_tuning.inner_split
categorical_frames = tree_tuning.categorical_frames
configurations = tree_tuning.configurations
best_stage = tree_tuning.best_stage
REFERENCE = tree_tuning.REFERENCE
from eventflow.data import CLASSES


def test_inner_split_excludes_saved_validation_and_persists(tmp_path):
    train = list(range(100))
    outer_val = list(range(100, 125))
    a, b = inner_split(train, outer_val, tmp_path)
    assert len(b) == 15
    assert set(a) | set(b) == set(train)
    assert not set(a) & set(b)
    assert not (set(a) | set(b)) & set(outer_val)
    assert inner_split(train[::-1], outer_val, tmp_path) == (a, b)
    # A saved holdout containing an outer-validation ID must be rejected.
    pd.DataFrame({'sequence_id': [outer_val[0]] + b[1:]}).to_csv(
        tmp_path / 'inner_val_ids.csv', index=False)
    with pytest.raises(ValueError, match='deterministic training-only split'):
        inner_split(train, outer_val, tmp_path)
    with pytest.raises(ValueError, match='overlap'):
        inner_split(train, [0, 100], tmp_path)


def test_category_vocabulary_uses_fit_machines_only():
    train = pd.DataFrame({'sequence_id': [1, 1], 'event_index': [0, 1],
                          'event_type': ['A', 'B']})
    val = pd.DataFrame({'sequence_id': [2, 2], 'event_index': [0, 1],
                        'event_type': ['UNSEEN', 'A']})
    x_train, x_val = categorical_frames(train, val)
    assert len(x_train.columns) == 30
    assert x_val.event_type.isna().iloc[0]
    assert 'UNSEEN' not in x_val.event_lag_1.cat.categories
    assert x_val.event_lag_1.iloc[0] == 'NONE'


def test_search_has_twelve_unique_settings_including_reference():
    settings = configurations()
    assert len(settings) == 12
    assert settings[0] == REFERENCE
    assert len({tuple(sorted(s.items())) for s in settings}) == 12


def test_stage_selection_checks_every_25_and_reorders_classes():
    class Model:
        classes_ = CLASSES[::-1]

        def staged_predict_proba(self, frame):
            for step in range(1, 601):
                probabilities = np.full((1, 14), 0.8 / 13)
                # Iteration 26 is better, but is outside the agreed checkpoints.
                probability = 0.9 if step == 26 else (0.8 if step == 50 else 0.2)
                probabilities[:] = (1 - probability) / 13
                probabilities[0, -1] = probability
                yield probabilities

    trees, score, score_200 = best_stage(Model(), None, [CLASSES[0]])
    assert trees == 50
    assert score == pytest.approx(-np.log(0.8))
    assert score_200 == pytest.approx(-np.log(0.2))
