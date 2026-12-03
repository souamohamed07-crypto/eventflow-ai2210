import numpy as np
import pandas as pd

from eventflow.cv import fold_groups, make_folds, sample_prefix_cuts


def test_five_folds_cover_all_6500_machines_once_and_pairwise_disjoint():
    machine_ids = [f'M{i:05d}' for i in range(6500)]
    folds = make_folds(reversed(machine_ids))
    pd.testing.assert_frame_equal(folds, make_folds(machine_ids))
    assert folds.sequence_id.is_unique
    assert set(folds.sequence_id) == set(machine_ids)
    assert folds.fold.value_counts().to_dict() == {i: 1300 for i in range(5)}


def test_inner_validation_comes_only_from_each_training_part():
    ids = {f'M{i:05d}' for i in range(6500)}
    folds = make_folds(ids)
    all_holdouts = set()
    for fold in range(5):
        train, fit, inner, holdout = map(set, fold_groups(folds, fold))
        assert len(inner) == 780 and len(fit) == 4420 and len(train) == 5200
        assert fit | inner == train
        assert not fit & inner and not train & holdout
        assert not all_holdouts & holdout and train | holdout == ids
        all_holdouts |= holdout
    assert all_holdouts == ids


def test_saved_prefix_pool_is_deterministic_and_leaves_an_observed_target():
    lengths = pd.Series({'a': 120, 'b': 135})
    pool = np.arange(90, 150)
    cuts = sample_prefix_cuts(lengths, pool, fold=0)
    pd.testing.assert_frame_equal(cuts, sample_prefix_cuts(lengths, pool, fold=0))
    assert cuts.groupby('sequence_id').size().between(3, 5).all()
    assert cuts.prefix_length.isin(pool).all()
    assert (cuts.prefix_length < cuts.sequence_id.map(lengths)).all()
    assert not cuts.duplicated().any()
