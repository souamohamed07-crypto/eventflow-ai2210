"""Persist machine-level splits and reproducible prefix cut points."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from .data import ROOT

SEED = 2210


def load_or_create_splits(events, test, directory=None):
    directory = Path(directory or ROOT / 'splits')
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / name for name in
             ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv')]
    if all(path.exists() for path in paths):
        train_ids, val_ids = [pd.read_csv(p).sequence_id.tolist() for p in paths[:2]]
        cuts = pd.read_csv(paths[2])
        if set(train_ids) & set(val_ids) or set(train_ids + val_ids) != set(events.sequence_id):
            raise ValueError('Saved split does not match the supplied sequences')
        return train_ids, val_ids, cuts
    if any(path.exists() for path in paths):
        raise ValueError('Incomplete saved split; restore the missing files')
    ids = np.array(sorted(events.sequence_id.unique()))
    a, b = next(GroupShuffleSplit(test_size=.2, random_state=SEED).split(ids, groups=ids))
    train_ids, val_ids = ids[a].tolist(), ids[b].tolist()
    lengths = events.groupby('sequence_id').size()
    empirical = test.groupby('sequence_id').size().to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []
    for sequence_id in val_ids:
        # Condition on a following event existing; no test values or labels are used.
        eligible = empirical[empirical < lengths[sequence_id]]
        if len(eligible) == 0 or len(np.unique(eligible)) < 3:
            raise ValueError('Cannot construct at least three distinct valid cut points')
        count = min(int(rng.integers(3, 6)), len(np.unique(eligible)))
        chosen = []
        while len(chosen) < count:
            length = int(rng.choice(eligible))
            if length not in chosen:
                chosen.append(length)
        rows.extend((sequence_id, length) for length in sorted(chosen))
    cuts = pd.DataFrame(rows, columns=['sequence_id', 'prefix_length'])
    pd.DataFrame({'sequence_id': train_ids}).to_csv(paths[0], index=False)
    pd.DataFrame({'sequence_id': val_ids}).to_csv(paths[1], index=False)
    cuts.to_csv(paths[2], index=False)
    return train_ids, val_ids, cuts


def testlike_examples(examples, cuts):
    # Position is the observed row count, not an assumption about event_index origin.
    positioned = examples.copy()
    positioned['prefix_length'] = positioned.groupby('sequence_id').cumcount() + 1
    result = cuts.merge(positioned, on=['sequence_id', 'prefix_length'],
                        how='left', validate='one_to_one')
    if result.target.isna().any():
        raise ValueError('A cut has no following event')
    return result
