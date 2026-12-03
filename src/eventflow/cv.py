"""Deterministic machine folds, inner holdouts and test-like validation cuts."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from .analysis import example_losses
from .data import CLASSES
from .split import SEED

FOLD_COUNT = 5
METRIC_FIELDS = ('model', 'fold', 'best_epoch', 'val_all_loss', 'val_testlike_loss',
                 'val_all_accuracy', 'val_testlike_accuracy')


def make_folds(machine_ids):
    machines = np.array(sorted(set(machine_ids)))
    assignments = np.empty(len(machines), dtype=int)
    for fold, (_, holdout) in enumerate(KFold(FOLD_COUNT, shuffle=True, random_state=SEED).split(machines)):
        assignments[holdout] = fold
    return pd.DataFrame({'sequence_id': machines, 'fold': assignments})


def fold_groups(folds, fold):
    holdout = folds.loc[folds.fold == fold, 'sequence_id'].tolist()
    train = folds.loc[folds.fold != fold, 'sequence_id'].tolist()
    fit, inner = train_test_split(train, test_size=0.15, random_state=SEED)
    return train, fit, inner, holdout


def sample_prefix_cuts(lengths, saved_lengths, fold):
    """Resample the stored prefix-length pool without reading any test files."""
    generator = np.random.default_rng(np.random.SeedSequence([SEED, fold]))
    saved_lengths = np.asarray(saved_lengths, dtype=int)
    rows = []
    for machine, length in sorted(lengths.items()):
        eligible = saved_lengths[saved_lengths < length]
        distinct = len(np.unique(eligible))
        if distinct < 3:
            raise ValueError(f'Fewer than three eligible prefix lengths for {machine}')
        count = min(int(generator.integers(3, 6)), distinct)
        selected = set()
        # Duplicate draws are ignored, as in the fixed validation split.
        while len(selected) < count:
            selected.add(int(generator.choice(eligible)))
        rows.extend((machine, length) for length in sorted(selected))
    return pd.DataFrame(rows, columns=['sequence_id', 'prefix_length'])


def fold_targets(examples):
    targets = pd.Categorical(examples.target, categories=CLASSES).codes
    if (targets < 0).any():
        raise ValueError('Unknown class in held-out targets')
    return targets


def metrics(probabilities, targets, prefix_rows):
    predictions = (probabilities, probabilities[prefix_rows])
    truths = (targets, targets[prefix_rows])
    losses = [float(example_losses(p, y).mean()) for p, y in zip(predictions, truths)]
    accuracies = [float((p.argmax(axis=1) == y).mean()) for p, y in zip(predictions, truths)]
    return dict(zip(METRIC_FIELDS[3:], losses + accuracies))
