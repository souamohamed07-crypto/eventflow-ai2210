"""Fit inner-train trees and compare probability blends on fixed validation rows."""
from importlib import import_module
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

analysis_report = import_module("09_error_analysis_calibration")
markdown_table = analysis_report.markdown_table
read_ids = analysis_report.read_ids
baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run
logistic_probabilities = baseline_tools.logistic_probabilities
event_order = import_module("04d_event_order")
event_only_features = event_order.event_only_features
from eventflow.analysis import example_losses
from eventflow.data import READINGS, ROOT, load_events, next_event_examples
from eventflow.features import add_recent_gaps, add_time_since
from eventflow.impute import SensorImputer
from eventflow.predict import comparison_splits, validate_predictions, write_predictions
from eventflow.step_features import CATEGORIES
tree_tools = import_module("04f_trees_final")
ROW_COLUMNS = tree_tools.ROW_COLUMNS
SETTINGS = tree_tools.SETTINGS
TIME_COLUMNS = tree_tools.TIME_COLUMNS
fit_categories = tree_tools.fit_categories

FAMILIES = ('tree', 'gru', 'transformer')
SPLITS = ('inner_val', 'val_all', 'val_testlike')
CHECKPOINTS = {
    'baseline': {
        'gru': 'gru_k30_events+gap+sensors+categories.pt',
        'transformer': 'transformer_k30_events+gap+sensors+categories_d128_ff256_ep50.pt',
    },
    'b016': {
        'gru': 'gru_k30_events+gap+sensors+categories+timesince_ep50.pt',
        'transformer': 'transformer_k30_events+gap+sensors+categories+timesince_d128_ff256_ep50.pt',
    },
}
for family in ('gru', 'transformer'):
    CHECKPOINTS[f'b016-{family}'] = {
        **CHECKPOINTS['baseline'], family: CHECKPOINTS['b016'][family],
    }


def tree_features(frame, imputer):
    events = event_only_features(frame, 30)
    timing = add_time_since(add_recent_gaps(frame))[TIME_COLUMNS]
    current, _ = imputer.transform(frame, 'C')
    return events.join(timing).join(current[ROW_COLUMNS])


def tree_predictions(fit, cases, cut_rows, *, settings=SETTINGS):
    # Fit preprocessing and boosting on the same inner-train machines as the deep models.
    imputer = SensorImputer(READINGS).fit(fit)
    x_fit = tree_features(fit, imputer)
    x_other = {name: tree_features(frame, imputer) for name, frame in cases.items()}
    categorical = x_fit.columns[:30].tolist() + CATEGORIES
    for frame in x_other.values():
        fit_categories(x_fit, frame, categorical)
    print(f'Fitting T2 trees on {fit.sequence_id.nunique()} fit machines and {len(fit):,} rows',
          flush=True)
    model = HistGradientBoostingClassifier(**settings).fit(x_fit, fit.target)
    print('Tree fit complete', flush=True)
    probabilities = {split: logistic_probabilities(model, frame) for split, frame in x_other.items()}
    probabilities['val_testlike'] = probabilities['val_all'][cut_rows]
    return probabilities


def saved_tree_predictions(directory, targets):
    """Reuse the fixed inner-train tree predictions when swapping deep checkpoints."""
    paths = [directory / f'{split}_targets.npy' for split in SPLITS]
    paths.extend(directory / f'tree_{split}.npy' for split in SPLITS)
    if not all(path.exists() for path in paths):
        return None
    predictions = {}
    for split in SPLITS:
        original = np.load(directory / f'{split}_targets.npy', allow_pickle=False)
        if not np.array_equal(original, targets[split]):
            raise ValueError('Saved tree rows do not match the new validation cases')
        predictions[split] = np.load(directory / f'tree_{split}.npy', allow_pickle=False)
        validate_predictions(predictions[split], targets[split])
    return predictions


def grid():
    # Integer tenths sum exactly to ten before converting to floating-point weights.
    return [(tree, gru, 10 - tree - gru) for tree in range(11) for gru in range(11 - tree)]


def blend(models, split, weights):
    return sum(weight * models[family][split] for family, weight in zip(FAMILIES, weights) if weight)


def select_weights(models, inner_targets):
    scores = {}
    for parts in grid():
        weights = tuple(part / 10 for part in parts)
        scores[parts] = float(example_losses(blend(models, 'inner_val', weights), inner_targets).mean())
    # Require two or three nonzero components, respectively.
    best = [min((parts for parts in scores if sum(part > 0 for part in parts) == n),
                key=scores.__getitem__) for n in (2, 3)]
    return [tuple(part / 10 for part in parts) for parts in best]


def evaluate(models, targets, deep_version):
    pair, triple = select_weights(models, targets['inner_val'])
    variants = [
        ('T2 trees', (1, 0, 0)),
        ('GRU', (0, 1, 0)),
        ('Transformer', (0, 0, 1)),
        ('Best pair', pair),
        ('Best triple', triple),
    ]
    rows = []
    for label, weights in variants:
        scores = [float(example_losses(blend(models, split, weights), targets[split]).mean())
                  for split in SPLITS]
        rows.append((label, *weights, *scores))
    tree, gru, truth = models['tree']['val_all'], models['gru']['val_all'], targets['val_all']
    disagreement = float(np.mean(tree.argmax(axis=1) != gru.argmax(axis=1)))
    correlation = float(np.corrcoef(example_losses(tree, truth), example_losses(gru, truth))[0, 1])
    text = '\n\n'.join([
        '# Inner-validation selection for a tree and two deep models',
        'The T2 trees use the B-015 settings, with the last 30 events, causal timing, and '
        'current-row inputs. They were fitted on the deep models’ inner-training machines. '
        f'The deep checkpoint set is `{deep_version}`. All three models predict the same saved rows.',
        'Weights were chosen only by INNER-VAL log loss, in increments of 0.1. '
        'The pair uses exactly two positive weights and the triple exactly three.',
        markdown_table(['Model', 'Tree weight', 'GRU weight', 'Transformer weight',
                        'INNER-VAL loss', 'VAL-ALL loss', 'VAL-TESTLIKE loss'], rows),
        f'On VAL-ALL, the trees and GRU disagree on **{disagreement:.3%}** of top guesses. '
        f'The correlation of their per-example log losses is **{correlation:.6f}**.',
        'All scores are validation results. The held-out test CSVs were not used.',
    ])
    report = ROOT / 'reports' / ('ensemble3.md' if deep_version == 'baseline' else f'ensemble3_{deep_version}.md')
    report.write_text(text + '\n')
    for label, tree_w, gru_w, tf_w, inner_loss, val, cut in rows[-2:]:
        append_run('tree_deep_probability_ensemble', label,
                   f'tree={tree_w}; gru={gru_w}; transformer={tf_w}; checkpoints={deep_version}',
                   (val, cut), notes=f'B-017; selected on INNER-VAL ({inner_loss:.8f}); no test evaluation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deep-version', choices=tuple(CHECKPOINTS), default='baseline')
    parser.add_argument('--gru-checkpoint', type=Path, help='Override the selected GRU checkpoint path')
    parser.add_argument('--transformer-checkpoint', type=Path, help='Override the selected Transformer checkpoint path')
    args = parser.parse_args()
    torch.set_num_threads(4)
    splits = ROOT / 'splits'
    fit_ids = set(read_ids(splits / 'gru_train_ids.csv'))
    inner_ids = set(read_ids(splits / 'gru_inner_val_ids.csv'))
    val_ids = set(read_ids(splits / 'val_ids.csv'))
    train_ids = set(read_ids(splits / 'train_ids.csv'))
    if fit_ids & inner_ids or fit_ids | inner_ids != train_ids or train_ids & val_ids:
        raise ValueError('Expected disjoint inner fit, inner validation and main validation machines')
    events = load_events('train')
    examples = next_event_examples(events)
    cuts = pd.read_csv(splits / 'testlike_cuts.csv')
    cases, cut_rows = comparison_splits(examples, inner_ids, val_ids, cuts)
    paths = {family: ROOT / 'models' / name for family, name in CHECKPOINTS[args.deep_version].items()}
    if args.gru_checkpoint is not None:
        paths['gru'] = args.gru_checkpoint
    if args.transformer_checkpoint is not None:
        paths['transformer'] = args.transformer_checkpoint
    directory = ROOT / 'predictions' / f'ensemble3_{args.deep_version}'
    models, targets = write_predictions(directory, paths, cases, cut_rows)
    baseline_tree = ROOT / 'predictions' / 'ensemble3_baseline'
    tree = saved_tree_predictions(baseline_tree, targets) if args.deep_version != 'baseline' else None
    if tree is None:
        tree = tree_predictions(examples[examples.sequence_id.isin(fit_ids)], cases, cut_rows)
    else:
        print('Reusing the checked fixed-split T2 tree probabilities', flush=True)
    for split, probabilities in tree.items():
        validate_predictions(probabilities, targets[split])
        np.save(directory / f'tree_{split}.npy', probabilities, allow_pickle=False)
    models['tree'] = tree
    evaluate(models, targets, args.deep_version)
    print('B-017 three-model ensemble complete', flush=True)


if __name__ == '__main__':
    main()
