"""Run the B-014 validation-only deep-model analysis on CPU."""
from importlib import import_module
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run
from eventflow.analysis import (
    choose_gru_weight, example_losses, fit_temperature, reliability, temperature_scale,
)
from eventflow.data import CLASSES, ROOT, load_events, next_event_examples
from eventflow.predict import comparison_splits, write_predictions

VALIDATION = ('val_all', 'val_testlike')
CHECKPOINTS = {
    'gru': ROOT / 'models/gru_k30_events+gap+sensors+categories.pt',
    'transformer': ROOT / 'models/transformer_k30_events+gap+sensors.pt',
}


def markdown_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(f'{cell:.6f}' if isinstance(cell, (float, np.floating))
                                  else str(cell) for cell in row) + ' |' for row in rows)
    return '\n'.join(lines)


def error_analysis(gru, targets, rows, output):
    losses = example_losses(gru, targets)
    guesses = gru.argmax(axis=1)
    confusion = confusion_matrix(targets, guesses, labels=np.arange(len(CLASSES)))
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    class_rows = []
    for index, label in enumerate(CLASSES):
        actual = targets == index
        correct = confusion[index, index]
        class_rows.append((label, support[index], losses[actual].mean(),
                           correct / predicted[index] if predicted[index] else '—',
                           correct / support[index], gru[actual, index].mean()))

    wrong = [(CLASSES[i], CLASSES[j], confusion[i, j])
             for i, j in zip(*np.nonzero(confusion)) if i != j]
    wrong.sort(key=lambda row: -row[2])
    length = rows.groupby('sequence_id', sort=False).cumcount().to_numpy() + 1
    buckets = [('Under 30', length < 30), ('30–89', (length >= 30) & (length < 90)),
               ('90–250', (length >= 90) & (length <= 250)), ('Over 250', length > 250)]
    order = np.argsort(support, kind='stable')
    frequency_groups = [('Three rarest', order[:3]), ('Three most common', order[-3:])]
    frequency_rows = []
    for label, classes in frequency_groups:
        selected = np.isin(targets, classes)
        frequency_rows.append((label, ', '.join(CLASSES[i] for i in classes),
                               selected.sum(), losses[selected].mean()))

    output.write_text('\n\n'.join([
        '# GRU error analysis',
        'VAL-ALL, using the B-011 GRU with gap, sensors and categories. '
        'Support is the number of observed next-event targets. Precision and recall use the top prediction. '
        'True-class probability and log loss average over rows with the given target.',
        markdown_table(['Event', 'Support', 'Log loss', 'Precision', 'Recall', 'Mean true-class probability'], class_rows),
        '## Most frequent incorrect top predictions',
        markdown_table(['True event', 'Top guess', 'Count'], wrong[:10]),
        '## Loss by observed prefix length',
        markdown_table(['Observed events', 'Rows', 'Log loss'],
                       [(label, mask.sum(), losses[mask].mean() if mask.any() else '—')
                        for label, mask in buckets]),
        '## Rarest and most common classes',
        'Groups are ranked by VAL-ALL target frequency. The group loss is weighted by row count.',
        markdown_table(['Group', 'Events', 'Rows', 'Log loss'], frequency_rows),
    ]) + '\n')


def calibration(gru, targets, directory):
    temperature = fit_temperature(gru['inner_val'], targets['inner_val'])
    rows = []
    for split in VALIDATION:
        original = gru[split]
        scaled = temperature_scale(original, temperature)
        rows.append((split, example_losses(original, targets[split]).mean(),
                     example_losses(scaled, targets[split]).mean(),
                     reliability(original, targets[split])[-1],
                     reliability(scaled, targets[split])[-1]))

    figure_dir = directory / 'figures'
    figure_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], color='0.55', linestyle='--', label='Perfect calibration')
    for label, probabilities in [('Original GRU', gru['val_all']),
                                 ('Temperature scaled', temperature_scale(gru['val_all'], temperature))]:
        confidence, accuracy, _, _ = reliability(probabilities, targets['val_all'])
        ax.plot(confidence, accuracy, 'o-', label=label)
    ax.set(xlabel='Mean top-class confidence', ylabel='Top-class accuracy',
           xlim=(0, 1), ylim=(0, 1), title='GRU reliability on VAL-ALL')
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(figure_dir / 'reliability_gru.png', dpi=150)
    plt.close(fig)

    (directory / 'calibration.md').write_text('\n\n'.join([
        '# GRU calibration',
        f'Temperature **{temperature:.6f}** was chosen by minimizing multiclass log loss on INNER-VAL. '
        'The reliability diagram uses ten equal-width top-confidence bins and shows occupied bins. '
        'ECE is the row-weighted mean absolute gap between bin accuracy and mean confidence.',
        markdown_table(['Split', 'Original loss', 'Scaled loss', 'Original ECE', 'Scaled ECE'], rows),
        '![Top-class reliability diagram](figures/reliability_gru.png)',
    ]) + '\n')
    return temperature, rows


def ensemble(gru, transformer, targets, split_summary, output):
    weight, grid = choose_gru_weight(gru['inner_val'], transformer['inner_val'], targets['inner_val'])
    variants = [('GRU', 1.0), ('Transformer', 0.0), ('Equal average', 0.5), ('Selected average', weight)]
    rows = []
    for label, w in variants:
        losses = [example_losses(w * gru[split] + (1 - w) * transformer[split],
                                 targets[split]).mean() for split in VALIDATION]
        rows.append((label, w, *losses))

    diversity = []
    for split in ('inner_val', *VALIDATION):
        a, b, truth = gru[split], transformer[split], targets[split]
        disagree = np.mean(a.argmax(axis=1) != b.argmax(axis=1))
        correlation = np.corrcoef(example_losses(a, truth), example_losses(b, truth))[0, 1]
        diversity.append((split, disagree, correlation))

    output.write_text('\n\n'.join([
        '# GRU and Transformer probability ensemble',
        'The GRU uses gap, sensors and categories. The Transformer uses gap and sensors. '
        'Weights were selected on the saved deep-model INNER-VAL machines by multiclass log loss. '
        'Tuned trees were refitted on their full training split and are excluded from this evaluation.',
        f'Inner split check. {split_summary}',
        '## Main validation results',
        markdown_table(['Model', 'GRU weight', 'VAL-ALL loss', 'VAL-TESTLIKE loss'], rows),
        '## Inner-validation weight grid',
        markdown_table(['GRU weight', 'INNER-VAL loss'],
                       zip(np.arange(11) / 10, grid)),
        '## Diversity',
        'Correlation is Pearson correlation of the paired per-row true-class log losses.',
        markdown_table(['Split', 'Top-prediction disagreement', 'Log-loss correlation'], diversity),
    ]) + '\n')
    return weight, rows, diversity


def read_ids(path):
    values = pd.read_csv(path).sequence_id
    if not values.is_unique:
        raise ValueError(f'Machine IDs must be unique in {path}')
    return values.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree-inner-ids', type=Path, required=True)
    parser.add_argument('--gru-checkpoint', type=Path, default=CHECKPOINTS['gru'])
    parser.add_argument('--transformer-checkpoint', type=Path, default=CHECKPOINTS['transformer'])
    args = parser.parse_args()
    torch.set_num_threads(4)
    splits_dir = ROOT / 'splits'
    inner_ids = read_ids(splits_dir / 'gru_inner_val_ids.csv')
    val_ids = read_ids(splits_dir / 'val_ids.csv')
    tree_inner_ids = read_ids(args.tree_inner_ids)
    deep, trees = set(inner_ids), set(tree_inner_ids)
    split_summary = (f'Deep INNER-VAL has {len(deep)} machines. Tree INNER-VAL has {len(trees)}. '
                     f'They share {len(deep & trees)} machine IDs and '
                     f'{"match exactly" if deep == trees else "differ"}.')
    print(split_summary, flush=True)
    events = load_events('train')
    selected = events[events.sequence_id.isin(deep | set(val_ids))]
    examples = next_event_examples(selected)
    cuts = pd.read_csv(splits_dir / 'testlike_cuts.csv')
    splits, cut_rows = comparison_splits(examples, inner_ids, val_ids, cuts)
    checkpoints = {'gru': args.gru_checkpoint, 'transformer': args.transformer_checkpoint}
    predictions, targets = write_predictions(ROOT / 'predictions', checkpoints, splits, cut_rows)
    gru, transformer = predictions['gru'], predictions['transformer']
    reports = ROOT / 'reports'
    error_analysis(gru['val_all'], targets['val_all'], splits['val_all'], reports / 'error_analysis.md')
    temperature, calibration_rows = calibration(gru, targets, reports)
    weight, ensemble_rows, _ = ensemble(gru, transformer, targets, split_summary, reports / 'ensemble.md')
    append_run('gru_temperature', 'events+gap+sensors+categories', f'temperature={temperature:.8f}',
               tuple(row[2] for row in calibration_rows),
               notes='B-014; scalar fitted on inner validation; no test evaluation')
    append_run('deep_probability_ensemble', 'GRU + Transformer', f'gru_weight={weight:.1f}',
               ensemble_rows[-1][2:],
               notes='B-014; probability weight chosen on inner validation; no test evaluation')
    print('B-014 error analysis, calibration and ensemble complete.', flush=True)


if __name__ == '__main__':
    main()
