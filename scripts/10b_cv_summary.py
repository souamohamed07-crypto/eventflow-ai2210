"""Summarize machine-grouped CV metrics and fixed-weight deep ensembles."""
import argparse
from importlib import import_module
import numpy as np
import pandas as pd

analysis_report = import_module("09_error_analysis_calibration")
markdown_table = analysis_report.markdown_table
baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run
from eventflow.cv import FOLD_COUNT, METRIC_FIELDS, metrics
from eventflow.data import CLASSES, ROOT
from eventflow.predict import validate_predictions

MODELS = ('gru', 'transformer', 'trees', 'ensemble')
SCORE_KEYS = METRIC_FIELDS[3:]
SCORE_LABELS = ('Val-all loss', 'Val-testlike loss', 'Val-all accuracy', 'Val-testlike accuracy')


def fold_ensemble(directory, fold):
    locations = [directory / f'{family}_fold{fold}.npz' for family in ('gru', 'transformer')]
    with np.load(locations[0], allow_pickle=False) as gru, np.load(locations[1], allow_pickle=False) as transformer:
        for field in ('sequence_id', 'event_index', 'targets', 'prefix_rows'):
            if not np.array_equal(gru[field], transformer[field]):
                raise ValueError(f'Fold {fold}: {field} does not match across models')
        probabilities = 0.6 * gru['probabilities'] + 0.4 * transformer['probabilities']
        targets = gru['targets']
        validate_predictions(probabilities, targets)
        return metrics(probabilities, targets, gru['prefix_rows'])


def score_summary(values, key):
    mean, spread = np.mean(values), np.std(values, ddof=1)
    if key.endswith('accuracy'):
        return f'{mean:.3%} ± {spread:.3%}'
    return f'{mean:.6f} ± {spread:.6f}'


def ranking_lines(rows):
    scores = rows.pivot(index='fold', columns='model', values='val_all_loss')
    standalone = ['gru', 'transformer', 'trees']
    rankings = [list(row.sort_values().index) for _, row in scores[standalone].iterrows()]
    exact = [fold for fold, order in zip(scores.index, rankings) if order == standalone]
    tree_last = sum(order[-1] == 'trees' for order in rankings)
    winners = scores[standalone].idxmin(axis=1).value_counts()
    ensemble_wins = int((scores.ensemble < scores[standalone].min(axis=1)).sum())
    if len(exact) == FOLD_COUNT:
        order_line = 'The GRU, Transformer and trees ranked in that order on VAL-ALL in all five folds.'
    else:
        listed = ', '.join(map(str, exact)) if exact else 'none'
        order_line = f'The GRU → Transformer → trees ranking held on VAL-ALL in {len(exact)} of 5 folds (folds {listed}).'
    return [
        order_line,
        'Best standalone counts by fold were ' + ', '.join(f'{model} {winners.get(model, 0)}' for model in standalone) + '.',
        f'The trees ranked third among standalone models in {tree_last} of 5 folds.',
        f'The fixed 60/40 ensemble beat the best standalone model in {ensemble_wins} of 5 folds.',
    ]


def fold_zero_context(rows, directory):
    folds = pd.read_csv(ROOT / 'splits' / 'cv5_folds.csv')
    exploratory = pd.read_csv(ROOT / 'splits' / 'val_ids.csv')
    reuse = set(folds.loc[folds.fold == 0, 'sequence_id']) == set(exploratory.sequence_id)
    context = ['Fold 0 uses the same held-out machines as exploratory validation.'] if reuse else []
    deltas = []
    for family in MODELS[:3]:
        scores = rows.loc[rows.model == family].set_index('fold').val_testlike_loss
        deltas.append(scores.drop(0).mean() - scores.loc[0])
    if min(deltas) > 0.03:
        context.append(f'Fold 0 test-like loss was {min(deltas):.3f}–{max(deltas):.3f} lower than the mean '
                       'of folds 1–4 for the three standalone models.')
        recovery = CLASSES.index('RECOVERY')
        shares = []
        for fold in range(FOLD_COUNT):
            with np.load(directory / f'gru_fold{fold}.npz', allow_pickle=False) as bundle:
                shares.append(float(np.mean(bundle['targets'][bundle['prefix_rows']] == recovery)))
        context.append(f'RECOVERY made up {shares[0]:.3%} of fold 0 test-like targets and '
                       f'{min(shares[1:]):.3%}–{max(shares[1:]):.3%} in folds 1–4.')
    return ' '.join(context)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    raw = pd.read_csv(ROOT / 'results' / 'cv5_folds.csv')
    expected = {(model, fold) for model in MODELS[:3] for fold in range(FOLD_COUNT)}
    if len(raw) != len(expected) or set(zip(raw.model, raw.fold)) != expected:
        raise ValueError('Expected one recorded result for each of the 15 model-fold runs')
    directory = ROOT / 'predictions' / 'cv'
    ensemble_rows = [dict(model='ensemble', fold=fold, best_epoch='',
                          **fold_ensemble(directory, fold)) for fold in range(FOLD_COUNT)]
    all_rows = pd.concat([raw, pd.DataFrame(ensemble_rows)], ignore_index=True)
    summary = []
    details = []
    for model in MODELS:
        rows = all_rows[all_rows.model == model].sort_values('fold')
        summary.append((model, *(score_summary(rows[key], key) for key in SCORE_KEYS)))
        for row in rows.itertuples(index=False):
            best = '—' if pd.isna(row.best_epoch) or row.best_epoch == '' else str(int(row.best_epoch))
            details.append((row.fold, model, best, f'{row.val_all_loss:.6f}',
                            f'{row.val_testlike_loss:.6f}', f'{row.val_all_accuracy:.3%}',
                            f'{row.val_testlike_accuracy:.3%}'))
    context = fold_zero_context(all_rows, directory)
    report = [
        '# Machine-grouped five-fold comparison', '',
        'All 6,500 training machines were assigned once to five shuffled folds (seed 2210). '
        'Deep model stopping used a separate 15% holdout from each training part. Settings were fixed for all folds. '
        'The ensemble applies 60% GRU and 40% time-since Transformer on matched held-out examples. '
        'Test-like cuts resample saved prefix lengths and have observed next events.', '',
        '## Mean ± sample standard deviation across folds', '',
        markdown_table(['Model', *SCORE_LABELS], summary), '',
        '## Per-fold results', '',
        markdown_table(['Fold', 'Model', 'Best epoch', *SCORE_LABELS], details), '',
        *([context, ''] if context else []),
        '## Conclusion', '',
        *[f'- {line}' for line in ranking_lines(all_rows)], '',
    ]
    (ROOT / 'reports' / 'cv5.md').write_text('\n'.join(report))
    # Log one aggregate per model; individual folds remain in their dedicated CSV.
    existing = pd.read_csv(ROOT / 'results' / 'experiments.csv')
    for model in MODELS:
        experiment = f'cv5_{model}'
        if experiment in existing.model.values:
            continue
        group = all_rows[all_rows.model == model]
        means = [group[key].mean() for key in SCORE_KEYS]
        append_run(experiment, 'B-019 fixed configurations, grouped by machine',
                   'seed=2210; folds=5; no per-fold setting selection',
                   tuple(means[:2]), accuracies=tuple(means[2:]),
                   notes='B-019; mean of five held-out folds; no test evaluation')
    print('Wrote reports/cv5.md', flush=True)


if __name__ == '__main__':
    main()
