"""Measure how much ordered event identities help as history length grows."""
from importlib import import_module
from pathlib import Path
import argparse
import csv
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run
logistic_probabilities = baseline_tools.logistic_probabilities
last_events = import_module("04a_last_events")
SETTINGS = last_events.SETTINGS
from eventflow.data import ROOT, accuracy, load_events, loss, next_event_examples
from eventflow.features import add_event_lags
from eventflow.split import load_or_create_splits, testlike_examples

K_VALUES = (1, 3, 5, 10, 20, 30, 50, 100)


def logged_results():
    """Reuse completed B-006 runs so a partial run preserves the full report."""
    rows = {}
    with (ROOT / 'results' / 'experiments.csv').open(newline='') as stream:
        for run in csv.DictReader(stream):
            if (not run['notes'].startswith('B-006;') or
                    run['model'] != 'hist_gradient_boosting' or
                    run['settings'] != str(SETTINGS)):
                continue
            k = int(run['features'].split('; k=')[1].split(';')[0])
            if k not in K_VALUES:
                continue
            rows[k] = dict(k=k, features=k,
                           all=float(run['val_logloss_all']),
                           testlike=float(run['val_logloss_testlike']),
                           acc_all=float(run['val_acc_all']),
                           acc_testlike=float(run['val_acc_testlike']),
                           time=float(run['notes'].split('training_time=')[1][:-1]))
    return [rows[k] for k in K_VALUES if k in rows]


def save_figure(rows):
    """Plot validation loss only; the baseline is a fixed reference."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([row['k'] for row in rows], [row['all'] for row in rows],
            marker='o', label='Event types only')
    ax.axhline(1.838629, color='gray', linestyle='--', label='Transition table')
    ax.set_xscale('log')
    ax.set_xticks(K_VALUES, labels=[str(k) for k in K_VALUES])
    ax.set(xlabel='History length k (including current event)',
           ylabel='VAL-ALL log loss', title='Event-order history length')
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    directory = ROOT / 'reports' / 'figures'
    directory.mkdir(exist_ok=True)
    fig.savefig(directory / 'event_order.png', dpi=150)
    plt.close(fig)


def event_only_features(frame, k):
    """Select exactly the current event and k-1 causal event-type lags."""
    columns = ['event_type'] + [f'event_lag_{lag}' for lag in range(1, k)]
    # Explicit selection excludes targets, identifiers, sensors and other metadata.
    return add_event_lags(frame, k)[columns].copy()


def write_report(k_values, elapsed):
    """Summarize all logged lengths without rerunning earlier models."""
    rows = logged_results()
    save_figure(rows)
    report = ('# Event order experiment\n\n'
              'Fixed saved machine split; log loss is lower-is-better and accuracy '
              'is the top-1 share. k includes the current event.\n\n'
              '| k | Number of features | VAL-ALL loss | VAL-TESTLIKE loss | '
              'VAL-ALL accuracy | VAL-TESTLIKE accuracy | Fit time (s) |\n'
              '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n')
    for row in rows:
        report += (f"| {row['k']} | {row['features']} | {row['all']:.6f} | "
                   f"{row['testlike']:.6f} | {row['acc_all']:.6f} | "
                   f"{row['acc_testlike']:.6f} | {row['time']:.2f} |\n")
    report += ('\nTransition-table baseline (reference only): VAL-ALL loss '
               '**1.838629**, VAL-TESTLIKE loss **1.738609**. '
               'k=1 uses the same input identity with a different estimator.\n\n'
               f'Identical model settings for all {len(rows)} runs: `{SETTINGS}`. '
               'Every training-split example is used. The only inputs are categorical '
               'event_type and event_lag_1 through event_lag_{k-1}; machine starts '
               'are padded with NONE. Category vocabularies are fitted on TRAIN only. '
               'VAL-TESTLIKE lag values use only the observed prefix within the machine. '
               'No test data is read or evaluated.\n\n'
               f'Latest run (k={", ".join(map(str, k_values))}): '
               f'{elapsed:.2f} seconds for data preparation, fitting and scoring; '
               'fit times measure model.fit only. Earlier results are reused from '
               'results/experiments.csv.\n\n'
               '![VAL-ALL log loss against history length](figures/event_order.png)\n\n'
               'Conclusion:\n\n')
    best = min(rows, key=lambda row: row['all'])
    last = rows[-1]
    if best['k'] < last['k']:
        trend = (f"Gains level off around k={best['k']}; the longer histories tested "
                 'do not improve VAL-ALL loss further.')
    else:
        trend = f"There is no clear plateau through k={last['k']}."
    report += ('Loss falls sharply with a few earlier events and then improves more slowly.<br>\n'
               f"The lowest VAL-ALL loss is {best['all']:.6f} at k={best['k']}; "
               f"k={last['k']} gives {last['all']:.6f}.<br>\n"
               f'{trend}<br>\n'
               f"Start deep sequence models with about {best['k']} events and validate "
               'longer windows separately, since their useful history may differ.\n')
    (ROOT / 'reports' / 'event_order.md').write_text(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k', type=int, nargs='+', choices=K_VALUES,
                        default=list(K_VALUES), help='History lengths to run')
    args = parser.parse_args()
    start = time.perf_counter()
    # Require the saved split so this run never needs to load test data.
    for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv'):
        if not (ROOT / 'splits' / name).exists():
            raise ValueError('Restore the B-001 saved splits before running')
    events = load_events()
    train_ids, val_ids, cuts = load_or_create_splits(events, None)
    examples = next_event_examples(events)
    train = examples[examples.sequence_id.isin(train_ids)].copy()
    val = examples[examples.sequence_id.isin(val_ids)].copy()
    # Deduplicate arguments so each requested history is logged just once.
    for k in dict.fromkeys(args.k):
        x_train = event_only_features(train, k)
        x_val = event_only_features(val, k)
        # Positive shifts use only each row's prefix. Select cuts afterwards to
        # retain earlier observations; identifiers and targets never enter X.
        val_history = val[['sequence_id', 'event_index', 'target']].join(x_val)
        testlike = testlike_examples(val_history, cuts)
        x_testlike = testlike[x_train.columns].copy()
        for column in x_train.columns:
            dtype = pd.CategoricalDtype(categories=x_train[column].dropna().unique())
            for frame in (x_train, x_val, x_testlike):
                # TRAIN alone supplies vocabularies; unseen categories become NaN.
                frame[column] = frame[column].astype(dtype)
        model = HistGradientBoostingClassifier(**SETTINGS)
        fit_start = time.perf_counter()
        model.fit(x_train, train.target)
        fit_time = time.perf_counter() - fit_start
        probabilities = [logistic_probabilities(model, frame)
                         for frame in (x_val, x_testlike)]
        targets = (val.target, testlike.target)
        scores = tuple(loss(y, p) for y, p in zip(targets, probabilities))
        accuracies = tuple(accuracy(y, p) for y, p in zip(targets, probabilities))
        append_run('hist_gradient_boosting', f'event types only; k={k}; event lags={k - 1}',
                   str(SETTINGS), scores, accuracies=accuracies,
                   notes=f'B-006; train-only categories; no test evaluation; '
                   f'training_time={fit_time:.2f}s')
        print(f'k={k}: losses={scores[0]:.6f} / {scores[1]:.6f}; '
              f'accuracies={accuracies[0]:.6f} / {accuracies[1]:.6f}; '
              f'fit={fit_time:.2f}s', flush=True)
    elapsed = time.perf_counter() - start
    write_report(tuple(dict.fromkeys(args.k)), elapsed)
    print(f'Runtime: {elapsed:.2f} seconds', flush=True)


if __name__ == '__main__':
    main()
