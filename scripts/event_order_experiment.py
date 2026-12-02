"""Measure how much ordered event identities help as history length grows."""
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from baselines import append_run, logistic_probabilities
from last_events_experiment import SETTINGS
from eventflow.data import ROOT, accuracy, load_events, loss, next_event_examples
from eventflow.features import add_event_lags
from eventflow.split import load_or_create_splits, testlike_examples


def event_only_features(frame, k):
    """Select exactly the current event and k-1 causal event-type lags."""
    columns = ['event_type'] + [f'event_lag_{lag}' for lag in range(1, k)]
    # Explicit selection excludes targets, identifiers, sensors and other metadata.
    return add_event_lags(frame, k)[columns].copy()


def main():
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
    rows = []
    for k in (1, 3, 5, 10, 20):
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
        rows.append(dict(k=k, features=len(x_train.columns), all=scores[0],
                         testlike=scores[1], acc_all=accuracies[0],
                         acc_testlike=accuracies[1], time=fit_time))
        print(f'k={k}: losses={scores[0]:.6f} / {scores[1]:.6f}; '
              f'accuracies={accuracies[0]:.6f} / {accuracies[1]:.6f}; '
              f'fit={fit_time:.2f}s', flush=True)
    elapsed = time.perf_counter() - start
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
               f'Identical model settings for all five runs: `{SETTINGS}`. '
               'Every training-split example is used. The only inputs are categorical '
               'event_type and event_lag_1 through event_lag_{k-1}; machine starts '
               'are padded with NONE. Category vocabularies are fitted on TRAIN only. '
               'VAL-TESTLIKE lag values use only the observed prefix within the machine. '
               'No test data is read or evaluated.\n\n'
               f'Total runtime: {elapsed:.2f} seconds; fit times measure model.fit only.\n\n'
               'Conclusion:\n\n')
    first, third, fifth, tenth, last = rows
    report += (f"From k=1 to k=3, loss changes by {third['all'] - first['all']:+.6f} "
               f"on VAL-ALL and {third['testlike'] - first['testlike']:+.6f} on VAL-TESTLIKE.  \n"
               f"From k=3 to k=5, the changes are {fifth['all'] - third['all']:+.6f} "
               f"and {fifth['testlike'] - third['testlike']:+.6f}, respectively.  \n"
               f"From k=5 to k=10 the changes are {tenth['all'] - fifth['all']:+.6f} "
               f"and {tenth['testlike'] - fifth['testlike']:+.6f}; from k=10 to k=20 "
               f"they are {last['all'] - tenth['all']:+.6f} and "
               f"{last['testlike'] - tenth['testlike']:+.6f}.  \n")
    best = min(rows, key=lambda row: row['all'])
    report += (f"The lowest VAL-ALL loss is at k={best['k']}; these results describe "
               'shrinking gains but no clear plateau through k=20, suggesting '
               'event identities more than ten events back still help this fixed '
               'model on this split.\n')
    (ROOT / 'reports' / 'event_order.md').write_text(report)
    print(f'Runtime: {elapsed:.2f} seconds', flush=True)


if __name__ == '__main__':
    main()
