"""Compare two causal time-feature groups against the fixed B-004 R6 base."""
import argparse
from importlib import import_module
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

baseline_tools = import_module("02_baselines")
CATEGORICAL = baseline_tools.CATEGORICAL
append_run = baseline_tools.append_run
logistic_probabilities = baseline_tools.logistic_probabilities
last_events = import_module("04a_last_events")
SETTINGS = last_events.SETTINGS
from eventflow.data import CLASSES, READINGS, ROOT, accuracy, load_events, loss, next_event_examples
from eventflow.features import add_event_lags, add_recent_counts, add_recent_gaps, add_time_since
from eventflow.impute import SensorImputer
from eventflow.split import load_or_create_splits, testlike_examples


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    start = time.perf_counter()
    for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv'):
        if not (ROOT / 'splits' / name).exists():
            raise ValueError('Restore the B-001 saved splits before running')
    events = load_events()
    train_ids, val_ids, cuts = load_or_create_splits(events, None)
    examples = next_event_examples(events)
    train = examples[examples.sequence_id.isin(train_ids)].copy()
    val = examples[examples.sequence_id.isin(val_ids)].copy()
    imputer = SensorImputer(READINGS).fit(train)
    train, _ = imputer.transform(train, 'C')
    val, _ = imputer.transform(val, 'C')
    # Freeze the B-004 numeric columns before constructing history features.
    numeric = [c for c in train.select_dtypes(include='number').columns
               if c not in {'sequence_id', 'event_index', 'timestamp', 'prefix_length'}
               and c not in CATEGORICAL]
    categorical = CATEGORICAL + ['event_lag_1', 'event_lag_2']
    train, val = add_event_lags(train, 3), add_event_lags(val, 3)
    for column in categorical:
        dtype = pd.CategoricalDtype(categories=train[column].dropna().unique())
        for frame in (train, val):
            frame[column] = frame[column].astype(dtype)
    train, val = add_recent_counts(train, 20), add_recent_counts(val, 20)
    base_columns = categorical + numeric + [f'count_20_{event}' for event in CLASSES]
    # Compute on complete observed histories, then select VAL-TESTLIKE cuts.
    train = add_time_since(add_recent_gaps(train))
    val = add_time_since(add_recent_gaps(val))
    testlike = testlike_examples(val, cuts)
    gaps = ['gap_1', 'gap_mean_20', 'gap_max_20']
    since = [f'time_since_{event}' for event in CLASSES]
    rows = []
    for run, group, extra in [('T0', 'base', []), ('T1', 'base + recent gaps', gaps),
                               ('T2', 'base + time-since', since),
                               ('T3', 'base + both', gaps + since)]:
        columns = base_columns + extra
        model = HistGradientBoostingClassifier(**SETTINGS)
        fit_start = time.perf_counter()
        model.fit(train[columns], train.target)
        fit_time = time.perf_counter() - fit_start
        probabilities = [logistic_probabilities(model, frame[columns])
                         for frame in (val, testlike)]
        scores = tuple(loss(frame.target, p)
                       for frame, p in zip((val, testlike), probabilities))
        accuracies = tuple(accuracy(frame.target, p)
                           for frame, p in zip((val, testlike), probabilities))
        append_run('hist_gradient_boosting', group + '; k=3; counts N=20',
                   str(SETTINGS) + '; imputation=C', scores, accuracies=accuracies,
                   notes=f'B-005 {run}; train-only medians and categories; '
                   f'no test evaluation; training_time={fit_time:.2f}s')
        rows.append(dict(run=run, features=group, all=scores[0], testlike=scores[1],
                         acc_all=accuracies[0], acc_testlike=accuracies[1], time=fit_time))
        print(f'{run}: {group}; losses={scores[0]:.6f} / {scores[1]:.6f}; '
              f'accuracies={accuracies[0]:.6f} / {accuracies[1]:.6f}; '
              f'fit={fit_time:.2f}s', flush=True)
        if run == 'T0' and (abs(scores[0] - 1.598118) > .001
                            or abs(scores[1] - 1.523103) > .001):
            raise ValueError('T0 does not reproduce B-004 R6 within 0.001; stopping')
    elapsed = time.perf_counter() - start
    base = rows[0]
    report = ('# Time features experiment\n\n'
              'Saved machine split; loss is lower-is-better, accuracy is the top-1 share. '
              'Change vs base is signed log loss (all / testlike).\n\n'
              '| Run | Features | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | '
              'VAL-TESTLIKE accuracy | Change vs base | Fit time (s) |\n'
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n')
    for row in rows:
        report += (f"| {row['run']} | {row['features']} | {row['all']:.6f} | "
                   f"{row['testlike']:.6f} | {row['acc_all']:.6f} | {row['acc_testlike']:.6f} | "
                   f"{row['all'] - base['all']:+.6f} / "
                   f"{row['testlike'] - base['testlike']:+.6f} | {row['time']:.2f} |\n")
    report += (f'\nFixed model settings: `{SETTINGS}`. '
               'Base = template current row with SensorImputer C, two event lags and '
               '14 count_20 columns; no run length. Medians and category vocabularies '
               'are fitted on TRAIN only. No test data is read.\n\n'
               'Gaps use the numeric timestamp unit. The rolling window contains the '
               'last 20 per-event incoming gaps, including the current gap; missing '
               'machine-start gaps are ignored. Time-since includes the current event '
               '(zero for its type) and leaves unobserved types as NaN. '
               'All histories reset at machine boundaries and use only observed rows.\n\n'
               f'Total runtime: {elapsed:.2f} seconds; fit time measures model.fit only.\n\n'
               'Conclusion:\n\n')
    for row in rows[1:]:
        report += (f"Adding {row['features'].replace('base + ', '')} "
                   f"{'improves' if row['all'] < base['all'] else 'does not improve'} "
                   f"VAL-ALL loss ({row['all'] - base['all']:+.6f}); "
                   f"VAL-TESTLIKE changes by {row['testlike'] - base['testlike']:+.6f}.  \n")
    best = min(rows, key=lambda row: row['all'])
    report += (f"The lowest VAL-ALL loss is {best['run']} ({best['features']}): "
               f"{best['all']:.6f}, a change of {best['all'] - base['all']:+.6f} from base.\n")
    (ROOT / 'reports' / 'time_features.md').write_text(report)
    print(f'Runtime: {elapsed:.2f} seconds', flush=True)


if __name__ == '__main__':
    main()
