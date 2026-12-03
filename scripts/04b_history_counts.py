"""Add run length and one recent-count window to the fixed B-003 model."""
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
from eventflow.data import CLASSES, READINGS, ROOT, load_events, loss, next_event_examples
from eventflow.features import add_event_lags, add_recent_counts, add_run_length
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
    # Freeze the exact B-003 column selection before adding any new features.
    numeric = [c for c in train.select_dtypes(include='number').columns
               if c not in {'sequence_id', 'event_index', 'timestamp', 'prefix_length'}
               and c not in CATEGORICAL]
    categorical = CATEGORICAL + ['event_lag_1', 'event_lag_2']
    base_columns = categorical + numeric
    train = add_event_lags(train, 3)
    val = add_event_lags(val, 3)
    for column in categorical:
        dtype = pd.CategoricalDtype(categories=train[column].dropna().unique())
        for frame in (train, val):
            frame[column] = frame[column].astype(dtype)
    rows = []
    for run in range(7):
        # R6 uses only the four count candidates' VAL-ALL scores to choose N.
        n = None if run < 2 else ((5, 10, 20, 50)[run - 2] if run < 6
                                  else min(rows[2:6], key=lambda row: row['all'])['n'])
        use_run_length = run in range(1, 6)
        columns = base_columns.copy()
        x_train, x_val = train, val
        features = 'base k=3'
        if use_run_length:
            x_train, x_val = add_run_length(x_train), add_run_length(x_val)
            columns += ['run_length']
            features += ' + run_length'
        if n is not None:
            x_train, x_val = add_recent_counts(x_train, n), add_recent_counts(x_val, n)
            columns += [f'count_{n}_{event}' for event in CLASSES]
            features += f' + counts N={n}'
        # Build causal history before selecting cuts, so all earlier rows remain available.
        testlike = testlike_examples(x_val, cuts)
        model = HistGradientBoostingClassifier(**SETTINGS)
        fit_start = time.perf_counter()
        model.fit(x_train[columns], train.target)
        training_time = time.perf_counter() - fit_start
        scores = (loss(val.target, logistic_probabilities(model, x_val[columns])),
                  loss(testlike.target, logistic_probabilities(model, testlike[columns])))
        append_run('hist_gradient_boosting', features, str(SETTINGS) + '; imputation=C',
                   scores, notes=f'B-004 R{run}; train-only medians and categories; '
                   f'no test evaluation; training_time={training_time:.2f}s')
        rows.append(dict(run=f'R{run}', features=features, all=scores[0],
                         testlike=scores[1], time=training_time, n=n))
        print(f'R{run}: {features}; VAL-ALL={scores[0]:.6f}, '
              f'VAL-TESTLIKE={scores[1]:.6f}, training={training_time:.2f}s', flush=True)
        if run == 0 and (abs(scores[0] - 1.688441) > .001
                         or abs(scores[1] - 1.606823) > .001):
            raise ValueError('R0 does not reproduce B-003 within 0.001; stopping')
    elapsed = time.perf_counter() - start
    base, run_only = rows[:2]
    best = min(rows[2:6], key=lambda row: row['all'])
    growing = all(b['all'] < a['all'] for a, b in zip(rows[2:5], rows[3:6]))
    report = ('# History counts experiment\n\n'
              'Log loss (lower is better), using the saved machine split. '
              'Changes are signed loss differences from R0; negative is better.\n\n'
              '| Run | Features | VAL-ALL | VAL-TESTLIKE | Change vs base (all / testlike) | Training time (s) |\n'
              '| --- | --- | ---: | ---: | ---: | ---: |\n')
    for row in rows:
        report += (f"| {row['run']} | {row['features']} | {row['all']:.6f} | "
                   f"{row['testlike']:.6f} | {row['all'] - base['all']:+.6f} / "
                   f"{row['testlike'] - base['testlike']:+.6f} | {row['time']:.2f} |\n")
    report += (f'\nFixed settings in all seven runs: `{SETTINGS}`. '
               'The base is the B-003 template current row plus event_lag_1 and event_lag_2. '
               'SensorImputer C and category vocabularies are fitted on TRAIN only. '
               'Counts include the current row and reset at sequence boundaries. '
               'N is chosen on VAL-ALL among R2–R5 only; no test data is read.\n\n'
               f'Total runtime: {elapsed:.2f} seconds; training times measure model.fit only.\n\n'
               'Conclusion:\n\n'
               f"Run length {'helps' if run_only['all'] < base['all'] else 'does not help'} "
               f"on VAL-ALL ({run_only['all'] - base['all']:+.6f}); its VAL-TESTLIKE change is "
               f"{run_only['testlike'] - base['testlike']:+.6f}.  \n"
               f"The best count window with run length is N={best['n']} by VAL-ALL "
               f"({best['all']:.6f}; VAL-TESTLIKE {best['testlike']:.6f}).  \n"
               f"The gain {'keeps growing' if growing else 'does not keep growing'} "
               'as N increases from 5 to 50 on VAL-ALL.  \n'
               f"Removing run length at N={best['n']} changes loss by "
               f"{rows[6]['all'] - best['all']:+.6f} on VAL-ALL and "
               f"{rows[6]['testlike'] - best['testlike']:+.6f} on VAL-TESTLIKE.\n")
    (ROOT / 'reports' / 'history_counts.md').write_text(report)
    print(f'Runtime: {elapsed:.2f} seconds', flush=True)


if __name__ == '__main__':
    main()
