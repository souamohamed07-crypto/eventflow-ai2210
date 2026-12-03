"""Change only the number of observed event types in a fixed classic model."""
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
from eventflow.data import READINGS, ROOT, load_events, loss, next_event_examples
from eventflow.features import add_event_lags
from eventflow.impute import SensorImputer
from eventflow.split import SEED, load_or_create_splits, testlike_examples

SETTINGS = dict(learning_rate=0.1, max_iter=200, max_leaf_nodes=31,
                early_stopping=False, random_state=SEED,
                categorical_features='from_dtype')


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    start = time.perf_counter()
    # Require saved splits, so this experiment never needs to read test data.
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
    # Use the template's numeric selection, including severity, without row IDs.
    numeric = [c for c in train.select_dtypes(include='number').columns
               if c not in {'sequence_id', 'event_index', 'timestamp', 'prefix_length'}
               and c not in CATEGORICAL]
    rows = []
    for k in (1, 2, 3):
        categorical = CATEGORICAL + [f'event_lag_{lag}' for lag in range(1, k)]
        columns = categorical + numeric
        x_train = add_event_lags(train, k)[columns].copy()
        x_val = add_event_lags(val, k)
        # Causal shifts and filling give exactly the same values as each prefix.
        # Select cuts after these operations so earlier observations are retained.
        testlike = testlike_examples(x_val, cuts)
        x_val = x_val[columns].copy()
        x_testlike = testlike[columns].copy()
        for column in categorical:
            # Learn category vocabularies on TRAIN only; unseen values become NaN.
            dtype = pd.CategoricalDtype(categories=x_train[column].dropna().unique())
            for frame in (x_train, x_val, x_testlike):
                frame[column] = frame[column].astype(dtype)
        model = HistGradientBoostingClassifier(**SETTINGS)
        fit_start = time.perf_counter()
        model.fit(x_train, train.target)
        training_time = time.perf_counter() - fit_start
        # The shared helper explicitly reorders sklearn probabilities to CLASSES.
        scores = (loss(val.target, logistic_probabilities(model, x_val)),
                  loss(testlike.target, logistic_probabilities(model, x_testlike)))
        append_run('hist_gradient_boosting', f'template current row; k={k}; '
                   f'event lags={k - 1}', str(SETTINGS) + '; imputation=C', scores,
                   notes=f'Train-only medians and categories; no test evaluation; '
                   f'training_time={training_time:.2f}s')
        rows.append((k, *scores, training_time))
        print(f'k={k}: VAL-ALL={scores[0]:.6f}, VAL-TESTLIKE={scores[1]:.6f}, '
              f'training={training_time:.2f}s', flush=True)
    elapsed = time.perf_counter() - start
    report = ('# Last-events experiment\n\n'
              'Log loss (lower is better), fixed saved machine split. '
              'Only k changes; k includes the current event.\n\n'
              '| k | VAL-ALL | VAL-TESTLIKE | Training time (s) |\n'
              '| --- | ---: | ---: | ---: |\n' +
              '\n'.join(f'| {k} | {a:.6f} | {b:.6f} | {t:.2f} |'
                        for k, a, b, t in rows) + '\n\n'
              'Logistic-regression baseline (B-001/B-002 reference): '
              'VAL-ALL **1.7907**, VAL-TESTLIKE **1.6960**.\n\n'
              f'Fixed settings for every k: `{SETTINGS}`. '
              'SensorImputer C and category vocabularies are fitted on TRAIN examples only. '
              'Features are the template current row (including severity) and k-1 event-type lags. '
              'VAL-TESTLIKE uses only observations within each prefix; '
              'no test data is read or evaluated.\n\n'
              f'Total runtime: {elapsed:.2f} seconds; training times measure model.fit only.\n\n'
              'Conclusion:\n\n' +
              f'Adding one earlier event changes VAL-ALL loss by {rows[1][1] - rows[0][1]:+.6f} '
              f'and VAL-TESTLIKE by {rows[1][2] - rows[0][2]:+.6f} versus k=1.  \n' +
              f'Adding two earlier events changes VAL-ALL loss by {rows[2][1] - rows[0][1]:+.6f} '
              f'and VAL-TESTLIKE by {rows[2][2] - rows[0][2]:+.6f} versus k=1.  \n' +
              'These results measure history gains for one fixed model and split; '
              'negative changes mean better predictions.\n')
    (ROOT / 'reports' / 'last_events.md').write_text(report)
    print(f'Runtime: {elapsed:.2f} seconds', flush=True)


if __name__ == '__main__':
    main()
