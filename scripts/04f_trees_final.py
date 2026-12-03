"""Compare three feature sets at the frozen B-008 tuned tree settings."""
import argparse
from importlib import import_module
import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

# The B-006 feature helper also puts src on the import path.
event_order = import_module("04d_event_order")
event_only_features = event_order.event_only_features
baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run
logistic_probabilities = baseline_tools.logistic_probabilities
from eventflow.data import CLASSES, READINGS, ROOT, accuracy, load_events, loss, next_event_examples
from eventflow.features import add_recent_gaps, add_time_since
from eventflow.impute import SensorImputer
from eventflow.split import SEED, load_or_create_splits, testlike_examples
from eventflow.step_features import CATEGORIES


SETTINGS = dict(max_iter=600, early_stopping=False, random_state=SEED,
                categorical_features='from_dtype', l2_regularization=1,
                learning_rate=0.03, max_features=0.5, max_leaf_nodes=31,
                min_samples_leaf=100)
TIME_COLUMNS = ['gap_1', 'gap_mean_20', 'gap_max_20', *(f'time_since_{event}' for event in CLASSES)]
ROW_COLUMNS = ['severity', *READINGS, *CATEGORIES]
REFERENCE = 1.567182


def fit_categories(train, val, columns):
    for column in columns:
        dtype = pd.CategoricalDtype(categories=train[column].dropna().unique())
        train[column] = train[column].astype(dtype)
        val[column] = val[column].astype(dtype)


def run_variant(name, features, train, val, train_target, val_target, cut_rows):
    print(f'Start {name}: {features}; {train.shape[1]} columns', flush=True)
    start = time.perf_counter()
    model = HistGradientBoostingClassifier(**SETTINGS).fit(train, train_target)
    fit_time = time.perf_counter() - start
    probabilities = logistic_probabilities(model, val)
    targets = (val_target, val_target.iloc[cut_rows])
    predictions = (probabilities, probabilities[cut_rows])
    scores = tuple(loss(y, p) for y, p in zip(targets, predictions))
    accuracies = tuple(accuracy(y, p) for y, p in zip(targets, predictions))
    append_run('hist_gradient_boosting', f'{name}; {features}', str(SETTINGS),
               scores, accuracies=accuracies,
               notes=f'B-015; {name}; no test evaluation; training_time={fit_time:.2f}s')
    print(f'Finished {name}: val-all={scores[0]:.6f}, val-testlike={scores[1]:.6f}, '
          f'acc-all={accuracies[0]:.6f}, acc-testlike={accuracies[1]:.6f}; fit={fit_time:.2f}s',
          flush=True)
    if name == 'T0':
        print(f'T0 loss difference from B-008: {scores[0] - REFERENCE:+.6f}', flush=True)
    return (name, features, train.shape[1], *scores, *accuracies, fit_time)


def write_report(rows):
    lines = [
        '# Tuned trees with causal time and current-row features', '',
        'We froze the B-008 tuned settings and fit each feature set on all TRAIN machines. '
        'VAL-TESTLIKE selects stored prefix endpoints after causal feature construction. '
        'Method C fills the 16 sensors from prior observed readings, with train-fitted event and global median fallbacks. '
        'The five current-row categories use vocabularies from TRAIN. No test data was read.', '',
        f'Settings: `{SETTINGS}`.', '',
        '| Run | Inputs | Features | Val-all loss | Val-testlike loss | Val-all accuracy | Val-testlike accuracy | Fit seconds |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    lines += [f'| {run} | {features} | {count} | {val:.6f} | {cut:.6f} | '
              f'{acc:.6f} | {cut_acc:.6f} | {seconds:.2f} |'
              for run, features, count, val, cut, acc, cut_acc, seconds in rows]
    t0, t1, t2 = rows
    best = min(rows, key=lambda row: row[3])
    lines += ['', '## Conclusion', '',
              f'- T0 scored {t0[3]:.6f} on VAL-ALL, a difference of {t0[3] - REFERENCE:+.6f} from B-008.',
              f'- Time features changed VAL-ALL loss by {t1[3] - t0[3]:+.6f}.',
              f'- Current-row columns changed it by {t2[3] - t1[3]:+.6f}. '
              f'{best[0]} had the lowest VAL-ALL loss at {best[3]:.6f}.', '']
    (ROOT / 'reports' / 'trees_final.md').write_text('\n'.join(lines))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    start = time.perf_counter()
    for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv'):
        if not (ROOT / 'splits' / name).exists():
            raise ValueError('Restore the saved validation split and prefix cuts')
    events = load_events('train')
    train_ids, val_ids, cuts = load_or_create_splits(events, None)
    examples = next_event_examples(events)
    train = examples[examples.sequence_id.isin(train_ids)]
    val = examples[examples.sequence_id.isin(val_ids)]
    indexed = val[['sequence_id', 'event_index', 'target']].assign(row=range(len(val)))
    cut_rows = testlike_examples(indexed, cuts).row.to_numpy(dtype=int)

    x_train, x_val = (event_only_features(frame, 30) for frame in (train, val))
    fit_categories(x_train, x_val, x_train.columns)
    rows = [run_variant('T0', 'Last 30 events', x_train, x_val, train.target, val.target, cut_rows)]

    x_train, x_val = (frame.join(add_time_since(add_recent_gaps(raw))[TIME_COLUMNS])
                      for frame, raw in ((x_train, train), (x_val, val)))
    rows.append(run_variant('T1', 'T0 plus causal time features',
                            x_train, x_val, train.target, val.target, cut_rows))

    imputer = SensorImputer(READINGS).fit(train)
    train_rows, val_rows = (imputer.transform(frame, 'C')[0][ROW_COLUMNS] for frame in (train, val))
    fit_categories(train_rows, val_rows, CATEGORIES)
    rows.append(run_variant('T2', 'T1 plus 22 current-row features',
                            x_train.join(train_rows), x_val.join(val_rows),
                            train.target, val.target, cut_rows))
    write_report(rows)
    print(f'Runtime: {time.perf_counter() - start:.2f}s', flush=True)


if __name__ == '__main__':
    main()
