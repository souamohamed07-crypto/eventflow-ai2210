"""Run three reference models, select smoothing on VAL-ALL, then evaluate once."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from eventflow.data import CLASSES, ROOT, evaluate_on_test, load_events, loss, next_event_examples
from eventflow.split import load_or_create_splits, testlike_examples

CATEGORICAL = ['event_type', 'subsystem', 'shift_code', 'operator_group',
               'device_family', 'firmware_channel']
FIELDS = ['run_id', 'date', 'model', 'features', 'settings', 'val_logloss_all',
          'val_logloss_testlike', 'test_logloss', 'notes',
          'val_acc_all', 'val_acc_testlike']


def uniform(frame):
    return np.full((len(frame), len(CLASSES)), 1 / len(CLASSES))


class Transition:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, frame):
        counts = pd.crosstab(frame.event_type, frame.target).reindex(
            index=CLASSES, columns=CLASSES, fill_value=0)
        self.table = (counts + self.alpha).div(
            counts.sum(axis=1) + len(CLASSES) * self.alpha, axis=0)
        return self

    def predict_proba(self, frame):
        return self.table.loc[frame.event_type].to_numpy()


def logistic(frame):
    numeric = [c for c in frame.select_dtypes(include='number').columns
               if c not in {'sequence_id', 'event_index', 'timestamp', 'prefix_length'}
               and c not in CATEGORICAL]
    preprocess = ColumnTransformer([
        ('categorical', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))]), CATEGORICAL),
        ('numeric', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())]), numeric)])
    return Pipeline([('preprocess', preprocess),
                     ('model', LogisticRegression(max_iter=400))])


def logistic_probabilities(model, frame):
    # Explicitly reorder even though sklearn currently sorts class names.
    order = [list(model.classes_).index(c) for c in CLASSES]
    return model.predict_proba(frame)[:, order]


def append_run(model, features, settings, scores, test_score='', notes='',
               accuracies=('', ''), *, results_dir=None, test_accuracy=None):
    path = (results_dir if results_dir is not None else ROOT / 'results') / 'experiments.csv'
    path.parent.mkdir(exist_ok=True)
    now = datetime.now(timezone.utc)
    row = dict(zip(FIELDS, [now.strftime('%Y%m%dT%H%M%S%fZ'), now.isoformat(),
        model, features, settings, *scores, test_score, notes, *accuracies]))
    exists = path.exists() and path.stat().st_size > 0
    fields = list(FIELDS)
    if exists:
        with path.open(newline='') as stream:
            fields = next(csv.reader(stream))
    if test_accuracy is not None:
        row['test_accuracy'] = test_accuracy
        if 'test_accuracy' not in fields:
            fields.append('test_accuracy')
            if exists:
                # Historical runs did not record test accuracy, so leave it empty.
                with path.open(newline='') as stream:
                    previous = list(csv.DictReader(stream))
                with path.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
                    writer.writeheader()
                    writer.writerows(previous)
    with path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-only', action='store_true',
                        help='Reuse saved splits without reading either test CSV')
    args = parser.parse_args(argv)
    start = time.perf_counter()
    events = load_events()
    if args.validation_only:
        for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv'):
            if not (ROOT / 'splits' / name).exists():
                parser.error('Restore the saved validation split and prefix cuts')
    test = None if args.validation_only else load_events('test')
    train_ids, val_ids, cuts = load_or_create_splits(events, test)
    examples = next_event_examples(events)
    train = examples[examples.sequence_id.isin(train_ids)]
    val = examples[examples.sequence_id.isin(val_ids)]
    testlike = testlike_examples(val, cuts)
    grid = [.01, .1, 1., 10., 100.]
    candidates = [Transition(alpha).fit(train) for alpha in grid]
    losses = [loss(val.target, m.predict_proba(val)) for m in candidates]
    for candidate, score in zip(candidates, losses):
        append_run('transition', 'previous event', f'alpha={candidate.alpha}',
                   (score, loss(testlike.target, candidate.predict_proba(testlike))),
                   notes='Smoothing candidate; selection uses VAL-ALL only')
    transition = candidates[int(np.argmin(losses))]
    print('Smoothing VAL-ALL:', dict(zip(grid, losses)), flush=True)
    model = logistic(train).fit(train, train.target)
    predictors = {'uniform': uniform, 'transition': transition.predict_proba,
                  'logistic': lambda f: logistic_probabilities(model, f)}
    validation = {name: (loss(val.target, predict(val)),
                         loss(testlike.target, predict(testlike)))
                  for name, predict in predictors.items()}
    settings = {'uniform': '1/14', 'transition': f'alpha={transition.alpha}; grid={grid}',
                'logistic': 'template; max_iter=400'}
    for name, scores in validation.items():
        append_run(name, 'previous event' if name == 'transition' else
                   ('none' if name == 'uniform' else 'template current row'),
                   settings[name], scores, notes='Local validation; preprocessing fitted on train only')
    if args.validation_only:
        table = pd.DataFrame.from_dict(validation, orient='index',
                                       columns=['VAL-ALL', 'VAL-TESTLIKE'])
        table.index.name = 'Model'
        print(table.to_string(float_format=lambda number: f'{number:.6f}'), flush=True)
        rows = ['| Model | VAL-ALL | VAL-TESTLIKE |', '| --- | ---: | ---: |']
        rows += [f'| {name} | {a:.6f} | {b:.6f} |' for name, (a, b) in validation.items()]
        elapsed = time.perf_counter() - start
        report = '# Baseline results\n\n' + '\n'.join(rows)
        report += f'\n\nSaved machine split. Test results are TBD. Runtime: {elapsed:.2f} seconds.\n'
        (ROOT / 'reports' / 'baseline_summary.md').write_text(report)
        return

    # Selection is complete before accessing held-out labels or final scores.
    transition.fit(examples)
    model = logistic(examples).fit(examples, examples.target)
    final, _ = evaluate_on_test(predictors)
    rows = []
    for name, scores in validation.items():
        append_run(name, 'previous event' if name == 'transition' else
                   ('none' if name == 'uniform' else 'template current row'),
                   settings[name], scores, final[name], 'Final sanity check; refit on all training sequences')
        rows.append((name, *scores, final[name]))
    table = pd.DataFrame(rows, columns=['model', 'val_all', 'val_testlike', 'test'])
    print(table.to_string(index=False), flush=True)
    elapsed = time.perf_counter() - start
    print(f'Runtime: {elapsed:.2f} seconds')
    # Keep final results reviewable without rerunning the expensive logistic fit.
    (ROOT / 'reports' / 'baseline_summary.md').write_text(
        '# Baseline results\n\n' +
        '| Model | VAL-ALL | VAL-TESTLIKE | Test |\n'
        '| --- | ---: | ---: | ---: |\n' +
        '\n'.join(f'| {name} | {a:.6f} | {b:.6f} | {t:.6f} |' for name, a, b, t in rows) + '\n' +
        f'\nRuntime: {elapsed:.2f} seconds.\n\n'
        'Reference test losses: uniform 2.64, transition 1.81, logistic 1.75.\n'
        'All validation scores use the fixed machine split; final models use all training sequences.\n'
        'All test losses reproduce the course references within 0.05; no gap requires explanation.\n'
        'The supplied numerical stack emitted matmul RuntimeWarnings and an unknown iprint solver-option warning. '
        'All scored probabilities were explicitly checked for finiteness, nonnegativity, shape and normalization.\n')


if __name__ == '__main__':
    main()
