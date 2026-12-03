"""Compare sensor filling with the unchanged B-001 current-row classifier."""
import argparse
from importlib import import_module
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run
logistic = baseline_tools.logistic
logistic_probabilities = baseline_tools.logistic_probabilities
from eventflow.data import READINGS, ROOT, load_events, loss, next_event_examples
from eventflow.impute import SensorImputer
from eventflow.split import SEED, load_or_create_splits, testlike_examples

METHODS = {'A': 'Global median', 'B': 'Event-type median',
           'C': 'Earlier reading + B fallback', 'D': 'C + missing indicators'}


def reconstruction(imputer, validation):
    rng = np.random.default_rng(SEED)
    hidden = pd.DataFrame(False, index=validation.index, columns=READINGS)
    for sensor in READINGS:
        known = validation.index[validation[sensor].notna()]
        chosen = rng.choice(known, size=round(.02 * len(known)), replace=False)
        hidden.loc[chosen, sensor] = True
    masked = validation.copy()
    masked[READINGS] = masked[READINGS].mask(hidden)
    rows = []
    for method in METHODS:
        filled, _ = imputer.transform(masked, method)
        errors = (filled[READINGS] - validation[READINGS]).abs().where(hidden)
        rows.append([method, errors.stack().mean(), *errors.mean().tolist()])
    return pd.DataFrame(rows, columns=['Method', 'Overall', *READINGS]), hidden


def markdown_table(frame):
    # Avoid an optional table-formatting dependency in the offline environment.
    def display(value):
        return f'{value:.6f}' if isinstance(value, (float, np.floating)) else str(value)
    return ('| ' + ' | '.join(frame.columns) + ' |\n' +
            '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |\n' +
            '\n'.join('| ' + ' | '.join(map(display, row)) + ' |'
                      for row in frame.itertuples(index=False, name=None)) + '\n')


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    start = time.perf_counter()
    events = load_events()
    # Require B-001's saved splits so even test event histories are never read.
    for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv'):
        if not (ROOT / 'splits' / name).exists():
            raise ValueError('Restore the B-001 saved splits before running')
    train_ids, val_ids, cuts = load_or_create_splits(events, None)
    examples = next_event_examples(events)
    train = examples[examples.sequence_id.isin(train_ids)].copy()
    val = examples[examples.sequence_id.isin(val_ids)].copy()
    validation_events = events[events.sequence_id.isin(val_ids)].copy()
    # Match the baseline fit population, including its omission of final rows.
    imputer = SensorImputer(READINGS).fit(train)
    mae, hidden = reconstruction(imputer, validation_events)
    scores = []
    fallback_rows = []
    for label, frame in [('TRAIN examples', train), ('VAL-ALL', val)]:
        _, fallback = imputer.transform(frame, 'C')
        needed = int(fallback.to_numpy().sum())
        missing = int(frame[READINGS].isna().to_numpy().sum())
        fallback_rows.append([label, needed, missing, needed / missing if missing else 0.])
    for method, description in METHODS.items():
        method_start = time.perf_counter()
        filled_train, _ = imputer.transform(train, method)
        # Fill the full history before selecting cut rows, preserving earlier readings.
        filled_val, _ = imputer.transform(val, method)
        testlike = testlike_examples(filled_val, cuts)
        model = logistic(filled_train).fit(filled_train, train.target)
        values = (loss(val.target, logistic_probabilities(model, filled_val)),
                  loss(testlike.target, logistic_probabilities(model, testlike)))
        duration = time.perf_counter() - method_start
        per_sensor = '; '.join(f'{s}={mae.loc[mae.Method == method, s].iloc[0]:.6f}'
                               for s in READINGS)
        append_run('logistic_imputation_' + method, 'template current row' +
                   (' + sensor missing indicators' if method == 'D' else ''),
                   f'template; max_iter=400; imputation={description}; seed={SEED}', values,
                   notes=f'Train-only medians; no test evaluation; runtime={duration:.2f}s; '
                   f'reconstruction overall={mae.loc[mae.Method == method, "Overall"].iloc[0]:.6f}; '
                   f'reconstruction MAE: {per_sensor}; C fallback={fallback_rows}')
        scores.append([method, *values])
        print(f'{method}: VAL-ALL={values[0]:.6f}, VAL-TESTLIKE={values[1]:.6f} '
              f'({duration:.2f}s)', flush=True)
    score_table = pd.DataFrame(scores, columns=['Method', 'VAL-ALL', 'VAL-TESTLIKE'])
    missing_table = pd.DataFrame({'Sensor': READINGS})
    for label, frame in [('TRAIN', events[events.sequence_id.isin(train_ids)]),
                         ('VAL', validation_events)]:
        missing_table[label + ' missing'] = frame[READINGS].isna().sum().to_numpy()
        missing_table[label + ' rate'] = frame[READINGS].isna().mean().to_numpy()
    fallback_table = pd.DataFrame(fallback_rows, columns=['View', 'Fallback cells',
                                                       'Missing cells', 'Fallback rate'])
    # Transpose per-sensor errors to keep the report narrow enough to read.
    reconstruction_table = mae.set_index('Method').T.rename_axis('Sensor').reset_index()
    elapsed = time.perf_counter() - start
    report = ('# Imputation experiment\n\n' +
              '\n'.join(f'{key}: {value}.' for key, value in METHODS.items()) + '\n\n' +
              'Fixed B-001 machine splits and logistic settings; medians and indicator selection '
              'fit on TRAIN examples only. No test data read or evaluated.\n\n' +
              'Missing rates below are fractions of all event rows in each split.\n\n' +
              markdown_table(missing_table) + '\nLog loss (lower is better):\n\n' +
              markdown_table(score_table) + '\nReconstruction MAE (lower is better):\n\n' +
              markdown_table(reconstruction_table) +
              f'\nSeed {SEED}; hid {hidden.to_numpy().sum()} known validation cells '
              '(2% per sensor, rounded), using the same mask for every method. '
              'Hidden values cannot supply history. Overall MAE pools cells across sensors '
              'in their original units; sensor scales differ. D fills identically to C.\n\n' +
              'C fallback among originally missing cells (D is identical):\n\n' +
              markdown_table(fallback_table) + f'\nRuntime: {elapsed:.2f} seconds.\n')
    best = score_table.loc[score_table['VAL-ALL'].idxmin(), 'Method']
    reconstruction_best = mae.loc[mae.Overall.idxmin(), 'Method']
    report += ('\nConclusion:\n\n' +
               f'Method {best} has the lowest validation log loss across all prediction rows.\n' +
               f'Method {reconstruction_best} has the lowest pooled reconstruction error; this does not guarantee the best predictions.\n' +
               'Use validation prediction loss to choose filling, and treat these small differences as evidence from one fixed split.\n')
    (ROOT / 'reports' / 'imputation.md').write_text(report)
    print(markdown_table(reconstruction_table), flush=True)
    print(markdown_table(fallback_table), flush=True)
    print(f'Runtime: {elapsed:.2f} seconds', flush=True)


if __name__ == '__main__':
    main()
