"""Add current-row feature groups cumulatively to the fixed 30-event model."""
import argparse
from importlib import import_module
import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

# This helper also makes src importable when this file is run as a script.
event_order = import_module("04d_event_order")
event_only_features = event_order.event_only_features
baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run
logistic_probabilities = baseline_tools.logistic_probabilities
last_events = import_module("04a_last_events")
SETTINGS = last_events.SETTINGS
from eventflow.data import ROOT, accuracy, load_events, loss, next_event_examples
from eventflow.impute import SensorImputer
from eventflow.split import load_or_create_splits, testlike_examples


GROUPS = [
    ('base', []),
    ('severity', ['severity']),
    ('primary sensors', ['temperature_reading', 'temp_probe_b', 'vibration_reading',
                         'vibration_probe_b', 'pressure_reading', 'coolant_flow',
                         'load_reading', 'power_draw']),
    ('other sensors', ['control_signal', 'ambient_index', 'efficiency_estimate',
                       'acoustic_level', 'telemetry_ch_1', 'telemetry_ch_2',
                       'telemetry_ch_3', 'telemetry_ch_4']),
    ('device metadata', ['device_family', 'firmware_channel']),
    ('shift and operator', ['shift_code', 'operator_group']),
    ('subsystem', ['subsystem']),
]
CATEGORICAL = ['device_family', 'firmware_channel', 'shift_code',
               'operator_group', 'subsystem']


def write_report(rows, elapsed):
    """Report both validation views; use VAL-ALL loss for the stopping point."""
    report = ('# Current-row columns experiment\n\n'
              'Groups accumulate in order. Lower log loss is better; accuracy is '
              'the top-1 share. Changes show loss deltas as ALL / TESTLIKE; '
              'negative values mean improvement.\n\n'
              '| Run | Group added | Number of features | VAL-ALL loss | '
              'VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy | '
              'Change vs previous run | Change vs base | Fit time (s) |\n'
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |\n')
    base = rows[0]
    for index, row in enumerate(rows):
        previous = rows[max(0, index - 1)]
        delta = '—' if index == 0 else (
            f"{row['all'] - previous['all']:+.6f} / "
            f"{row['testlike'] - previous['testlike']:+.6f}")
        report += (f"| S{index} | {row['group']} | {row['features']} | "
                   f"{row['all']:.6f} | {row['testlike']:.6f} | "
                   f"{row['acc_all']:.6f} | {row['acc_testlike']:.6f} | {delta} | "
                   f"{row['all'] - base['all']:+.6f} / "
                   f"{row['testlike'] - base['testlike']:+.6f} | {row['time']:.2f} |\n")
    report += (f'\nIdentical model settings for all seven runs: `{SETTINGS}`.\n\n'
               'Base inputs: event_type and event_lag_1 through event_lag_29, '
               'categorical, with NONE at machine starts. Added columns in order:\n\n')
    for index, (group, columns) in enumerate(GROUPS[1:], 1):
        report += f"- S{index} ({group}): {', '.join(columns)}.\n"
    report += ('\nAll requested names match the data; no mapping was needed. '
               'Severity is numeric; device, firmware, shift, operator and subsystem '
               'are categorical, including the integer-valued shift_code. '
               'SensorImputer C medians and category vocabularies are fitted only '
               'on TRAIN examples. Sensor filling uses earlier observed readings '
               'within the machine, then TRAIN event-type medians (global median '
               'fallback). No missingness indicators are added. Causal filling and '
               'event lags are computed before selecting prefix endpoints, so '
               'VAL-TESTLIKE inputs use only each observed prefix. '
               'No test data is read or evaluated.\n\n'
               f'S0 differs from the B-006 VAL-ALL reference 1.585986 by '
               f"{base['all'] - 1.585986:+.6f} (required tolerance 0.001). "
               f'Total runtime: {elapsed:.2f} seconds; fit times measure model.fit only.\n\n'
               'Conclusion:\n\n')
    helpful = [rows[i]['group'] for i in range(1, len(rows))
               if rows[i]['all'] < rows[i - 1]['all']]
    unhelpful = [rows[i]['group'] for i in range(1, len(rows))
                 if rows[i]['all'] >= rows[i - 1]['all']]
    best = min(range(len(rows)), key=lambda i: rows[i]['all'])
    best_testlike = min(range(len(rows)), key=lambda i: rows[i]['testlike'])
    report += (f"Groups that lower VAL-ALL loss when added: {', '.join(helpful) or 'none'}.  \n"
               f"Groups that do not lower VAL-ALL loss: {', '.join(unhelpful) or 'none'}.  \n"
               f"The best stopping point by VAL-ALL is S{best}, with loss {rows[best]['all']:.6f}; "
               f"VAL-TESTLIKE is lowest at S{best_testlike} ({rows[best_testlike]['testlike']:.6f}).  \n"
               'These are cumulative gains on one fixed split; each group is judged '
               'with all earlier groups already present.\n')
    (ROOT / 'reports' / 'row_columns.md').write_text(report)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    start = time.perf_counter()
    # Require saved splits so creating cuts never needs to read test data.
    for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv'):
        if not (ROOT / 'splits' / name).exists():
            raise ValueError('Restore the B-001 saved splits before running')
    events = load_events()
    required = [column for _, columns in GROUPS for column in columns]
    missing = set(required) - set(events.columns)
    if missing:
        raise ValueError(f'Requested columns missing from data: {sorted(missing)}')
    train_ids, val_ids, cuts = load_or_create_splits(events, None)
    examples = next_event_examples(events)
    train = examples[examples.sequence_id.isin(train_ids)].copy()
    val = examples[examples.sequence_id.isin(val_ids)].copy()
    sensors = GROUPS[2][1] + GROUPS[3][1]
    imputer = SensorImputer(sensors).fit(train)
    train, _ = imputer.transform(train, 'C')
    val, _ = imputer.transform(val, 'C')
    x_train = event_only_features(train, 30)
    x_val = event_only_features(val, 30)
    event_columns = list(x_train.columns)
    rows = []
    for index, (group, added) in enumerate(GROUPS):
        # Add only this group's current-row values; earlier groups stay in X.
        for column in added:
            x_train[column] = train[column]
            x_val[column] = val[column]
        for column in event_columns + [c for c in CATEGORICAL if c in x_train]:
            dtype = pd.CategoricalDtype(categories=x_train[column].dropna().unique())
            x_train[column] = x_train[column].astype(dtype)
            x_val[column] = x_val[column].astype(dtype)
        # Positive shifts and imputation read only earlier observations. Selecting
        # endpoints afterwards therefore gives the same inputs as separate prefixes.
        history = val[['sequence_id', 'event_index', 'target']].join(x_val)
        testlike = testlike_examples(history, cuts)
        x_testlike = testlike[x_train.columns].copy()
        model = HistGradientBoostingClassifier(**SETTINGS)
        fit_start = time.perf_counter()
        model.fit(x_train, train.target)
        fit_time = time.perf_counter() - fit_start
        probabilities = [logistic_probabilities(model, frame)
                         for frame in (x_val, x_testlike)]
        targets = (val.target, testlike.target)
        scores = tuple(loss(y, p) for y, p in zip(targets, probabilities))
        accuracies = tuple(accuracy(y, p) for y, p in zip(targets, probabilities))
        append_run('hist_gradient_boosting',
                   f'S{index}; columns=' + ', '.join(x_train.columns),
                   str(SETTINGS), scores, accuracies=accuracies,
                   notes=f'B-007; S{index}; added={group}; k=30; '
                   'imputation=C; train-only medians and categories; '
                   f'no test evaluation; training_time={fit_time:.2f}s')
        print(f'S{index}: losses={scores[0]:.6f} / {scores[1]:.6f}; '
              f'accuracies={accuracies[0]:.6f} / {accuracies[1]:.6f}; '
              f'features={len(x_train.columns)}; fit={fit_time:.2f}s', flush=True)
        if index == 0 and abs(scores[0] - 1.585986) > 0.001:
            raise ValueError('S0 does not reproduce B-006 within 0.001; stopping')
        rows.append(dict(group=group, features=len(x_train.columns),
                         all=scores[0], testlike=scores[1], acc_all=accuracies[0],
                         acc_testlike=accuracies[1], time=fit_time))
    elapsed = time.perf_counter() - start
    write_report(rows, elapsed)
    print(f'Runtime: {elapsed:.2f} seconds', flush=True)


if __name__ == '__main__':
    main()
