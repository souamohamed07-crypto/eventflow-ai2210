"""Tune 30-event trees using training machines only, then validate once."""
import argparse
from importlib import import_module
from pathlib import Path
import csv
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit, ParameterSampler

baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run
logistic_probabilities = baseline_tools.logistic_probabilities
event_order = import_module("04d_event_order")
event_only_features = event_order.event_only_features
logged_results = event_order.logged_results
from eventflow.data import CLASSES, ROOT, accuracy, load_events, loss, next_event_examples
from eventflow.split import SEED, load_or_create_splits, testlike_examples

SPACE = dict(learning_rate=[0.03, 0.05, 0.1], max_leaf_nodes=[15, 31, 63, 127],
             min_samples_leaf=[20, 100, 400], l2_regularization=[0, 1, 10],
             max_features=[1.0, 0.5])
REFERENCE = dict(learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
                 l2_regularization=0, max_features=1.0)
FIXED = dict(max_iter=600, early_stopping=False, random_state=SEED,
             categorical_features='from_dtype')


def inner_split(train_ids, val_ids, directory):
    """Persist a deterministic 15% machine holdout, rejecting contaminated IDs."""
    if set(train_ids) & set(val_ids):
        raise ValueError('Training and outer validation machines overlap')
    ids = np.array(sorted(train_ids))
    a, b = next(GroupShuffleSplit(test_size=0.15, random_state=SEED)
                .split(ids, groups=ids))
    groups = (ids[a].tolist(), ids[b].tolist())
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in zip(('inner_train_ids.csv', 'inner_val_ids.csv'), groups):
        path = directory / name
        if path.exists():
            if pd.read_csv(path).sequence_id.tolist() != expected:
                raise ValueError(f'{name} differs from the deterministic training-only split')
        else:
            pd.DataFrame({'sequence_id': expected}).to_csv(path, index=False)
    return groups


def categorical_frames(train, *others):
    """Build the same causal features, learning vocabularies on fit rows only."""
    frames = [event_only_features(frame, 30) for frame in (train, *others)]
    for column in frames[0]:
        dtype = pd.CategoricalDtype(categories=frames[0][column].dropna().unique())
        for frame in frames:
            frame[column] = frame[column].astype(dtype)
    return frames


def configurations():
    # Sampling without replacement avoids spending the budget on duplicate fits.
    sampled = list(ParameterSampler(SPACE, n_iter=12, random_state=SEED))
    return ([REFERENCE] + [dict(settings) for settings in sampled
                           if settings != REFERENCE])[:12]


def best_stage(model, frame, target):
    """Choose iteration count solely by inner-validation loss, every 25 rounds."""
    order = [list(model.classes_).index(c) for c in CLASSES]
    best_loss, best_trees, reference_loss = float('inf'), None, None
    for trees, probabilities in enumerate(model.staged_predict_proba(frame), 1):
        if trees % 25:
            continue
        score = loss(target, probabilities[:, order])
        if trees == 200:
            reference_loss = score
        if score < best_loss:
            best_loss, best_trees = score, trees
    return best_trees, best_loss, reference_loss


def write_report(rows, best, settings, scores, accuracies, baseline, elapsed,
                 fit_time, sizes):
    report = ('# Tree tuning on 30 events\n\n'
              'Only event_type and event_lag_1 through event_lag_29 are used, '
              'categorically, with NONE at machine starts. All lags are causal. '
              'No test files are read. The saved outer validation machines are '
              'scored only after selecting the winning configuration.\n\n'
              f'Inner split: {sizes[0]} train machines and {sizes[1]} validation '
              'machines (15%, rounded up), seed 2210. To target the approximately '
              f'40-minute budget, all {len(rows)} configurations use the same random '
              f'50% sample of inner-train machines ({sizes[2]} machines, '
              f'{sizes[3]} examples); all {sizes[4]} inner-validation examples are scored. '
              'The sample IDs are saved alongside the inner split IDs. Category '
              'vocabularies use only the machines actually fitted.\n\n'
              'Random search samples without replacement, seed 2210, and always '
              'includes the untuned settings. Each fit runs 600 boosting iterations '
              'with early_stopping=False; staged probabilities select the best '
              'iteration among 25, 50, ..., 600. In multiclass boosting, each '
              'iteration contains one tree per class. All fits use '
              "categorical_features='from_dtype' and random_state=2210.\n\n"
              '## Top 10 configurations\n\n'
              '| Settings (remaining settings fixed above) | Iterations | Inner-val loss | Fit seconds |\n'
              '| --- | ---: | ---: | ---: |\n')
    for row in sorted(rows, key=lambda r: r['inner_val_logloss'])[:10]:
        report += (f"| `{row['settings']}` | {row['best_trees']} | "
                   f"{row['inner_val_logloss']:.6f} | {row['fit_seconds']:.2f} |\n")
    changes = [f'{key}: {REFERENCE[key]} → {value}'
               for key, value in json.loads(best['settings']).items()
               if REFERENCE[key] != value]
    changes.append(f"max_iter: 200 → {best['best_trees']}")
    report += ('\nWinner changes versus untuned: ' + '; '.join(changes) + '.\n\n'
               f'Final full-train settings: `{settings}`. Full-train fit time: '
               f'{fit_time:.2f}s. Total runtime including preparation, stage scoring, '
               f'and final evaluation: {elapsed:.2f}s ({elapsed / 60:.2f} minutes).\n\n'
               '## Final validation\n\n'
               '| Model | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy |\n'
               '| --- | ---: | ---: | ---: | ---: |\n'
               f"| Untuned (recorded B-006 reference) | {baseline['all']:.6f} | "
               f"{baseline['testlike']:.6f} | {baseline['acc_all']:.6f} | {baseline['acc_testlike']:.6f} |\n"
               f'| Tuned | {scores[0]:.6f} | {scores[1]:.6f} | '
               f'{accuracies[0]:.6f} | {accuracies[1]:.6f} |\n\n'
               '## Conclusion\n\n'
               f"Tuning changed VAL-ALL loss by {scores[0] - baseline['all']:+.6f} "
               f"and VAL-TESTLIKE loss by {scores[1] - baseline['testlike']:+.6f}; negative means improvement.<br>\n"
               'The winning settings changed ' + '; '.join(changes) + '.<br>\n'
               f"Its best inner-validation loss was {best['inner_val_logloss']:.6f} "
               f"at {best['best_trees']} iterations; " +
               ('the 600-iteration boundary suggests more iterations might help.'
                if best['best_trees'] == 600 else
                'later iterations did not improve the inner holdout, consistent with overfitting.') +
               '<br>\nRandom search changes several settings together, so it cannot '
               'isolate their individual effects; the half-machine tuning sample '
               'may also favor different regularization than full training.\n')
    (ROOT / 'reports' / 'tuning_trees.md').write_text(report)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    start = time.perf_counter()
    for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv'):
        if not (ROOT / 'splits' / name).exists():
            raise ValueError('Restore the saved outer split before tuning')
    # Read the fixed reference for reporting, never for selecting configurations.
    baseline = next(row for row in logged_results() if row['k'] == 30)
    events = load_events()
    train_ids, val_ids, cuts = load_or_create_splits(events, None)
    inner_train_ids, inner_val_ids = inner_split(train_ids, val_ids, ROOT / 'splits')
    rng = np.random.default_rng(SEED)
    sample_ids = sorted(rng.choice(inner_train_ids,
                                  size=int(np.ceil(len(inner_train_ids) * 0.5)),
                                  replace=False).tolist())
    pd.DataFrame({'sequence_id': sample_ids}).to_csv(
        ROOT / 'splits' / 'inner_fit_ids.csv', index=False)
    examples = next_event_examples(events)
    inner_train = examples[examples.sequence_id.isin(sample_ids)].copy()
    inner_val = examples[examples.sequence_id.isin(inner_val_ids)].copy()
    x_train, x_val = categorical_frames(inner_train, inner_val)
    print(f'Inner fit: {len(sample_ids)} machines / {len(inner_train)} rows; '
          f'inner validation: {len(inner_val_ids)} machines / {len(inner_val)} rows', flush=True)
    rows = []
    path = ROOT / 'results' / 'tuning_trees.csv'
    # Checkpoint every completed configuration so long runs remain reviewable.
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            'configuration', 'settings', 'max_iter', 'early_stopping', 'random_state',
            'categorical_features', 'best_trees', 'inner_val_logloss',
            'inner_val_logloss_200', 'fit_seconds', 'stage_seconds',
            'fit_machines', 'fit_rows', 'inner_val_machines', 'inner_val_rows'])
        writer.writeheader()
        for number, params in enumerate(configurations(), 1):
            model = HistGradientBoostingClassifier(**FIXED, **params)
            fit_start = time.perf_counter()
            model.fit(x_train, inner_train.target)
            fit_seconds = time.perf_counter() - fit_start
            stage_start = time.perf_counter()
            trees, score, score_200 = best_stage(model, x_val, inner_val.target)
            row = dict(configuration=number, settings=json.dumps(params, sort_keys=True),
                       **FIXED, best_trees=trees, inner_val_logloss=score,
                       inner_val_logloss_200=score_200, fit_seconds=fit_seconds,
                       stage_seconds=time.perf_counter() - stage_start,
                       fit_machines=len(sample_ids), fit_rows=len(inner_train),
                       inner_val_machines=len(inner_val_ids), inner_val_rows=len(inner_val))
            rows.append(row)
            writer.writerow(row)
            stream.flush()
            print(f'Config {number}/12: {params}; best={trees}, loss={score:.6f}, '
                  f'fit={fit_seconds:.2f}s, elapsed={time.perf_counter() - start:.2f}s', flush=True)
    best = min(rows, key=lambda row: row['inner_val_logloss'])
    settings = dict(FIXED, **json.loads(best['settings']))
    settings['max_iter'] = best['best_trees']
    # Selection is now frozen. Rebuild vocabularies on FULL TRAIN before scoring VAL.
    train = examples[examples.sequence_id.isin(train_ids)].copy()
    val = examples[examples.sequence_id.isin(val_ids)].copy()
    x_train, x_val = categorical_frames(train, val)
    testlike = testlike_examples(val[['sequence_id', 'event_index', 'target']].join(x_val), cuts)
    x_testlike = testlike[x_train.columns].copy()
    model = HistGradientBoostingClassifier(**settings)
    fit_start = time.perf_counter()
    model.fit(x_train, train.target)
    fit_time = time.perf_counter() - fit_start
    probabilities = [logistic_probabilities(model, frame) for frame in (x_val, x_testlike)]
    targets = (val.target, testlike.target)
    scores = tuple(loss(y, p) for y, p in zip(targets, probabilities))
    accuracies = tuple(accuracy(y, p) for y, p in zip(targets, probabilities))
    elapsed = time.perf_counter() - start
    append_run('hist_gradient_boosting', 'event types only; k=30; event lags=29',
               str(settings), scores, accuracies=accuracies,
               notes=f'B-008; inner-machine tuning; 12 configurations; '
               f'50% inner-train machines; final fit all train machines; '
               f'no test evaluation; training_time={fit_time:.2f}s; runtime={elapsed:.2f}s')
    write_report(rows, best, settings, scores, accuracies, baseline, elapsed, fit_time,
                 (len(inner_train_ids), len(inner_val_ids), len(sample_ids),
                  len(inner_train), len(inner_val)))
    print(f'Best: {settings}\nValidation losses: {scores}; accuracies: {accuracies}'
          f'\nRuntime: {elapsed:.2f}s', flush=True)


if __name__ == '__main__':
    main()
