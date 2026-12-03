"""Score the preselected EventFlow checkpoints once on the course holdout."""
import argparse
import csv
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

baseline = import_module('02_baselines')
trees = import_module('04f_trees_final')
ensemble = import_module('08b_ensemble3')

from eventflow.data import CLASSES, READINGS, ROOT, accuracy, evaluate_on_test, load_events, loss, next_event_examples
from eventflow.impute import SensorImputer
from eventflow.predict import load_checkpoint, predict_examples, validate_predictions
from eventflow.sequences import event_windows
from eventflow.split import load_or_create_splits, testlike_examples as select_testlike
from eventflow.step_features import CATEGORIES

CHECKPOINTS = {
    'gru': (
        'gru_k30_events+gap+sensors+categories.pt',
        'fb529b782ac43990e9729dedae57abfc256a29144fb8d5a9290ff115f537f124',
        ('events', 'gap', 'sensors', 'categories'),
        24_298,
    ),
    'transformer': (
        'transformer_k30_events+gap+sensors+categories+timesince_d128_ff256_ep50.pt',
        'e7ae43d6ada2ebc4592e140f19e8dd833d7a13fa8c063045224635dc9680b5f2',
        ('events', 'gap', 'sensors', 'categories', 'timesince'),
        281_466,
    ),
}
TREE_FILE = ROOT / 'models' / 'final_t2_reference.joblib'
TREE_VALIDATION = (1.5263868755342487, 1.448089, 0.5061721218563284, 0.533206)
PREDICTIONS = ROOT / 'results' / 'final_test_predictions.csv'
REPORT = ROOT / 'reports' / 'final_test.md'
AUDIT = ROOT / 'predictions' / 'final_test'
MODELS = {
    'ensemble': '60% GRU + 40% Transformer',
    'gru': 'GRU',
    'transformer': 'Transformer',
    'trees': 'Tuned trees',
}
BASELINES = {'uniform': 'Uniform', 'transition': 'Transition table',
             'logistic': 'Template logistic regression'}
LEDGER = ROOT / 'results' / 'experiments.csv'
WINDOW = 30


def load_fixed_models():
    fixed = {}
    for name, (filename, checksum, inputs, parameters) in CHECKPOINTS.items():
        model_path = ROOT / 'models' / filename
        with model_path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != checksum:
                raise ValueError(f'{name}: expected the approved checkpoint {filename}')
        model, features, k = load_checkpoint(model_path, name)
        if (k != WINDOW or features is None or features.inputs != inputs
                or sum(parameter.numel() for parameter in model.parameters()) != parameters):
            raise ValueError(f'{name}: checkpoint architecture does not match the approved configuration')
        fixed[name] = (model, features, k)
    return fixed
def prepare_reference_tree(destination=TREE_FILE):
    """Recreate the historical T2 reference using its original training machines."""
    for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv'):
        if not (ROOT / 'splits' / name).is_file():
            raise ValueError(f'Missing original split file: {name}')
    events = load_events('train')
    train_ids, val_ids, cuts = load_or_create_splits(events, None)
    if len(train_ids) != 5200 or len(val_ids) != 1300:
        raise ValueError('Expected the original B-015 machine split')
    examples = next_event_examples(events)
    train = examples[examples.sequence_id.isin(train_ids)]
    val = examples[examples.sequence_id.isin(val_ids)].reset_index(drop=True)
    imputer = SensorImputer(READINGS).fit(train)
    x_train, x_val = (ensemble.tree_features(frame, imputer) for frame in (train, val))
    categorical = x_train.columns[:30].tolist() + CATEGORIES
    trees.fit_categories(x_train, x_val, categorical)
    print('Fitting the fixed B-015 T2 reference on 5,200 training machines.', flush=True)
    model = HistGradientBoostingClassifier(**trees.SETTINGS).fit(x_train, train.target)
    probabilities = baseline.logistic_probabilities(model, x_val)
    indexed = val[['sequence_id', 'target']].assign(row=np.arange(len(val)))
    cut_rows = select_testlike(indexed, cuts).row.to_numpy(dtype=int)
    scores = (loss(val.target, probabilities), loss(val.target.iloc[cut_rows], probabilities[cut_rows]),
              accuracy(val.target, probabilities), accuracy(val.target.iloc[cut_rows], probabilities[cut_rows]))
    if not np.allclose(scores, TREE_VALIDATION, atol=1e-6, rtol=0):
        raise ValueError(f'T2 reference did not reproduce B-015 validation results: {scores}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=model, imputer=imputer, dtypes=x_train.dtypes.loc[categorical].to_dict(),
                     columns=list(x_train.columns), validation=scores), destination)
    print('Verified B-015 validation and saved the reference:', *(f'{score:.6f}' for score in scores),
          flush=True)


@torch.inference_mode()
def prefix_probabilities(model, features, k, observed):
    """Use complete observed histories to construct the final window per machine."""
    ids = observed.sequence_id.unique()
    matrices = []
    for start in range(0, len(ids), 64):
        rows = observed[observed.sequence_id.isin(ids[start:start + 64])]
        last = ~rows.sequence_id.duplicated(keep='last').to_numpy()
        events = event_windows(rows, k)[last]
        numeric, categorical = features.transform(rows, k)
        tensors = [torch.from_numpy(value) for value in (events, numeric[last], categorical[last])]
        matrices.append(model(*tensors).softmax(dim=1).numpy())
    probabilities = np.concatenate(matrices)
    validate_predictions(probabilities, ids)
    return pd.DataFrame(probabilities, index=ids, columns=CLASSES)


def verify_fixed_models(models):
    for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv', 'gru_train_ids.csv'):
        if not (ROOT / 'splits' / name).is_file():
            raise ValueError(f'Missing the original split file {name}')
    events = load_events('train')
    _, validation_ids, cuts = load_or_create_splits(events, None)
    inner_fit = pd.read_csv(ROOT / 'splits' / 'gru_train_ids.csv').sequence_id
    if len(inner_fit) != 4420 or not inner_fit.is_unique or set(inner_fit) & set(validation_ids):
        raise ValueError('Expected the recorded 4,420 inner-train machines')
    validation = next_event_examples(events[events.sequence_id.isin(validation_ids)])
    cut_rows = select_testlike(validation.assign(row=np.arange(len(validation))), cuts).row.to_numpy()
    expected = {'gru': (1.481304, 1.403923), 'transformer': (1.486090, 1.414212)}
    for family, (model, features, k) in models.items():
        probabilities, _ = predict_examples(model, features, k, validation)
        scores = (loss(validation.target, probabilities),
                  loss(validation.target.iloc[cut_rows], probabilities[cut_rows]))
        if not np.allclose(scores, expected[family], atol=1e-6, rtol=0):
            raise ValueError(f'{family}: the frozen pipeline did not reproduce its validation losses')
        # A real prefix ending at a saved cut should reproduce the full validation
        # pipeline at that row, including any history just before the final window.
        sample = cuts.drop_duplicates('sequence_id').head(6)
        prefixes = pd.concat([
            events[events.sequence_id == cut.sequence_id].head(cut.prefix_length)
            for cut in sample.itertuples(index=False)
        ]).sort_values(['sequence_id', 'event_index'])
        matched = select_testlike(validation.assign(row=np.arange(len(validation))), sample)
        endpoints = prefix_probabilities(model, features, k, prefixes)
        np.testing.assert_allclose(endpoints.loc[matched.sequence_id].to_numpy(),
                                   probabilities[matched.row], atol=2e-6, rtol=0)
        print(f'{family}: reproduced validation losses {scores[0]:.6f}, {scores[1]:.6f}; '
              'observed-prefix inference matches saved cuts.', flush=True)


def tree_reference_probabilities(tree, observed):
    full_features = ensemble.tree_features(observed, tree['imputer'])
    if list(full_features.columns) != tree['columns']:
        raise ValueError('T2 comparison feature columns changed')
    for column, dtype in tree['dtypes'].items():
        full_features[column] = full_features[column].astype(dtype)
    last = ~observed.sequence_id.duplicated(keep='last')
    matrix = baseline.logistic_probabilities(tree['model'], full_features.loc[last])
    validate_predictions(matrix, observed.loc[last, 'sequence_id'])
    return pd.DataFrame(matrix, index=observed.loc[last, 'sequence_id'], columns=CLASSES)


def existing_scores():
    with LEDGER.open(newline='') as stream:
        rows = list(csv.DictReader(stream, strict=True))
    cross_validation, references = {}, {}
    for family in MODELS:
        matches = [row for row in rows if row['model'] == f'cv5_{family}']
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one five-fold aggregate for {family}')
        row = matches[0]
        cross_validation[family] = tuple(float(row[key]) for key in (
            'val_logloss_all', 'val_logloss_testlike', 'val_acc_all', 'val_acc_testlike',
        ))
    for family in BASELINES:
        recorded = {float(row['test_logloss']) for row in rows
                    if row['model'] == family and row['test_logloss']}
        if len(recorded) != 1:
            raise ValueError(f'Missing or inconsistent B-001 baseline score for {family}')
        references[family] = recorded.pop()
    return cross_validation, references


def write_report(scores, cv, references):
    rows = [
        '# Final test evaluation', '',
        '| Model | Role | Five-fold VAL-ALL mean | Five-fold VAL-TESTLIKE mean | Test log loss | Test accuracy |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for family, label in MODELS.items():
        status = 'Final result' if family == 'ensemble' else 'Reported, not used for selection'
        test_loss, test_accuracy = scores[family]
        rows.append(f'| {label} | {status} | {cv[family][0]:.6f} | {cv[family][1]:.6f} | '
                    f'{test_loss:.6f} | {test_accuracy:.3%} |')
    for family, label in BASELINES.items():
        rows.append(f'| {label} | B-001 reference | — | — | {references[family]:.6f} | — |')
    rows.extend([
        '',
        'The final score uses a fixed 60/40 blend of the original GRU and time-since Transformer checkpoints.',
        'Each machine contributes one prediction from its observed prefix, using the neural preprocessing saved during training.',
        'The B-001 baseline losses are historical references without recorded test accuracy or five-fold means.',
        '',
    ])
    REPORT.write_text('\n'.join(rows))


def update_readme(scores):
    readme = ROOT / 'README.md'
    original = readme.read_text()
    old_heading = '## Final validation comparison\n'
    heading = '## Final validation and test comparison\n'
    head, table = original.split(old_heading if old_heading in original else heading, 1)
    table, tail = table.split('## AI use\n', 1)
    updated = []
    for line in table.splitlines():
        if line.startswith('| Model |'):
            line = '| Model | VAL-ALL loss | VAL-TESTLIKE loss | Test loss | Test accuracy |'
        elif line.startswith('| --- |'):
            line = '| --- | ---: | ---: | ---: | ---: |'
        for family, label in MODELS.items():
            if line.startswith(f'| {label} |'):
                test_loss, test_accuracy = scores[family]
                values = [f'{test_loss:.3f}', f'{test_accuracy:.3%}']
                if family == 'ensemble':
                    values = [f'**{value}**' for value in values]
                line = '|'.join(line.split('|')[:4]) + f'| {values[0]} | {values[1]} |'
                break
        if line == 'Final test results are pending model selection and approval.':
            line = 'The ensemble was selected before the holdout evaluation. See the [final test report](reports/final_test.md) for the comparison rows.'
        updated.append(line)
    readme.write_text(head + heading + '\n'.join(updated) + '\n## AI use\n' + tail)


def publish(scores, cv, references, matrices, file_order):
    prediction = matrices['ensemble'].loc[file_order].rename_axis('sequence_id')
    prediction.to_csv(PREDICTIONS, float_format='%.12g')
    write_report(scores, cv, references)
    update_readme(scores)
    configurations = {
        'ensemble': '0.6 × B-011 GRU + 0.4 × B-016 Transformer',
        'gru': 'B-011 frozen GRU; k=30; gap,sensors,categories',
        'transformer': 'B-016 frozen Transformer; k=30; d-model=128; ff=256; gap,sensors,categories,timesince',
        'trees': 'B-015 T2 frozen settings; fit on original 5,200 training machines',
    }
    for family in MODELS:
        test_loss, test_accuracy = scores[family]
        note = 'final result' if family == 'ensemble' else 'reported, not used for selection'
        baseline.append_run(f'final_test_{family}', 'One next-event prediction per test prefix',
                            configurations[family], cv[family][:2], test_score=test_loss,
                            test_accuracy=test_accuracy, accuracies=cv[family][2:],
                            notes=f'B-022; {note}; validation columns are five-fold means')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-tree', action='store_true', help='Rebuild and verify the B-015 reference on training data')
    modes.add_argument('--verify-checkpoints', action='store_true', help='Verify the frozen models on validation only')
    args = parser.parse_args()
    torch.set_num_threads(4)

    if args.prepare_tree:
        prepare_reference_tree()
        return
    fixed = load_fixed_models()
    if args.verify_checkpoints:
        verify_fixed_models(fixed)
        return
    marker = AUDIT / 'score-started'
    if any(path.exists() for path in (marker, PREDICTIONS, REPORT)):
        parser.error('This worktree has an existing final-test attempt or result')
    cv, references = existing_scores()
    if not TREE_FILE.is_file():
        prepare_reference_tree()
    tree = joblib.load(TREE_FILE)
    if not np.allclose(tree['validation'], TREE_VALIDATION, atol=1e-6, rtol=0):
        raise ValueError('The locally prepared T2 reference does not reproduce B-015')

    raw = load_events('test', sort=False)
    file_order = raw.sequence_id.drop_duplicates().to_list()
    if len(file_order) != 900 or raw[['sequence_id', 'event_index']].isna().any().any():
        raise ValueError('Expected 900 complete machine identifiers and event positions')
    if raw.duplicated(['sequence_id', 'event_index']).any():
        raise ValueError('Repeated test event position')
    observed = raw.sort_values(['sequence_id', 'event_index']).reset_index(drop=True)
    matrices = {family: prefix_probabilities(*snapshot, observed)
                for family, snapshot in fixed.items()}
    matrices['ensemble'] = 0.6 * matrices['gru'] + 0.4 * matrices['transformer']
    matrices['trees'] = tree_reference_probabilities(tree, observed)

    for frame in matrices.values():
        if not frame.index.is_unique or set(frame.index) != set(file_order):
            raise ValueError('Predictions do not match the observed test machines')
        validate_predictions(frame.to_numpy(), frame.index)
    predictors = {name: (lambda last, frame=frame: frame.loc[last.index].to_numpy())
                  for name, frame in matrices.items()}
    AUDIT.mkdir(parents=True, exist_ok=True)
    # The exclusive marker prevents a later invocation from scoring the test again,
    # even if report or CSV publication fails after labels are read.
    with marker.open('x') as stream:
        stream.write('Official B-022 evaluation started.\n')
    scores, _ = evaluate_on_test(predictors, test_events=observed, with_accuracy=True)
    (AUDIT / 'scores.json').write_text(json.dumps(scores, indent=2) + '\n')
    publish(scores, cv, references, matrices, file_order)
    print('Final test results recorded once in reports/final_test.md.', flush=True)


if __name__ == '__main__':
    main()
