"""Train one machine-grouped EventFlow CV fold and save held-out probabilities."""
from importlib import import_module
import argparse
import csv
import time

import numpy as np
import pandas as pd
import torch

ensemble_tools = import_module("08b_ensemble3")
tree_predictions = ensemble_tools.tree_predictions
from eventflow.cv import FOLD_COUNT, METRIC_FIELDS, fold_groups, fold_targets, make_folds, metrics, sample_prefix_cuts
from eventflow.data import ROOT, load_events, next_event_examples
from eventflow.device import training_device
from eventflow.gru_model import EventGRU
from eventflow.predict import validate_predictions
from eventflow.split import SEED, testlike_examples
from eventflow.step_features import StepFeatures, parse_inputs
from eventflow.transformer_model import EventTransformer
tree_tools = import_module("04f_trees_final")
SETTINGS = tree_tools.SETTINGS
gru_training = import_module("06_train_gru")
gru_epoch = gru_training.epoch_loss
make_loader = gru_training.make_loader
predict = gru_training.predict
transformer_training = import_module("07_train_transformer")
transformer_epoch = transformer_training.epoch_loss

WINDOW = 30
MAX_EPOCHS = 50
PATIENCE = 2


def train_deep(family, fit, inner, holdout, device, smoke):
    inputs = 'gap,sensors,categories' if family == 'gru' else 'gap,sensors,categories,timesince'
    features = StepFeatures(parse_inputs(inputs)).fit(fit)
    options = dict(numeric_dim=len(features.numeric_columns), category_sizes=features.category_sizes)
    if family == 'gru':
        model = EventGRU(**options).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        epoch_loss = gru_epoch
    else:
        model = EventTransformer(WINDOW, d_model=128, ff=256, **options).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        epoch_loss = transformer_epoch
    fit_loader = make_loader(fit, WINDOW, shuffle=True, step_features=features)
    inner_loader = make_loader(inner, WINDOW, step_features=features)
    best_loss, stale = float('inf'), 0
    for epoch in range(1, (1 if smoke else MAX_EPOCHS) + 1):
        start = time.perf_counter()
        loss_train = epoch_loss(model, fit_loader, device, optimizer)
        loss_inner = epoch_loss(model, inner_loader, device)
        print(f'Epoch {epoch}: inner-train={loss_train:.6f}; inner-val={loss_inner:.6f}; '
              f'time={time.perf_counter() - start:.2f}s', flush=True)
        if loss_inner < best_loss:
            best_loss, best_epoch, stale = loss_inner, epoch, 0
            best_weights = {name: value.detach().cpu().clone()
                            for name, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_weights)
    holdout_loader = make_loader(holdout, WINDOW, step_features=features)
    return predict(model, holdout_loader, device), best_epoch


def result_exists(path, model, fold):
    if not path.exists():
        return False
    with path.open(newline='') as stream:
        return any(row['model'] == model and int(row['fold']) == fold for row in csv.DictReader(stream))


def record_metrics(path, row):
    header = not path.exists() or path.stat().st_size == 0
    with path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS, lineterminator='\n')
        if header:
            writer.writeheader()
        writer.writerow(row)


def read_folds(path, events):
    expected = make_folds(events.sequence_id.unique())
    if path.exists():
        if not pd.read_csv(path).equals(expected):
            raise ValueError('The saved CV assignments differ from the deterministic machine folds')
    else:
        expected.to_csv(path, index=False)
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('gru', 'transformer', 'trees'), required=True)
    parser.add_argument('--fold', type=int, choices=range(FOLD_COUNT), required=True)
    parser.add_argument('--smoke', action='store_true', help='A small CPU-only run with separate outputs')
    args = parser.parse_args(argv)
    device = training_device(cpu_only=args.smoke or args.model == 'trees')
    print(f'Device: {device}', flush=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    start = time.perf_counter()

    directory = ROOT / 'predictions' / 'cv'
    if args.smoke:
        directory = ROOT / 'results' / 'logs' / 'smoke' / 'runs' / 'cv'
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / 'cv5_folds.csv' if args.smoke else ROOT / 'results' / 'cv5_folds.csv'
    if result_exists(csv_path, args.model, args.fold):
        print(f'{args.model} fold {args.fold} already has a metric row.')
        return

    events = load_events('train')
    folds = read_folds(ROOT / 'splits' / 'cv5_folds.csv', events)
    train_ids, fit_ids, inner_ids, holdout_ids = fold_groups(folds, args.fold)
    if args.smoke:
        rng = np.random.default_rng(SEED)
        fit_ids = rng.choice(fit_ids, 36, replace=False).tolist()
        inner_ids = rng.choice(inner_ids, 12, replace=False).tolist()
        holdout_ids = rng.choice(holdout_ids, 12, replace=False).tolist()
        train_ids = fit_ids + inner_ids
        events = events[events.sequence_id.isin(train_ids + holdout_ids)]

    examples = next_event_examples(events)
    holdout = examples[examples.sequence_id.isin(holdout_ids)].reset_index(drop=True)
    lengths = events[events.sequence_id.isin(holdout_ids)].groupby('sequence_id').size()
    saved = pd.read_csv(ROOT / 'splits' / 'testlike_cuts.csv').prefix_length
    cuts = sample_prefix_cuts(lengths, saved, args.fold)
    prefix_rows = testlike_examples(holdout.assign(row=np.arange(len(holdout))), cuts).row.to_numpy()
    print(f'fold {args.fold}: train={len(train_ids):,}; inner-fit={len(fit_ids):,}; '
          f'inner-val={len(inner_ids):,}; holdout={len(holdout_ids):,}; cuts={len(cuts):,}', flush=True)
    if args.model == 'trees':
        train = examples[examples.sequence_id.isin(train_ids)]
        settings = dict(SETTINGS, max_iter=2) if args.smoke else SETTINGS
        probabilities = tree_predictions(train, {'val_all': holdout}, prefix_rows,
                                         settings=settings)['val_all']
        best_epoch = ''
    else:
        fit = examples[examples.sequence_id.isin(fit_ids)]
        inner = examples[examples.sequence_id.isin(inner_ids)]
        probabilities, best_epoch = train_deep(args.model, fit, inner, holdout, device, args.smoke)
    targets = fold_targets(holdout)
    validate_predictions(probabilities, targets)
    output = directory / f'{args.model}_fold{args.fold}.npz'
    # A single bundle carries the row IDs and exact test-like indices with its probabilities.
    np.savez(output, probabilities=probabilities, targets=targets,
             sequence_id=holdout.sequence_id.to_numpy(dtype=str),
             event_index=holdout.event_index.to_numpy(), prefix_rows=prefix_rows)
    row = dict(model=args.model, fold=args.fold, best_epoch=best_epoch,
               **metrics(probabilities, targets, prefix_rows))
    record_metrics(csv_path, row)
    print(f'Finished {args.model} fold {args.fold}: {row}; runtime={time.perf_counter() - start:.2f}s',
          flush=True)


if __name__ == '__main__':
    main()
