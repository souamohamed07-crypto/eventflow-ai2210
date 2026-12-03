"""Train a GRU with selectable per-step inputs with a machine-level inner stopping split."""
from importlib import import_module
import argparse
import math
import random
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run
from eventflow.data import CLASSES, ROOT, accuracy, load_events, loss, next_event_examples
from eventflow.device import training_device
from eventflow.gru_model import EventGRU
from eventflow.sequences import sequence_examples
from eventflow.step_features import INPUTS, StepFeatures, parse_inputs
from eventflow.split import SEED, load_or_create_splits, testlike_examples


def inner_split(train_ids):
    """Persist a reproducible 15% holdout of TRAIN machines only."""
    ids = np.array(sorted(train_ids))
    a, b = next(GroupShuffleSplit(test_size=.15, random_state=SEED).split(ids, groups=ids))
    groups = (ids[a].tolist(), ids[b].tolist())
    paths = [ROOT / 'splits' / name for name in
             ('gru_train_ids.csv', 'gru_inner_val_ids.csv')]
    if any(path.exists() for path in paths):
        if not all(path.exists() for path in paths):
            raise ValueError('Incomplete saved GRU inner split')
        saved = [pd.read_csv(path).sequence_id.tolist() for path in paths]
        if any(set(old) != set(new) for old, new in zip(saved, groups)):
            raise ValueError('Saved GRU inner split differs from seeded TRAIN split')
    return groups


def make_loader(examples, k, shuffle=False, step_features=None):
    windows, targets = sequence_examples(examples, k)
    if len(targets) == 0:
        raise ValueError('Each split must contain next-event examples')
    tensors = [torch.from_numpy(windows)]
    if step_features is not None:
        numeric, categorical = step_features.transform(examples, k)
        tensors.extend((torch.from_numpy(numeric), torch.from_numpy(categorical)))
    tensors.append(torch.from_numpy(targets))
    dataset = TensorDataset(*tensors)
    return DataLoader(dataset, batch_size=1024, shuffle=shuffle)


def epoch_loss(model, loader, device, optimizer=None):
    """Average cross entropy over examples; update weights only during training."""
    model.train(optimizer is not None)
    criterion = nn.CrossEntropyLoss()
    total = 0.0
    count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for *inputs, targets in loader:
            inputs = [values.to(device) for values in inputs]
            targets = targets.to(device)
            if optimizer is not None:
                optimizer.zero_grad()  # Clear the previous batch's gradients.
            batch_loss = criterion(model(*inputs), targets)
            if optimizer is not None:
                batch_loss.backward()  # Backpropagate through linear, GRU and embedding.
                optimizer.step()  # Adam uses these gradients to update the weights.
            total += batch_loss.item() * len(targets)
            count += len(targets)
    return total / count


def predict(model, loader, device):
    model.eval()
    probabilities = []
    with torch.no_grad():
        for *inputs, _ in loader:
            inputs = [values.to(device) for values in inputs]
            probabilities.append(model(*inputs).softmax(dim=1).cpu().numpy())
    return np.concatenate(probabilities)


def write_report(k, suffix, device, history, best_epoch, scores, accuracies, settings, output_root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure_name = f'gru_training_k{k}{suffix}.png'
    directory = output_root / 'reports' / 'figures'
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(history.epoch, history.inner_train_loss, marker='o', label='Inner train')
    ax.plot(history.epoch, history.inner_val_loss, marker='o', label='Inner validation')
    ax.set(xlabel='Epoch', ylabel='Cross entropy / log loss', title=f'GRU, k={k}{suffix}')
    ax.set_xticks(history.epoch)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / figure_name, dpi=150)
    plt.close(fig)
    label = 'SMOKE subset (pipeline check only)' if settings['smoke'] else 'Full TRAIN inner split'
    comparison = 'lower' if scores[0] < 1.585985 else 'higher'
    conclusion = [
        f'The best inner-validation epoch was {best_epoch} of {len(history)} on {device}.',
        f'VAL-ALL loss is {scores[0]:.6f}, {comparison} than the k=30 tree reference.',
        f'VAL-TESTLIKE loss is {scores[1]:.6f}; its accuracy is {accuracies[1]:.6f}.',
        ('This smoke subset checks execution only; it cannot establish model quality.' if settings['smoke'] else
         'Selection used only inner validation; main validation was scored after restoring best weights.'),
    ]
    report = (
        f'# GRU k={k}\n\n{label}. Device: **{device}**.\n\n'
        'Inputs are the current event and up to k-1 earlier events within the same machine, '
        'left-padded with zero. Class IDs follow the fixed CLASSES order. '
        'The inner holdout is 15% of TRAIN machines (seed 2210); main validation is excluded '
        'from training and stopping. No test data is read.\n\n'
        f'Inputs: `{settings["inputs"]}`. Settings: `{settings}`. Best epoch: {best_epoch}. '
        'Training loss averages batch losses while weights change; inner-validation loss '
        'uses the weights at the end of each epoch. Patience is 2 epochs.\n\n'
        '| Model | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy |\n'
        '| --- | ---: | ---: | ---: | ---: |\n'
        f'| GRU k={k} | {scores[0]:.6f} | {scores[1]:.6f} | {accuracies[0]:.6f} | {accuracies[1]:.6f} |\n'
        '| Events-only trees k=30 | 1.585985 | 1.501982 | 0.493923 | — |\n\n'
        'Tree scores are the supplied full-validation reference; smoke uses fewer machines.\n\n'
        f'![Training loss](figures/{figure_name})\n\nConclusion:\n\n' +
        '<br>\n'.join(conclusion) + '\n'
    )
    (output_root / 'reports' / f'gru_k{k}{suffix}.md').write_text(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', default='events', help='Comma list: ' + ', '.join(INPUTS))
    parser.add_argument('--k', type=int, default=30)
    parser.add_argument('--max-epochs', type=int, default=15)
    parser.add_argument('--embed', type=int, default=16)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--smoke', action='store_true', help='Subset, one epoch, separate outputs, logged as smoke')
    args = parser.parse_args()
    if args.k < 1 or not 1 <= args.max_epochs <= 60:
        parser.error('k must be positive and max-epochs must be between 1 and 60')
    if min(args.embed, args.hidden, args.layers) < 1:
        parser.error('model dimensions and layer count must be positive')
    if not 0 <= args.dropout < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('dropout must be in [0, 1) and learning rate must be finite and positive')
    try:
        inputs = parse_inputs(args.inputs)
    except ValueError as error:
        parser.error(str(error))
    input_name = '+'.join(inputs)
    start = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = training_device(cpu_only=args.smoke)
    output_root = ROOT / 'results' / 'logs' / 'smoke' / 'runs' if args.smoke else ROOT
    print(f'Device: {device}', flush=True)
    # Require saved splits: constructing new cuts would require reading test histories.
    for name in ('train_ids.csv', 'val_ids.csv', 'testlike_cuts.csv'):
        if not (ROOT / 'splits' / name).exists():
            raise ValueError('Restore the fixed saved splits before running')
    events = load_events('train')
    train_ids, val_ids, cuts = load_or_create_splits(events, None)
    fit_ids, inner_ids = inner_split(train_ids)
    # Include changed settings in the artifact names so sweeps keep each result.
    settings_for_name = (
        ('e', args.embed, parser.get_default('embed')),
        ('h', args.hidden, parser.get_default('hidden')),
        ('l', args.layers, parser.get_default('layers')),
        ('drop', args.dropout, parser.get_default('dropout')),
        ('lr', args.lr, parser.get_default('lr')),
        ('ep', args.max_epochs, parser.get_default('max_epochs')),
    )
    suffix = f'_{input_name}' + ''.join(
        f'_{tag}{value}' for tag, value, default in settings_for_name if value != default)
    if args.smoke:
        suffix += '_smoke'
    max_epochs = 1 if args.smoke else args.max_epochs
    if args.smoke:
        rng = np.random.default_rng(SEED)
        fit_ids = rng.choice(fit_ids, min(200, len(fit_ids)), replace=False).tolist()
        inner_ids = rng.choice(inner_ids, min(50, len(inner_ids)), replace=False).tolist()
        val_ids = rng.choice(val_ids, min(100, len(val_ids)), replace=False).tolist()
        events = events[events.sequence_id.isin(fit_ids + inner_ids + val_ids)]
    split_directory = output_root / 'splits'
    split_directory.mkdir(parents=True, exist_ok=True)
    for name, ids in (('train', fit_ids), ('inner_val', inner_ids)):
        pd.DataFrame({'sequence_id': ids}).to_csv(
            split_directory / (f'gru_{name}_ids' + ('_smoke.csv' if args.smoke else '.csv')), index=False)
    examples = next_event_examples(events)
    train = examples[examples.sequence_id.isin(fit_ids)]
    inner_val = examples[examples.sequence_id.isin(inner_ids)]
    val = examples[examples.sequence_id.isin(val_ids)]
    step_features = None
    model_options = {}
    if inputs != ('events',):
        # Fit all learned preprocessing on inner-train machines only.
        step_features = StepFeatures(inputs).fit(events[events.sequence_id.isin(fit_ids)])
        model_options = dict(numeric_dim=len(step_features.numeric_columns),
                             category_sizes=step_features.category_sizes)
    train_loader = make_loader(train, args.k, shuffle=True, step_features=step_features)
    inner_loader = make_loader(inner_val, args.k, step_features=step_features)
    print(f'Machines: train={len(fit_ids)}, inner-val={len(inner_ids)}, val={len(val_ids)}; '
          f'examples: train={len(train)}, inner-val={len(inner_val)}, val={len(val)}', flush=True)
    architecture = dict(embedding=args.embed, hidden=args.hidden,
                        layers=args.layers, dropout=args.dropout)
    model = EventGRU(**model_options, **architecture).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: GRU={parameters}', flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_loss = float('inf')
    stale = 0
    rows = []
    log_path = output_root / 'results' / f'gru_training_log_k{args.k}{suffix}.csv'
    log_path.parent.mkdir(exist_ok=True)
    for epoch in range(1, max_epochs + 1):
        epoch_start = time.perf_counter()
        train_loss = epoch_loss(model, train_loader, device, optimizer)
        val_loss = epoch_loss(model, inner_loader, device)
        elapsed = time.perf_counter() - epoch_start
        rows.append(dict(epoch=epoch, inner_train_loss=train_loss, inner_val_loss=val_loss,
                         seconds=elapsed, device=str(device)))
        pd.DataFrame(rows).to_csv(log_path, index=False)
        print(f'Epoch {epoch}: inner-train={train_loss:.6f}, inner-val loss={val_loss:.6f}, '
              f'time={elapsed:.2f}s', flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            # Clone because state_dict tensors otherwise track later weight updates.
            best_weights = {name: value.detach().cpu().clone()
                            for name, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= 2:
            break
    model.load_state_dict(best_weights)
    settings = dict(parameters=parameters, inputs=input_name, model_options=model_options,
                    architecture=architecture, k=args.k, embedding=args.embed,
                    hidden=args.hidden, layers=args.layers,
                    dropout=args.dropout, batch_size=1024,
                    optimizer='Adam', lr=args.lr, seed=SEED, inner_fraction=.15,
                    patience=2, max_epochs=max_epochs, epochs_used=len(rows),
                    best_epoch=best_epoch, device=str(device), smoke=args.smoke)
    model_dir = output_root / 'models'
    model_dir.mkdir(exist_ok=True)
    torch.save(dict(state_dict=best_weights, classes=list(CLASSES), settings=settings,
                    preprocessing=step_features.state_dict() if step_features is not None else None),
               model_dir / f'gru_k{args.k}{suffix}.pt')
    probabilities = predict(model, make_loader(val, args.k, step_features=step_features), device)
    # Select cut rows only after building histories: every selected window is prefix-only.
    indexed = val.assign(window_row=np.arange(len(val)))
    testlike = testlike_examples(indexed, cuts[cuts.sequence_id.isin(val_ids)])
    prefix_probabilities = probabilities[testlike.window_row.to_numpy(dtype=int)]
    scores = (loss(val.target, probabilities), loss(testlike.target, prefix_probabilities))
    accuracies = (accuracy(val.target, probabilities), accuracy(testlike.target, prefix_probabilities))
    append_run('gru', f'last {args.k} events; inputs={input_name}', str(settings),
               scores, accuracies=accuracies,
               notes=('B-016' if 'timesince' in inputs else 'B-012') +
                     '; inner-machine early stopping; no test evaluation' +
                     ('; SMOKE pipeline check only' if args.smoke else ''),
               results_dir=output_root / 'results')
    write_report(args.k, suffix, device, pd.DataFrame(rows), best_epoch, scores, accuracies,
                 settings, output_root)
    print(f'Best epoch: {best_epoch}; VAL-ALL loss={scores[0]:.6f}, accuracy={accuracies[0]:.6f}; '
          f'VAL-TESTLIKE loss={scores[1]:.6f}, accuracy={accuracies[1]:.6f}', flush=True)
    print(f'Runtime: {time.perf_counter() - start:.2f}s; smoke={args.smoke}', flush=True)


if __name__ == '__main__':
    main()
