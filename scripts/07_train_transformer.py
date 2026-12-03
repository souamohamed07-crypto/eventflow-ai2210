"""Train a Transformer with selectable per-step inputs with a machine-level inner stopping split."""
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
from torch import nn

baseline_tools = import_module("02_baselines")
append_run = baseline_tools.append_run
from eventflow.data import CLASSES, ROOT, accuracy, load_events, loss, next_event_examples
from eventflow.device import training_device
from eventflow.gru_model import EventGRU
from eventflow.transformer_model import EventTransformer
gru_training = import_module("06_train_gru")
inner_split = gru_training.inner_split
make_loader = gru_training.make_loader
predict = gru_training.predict
from eventflow.step_features import INPUTS, StepFeatures, parse_inputs
from eventflow.split import SEED, load_or_create_splits, testlike_examples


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
                batch_loss.backward()  # Backpropagate through attention, positions and event embeddings.
                # Limit the total gradient norm to stabilize attention training.
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()  # AdamW updates weights with decoupled weight decay.
            total += batch_loss.item() * len(targets)
            count += len(targets)
    return total / count


def write_report(k, suffix, device, history, best_epoch, scores, accuracies, settings, output_root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure_name = f'transformer_training_k{k}{suffix}.png'
    directory = output_root / 'reports' / 'figures'
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(history.epoch, history.inner_train_loss, marker='o', label='Inner train')
    ax.plot(history.epoch, history.inner_val_loss, marker='o', label='Inner validation')
    ax.set(xlabel='Epoch', ylabel='Cross entropy / log loss', title=f'Transformer, k={k}{suffix}')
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
        f'# Transformer k={k}\n\n{label}. Device: **{device}**.\n\n'
        'Inputs are the current event and up to k-1 earlier events within the same machine, '
        'left-padded with zero. Class IDs follow the fixed CLASSES order. '
        'The inner holdout is 15% of TRAIN machines (seed 2210); main validation is excluded '
        'from training and stopping. No test data is read.\n\n'
        f'Trainable parameters: GRU **{settings["gru_parameters"]:,}**; '
        f'Transformer **{settings["transformer_parameters"]:,}** (k={k}).\n\n'
        f'Inputs: `{settings["inputs"]}`. Settings: `{settings}`. Best epoch: {best_epoch}. '
        'Training loss averages batch losses while weights change; inner-validation loss '
        'uses the weights at the end of each epoch. Patience is 2 epochs.\n\n'
        '| Model | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy |\n'
        '| --- | ---: | ---: | ---: | ---: |\n'
        f'| Transformer k={k} | {scores[0]:.6f} | {scores[1]:.6f} | {accuracies[0]:.6f} | {accuracies[1]:.6f} |\n'
        '| GRU k=30 (full reference) | 1.522296 | 1.455821 | 0.505931 | 0.535502 |\n'
        '| Events-only trees k=30 | 1.585985 | 1.501982 | 0.493923 | — |\n\n'
        'Tree and GRU scores are supplied full-validation references; smoke uses fewer machines.\n\n'
        f'![Training loss](figures/{figure_name})\n\nConclusion:\n\n' +
        '<br>\n'.join(conclusion) + '\n'
    )
    (output_root / 'reports' / f'transformer_k{k}{suffix}.md').write_text(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', default='events', help='Comma list: ' + ', '.join(INPUTS))
    parser.add_argument('--k', type=int, default=30)
    parser.add_argument('--max-epochs', type=int, default=15)
    parser.add_argument('--d-model', type=int, default=64)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--ff', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--smoke', action='store_true', help='Subset, one epoch, separate outputs, logged as smoke')
    args = parser.parse_args()
    if args.k < 1 or not 1 <= args.max_epochs <= 60:
        parser.error('k must be positive and max-epochs must be between 1 and 60')
    if min(args.d_model, args.layers, args.heads, args.ff) < 1:
        parser.error('model dimensions and layer count must be positive')
    if args.d_model % args.heads:
        parser.error('--d-model must be divisible by --heads')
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
    # Require the GRU's saved inner split; do not create a new holdout.
    for name in ('gru_train_ids.csv', 'gru_inner_val_ids.csv'):
        if not (ROOT / 'splits' / name).exists():
            raise ValueError('Restore the saved GRU inner split before running')
    fit_ids, inner_ids = inner_split(train_ids)
    # Include changed settings in the artifact names so sweeps keep each result.
    settings_for_name = (
        ('d', args.d_model, parser.get_default('d_model')),
        ('l', args.layers, parser.get_default('layers')),
        ('heads', args.heads, parser.get_default('heads')),
        ('ff', args.ff, parser.get_default('ff')),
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
    # Count both architectures before constructing the seeded training model.
    gru_parameters = sum(p.numel() for p in EventGRU(**model_options).parameters() if p.requires_grad)
    torch.manual_seed(SEED)
    architecture = dict(d_model=args.d_model, layers=args.layers,
                        heads=args.heads, ff=args.ff, dropout=args.dropout)
    model = EventTransformer(args.k, **model_options, **architecture).to(device)
    transformer_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: GRU={gru_parameters}, Transformer={transformer_parameters}', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    best_loss = float('inf')
    stale = 0
    rows = []
    log_path = output_root / 'results' / f'transformer_training_log_k{args.k}{suffix}.csv'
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
    settings = dict(inputs=input_name, model_options=model_options, architecture=architecture,
                    k=args.k, embedding=args.d_model, heads=args.heads,
                    feedforward=args.ff, layers=args.layers, dropout=args.dropout, norm_first=True, batch_size=1024,
                    optimizer='AdamW', lr=args.lr, weight_decay=.01, gradient_clip=1.0,
                    gru_parameters=gru_parameters, transformer_parameters=transformer_parameters,
                    seed=SEED, inner_fraction=.15,
                    patience=2, max_epochs=max_epochs, epochs_used=len(rows),
                    best_epoch=best_epoch, device=str(device), smoke=args.smoke)
    model_dir = output_root / 'models'
    model_dir.mkdir(exist_ok=True)
    torch.save(dict(state_dict=best_weights, classes=list(CLASSES), settings=settings,
                    preprocessing=step_features.state_dict() if step_features is not None else None),
               model_dir / f'transformer_k{args.k}{suffix}.pt')
    probabilities = predict(model, make_loader(val, args.k, step_features=step_features), device)
    # Select cut rows only after building histories: every selected window is prefix-only.
    indexed = val.assign(window_row=np.arange(len(val)))
    testlike = testlike_examples(indexed, cuts[cuts.sequence_id.isin(val_ids)])
    prefix_probabilities = probabilities[testlike.window_row.to_numpy(dtype=int)]
    scores = (loss(val.target, probabilities), loss(testlike.target, prefix_probabilities))
    accuracies = (accuracy(val.target, probabilities), accuracy(testlike.target, prefix_probabilities))
    append_run('transformer', f'last {args.k} events; inputs={input_name}', str(settings),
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
