"""Compare validation continuations with CPU GRU and Markov rollouts."""
from importlib import import_module
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

baseline_tools = import_module("02_baselines")
Transition = baseline_tools.Transition
append_run = baseline_tools.append_run
from eventflow.data import CLASSES, ROOT, load_events, next_event_examples
from eventflow.generate import (
    diagnostic_row, distributions, gru_rollouts, markov_rollouts, training_ngrams,
)
from eventflow.gru_model import EventGRU
from eventflow.split import SEED

STEPS = 20
REPEATS = 10
PREFIX_COUNT = 200
REFERENCE_COUNT = 2_000


def validation_windows(sequences, val_ids, cuts, k, rng):
    candidates = cuts[cuts.sequence_id.isin(val_ids) & cuts.prefix_length.between(90, 250)]
    # Reuse precomputed test-like cut lengths, with enough observed future to score each one.
    eligible = {}
    for row in candidates.itertuples(index=False):
        if row.prefix_length + STEPS <= len(sequences[row.sequence_id]):
            eligible.setdefault(row.sequence_id, []).append(row.prefix_length)
    chosen = rng.choice(sorted(eligible), PREFIX_COUNT, replace=False)
    prefixes, continuations = [], []
    for machine in chosen:
        cut = rng.choice(eligible[machine])
        sequence = sequences[machine]
        prefixes.append(np.frombuffer(sequence[cut - k:cut], dtype=np.uint8))
        continuations.append(np.frombuffer(sequence[cut:cut + STEPS], dtype=np.uint8))

    # Draw real windows from the validation split, weighting by the available start positions.
    machines = sorted(val_ids)
    window_counts = np.array([max(0, len(sequences[machine]) - STEPS + 1)
                              for machine in machines])
    window_ends = window_counts.cumsum()
    starts = rng.choice(window_ends[-1], REFERENCE_COUNT, replace=False)
    groups = np.searchsorted(window_ends, starts, side='right')
    offsets = starts - (window_ends - window_counts)[groups]
    reference = [np.frombuffer(sequences[machines[group]][offset:offset + STEPS], dtype=np.uint8)
                 for group, offset in zip(groups, offsets)]
    return np.stack(prefixes), np.stack(continuations)[:, None, :], np.stack(reference)[:, None, :]


def figures(summaries, directory):
    directory.mkdir(parents=True, exist_ok=True)
    methods = ['Real (matched)', 'GRU T=1.0', 'GRU T=0.7', 'Markov']
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, method in enumerate(methods):
        counts = summaries[method][0][0]
        fraction = [counts[bytes([event])] / counts.total()
                    for event in range(1, len(CLASSES) + 1)]
        ax.bar(np.arange(len(CLASSES)) + (i - 1.5) * 0.2, fraction, 0.2, label=method)
    ax.set_xticks(np.arange(len(CLASSES)), [name.replace('_', ' ') for name in CLASSES],
                  rotation=45, ha='right')
    ax.set_ylabel('Share of events')
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / 'generation_frequencies.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for method, (_, counts, _) in summaries.items():
        if method == 'Real (matched)':
            continue
        lengths = np.arange(1, STEPS + 1)
        ax.plot(lengths, [counts[length] / counts.total() for length in lengths], label=method)
    ax.set(xlabel='Run length within the continuation', ylabel='Share of observed runs')
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / 'generation_run_lengths.png', dpi=150)
    plt.close(fig)


def text_events(tokens):
    return ' → '.join(CLASSES[int(token) - 1] for token in tokens)


def table(rows, fields):
    lines = ['| Method | ' + ' | '.join(label for _, label in fields) + ' |',
             '| --- | ' + ' | '.join('---:' for _ in fields) + ' |']
    for row in rows:
        values = [row.get(field, np.nan) for field, _ in fields]
        formatted = ['—' if pd.isna(value) else f'{value:.3f}' for value in values]
        lines.append('| ' + row['method'] + ' | ' + ' | '.join(formatted) + ' |')
    return '\n'.join(lines)


def write_report(rows, prefixes, rollouts, best_epoch):
    diagnostic_fields = [('js_1gram', 'Event JS'), ('js_2gram', 'Bigram JS'),
                         ('js_3gram', 'Trigram JS'), ('js_runs', 'Run-length JS'),
                         ('distinct_1', 'Distinct-1'), ('distinct_2', 'Distinct-2'),
                         ('distinct_3', 'Distinct-3'), ('hamming', 'Within-prefix Hamming'),
                         ('train_match_10', 'Train 10-gram overlap'),
                         ('train_match_20', 'Train 20-gram overlap')]
    run_fields = [(f'mean_run_{event}', name)
                  for event, name in enumerate(CLASSES, 1)]
    best = min(rows[2:], key=lambda row: row['js_1gram'])
    best_bigram = min(rows[2:], key=lambda row: row['js_2gram'])
    best_trigram = min(rows[2:], key=lambda row: row['js_3gram'])
    best_runs = min(rows[2:], key=lambda row: row['js_runs'])
    normal = next(row for row in rows if row['method'] == 'GRU T=1.0')
    cooler = next(row for row in rows if row['method'] == 'GRU T=0.7')
    lines = [
        '# Event generation on validation machines', '',
        f'The events-only GRU uses a 30-event rolling window and the checkpoint selected at epoch {best_epoch}. '
        'We sampled 200 validation machines and used saved test-like cut lengths between 90 and 250 events. '
        'Each cut leaves 20 observed events. The Markov table uses TRAIN machines with additive smoothing α = 10. '
        'All comparisons use seed 2210. The held-out test files were not read.', '',
        '## Diagnostics', '',
        'JS is Jensen–Shannon divergence in bits, measured against 2,000 random real validation windows. '
        'The 200 true continuations give a comparison at the matched cuts. The CSV includes JS against both real pools. '
        'Distinct ratios divide unique n-grams by total n-grams, so they depend on pool size. '
        'Hamming is the mean fraction of positions that differ within a prefix, where repeats exist. '
        'Train overlap is the share of observed n-gram occurrences present in TRAIN windows.', '',
        table(rows, diagnostic_fields), '', '### Mean observed run length by event', '',
        table(rows, run_fields), '', '## Examples', '',
    ]
    for i in range(3):
        lines += [f'### Prefix {i + 1}', '', f'- **Last 10 events** {text_events(prefixes[i, -10:])}',
                  f'- **Real next 20** {text_events(rollouts["Real (matched)"][i, 0])}',
                  f'- **GRU T=1.0** {text_events(rollouts["GRU T=1.0"][i, 0])}',
                  f'- **GRU T=0.7** {text_events(rollouts["GRU T=0.7"][i, 0])}', '']
    lines += [
        '## Conclusion', '',
        f'- {best["method"]} came closest to the real event mix among generators (JS {best["js_1gram"]:.3f}).',
        f'- {best_bigram["method"]} came closest on adjacent event pairs (JS {best_bigram["js_2gram"]:.3f}).',
        f'- {best_trigram["method"]} came closest on event triples (JS {best_trigram["js_3gram"]:.3f}).',
        f'- {best_runs["method"]} best matched the lengths of repeated-event streaks (JS {best_runs["js_runs"]:.3f}).',
        f'- Within a prefix, normal GRU rollouts differed at {normal["hamming"]:.1%} of positions and cooler rollouts at {cooler["hamming"]:.1%}.',
        f'- Whole 20-event duplicates of TRAIN windows occurred in {normal["train_match_20"]:.1%} of normal GRU draws and {cooler["train_match_20"]:.1%} of cooler draws.', '',
        '![Event frequencies](figures/generation_frequencies.png)', '',
        '![Run lengths](figures/generation_run_lengths.png)', '',
    ]
    (ROOT / 'reports' / 'generation.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'models/gru_k30.pt')
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    settings = checkpoint['settings']
    if (tuple(checkpoint['classes']) != CLASSES or settings['k'] != 30
            or settings.get('inputs', 'events') != 'events' or settings['max_epochs'] != 50
            or settings['smoke']):
        raise ValueError('Expected the full events-only GRU with k=30 and epoch cap 50')
    model = EventGRU()
    model.load_state_dict(checkpoint['state_dict'])
    events = load_events('train')[['sequence_id', 'event_index', 'event_type']]
    tokens = {label: number for number, label in enumerate(CLASSES, 1)}
    sequences = {machine: bytes(group.event_type.map(tokens))
                 for machine, group in events.groupby('sequence_id')}
    fit_ids = pd.read_csv(ROOT / 'splits/train_ids.csv').sequence_id.tolist()
    val_ids = pd.read_csv(ROOT / 'splits/val_ids.csv').sequence_id.tolist()
    if set(fit_ids) & set(val_ids):
        raise ValueError('Train and validation machines must be disjoint')
    cuts = pd.read_csv(ROOT / 'splits/testlike_cuts.csv')
    rng = np.random.default_rng(SEED)
    prefixes, real, reference = validation_windows(sequences, val_ids, cuts, settings['k'], rng)
    train_examples = next_event_examples(events[events.sequence_id.isin(fit_ids)])
    transition = Transition(alpha=10).fit(train_examples).table.to_numpy()
    print('Generating CPU rollouts', flush=True)
    rollouts = {
        'Real (matched)': real,
        'Real (random)': reference,
        'GRU T=1.0': gru_rollouts(model, prefixes, STEPS, REPEATS, SEED, temperature=1.0),
        'GRU T=0.7': gru_rollouts(model, prefixes, STEPS, REPEATS, SEED, temperature=0.7),
        'GRU greedy': gru_rollouts(model, prefixes, STEPS, 1, SEED),
        'Markov': markov_rollouts(transition, prefixes, STEPS, REPEATS, rng),
    }
    print('Computing diagnostics and train-only overlap', flush=True)
    summaries = {name: distributions(pool) for name, pool in rollouts.items()}
    known = {n: training_ngrams(sequences, fit_ids, n) for n in (10, 20)}
    order = ['Real (matched)', 'Real (random)', 'GRU T=1.0', 'GRU T=0.7', 'GRU greedy', 'Markov']
    rows = []
    for name in order:
        row = diagnostic_row(rollouts[name], summaries[name], summaries['Real (random)'], known)
        matched = diagnostic_row(rollouts[name], summaries[name], summaries['Real (matched)'], known)
        for field in ('js_1gram', 'js_2gram', 'js_3gram', 'js_runs'):
            row[f'{field}_matched'] = matched[field]
        rows.append(dict(method=name, sequences=rollouts[name].shape[0] * rollouts[name].shape[1], **row))
    pd.DataFrame(rows).to_csv(ROOT / 'results' / 'generation_metrics.csv', index=False)
    write_report(rows, prefixes, rollouts, settings['best_epoch'])
    figures(summaries, ROOT / 'reports' / 'figures')
    append_run('generation', 'events only',
               f"seed=2210; k=30; prefixes=200; steps=20; repeats=10; checkpoint epoch={settings['best_epoch']}",
               ('', ''), notes='B-013; validation rollouts and train-only overlap; no test evaluation')
    print('Generation study complete', flush=True)


if __name__ == '__main__':
    main()
