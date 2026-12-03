"""Autoregressive event rollouts and diagnostics on fixed-length windows."""
from collections import Counter
from itertools import combinations

import numpy as np
import torch
from scipy.spatial.distance import jensenshannon


@torch.inference_mode()
def gru_rollouts(model, prefixes, steps, repeats, seed, temperature=None):
    """Event tokens are one-based in the window and logits are zero-based."""
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    windows = torch.from_numpy(np.repeat(prefixes, repeats, axis=0)).long()
    generated = []
    for _ in range(steps):
        logits = model(windows)
        if temperature is None:
            event = logits.argmax(dim=1, keepdim=True) + 1
        else:
            probabilities = (logits / temperature).softmax(dim=1)
            event = torch.multinomial(probabilities, 1, generator=rng) + 1
        generated.append(event)
        windows = torch.cat((windows[:, 1:], event), dim=1)
    return torch.cat(generated, dim=1).numpy().reshape(len(prefixes), repeats, steps)


def markov_rollouts(table, prefixes, steps, repeats, rng):
    current = np.repeat(prefixes[:, -1], repeats)
    generated = np.empty((len(current), steps), dtype=np.uint8)
    cdf = table.cumsum(axis=1)
    cdf[:, -1] = 1.0
    for step in range(steps):
        draws = rng.random(len(current))
        current = (draws[:, None] >= cdf[current - 1]).sum(axis=1) + 1
        generated[:, step] = current
    return generated.reshape(len(prefixes), repeats, steps)


def ngrams(sequence, n):
    # The 14 event tokens each fit in one byte, so the keys are exact.
    return (sequence[i:i + n] for i in range(len(sequence) - n + 1))


def training_ngrams(sequences, fit_ids, n):
    return {gram for machine in fit_ids for gram in ngrams(sequences[machine], n)}


def distributions(rollouts):
    windows = rollouts.reshape(-1, rollouts.shape[-1]).astype(np.uint8)
    counts = [Counter() for _ in range(3)]
    run_lengths = Counter()
    lengths_by_event = {}
    for window in windows:
        for n, count in enumerate(counts, 1):
            count.update(ngrams(window.tobytes(), n))
        # Include edge runs as observed within the 20-event window for every method.
        starts = np.r_[0, np.flatnonzero(window[1:] != window[:-1]) + 1]
        lengths = np.diff(np.r_[starts, len(window)])
        run_lengths.update(lengths)
        for event, length in zip(window[starts], lengths):
            lengths_by_event.setdefault(int(event), []).append(length)
    return counts, run_lengths, lengths_by_event


def js_divergence(left, right):
    keys = sorted(left.keys() | right.keys())
    return float(jensenshannon([left.get(key, 0) for key in keys],
                              [right.get(key, 0) for key in keys], base=2) ** 2)


def diagnostic_row(rollouts, summary, reference, known_ngrams):
    counts, lengths, by_event = summary
    ref_counts, ref_lengths, _ = reference
    row = {f'js_{n}gram': js_divergence(count, ref)
           for n, (count, ref) in enumerate(zip(counts, ref_counts), 1)}
    row['js_runs'] = js_divergence(lengths, ref_lengths)
    for n, count in enumerate(counts, 1):
        row[f'distinct_{n}'] = len(count) / count.total()
    pairs = list(combinations(range(rollouts.shape[1]), 2))
    row['hamming'] = (float(np.mean([np.mean(rollouts[:, a] != rollouts[:, b]) for a, b in pairs]))
                      if pairs else float('nan'))
    for n, known in known_ngrams.items():
        grams = Counter(gram for window in rollouts.reshape(-1, rollouts.shape[-1])
                        for gram in ngrams(window.astype(np.uint8).tobytes(), n))
        row[f'train_match_{n}'] = sum(count for gram, count in grams.items() if gram in known) / grams.total()
    row.update({f'mean_run_{event}': float(np.mean(values)) for event, values in by_event.items()})
    return row
