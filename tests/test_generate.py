import numpy as np
import torch

from eventflow.generate import gru_rollouts, training_ngrams


class FixedWriter(torch.nn.Module):
    def forward(self, windows):
        logits = torch.full((len(windows), 14), -torch.inf)
        logits[:, 0] = 0.0
        return logits


def test_sampling_only_draws_model_events_at_every_step():
    prefixes = np.array([[2, 3, 4], [14, 2, 3]])
    output = gru_rollouts(FixedWriter(), prefixes, steps=20, repeats=10,
                          seed=2210, temperature=0.7)
    assert output.shape == (2, 10, 20)
    assert np.all(output == 1)


def test_training_ngrams_use_only_fit_ids_and_keep_machine_boundaries():
    sequences = {0: bytes([1, 2]), 1: bytes([3, 4]), 2: bytes([5, 6])}
    assert training_ngrams(sequences, [0, 1], 2) == {bytes([1, 2]), bytes([3, 4])}
