"""Metrics and validation-only model choices for EventFlow probability outputs."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax


def example_losses(probabilities, targets):
    """Match sklearn's clipping convention for probability columns."""
    rows = np.arange(len(targets))
    return -np.log(np.clip(probabilities[rows, targets], np.finfo(probabilities.dtype).eps, 1))


def temperature_scale(probabilities, temperature):
    # log(p) is equivalent to the logits up to one additive constant per row.
    logits = np.log(np.clip(probabilities.astype(np.float64), np.finfo(np.float64).tiny, 1))
    return softmax(logits / temperature, axis=1)


def fit_temperature(inner_probabilities, inner_targets):
    def objective(log_temperature):
        scaled = temperature_scale(inner_probabilities, np.exp(log_temperature))
        return example_losses(scaled, inner_targets).mean()

    result = minimize_scalar(objective, bounds=(-5, 5), method='bounded')
    if not result.success:
        raise ValueError('Could not fit temperature on inner validation')
    return float(np.exp(result.x))


def reliability(probabilities, targets, bins=10):
    top = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = top == targets
    indices = np.minimum((confidence * bins).astype(int), bins - 1)
    counts = np.bincount(indices, minlength=bins)
    nonempty = counts > 0
    occupied = counts[nonempty]
    accuracy = np.bincount(indices, weights=correct, minlength=bins)[nonempty] / occupied
    confidence = np.bincount(indices, weights=confidence, minlength=bins)[nonempty] / occupied
    ece = float(np.average(np.abs(accuracy - confidence), weights=occupied))
    return confidence, accuracy, occupied, ece


def choose_gru_weight(inner_gru, inner_transformer, inner_targets):
    weights = np.arange(11) / 10
    scores = [example_losses(w * inner_gru + (1 - w) * inner_transformer, inner_targets).mean()
              for w in weights]
    return float(weights[np.argmin(scores)]), scores
