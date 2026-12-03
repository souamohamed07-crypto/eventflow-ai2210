import numpy as np
import pytest

from eventflow.analysis import example_losses, fit_temperature, temperature_scale
from eventflow.data import CLASSES
from eventflow.predict import validate_predictions


def test_prediction_rows_and_probabilities():
    probabilities = np.full((3, len(CLASSES)), 1 / len(CLASSES))
    targets = np.arange(3)
    validate_predictions(probabilities, targets)
    with pytest.raises(ValueError, match='rows'):
        validate_predictions(probabilities, targets[:2])
    with pytest.raises(ValueError, match='sum to one'):
        validate_predictions(probabilities * 0.9, targets)


def test_temperature_calibration_uses_inner_labels_and_does_not_need_validation():
    probabilities = np.full((12, len(CLASSES)), 0.1 / (len(CLASSES) - 1))
    probabilities[:, 0] = 0.9
    inner_targets = np.array([0, 1] * 6)
    temperature = fit_temperature(probabilities, inner_targets)
    assert temperature > 1
    scaled = temperature_scale(probabilities, temperature)
    validate_predictions(scaled, inner_targets)
    assert example_losses(scaled, inner_targets).mean() < example_losses(probabilities, inner_targets).mean()
    assert fit_temperature(probabilities, np.zeros(len(inner_targets), dtype=int)) < 1
