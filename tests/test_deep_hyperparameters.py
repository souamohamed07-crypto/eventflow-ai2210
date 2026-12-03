from eventflow.gru_model import EventGRU
from eventflow.transformer_model import EventTransformer


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def test_default_parameter_counts():
    assert parameter_count(EventGRU()) == 16_894
    assert parameter_count(EventTransformer()) == 70_862


def test_wider_gru_parameter_count():
    # Three gates, each with input weights, recurrent weights and two biases.
    expected = 15 * 16 + 3 * 128 * (16 + 128 + 2) + 14 * (128 + 1)
    assert parameter_count(EventGRU(hidden=128)) == expected
