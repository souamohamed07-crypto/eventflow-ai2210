"""Check the Transformer readout and attention padding mask."""
import pytest
import torch

from eventflow.transformer_model import EventTransformer


@pytest.mark.parametrize('k', [1, 3, 30])
def test_shape_and_probabilities(k):
    torch.manual_seed(2210)
    model = EventTransformer(k).eval()
    windows = torch.zeros((2, k), dtype=torch.long)
    windows[:, -1] = torch.tensor([1, 14])
    with torch.no_grad():
        logits = model(windows)
    assert logits.shape == (2, 14)
    probabilities = logits.softmax(dim=1)
    assert torch.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(2))


def test_padding_values_do_not_change_last_output():
    torch.manual_seed(2210)
    model = EventTransformer(5).eval()
    windows = torch.tensor([[0, 0, 0, 1, 2], [0, 0, 3, 4, 5]])
    with torch.no_grad():
        expected = model(windows)
        # Change what PAD tokens represent, keeping their mask positions fixed.
        # Without key padding masks these values would affect the last output.
        model.embedding.weight[0].copy_(torch.randn(64) * 100)
        actual = model(windows)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


def test_rejects_missing_current_event():
    model = EventTransformer(3)
    with pytest.raises(ValueError, match='last position'):
        model(torch.zeros((1, 3), dtype=torch.long))
