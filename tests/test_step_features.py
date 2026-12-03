"""Alignment, causal preprocessing and unchanged events-only architectures."""
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from eventflow.data import CLASSES
from eventflow.gru_model import EventGRU
from eventflow.sequences import event_windows
from eventflow.step_features import CATEGORIES, SENSORS, StepFeatures, parse_inputs
from eventflow.transformer_model import EventTransformer


def histories():
    frame = pd.DataFrame(dict(sequence_id=['a'] * 4 + ['b'] * 3,
                              event_index=[10, 20, 30, 40, 5, 15, 25],
                              timestamp=[0, 2, 7, 9, 100, 104, 110],
                              event_type=CLASSES[:7]))
    for column in SENSORS:
        frame[column] = np.arange(1, 8, dtype=float)
    for column in CATEGORIES:
        frame[column] = ['x', 'y', 'x', 'y', 'z', 'z', None]
    frame.loc[2, SENSORS] = np.nan
    return frame


@pytest.mark.parametrize('k', [1, 3, 30])
def test_alignment_padding_and_prefix_equivalence(k):
    frame = histories()
    fitted = StepFeatures(parse_inputs('gap,sensors,categories')).fit(frame.iloc[:4])
    numeric, categories = fitted.transform(frame, k)
    ids = event_windows(frame, k)
    assert (numeric[ids == 0] == 0).all()
    assert (categories[ids == 0] == 0).all()
    # k=1 provides each event's own values; IDs identify their source rows.
    row_numeric, row_categories = fitted.transform(frame, 1)
    real = ids > 0
    np.testing.assert_array_equal(numeric[real], row_numeric[ids[real] - 1, 0])
    np.testing.assert_array_equal(categories[real], row_categories[ids[real] - 1, 0])
    for machine, length in [('a', 3), ('b', 2)]:
        prefix = frame[frame.sequence_id == machine].iloc[:length]
        cut = prefix.index[-1]
        prefix_numeric, prefix_categories = fitted.transform(prefix, k)
        np.testing.assert_array_equal(prefix_numeric[-1], numeric[cut])
        np.testing.assert_array_equal(prefix_categories[-1], categories[cut])
    changed = frame.copy()
    changed.loc[3, SENSORS] = 100000
    changed.loc[3, CATEGORIES] = 'future'
    changed.loc[3, 'timestamp'] = 100000
    actual = fitted.transform(changed, k)
    np.testing.assert_array_equal(actual[0][:3], numeric[:3])
    np.testing.assert_array_equal(actual[1][:3], categories[:3])
    # The missing third reading uses the second reading, not the fourth.
    restored = numeric[2, -1] * fitted.std + fitted.mean
    np.testing.assert_allclose(restored[1:], 2, atol=1e-6)


def test_statistics_imputer_and_vocabulary_use_inner_train_only():
    frame = histories()
    train = frame.iloc[:4]
    fitted = StepFeatures(parse_inputs('gap,sensors,categories')).fit(train)
    expected = np.column_stack((np.log1p([0, 2, 5, 2]),
                                np.tile([1, 2, 2, 4], (len(SENSORS), 1)).T))
    np.testing.assert_allclose(fitted.mean, expected.mean(axis=0))
    np.testing.assert_allclose(fitted.std, expected.std(axis=0))
    np.testing.assert_allclose(fitted.imputer.global_medians, 2)
    changed = frame.copy()
    changed.loc[4:, SENSORS] = 1000000
    numeric, categories = fitted.transform(changed, 3)
    np.testing.assert_allclose(fitted.mean, expected.mean(axis=0))
    assert (categories[4:] == 0).all()  # Holdout-only category z is unknown.
    # Missing first value falls back to a train median, never a future reading.
    changed.loc[4, SENSORS] = np.nan
    numeric, _ = fitted.transform(changed, 3)
    restored = numeric[4, -1] * fitted.std + fitted.mean
    np.testing.assert_allclose(restored[1:], 2, atol=1e-6)


@pytest.mark.parametrize('model_class', [EventGRU, EventTransformer])
def test_events_only_matches_original_model(model_class):
    # Recreate the original module order to check identical seeded weights/output.
    torch.manual_seed(2210)
    embedding = nn.Embedding(15, 16 if model_class is EventGRU else 64, padding_idx=0)
    if model_class is EventGRU:
        core = nn.GRU(16, 64, num_layers=1, batch_first=True)
        output = nn.Linear(64, 14)
        modules = [embedding, core, output]
    else:
        positions = nn.Embedding(30, 64)
        layer = nn.TransformerEncoderLayer(64, 4, 128, 0.1, batch_first=True, norm_first=True)
        core = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        norm = nn.LayerNorm(64)
        output = nn.Linear(64, 14)
        modules = [embedding, positions, core, norm, output]
    for module in modules:
        module.eval()
    torch.manual_seed(2210)
    model = model_class().eval()
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for module in modules for p in module.parameters())
    windows = torch.zeros((2, 30), dtype=torch.long)
    windows[:, -2:] = torch.tensor([[1, 2], [3, 4]])
    with torch.no_grad():
        if model_class is EventGRU:
            _, hidden = core(embedding(windows))
            expected = output(hidden[-1])
        else:
            encoded = core(embedding(windows) + positions(torch.arange(30)),
                           src_key_padding_mask=windows == 0)
            expected = output(norm(encoded)[:, -1])
        torch.testing.assert_close(model(windows), expected, rtol=0, atol=0)


@pytest.mark.parametrize('selection', ['gap', 'sensors', 'categories', 'gap,sensors', 'gap,sensors,categories'])
@pytest.mark.parametrize('model_class', [EventGRU, EventTransformer])
def test_optional_inputs_forward_and_backward(selection, model_class):
    frame = histories()
    features = StepFeatures(parse_inputs(selection)).fit(frame.iloc[:4])
    numeric, categories = features.transform(frame, 3)
    model = model_class(numeric_dim=len(features.numeric_columns),
                        category_sizes=features.category_sizes,
                        **({'k': 3} if model_class is EventTransformer else {}))
    logits = model(torch.from_numpy(event_windows(frame, 3)),
                   torch.from_numpy(numeric), torch.from_numpy(categories))
    assert logits.shape == (len(frame), 14)
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    assert model.embedding.weight.grad is not None
    for embedding in model.categories:
        assert (embedding.weight.grad[0] == 0).all()


def test_input_selection():
    assert parse_inputs('categories,events,gap,gap') == ('events', 'gap', 'categories')
    with pytest.raises(ValueError):
        parse_inputs('gap,typo')
