"""CPU inference reproducible from deep-model checkpoints and saved machine splits."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import CLASSES
from .gru_model import EventGRU
from .sequences import sequence_examples
from .split import testlike_examples
from .step_features import StepFeatures
from .transformer_model import EventTransformer


def load_checkpoint(path, family):
    # Older B-011 preprocessing metadata contains NumPy scalar medians.
    scalar_types = [np._core.multiarray.scalar, np.dtype,
                    np.dtypes.Float64DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(scalar_types):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    settings = checkpoint['settings']
    if tuple(checkpoint['classes']) != CLASSES or settings['smoke']:
        raise ValueError('Expected a full checkpoint in the fixed class order')
    architecture = settings.get('architecture', {})
    options = settings.get('model_options', {})
    k = settings['k']
    constructors = {'gru': EventGRU, 'transformer': EventTransformer}
    if family == 'transformer':
        options = dict(options, k=k)
    model = constructors[family](**options, **architecture)
    model.load_state_dict(checkpoint['state_dict'])
    preprocessing = checkpoint.get('preprocessing')
    features = StepFeatures.from_state_dict(preprocessing) if preprocessing is not None else None
    return model.eval(), features, k


def validate_predictions(probabilities, targets):
    if probabilities.shape != (len(targets), len(CLASSES)):
        raise ValueError('Prediction rows or class columns differ from the targets')
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError('Probabilities must be finite and nonnegative')
    if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6):
        raise ValueError('Probability rows must sum to one')


@torch.inference_mode()
def predict_examples(model, features, k, examples):
    """Keep whole histories in each chunk so causal feature filling is unchanged."""
    machine_ids = examples.sequence_id.unique()
    probabilities, targets = [], []
    for start in range(0, len(machine_ids), 64):
        frame = examples[examples.sequence_id.isin(machine_ids[start:start + 64])]
        events, labels = sequence_examples(frame, k)
        arrays = (events, *features.transform(frame, k)) if features is not None else (events,)
        tensors = [torch.from_numpy(array) for array in arrays]
        for row in range(0, len(events), 1024):
            batch = [tensor[row:row + 1024] for tensor in tensors]
            probabilities.append(model(*batch).softmax(dim=1).numpy())
        targets.append(labels)
    probabilities = np.concatenate(probabilities)
    targets = np.concatenate(targets)
    validate_predictions(probabilities, targets)
    return probabilities, targets


def comparison_splits(examples, inner_ids, val_ids, cuts):
    if set(inner_ids) & set(val_ids):
        raise ValueError('Inner validation and main validation must be disjoint')
    inner = examples[examples.sequence_id.isin(inner_ids)].reset_index(drop=True)
    val = examples[examples.sequence_id.isin(val_ids)].reset_index(drop=True)
    selected_cuts = cuts[cuts.sequence_id.isin(val_ids)]
    cut_rows = testlike_examples(val.assign(row=np.arange(len(val))), selected_cuts)
    return {'inner_val': inner, 'val_all': val}, cut_rows.row.to_numpy(dtype=int)


def write_predictions(directory, checkpoints, splits, cut_rows):
    """Write the same ordered targets once for both model families."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    targets = {
        split: pd.Categorical(frame.target, categories=CLASSES).codes
        for split, frame in splits.items()
    }
    targets['val_testlike'] = targets['val_all'][cut_rows]
    for split, truth in targets.items():
        np.save(directory / f'{split}_targets.npy', truth, allow_pickle=False)
    np.save(directory / 'classes.npy', np.asarray(CLASSES), allow_pickle=False)

    results = {}
    for family, checkpoint in checkpoints.items():
        model, features, k = load_checkpoint(checkpoint, family)
        predictions = {}
        for split, frame in splits.items():
            print(f'CPU inference: {family}, {split}, {len(frame):,} rows', flush=True)
            probabilities, emitted_targets = predict_examples(model, features, k, frame)
            if not np.array_equal(emitted_targets, targets[split]):
                raise ValueError('Prediction labels do not match the saved row order')
            predictions[split] = probabilities
        predictions['val_testlike'] = predictions['val_all'][cut_rows]
        for split, probabilities in predictions.items():
            validate_predictions(probabilities, targets[split])
            np.save(directory / f'{family}_{split}.npy', probabilities, allow_pickle=False)
        results[family] = predictions
    return results, targets
