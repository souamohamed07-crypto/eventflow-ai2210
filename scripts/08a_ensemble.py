"""Regenerate the two-model ensemble report from saved validation predictions."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np

analysis = import_module('09_error_analysis_calibration')
baseline_tools = import_module('02_baselines')
from eventflow.data import ROOT
from eventflow.predict import validate_predictions

SPLITS = ('inner_val', 'val_all', 'val_testlike')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, default=ROOT / 'predictions')
    args = parser.parse_args()

    targets = {split: np.load(args.predictions / f'{split}_targets.npy', allow_pickle=False)
               for split in SPLITS}
    models = {}
    for model in ('gru', 'transformer'):
        models[model] = {}
        for split in SPLITS:
            probabilities = np.load(args.predictions / f'{model}_{split}.npy', allow_pickle=False)
            validate_predictions(probabilities, targets[split])
            models[model][split] = probabilities

    deep = set(analysis.read_ids(ROOT / 'splits' / 'gru_inner_val_ids.csv'))
    trees = set(analysis.read_ids(ROOT / 'splits' / 'inner_val_ids.csv'))
    summary = (f'Deep and tree INNER-VAL share {len(deep & trees)} machines. '
               f'Their machine sets {"match exactly" if deep == trees else "differ"}.')
    weight, rows, _ = analysis.ensemble(models['gru'], models['transformer'], targets, summary,
                                        ROOT / 'reports' / 'ensemble.md')
    baseline_tools.append_run('deep_probability_ensemble', 'GRU + Transformer',
                              f'gru_weight={weight:.1f}', rows[-1][2:],
                              notes='Selected on inner validation; no test evaluation')


if __name__ == '__main__':
    main()
