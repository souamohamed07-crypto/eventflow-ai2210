# EventFlow

AI2210 Deep Learning group project. Predict the next machine event as probabilities over 14 event classes, using the machine's observed history. The primary metric is multiclass log loss.

## Setup

Create the project environment with Python 3.13 and the pinned requirements.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Keep the original course CSVs in the git-ignored `data/` directory, or set `EVENTFLOW_DATA_DIR` to the directory that contains them. Validation reproduction uses `eventflow_train.csv` and the checked-in split files. Run `.venv/bin/python -m pytest -q` to verify the environment.

## Reproduce the validation results

Run from a dedicated worktree so the regenerated reports, checkpoints and appended experiment rows are easy to review.

```sh
bash scripts/reproduce.sh
```

The script runs EDA and baselines in validation-only mode, then regenerates the trees, deep-model experiments, generation study and analysis. It checks for the Mac GPU before deep training. The CPU commands and approximate runtimes are documented in the script. The final test section is commented out until approval.

The fixed 80/20 split (seed 2210) assigns whole machines to TRAIN or validation. VAL-ALL includes every position with an observed next event. VAL-TESTLIKE includes the stored prefix endpoints. Deep-model stopping, hyperparameter tuning, calibration and ensemble weighting use their designated inner validation machines.

## Validation results

Each row pairs the VAL-ALL and VAL-TESTLIKE results from the same run. The best individual model rows use the lowest recorded VAL-ALL for that model family. The ensemble weight was chosen on INNER-VAL.

<!-- Validation results -->
| Model | Configuration | VAL-ALL | VAL-TESTLIKE |
| --- | --- | ---: | ---: |
| Uniform | Uniform over 14 events | 2.639 | 2.639 |
| Transition table | Previous event, α=10 | 1.839 | 1.739 |
| Template logistic regression | Current row | 1.791 | 1.696 |
| Tuned trees | Last 30 events, time and current-row features | 1.526 | 1.448 |
| GRU | events + gap + sensors + categories (k=30), hidden 64, layers 1, LR 0.001 | 1.481 | 1.404 |
| Transformer | events + gap + sensors + categories (k=30), width 128, FF 256 | 1.489 | 1.423 |
| GRU + Transformer | 60% GRU and 40% Transformer | 1.475 | 1.400 |
<!-- End validation results -->

Final test results are TBD.

## Project layout

- `src/eventflow/` contains data access, feature construction, models and diagnostics.
- `scripts/` contains the experiment and reproduction entry points.
- `splits/` contains the checked-in machine splits and validation prefix cuts.
- `results/experiments.csv` records experiment settings and scores. `reports/` contains the write-ups and figures.
- `models/`, `predictions/` and `data/` are git-ignored. `tests/` contains verification tests.

## AI use

Claude assisted with planning, experiment design decisions and review. Codex wrote code, ran experiments and verified outputs. The team trained the models from scratch, with no pretrained weights or external data.
