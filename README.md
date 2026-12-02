# EventFlow

AI2210 group project: predict the next machine event as probabilities over 14 classes. The metric is multiclass log loss (lower is better). B-001 provides data loading, EDA, reproducible validation and three reference baselines. No external data or pretrained models are used.

## Setup

```sh
uv venv --python 3.13 .venv && uv pip install -r requirements.txt
```

The supplied environment already exists; the B-001 verification used it without installation or network access. Python 3.13 is explicitly required by this brief, superseding the older Python 3.12 instruction in AGENTS.md.

Keep the original CSVs in git-ignored `data/`, or set `EVENTFLOW_DATA_DIR` to their directory. Never modify the data or course notebook. No parquet cache is needed for these scripts.

## Run

From the project root:

```sh
.venv/bin/python scripts/eda.py
.venv/bin/python scripts/baselines.py
.venv/bin/python -m pytest -q
```

EDA regenerates [the numeric report](reports/eda_summary.md) and two supplementary figures in `reports/figures/`. Baselines regenerate [their summary](reports/baseline_summary.md). Both scripts append to `results/experiments.csv`; existing experiment rows are preserved. Smoothing candidates are logged as validation experiments, with no test scores. Selected models have a local validation row and a separate final-check row, so validation results survive a failed final refit.

The CSV loader sorts by sequence and event index. `src/eventflow/data.py` defines the one fixed alphabetical class order. Targets come from the next row within the same sequence; terminal rows are excluded. `evaluate_on_test` is the only function that reads test labels and aligns predictions to label-file sequence order. EDA calls it only for the explicitly required final label-frequency summary.

## Validation

An 80/20 GroupShuffleSplit with seed 2210 assigns 5,200 training and 1,300 validation machines. The small files in `splits/` are intended for version control and reused on every run. VAL-ALL contains every position with an observed following event. VAL-TESTLIKE has 5,225 cuts, with 3–5 distinct cuts per validation sequence. Prefix lengths are sampled from the empirical test-length distribution, conditioned on leaving a following event. Duplicate lengths are redrawn. A prefix length is a row count; the prefix ends immediately before its target. Current-row baselines use its last observed row, while future history models can use the full prefix.

Only training machines fit local preprocessing and models. The transition model selects additive smoothing alpha on VAL-ALL from `[0.01, 0.1, 1, 10, 100]` (selected: 10). Logistic regression reproduces the template: six categorical columns with most-frequent imputation and one-hot encoding, all remaining numeric measurements including severity with median imputation and standard scaling, excluding identifiers, event index and timestamp; `max_iter=400`. Final transition and logistic fits use all training sequences only after selection is complete. Test results must not guide subsequent selection.

## Reference results

| Model | VAL-ALL | VAL-TESTLIKE | Final test | Course test reference |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 2.639057 | 2.639057 | 2.639057 | ~2.64 |
| Transition, alpha=10 | 1.838629 | 1.738609 | 1.807143 | ~1.81 |
| Template logistic regression | 1.790722 | 1.695996 | 1.752499 | ~1.75 |

Both learned baselines are within 0.05 of the course references. VAL-TESTLIKE gives each machine 3–5 sampled positions instead of weighting every observed transition, so it measures a different distribution from VAL-ALL.

Verification runtimes are recorded in the generated reports. The supplied NumPy/scikit-learn/SciPy stack emits matrix-operation RuntimeWarnings and an unknown `iprint` solver-option warning. These remain visible: the runs complete, all probability tests require finite normalized values, and final scores reproduce the course references. No package or solver settings were changed to conceal the warnings. The initial pytest run also found an imported helper accidentally collected as a test; its import was namespaced, with assertions retained.

## AI use

Claude (planning, review) and Codex (code) were used. To be completed by the team with specific contributions, checks, limitations and the team's own understanding of every line before the oral examination.
