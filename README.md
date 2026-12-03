# EventFlow

AI2210 Deep Learning group project by group KMA.  
EventFlow predicts the next event in a machine’s history across 14 classes.  
We compare a boosted-tree model, a GRU, a Transformer, and a fixed probability ensemble using multiclass log loss.

## Setup

Use Python 3.13 and the pinned dependencies.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Put the original course CSVs in the git-ignored `data/` directory or set `EVENTFLOW_DATA_DIR` to their directory. The validation workflow uses `eventflow_train.csv` and the checked-in machine splits and prefix cuts. The held-out test CSVs are reserved for the final test-evaluation block.

## Reproduce validation

Run from a dedicated worktree with the data available.

```sh
./reproduce.sh
.venv/bin/python -m pytest -q
```

EDA, baseline fitting, tree experiments, and analyses run on CPU. Baselines and EDA take a few minutes. Tree tuning takes about 70 minutes, and the final tree feature comparison takes about 35 minutes. Scripts 06, 07, and the deep-model jobs in 10a use MPS or CUDA when available and fall back to CPU. Budget 10–30 minutes per deep run on a GPU, and roughly 80–105 minutes for each five-fold deep-model chain on the project Mac. A complete sequential reproduction takes several hours. CPU-only deep training takes longer. The generation study and saved-checkpoint analyses run on CPU.

`VAL-ALL` scores every observed next-event target. `VAL-TESTLIKE` scores saved prefix endpoints. Whole machines stay together throughout the five-fold comparison. Each deep fold uses an inner holdout for early stopping, and the ensemble keeps its 60/40 weighting fixed. The reproduction script keeps the final test-evaluation block commented and separate.

## Grader’s map

| Report section | Script | Output | Key result |
| --- | --- | --- | --- |
| Data and EDA | [01](scripts/01_eda.py) | [EDA summary](reports/eda_summary.md) | 6,500 training machines, 14 event classes |
| Validation | [10a](scripts/10a_cv_run.py) | [Machine folds](splits/cv5_folds.csv), [saved prefix cuts](splits/testlike_cuts.csv) | Five folds of 1,300 machines |
| Baselines | [02](scripts/02_baselines.py) | [Baseline results](reports/baseline_summary.md) | Logistic regression 1.791 VAL-ALL |
| Features | [03](scripts/03_imputation.py), [04a](scripts/04a_last_events.py), [04b](scripts/04b_history_counts.py), [04c](scripts/04c_time_features.py), [04d](scripts/04d_event_order.py), [04e](scripts/04e_row_columns.py), [04f](scripts/04f_trees_final.py) | [Imputation](reports/imputation.md), [event order](reports/event_order.md), [tree features](reports/trees_final.md) | Tuned trees with time and row inputs 1.526 VAL-ALL |
| Tree tuning | [05](scripts/05_tune_trees.py) | [Search and selected settings](reports/tuning_trees.md) | Tuned events-only trees 1.567 VAL-ALL |
| GRU | [06](scripts/06_train_gru.py) | [Events-only GRU, up to 50 epochs](reports/gru_k30_e50.md) | 1.515 VAL-ALL |
| Transformer | [07](scripts/07_train_transformer.py) | [Events-only Transformer, up to 50 epochs](reports/transformer_k30_e50.md) | 1.533 VAL-ALL |
| Deep-model inputs | [06](scripts/06_train_gru.py), [07](scripts/07_train_transformer.py) | [GRU with event features](reports/gru_k30_events+gap+sensors+categories.md), [Transformer with time-since inputs](reports/transformer_k30_events+gap+sensors+categories+timesince_d128_ff256_ep50.md) | GRU 1.481 and Transformer 1.486 VAL-ALL |
| Deep-model tuning | [06](scripts/06_train_gru.py), [07](scripts/07_train_transformer.py) | [Wide Transformer](reports/transformer_k30_events+gap+sensors+categories_d128_ff256_ep50.md), [experiment ledger](results/experiments.csv) | Wide Transformer 1.487 inner-validation |
| Ablations | [06](scripts/06_train_gru.py) | [Controlled GRU comparisons](reports/ablations.md) | 30 events performed best |
| Error analysis and calibration | [09](scripts/09_error_analysis_calibration.py) | [Error analysis](reports/error_analysis.md), [calibration](reports/calibration.md) | GRU ECE 0.404% before scaling |
| Ensemble | [08a](scripts/08a_ensemble.py), [08b](scripts/08b_ensemble3.py) | [Two-model blend](reports/ensemble.md), [latest pair and triple comparison](reports/ensemble3_b016-transformer.md) | 60/40 deep-model pair 1.472 VAL-ALL |
| Five-fold comparison | [10a](scripts/10a_cv_run.py), [10b](scripts/10b_cv_summary.py) | [Five-fold report](reports/cv5.md), [fold metrics](results/cv5_folds.csv) | Ensemble 1.468 ± 0.001 VAL-ALL |
| Generation | [11](scripts/11_generation.py) | [Rollouts and diagnostics](reports/generation.md) | GRU trigram JS 0.031 at temperature 1.0 |

The milestone table and figure can be rebuilt from their recorded scores and source commits. [Summary script](scripts/12_summary.py) · [Milestone report](reports/summary.md)

## Final validation and test comparison

Validation values use the mean ± sample standard deviation across five machine-grouped folds. Test values are from the single holdout evaluation. Lower log loss is better.

| Model | VAL-ALL loss | VAL-TESTLIKE loss | Test loss | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| 60% GRU + 40% Transformer | **1.468 ± 0.001** | **1.427 ± 0.019** | **1.449** | **56.111%** |
| GRU | 1.478 ± 0.002 | 1.438 ± 0.020 | 1.466 | 55.889% |
| Transformer | 1.484 ± 0.002 | 1.440 ± 0.020 | 1.456 | 55.667% |
| Tuned trees | 1.524 ± 0.003 | 1.479 ± 0.018 | 1.473 | 55.444% |

The ensemble was selected before the holdout evaluation. See the [final test report](reports/final_test.md) for the comparison rows.

## AI use
We used Claude (planning, experiment design, result analysis) and Codex
(writing the code in src/, scripts/ and tests/, and running experiments),
as permitted by the course policy. Design decisions and model choices were
ours. All models were trained from scratch on the course data.

## Project layout

```text
.
├── README.md
├── reproduce.sh
├── requirements.txt
├── scripts/                  # numbered experiment and analysis entry points
├── src/eventflow/            # models, features, splits, and shared metrics
├── splits/                  # checked-in machine IDs and validation prefix cuts
├── results/
│   ├── experiments.csv       # experiment ledger
│   ├── cv5_folds.csv         # per-fold model scores
│   ├── model_progress.csv   # scored milestones and source commits
│   └── logs/                # raw run logs and archived smoke outputs
├── reports/
│   └── figures/
├── tests/
├── _old/                    # archived course starter notebook
└── data/                    # local course CSVs, git-ignored
```

`.venv/`, `models/`, `predictions/`, and generated caches are local and git-ignored.
