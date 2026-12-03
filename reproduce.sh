#!/usr/bin/env bash
# Execute from a dedicated worktree with the original data and the pinned environment.
# Commands run in sequence because multiple scripts append to results/experiments.csv.
set -euo pipefail
cd "$(dirname "$0")"
python=.venv/bin/python
if [[ "${1:-}" = --help ]]; then
    printf 'Usage: ./reproduce.sh
Runs the validation workflow with the existing Python environment and data.
'
    exit 0
fi

# CPU, about 2–5 minutes. Reuse the saved split and prefix cuts.
"$python" scripts/01_eda.py --validation-only
"$python" scripts/02_baselines.py --validation-only

# CPU feature studies. The tree fits take several minutes each.
"$python" scripts/03_imputation.py
"$python" scripts/04a_last_events.py
"$python" scripts/04b_history_counts.py
"$python" scripts/04c_time_features.py

# CPU. Event-order sweep 10–30 min, tuning about 70 min, frozen feature tests about 35 min.
"$python" scripts/04d_event_order.py --k 1 3 5 10 20 30 50 100
"$python" scripts/04e_row_columns.py
"$python" scripts/05_tune_trees.py
"$python" scripts/04f_trees_final.py

# Deep training uses MPS or CUDA when available and falls back to CPU.
# Allow more time if the printed device is CPU.

# B-009/B-010 events-only histories and longer training. About 50–70 min total.
"$python" scripts/06_train_gru.py --k 30 --max-epochs 15 --inputs events
"$python" scripts/06_train_gru.py --k 60 --max-epochs 15 --inputs events
"$python" scripts/06_train_gru.py --k 100 --max-epochs 15 --inputs events
"$python" scripts/07_train_transformer.py --k 30 --max-epochs 15 --inputs events
"$python" scripts/06_train_gru.py --k 30 --max-epochs 50 --inputs events
"$python" scripts/07_train_transformer.py --k 30 --max-epochs 50 --inputs events

# B-011 per-event input ablations. About 75–100 min when run in sequence.
for inputs in gap gap,sensors gap,sensors,categories; do
    "$python" scripts/06_train_gru.py --k 30 --max-epochs 50 --inputs "$inputs"
    "$python" scripts/07_train_transformer.py --k 30 --max-epochs 50 --inputs "$inputs"
done

# B-012 tuning. About 105–135 min in sequence, depending on early stopping.
"$python" scripts/06_train_gru.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --hidden 128
"$python" scripts/06_train_gru.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --layers 2 --dropout 0.1
"$python" scripts/06_train_gru.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --lr 2e-3
"$python" scripts/07_train_transformer.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --lr 1e-3
"$python" scripts/07_train_transformer.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --dropout 0.0
"$python" scripts/07_train_transformer.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --d-model 128 --ff 256
"$python" scripts/07_train_transformer.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --d-model 128 --ff 256 --lr 1e-3

# B-016 per-step time-since input and B-020 controlled GRU comparisons.
"$python" scripts/06_train_gru.py --k 30 --max-epochs 50 --inputs gap,sensors,categories,timesince
"$python" scripts/07_train_transformer.py --k 30 --max-epochs 50 --inputs gap,sensors,categories,timesince --d-model 128 --ff 256
for inputs in sensors,categories gap,categories; do
    "$python" scripts/06_train_gru.py --k 30 --max-epochs 50 --inputs "$inputs"
done
for width in 10 20 50; do
    "$python" scripts/06_train_gru.py --k "$width" --max-epochs 50 --inputs gap,sensors,categories
done

# CPU, about 1–5 min. Run the studies with the matching generated checkpoints.
"$python" scripts/11_generation.py --checkpoint models/gru_k30_events_ep50.pt
"$python" scripts/09_error_analysis_calibration.py \
    --tree-inner-ids splits/inner_val_ids.csv \
    --gru-checkpoint models/gru_k30_events+gap+sensors+categories_ep50.pt \
    --transformer-checkpoint models/transformer_k30_events+gap+sensors_ep50.pt

# CPU. Fit the separate inner-train T2 reference and compare probability blends.
"$python" scripts/08b_ensemble3.py --gru-checkpoint models/gru_k30_events+gap+sensors+categories_ep50.pt
"$python" scripts/08b_ensemble3.py --deep-version b016-transformer --gru-checkpoint models/gru_k30_events+gap+sensors+categories_ep50.pt

# Five-fold comparison. Trees take about 70 min. Deep models take about 80–105 min each on MPS.
for model in trees gru transformer; do
    for fold in 0 1 2 3 4; do
        "$python" scripts/10a_cv_run.py --model "$model" --fold "$fold"
    done
done
"$python" scripts/10b_cv_summary.py
"$python" scripts/12_summary.py

# FINAL TEST EVALUATION: run once, after model selection, with Soua's approval
# The earlier baseline test losses are already recorded in B-001; skip rerunning them.
# Copy the exact approved B-011 GRU and B-016 Transformer checkpoints to models/.
# "$python" scripts/13_final_test.py --prepare-tree
# "$python" scripts/13_final_test.py
