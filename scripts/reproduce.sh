#!/usr/bin/env bash
# Execute from a dedicated worktree with the original data and the pinned environment.
# Commands run in sequence because multiple scripts append to results/experiments.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
python=.venv/bin/python

# CPU, about 2–5 minutes. Reuse the saved split and prefix cuts.
"$python" scripts/eda.py --validation-only
"$python" scripts/baselines.py --validation-only

# CPU. Event-order sweep 10–30 min, tuning about 70 min, frozen feature tests about 35 min.
"$python" scripts/event_order_experiment.py --k 1 3 5 10 20 30 50 100
"$python" scripts/tune_trees.py
"$python" scripts/final_trees.py

# GPU for all deep training. Fail before training if Apple Metal is unavailable.
"$python" -c 'import torch; assert torch.backends.mps.is_available(), "Deep training requires the Mac GPU"'

# B-009/B-010 events-only histories and longer training. About 50–70 min total.
"$python" scripts/train_gru.py --k 30 --max-epochs 15 --inputs events
"$python" scripts/train_gru.py --k 60 --max-epochs 15 --inputs events
"$python" scripts/train_gru.py --k 100 --max-epochs 15 --inputs events
"$python" scripts/train_transformer.py --k 30 --max-epochs 15 --inputs events
"$python" scripts/train_gru.py --k 30 --max-epochs 50 --inputs events
"$python" scripts/train_transformer.py --k 30 --max-epochs 50 --inputs events

# B-011 per-event input ablations. About 75–100 min when run in sequence.
for inputs in gap gap,sensors gap,sensors,categories; do
    "$python" scripts/train_gru.py --k 30 --max-epochs 50 --inputs "$inputs"
    "$python" scripts/train_transformer.py --k 30 --max-epochs 50 --inputs "$inputs"
done

# B-012 tuning. About 105–135 min in sequence, depending on early stopping.
"$python" scripts/train_gru.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --hidden 128
"$python" scripts/train_gru.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --layers 2 --dropout 0.1
"$python" scripts/train_gru.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --lr 2e-3
"$python" scripts/train_transformer.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --lr 1e-3
"$python" scripts/train_transformer.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --dropout 0.0
"$python" scripts/train_transformer.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --d-model 128 --ff 256
"$python" scripts/train_transformer.py --k 30 --max-epochs 50 --inputs gap,sensors,categories --d-model 128 --ff 256 --lr 1e-3

# CPU, about 1–5 min. Run the studies with the matching generated checkpoints.
"$python" scripts/generation_study.py --checkpoint models/gru_k30_events_ep50.pt
"$python" scripts/analyze_predictions.py \
    --tree-inner-ids splits/inner_val_ids.csv \
    --gru-checkpoint models/gru_k30_events+gap+sensors+categories_ep50.pt \
    --transformer-checkpoint models/transformer_k30_events+gap+sensors_ep50.pt

# FINAL TEST EVALUATION: run once, after model selection, with Soua's approval
# Baseline sanity check against the course reference numbers:
# "$python" scripts/baselines.py
# Final selected models' test evaluation: TBD.
