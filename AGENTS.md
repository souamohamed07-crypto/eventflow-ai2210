# AGENTS.md — EventFlow (AI2210 group project)

- Task: next-event prediction (14 classes) from machine event histories; metric: multiclass log loss.
- Data lives in `data/` (git-ignored). Never edit, move or commit it. Path can be overridden with `EVENTFLOW_DATA_DIR`.
- Never train, tune or select models on `eventflow_test.csv` / `eventflow_test_labels.csv`. Read test labels only in the final evaluation function.
- Fit any learned preprocessing on the training split only. Never use future events in a prediction.
- No pretrained models, embeddings or external data.
- Keep code simple and commented (explain why). A student must explain every line in an oral exam.
- Use the `uv` environment (Python 3.12). Log every experiment to `results/experiments.csv`.
- Stop and report if you find changes you did not make. Never push, never force, never delete files (move unused ones to `_old/`).
