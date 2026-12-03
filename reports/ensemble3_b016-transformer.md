# Inner-validation selection for a tree and two deep models

The T2 trees use the B-015 settings, with the last 30 events, causal timing, and current-row inputs. They were fitted on the deep models’ inner-training machines. The deep checkpoint set is `b016-transformer`. All three models predict the same saved rows.

Weights were chosen only by INNER-VAL log loss, in increments of 0.1. The pair uses exactly two positive weights and the triple exactly three.

| Model | Tree weight | GRU weight | Transformer weight | INNER-VAL loss | VAL-ALL loss | VAL-TESTLIKE loss |
| --- | --- | --- | --- | --- | --- | --- |
| T2 trees | 1 | 0 | 0 | 1.527281 | 1.527912 | 1.448317 |
| GRU | 0 | 1 | 0 | 1.479431 | 1.481304 | 1.403923 |
| Transformer | 0 | 0 | 1 | 1.485893 | 1.486090 | 1.414212 |
| Best pair | 0.000000 | 0.600000 | 0.400000 | 1.470185 | 1.471512 | 1.396667 |
| Best triple | 0.100000 | 0.500000 | 0.400000 | 1.470425 | 1.471658 | 1.396458 |

On VAL-ALL, the trees and GRU disagree on **18.702%** of top guesses. The correlation of their per-example log losses is **0.946469**.

All scores are validation results. The held-out test CSVs were not used.
