# GRU and Transformer probability ensemble

The GRU uses gap, sensors and categories. The Transformer uses gap and sensors. Weights were selected on the saved deep-model INNER-VAL machines by multiclass log loss. Tuned trees were refitted on their full training split and are excluded from this evaluation.

Inner split check. Deep INNER-VAL has 780 machines. Tree INNER-VAL has 780. They share 780 machine IDs and match exactly.

## Main validation results

| Model | GRU weight | VAL-ALL loss | VAL-TESTLIKE loss |
| --- | --- | --- | --- |
| GRU | 1.000000 | 1.481304 | 1.403923 |
| Transformer | 0.000000 | 1.494272 | 1.423056 |
| Equal average | 0.500000 | 1.475502 | 1.400993 |
| Selected average | 0.600000 | 1.474748 | 1.399666 |

## Inner-validation weight grid

| GRU weight | INNER-VAL loss |
| --- | --- |
| 0.000000 | 1.492918 |
| 0.100000 | 1.486570 |
| 0.200000 | 1.481759 |
| 0.300000 | 1.478121 |
| 0.400000 | 1.475499 |
| 0.500000 | 1.473808 |
| 0.600000 | 1.473011 |
| 0.700000 | 1.473102 |
| 0.800000 | 1.474116 |
| 0.900000 | 1.476141 |
| 1.000000 | 1.479431 |

## Diversity

Correlation is Pearson correlation of the paired per-row true-class log losses.

| Split | Top-prediction disagreement | Log-loss correlation |
| --- | --- | --- |
| inner_val | 0.149417 | 0.966538 |
| val_all | 0.147051 | 0.966874 |
| val_testlike | 0.132057 | 0.966798 |
