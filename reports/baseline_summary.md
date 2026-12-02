# Baseline results

| Model | VAL-ALL | VAL-TESTLIKE | Test |
| --- | ---: | ---: | ---: |
| uniform | 2.639057 | 2.639057 | 2.639057 |
| transition | 1.838629 | 1.738609 | 1.807143 |
| logistic | 1.790722 | 1.695996 | 1.752499 |

Runtime: 28.87 seconds.

Reference test losses: uniform 2.64, transition 1.81, logistic 1.75.
All validation scores use the fixed machine split; final models use all training sequences.
All test losses reproduce the course references within 0.05; no gap requires explanation.
The supplied numerical stack emitted matmul RuntimeWarnings and an unknown iprint solver-option warning. All scored probabilities were explicitly checked for finiteness, nonnegativity, shape and normalization.
