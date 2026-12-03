# Final test evaluation

| Model | Role | Five-fold VAL-ALL mean | Five-fold VAL-TESTLIKE mean | Test log loss | Test accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| 60% GRU + 40% Transformer | Final result | 1.467934 | 1.426554 | 1.449339 | 56.111% |
| GRU | Reported, not used for selection | 1.478082 | 1.437957 | 1.466182 | 55.889% |
| Transformer | Reported, not used for selection | 1.483751 | 1.440017 | 1.455694 | 55.667% |
| Tuned trees | Reported, not used for selection | 1.524135 | 1.478619 | 1.473251 | 55.444% |
| Uniform | B-001 reference | — | — | 2.639057 | — |
| Transition table | B-001 reference | — | — | 1.807143 | — |
| Template logistic regression | B-001 reference | — | — | 1.752499 | — |

The final score uses a fixed 60/40 blend of the original GRU and time-since Transformer checkpoints.
Each machine contributes one prediction from its observed prefix, using the neural preprocessing saved during training.
The B-001 baseline losses are historical references without recorded test accuracy or five-fold means.
