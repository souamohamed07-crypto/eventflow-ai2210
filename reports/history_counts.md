# History counts experiment

Log loss (lower is better), using the saved machine split. Changes are signed loss differences from R0; negative is better.

| Run | Features | VAL-ALL | VAL-TESTLIKE | Change vs base (all / testlike) | Training time (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| R0 | base k=3 | 1.688441 | 1.606823 | +0.000000 / +0.000000 | 83.59 |
| R1 | base k=3 + run_length | 1.699903 | 1.619228 | +0.011463 / +0.012405 | 86.34 |
| R2 | base k=3 + run_length + counts N=5 | 1.679213 | 1.597467 | -0.009227 / -0.009356 | 112.10 |
| R3 | base k=3 + run_length + counts N=10 | 1.643643 | 1.548199 | -0.044798 / -0.058624 | 114.15 |
| R4 | base k=3 + run_length + counts N=20 | 1.608653 | 1.539129 | -0.079788 / -0.067694 | 117.77 |
| R5 | base k=3 + run_length + counts N=50 | 1.646516 | 1.571306 | -0.041925 / -0.035517 | 115.90 |
| R6 | base k=3 + counts N=20 | 1.598118 | 1.523103 | -0.090322 / -0.083720 | 132.85 |

Fixed settings in all seven runs: `{'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 31, 'early_stopping': False, 'random_state': 2210, 'categorical_features': 'from_dtype'}`. The base is the B-003 template current row plus event_lag_1 and event_lag_2. SensorImputer C and category vocabularies are fitted on TRAIN only. Counts include the current row and reset at sequence boundaries. N is chosen on VAL-ALL among R2–R5 only; no test data is read.

Total runtime: 800.00 seconds; training times measure model.fit only.

Conclusion:

Run length does not help on VAL-ALL (+0.011463); its VAL-TESTLIKE change is +0.012405.  
The best count window with run length is N=20 by VAL-ALL (1.608653; VAL-TESTLIKE 1.539129).  
The gain does not keep growing as N increases from 5 to 50 on VAL-ALL.  
Removing run length at N=20 changes loss by -0.010535 on VAL-ALL and -0.016026 on VAL-TESTLIKE.
