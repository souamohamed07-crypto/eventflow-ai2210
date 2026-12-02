# Event order experiment

Fixed saved machine split; log loss is lower-is-better and accuracy is the top-1 share. k includes the current event.

| k | Number of features | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy | Fit time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1.838633 | 1.738418 | 0.419866 | 0.457990 | 46.88 |
| 3 | 3 | 1.692675 | 1.612545 | 0.469791 | 0.500478 | 80.25 |
| 5 | 5 | 1.653221 | 1.575866 | 0.477493 | 0.512919 | 83.76 |
| 10 | 10 | 1.621706 | 1.548854 | 0.485067 | 0.514067 | 77.00 |
| 20 | 20 | 1.602903 | 1.532074 | 0.491042 | 0.517895 | 103.46 |
| 30 | 30 | 1.585985 | 1.501982 | 0.493923 | 0.522679 | 119.30 |
| 50 | 50 | 1.592904 | 1.512133 | 0.494920 | 0.523254 | 148.95 |
| 100 | 100 | 1.593770 | 1.535045 | 0.494015 | 0.522679 | 202.93 |

Transition-table baseline (reference only): VAL-ALL loss **1.838629**, VAL-TESTLIKE loss **1.738609**. k=1 uses the same input identity with a different estimator.

Identical model settings for all 8 runs: `{'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 31, 'early_stopping': False, 'random_state': 2210, 'categorical_features': 'from_dtype'}`. Every training-split example is used. The only inputs are categorical event_type and event_lag_1 through event_lag_{k-1}; machine starts are padded with NONE. Category vocabularies are fitted on TRAIN only. VAL-TESTLIKE lag values use only the observed prefix within the machine. No test data is read or evaluated.

Latest run (k=30, 50, 100): 520.05 seconds for data preparation, fitting and scoring; fit times measure model.fit only. Earlier results are reused from results/experiments.csv.

![VAL-ALL log loss against history length](figures/event_order.png)

Conclusion:

Loss falls sharply with a few earlier events and then improves more slowly.<br>
The lowest VAL-ALL loss is 1.585985 at k=30; k=100 gives 1.593770.<br>
Gains level off around k=30; the longer histories tested do not improve VAL-ALL loss further.<br>
Start deep sequence models with about 30 events and validate longer windows separately, since their useful history may differ.
