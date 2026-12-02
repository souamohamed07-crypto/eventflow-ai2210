# Event order experiment

Fixed saved machine split; log loss is lower-is-better and accuracy is the top-1 share. k includes the current event.

| k | Number of features | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy | Fit time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1.838633 | 1.738418 | 0.419866 | 0.457990 | 46.88 |
| 3 | 3 | 1.692675 | 1.612545 | 0.469791 | 0.500478 | 80.25 |
| 5 | 5 | 1.653221 | 1.575866 | 0.477493 | 0.512919 | 83.76 |
| 10 | 10 | 1.621706 | 1.548854 | 0.485067 | 0.514067 | 77.00 |
| 20 | 20 | 1.602903 | 1.532074 | 0.491042 | 0.517895 | 103.46 |

Transition-table baseline (reference only): VAL-ALL loss **1.838629**, VAL-TESTLIKE loss **1.738609**. k=1 uses the same input identity with a different estimator.

Identical model settings for all five runs: `{'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 31, 'early_stopping': False, 'random_state': 2210, 'categorical_features': 'from_dtype'}`. Every training-split example is used. The only inputs are categorical event_type and event_lag_1 through event_lag_{k-1}; machine starts are padded with NONE. Category vocabularies are fitted on TRAIN only. VAL-TESTLIKE lag values use only the observed prefix within the machine. No test data is read or evaluated.

Total runtime: 423.23 seconds; fit times measure model.fit only.

Conclusion:

From k=1 to k=3, loss changes by -0.145959 on VAL-ALL and -0.125873 on VAL-TESTLIKE.  
From k=3 to k=5, the changes are -0.039453 and -0.036680, respectively.  
From k=5 to k=10 the changes are -0.031515 and -0.027012; from k=10 to k=20 they are -0.018803 and -0.016780.  
The lowest VAL-ALL loss is at k=20; these results describe shrinking gains but no clear plateau through k=20, suggesting event identities more than ten events back still help this fixed model on this split.
