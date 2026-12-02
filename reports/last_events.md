# Last-events experiment

Log loss (lower is better), fixed saved machine split. Only k changes; k includes the current event.

| k | VAL-ALL | VAL-TESTLIKE | Training time (s) |
| --- | ---: | ---: | ---: |
| 1 | 1.802155 | 1.710400 | 106.84 |
| 2 | 1.736976 | 1.634188 | 97.99 |
| 3 | 1.688441 | 1.606823 | 93.50 |

Logistic-regression baseline (B-001/B-002 reference): VAL-ALL **1.7907**, VAL-TESTLIKE **1.6960**.

Fixed settings for every k: `{'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 31, 'early_stopping': False, 'random_state': 2210, 'categorical_features': 'from_dtype'}`. SensorImputer C and category vocabularies are fitted on TRAIN examples only. Features are the template current row (including severity) and k-1 event-type lags. VAL-TESTLIKE uses only observations within each prefix; no test data is read or evaluated.

Total runtime: 315.06 seconds; training times measure model.fit only.

Conclusion:

Adding one earlier event changes VAL-ALL loss by -0.065179 and VAL-TESTLIKE by -0.076212 versus k=1.  
Adding two earlier events changes VAL-ALL loss by -0.113715 and VAL-TESTLIKE by -0.103577 versus k=1.  
These results measure history gains for one fixed model and split; negative changes mean better predictions.
