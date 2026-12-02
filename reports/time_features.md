# Time features experiment

Saved machine split; loss is lower-is-better, accuracy is the top-1 share. Change vs base is signed log loss (all / testlike).

| Run | Features | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy | Change vs base | Fit time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 | base | 1.598118 | 1.523103 | 0.491017 | 0.517512 | +0.000000 / +0.000000 | 134.10 |
| T1 | base + recent gaps | 1.593556 | 1.515193 | 0.491349 | 0.519809 | -0.004562 / -0.007910 | 138.71 |
| T2 | base + time-since | 1.575920 | 1.517989 | 0.497241 | 0.524593 | -0.022198 / -0.005114 | 155.67 |
| T3 | base + both | 1.575642 | 1.487388 | 0.498673 | 0.525359 | -0.022476 / -0.035715 | 156.01 |

Fixed model settings: `{'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 31, 'early_stopping': False, 'random_state': 2210, 'categorical_features': 'from_dtype'}`. Base = template current row with SensorImputer C, two event lags and 14 count_20 columns; no run length. Medians and category vocabularies are fitted on TRAIN only. No test data is read.

Gaps use the numeric timestamp unit. The rolling window contains the last 20 per-event incoming gaps, including the current gap; missing machine-start gaps are ignored. Time-since includes the current event (zero for its type) and leaves unobserved types as NaN. All histories reset at machine boundaries and use only observed rows.

Total runtime: 610.08 seconds; fit time measures model.fit only.

Conclusion:

Adding recent gaps improves VAL-ALL loss (-0.004562); VAL-TESTLIKE changes by -0.007910.  
Adding time-since improves VAL-ALL loss (-0.022198); VAL-TESTLIKE changes by -0.005114.  
Adding both improves VAL-ALL loss (-0.022476); VAL-TESTLIKE changes by -0.035715.  
The lowest VAL-ALL loss is T3 (base + both): 1.575642, a change of -0.022476 from base.
