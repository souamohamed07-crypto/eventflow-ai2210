# Tuned trees with causal time and current-row features

We froze the B-008 tuned settings and fit each feature set on all TRAIN machines. VAL-TESTLIKE selects stored prefix endpoints after causal feature construction. Method C fills the 16 sensors from prior observed readings, with train-fitted event and global median fallbacks. The five current-row categories use vocabularies from TRAIN. No test data was read.

Settings: `{'max_iter': 600, 'early_stopping': False, 'random_state': 2210, 'categorical_features': 'from_dtype', 'l2_regularization': 1, 'learning_rate': 0.03, 'max_features': 0.5, 'max_leaf_nodes': 31, 'min_samples_leaf': 100}`.

| Run | Inputs | Features | Val-all loss | Val-testlike loss | Val-all accuracy | Val-testlike accuracy | Fit seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 | Last 30 events | 30 | 1.567182 | 1.492513 | 0.496240 | 0.527081 | 485.87 |
| T1 | T0 plus causal time features | 47 | 1.536894 | 1.459645 | 0.501858 | 0.536842 | 605.10 |
| T2 | T1 plus 22 current-row features | 69 | 1.526387 | 1.448089 | 0.506172 | 0.533206 | 805.08 |

## Conclusion

- T0 scored 1.567182 on VAL-ALL, a difference of -0.000000 from B-008.
- Time features changed VAL-ALL loss by -0.030288.
- Current-row columns changed it by -0.010507. T2 had the lowest VAL-ALL loss at 1.526387.
