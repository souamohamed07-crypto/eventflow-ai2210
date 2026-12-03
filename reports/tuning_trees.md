# Tree tuning on 30 events

Only event_type and event_lag_1 through event_lag_29 are used, categorically, with NONE at machine starts. All lags are causal. No test files are read. The saved outer validation machines are scored only after selecting the winning configuration.

Inner split: 4420 train machines and 780 validation machines (15%, rounded up), seed 2210. To target the approximately 40-minute budget, all 12 configurations use the same random 50% sample of inner-train machines (2210 machines, 408647 examples); all 143866 inner-validation examples are scored. The sample IDs are saved alongside the inner split IDs. Category vocabularies use only the machines actually fitted.

Random search samples without replacement, seed 2210, and always includes the untuned settings. Each fit runs 600 boosting iterations with early_stopping=False; staged probabilities select the best iteration among 25, 50, ..., 600. In multiclass boosting, each iteration contains one tree per class. All fits use categorical_features='from_dtype' and random_state=2210.

## Top 10 configurations

| Settings (remaining settings fixed above) | Iterations | Inner-val loss | Fit seconds |
| --- | ---: | ---: | ---: |
| `{"l2_regularization": 1, "learning_rate": 0.03, "max_features": 0.5, "max_leaf_nodes": 31, "min_samples_leaf": 100}` | 600 | 1.578888 | 212.18 |
| `{"l2_regularization": 0, "learning_rate": 0.03, "max_features": 0.5, "max_leaf_nodes": 63, "min_samples_leaf": 400}` | 350 | 1.579599 | 352.60 |
| `{"l2_regularization": 0, "learning_rate": 0.03, "max_features": 1.0, "max_leaf_nodes": 31, "min_samples_leaf": 400}` | 550 | 1.580954 | 219.25 |
| `{"l2_regularization": 0, "learning_rate": 0.03, "max_features": 1.0, "max_leaf_nodes": 31, "min_samples_leaf": 100}` | 575 | 1.581482 | 252.16 |
| `{"l2_regularization": 0, "learning_rate": 0.05, "max_features": 0.5, "max_leaf_nodes": 15, "min_samples_leaf": 400}` | 600 | 1.581739 | 134.28 |
| `{"l2_regularization": 0, "learning_rate": 0.03, "max_features": 1.0, "max_leaf_nodes": 63, "min_samples_leaf": 100}` | 350 | 1.583116 | 406.00 |
| `{"l2_regularization": 10, "learning_rate": 0.1, "max_features": 0.5, "max_leaf_nodes": 15, "min_samples_leaf": 100}` | 325 | 1.583716 | 195.10 |
| `{"l2_regularization": 0, "learning_rate": 0.05, "max_features": 1.0, "max_leaf_nodes": 63, "min_samples_leaf": 100}` | 200 | 1.586339 | 457.34 |
| `{"l2_regularization": 1, "learning_rate": 0.1, "max_features": 0.5, "max_leaf_nodes": 31, "min_samples_leaf": 100}` | 150 | 1.586707 | 214.32 |
| `{"l2_regularization": 1, "learning_rate": 0.1, "max_features": 1.0, "max_leaf_nodes": 63, "min_samples_leaf": 400}` | 100 | 1.590691 | 642.34 |

Winner changes versus untuned: l2_regularization: 0 → 1; learning_rate: 0.1 → 0.03; max_features: 1.0 → 0.5; min_samples_leaf: 20 → 100; max_iter: 200 → 600.

Final full-train settings: `{'max_iter': 600, 'early_stopping': False, 'random_state': 2210, 'categorical_features': 'from_dtype', 'l2_regularization': 1, 'learning_rate': 0.03, 'max_features': 0.5, 'max_leaf_nodes': 31, 'min_samples_leaf': 100}`. Full-train fit time: 379.10s. Total runtime including preparation, stage scoring, and final evaluation: 4266.76s (71.11 minutes).

## Final validation

| Model | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy |
| --- | ---: | ---: | ---: | ---: |
| Untuned (recorded B-006 reference) | 1.585985 | 1.501982 | 0.493923 | 0.522679 |
| Tuned | 1.567182 | 1.492513 | 0.496240 | 0.527081 |

## Conclusion

Tuning changed VAL-ALL loss by -0.018803 and VAL-TESTLIKE loss by -0.009469; negative means improvement.<br>
The winning settings changed l2_regularization: 0 → 1; learning_rate: 0.1 → 0.03; max_features: 1.0 → 0.5; min_samples_leaf: 20 → 100; max_iter: 200 → 600.<br>
Its best inner-validation loss was 1.578888 at 600 iterations; the 600-iteration boundary suggests more iterations might help.<br>
Random search changes several settings together, so it cannot isolate their individual effects; the half-machine tuning sample may also favor different regularization than full training.
