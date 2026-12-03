# GRU k=30

Full TRAIN inner split. Device: **mps**.

Inputs are the current event and up to k-1 earlier events within the same machine, left-padded with zero. Class IDs follow the fixed CLASSES order. The inner holdout is 15% of TRAIN machines (seed 2210); main validation is excluded from training and stopping. No test data is read.

Inputs: `events+gap+sensors+categories+timesince`. Settings: `{'parameters': 29674, 'inputs': 'events+gap+sensors+categories+timesince', 'model_options': {'numeric_dim': 46, 'category_sizes': [7, 4, 6, 5, 5]}, 'architecture': {'embedding': 16, 'hidden': 64, 'layers': 1, 'dropout': 0.0}, 'k': 30, 'embedding': 16, 'hidden': 64, 'layers': 1, 'dropout': 0.0, 'batch_size': 1024, 'optimizer': 'Adam', 'lr': 0.001, 'seed': 2210, 'inner_fraction': 0.15, 'patience': 2, 'max_epochs': 50, 'epochs_used': 32, 'best_epoch': 30, 'device': 'mps', 'smoke': False}`. Best epoch: 30. Training loss averages batch losses while weights change; inner-validation loss uses the weights at the end of each epoch. Patience is 2 epochs.

| Model | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy |
| --- | ---: | ---: | ---: | ---: |
| GRU k=30 | 1.482631 | 1.409706 | 0.516017 | 0.548325 |
| Events-only trees k=30 | 1.585985 | 1.501982 | 0.493923 | — |

Tree scores are the supplied full-validation reference; smoke uses fewer machines.

![Training loss](figures/gru_training_k30_events+gap+sensors+categories+timesince_ep50.png)

Conclusion:

The best inner-validation epoch was 30 of 32 on mps.<br>
VAL-ALL loss is 1.482631, lower than the k=30 tree reference.<br>
VAL-TESTLIKE loss is 1.409706; its accuracy is 0.548325.<br>
Selection used only inner validation; main validation was scored after restoring best weights.
