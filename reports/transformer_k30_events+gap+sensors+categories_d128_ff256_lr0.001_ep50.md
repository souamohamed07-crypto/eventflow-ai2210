# Transformer k=30

Full TRAIN inner split. Device: **mps**.

Inputs are the current event and up to k-1 earlier events within the same machine, left-padded with zero. Class IDs follow the fixed CLASSES order. The inner holdout is 15% of TRAIN machines (seed 2210); main validation is excluded from training and stopping. No test data is read.

Trainable parameters: GRU **24,298**; Transformer **277,882** (k=30).

Inputs: `events+gap+sensors+categories`. Settings: `{'inputs': 'events+gap+sensors+categories', 'model_options': {'numeric_dim': 18, 'category_sizes': [7, 4, 6, 5, 5]}, 'architecture': {'d_model': 128, 'layers': 2, 'heads': 4, 'ff': 256, 'dropout': 0.1}, 'k': 30, 'embedding': 128, 'heads': 4, 'feedforward': 256, 'layers': 2, 'dropout': 0.1, 'norm_first': True, 'batch_size': 1024, 'optimizer': 'AdamW', 'lr': 0.001, 'weight_decay': 0.01, 'gradient_clip': 1.0, 'gru_parameters': 24298, 'transformer_parameters': 277882, 'seed': 2210, 'inner_fraction': 0.15, 'patience': 2, 'max_epochs': 50, 'epochs_used': 18, 'best_epoch': 16, 'device': 'mps', 'smoke': False}`. Best epoch: 16. Training loss averages batch losses while weights change; inner-validation loss uses the weights at the end of each epoch. Patience is 2 epochs.

| Model | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy |
| --- | ---: | ---: | ---: | ---: |
| Transformer k=30 | 1.490053 | 1.419208 | 0.515373 | 0.537416 |
| GRU k=30 (full reference) | 1.522296 | 1.455821 | 0.505931 | 0.535502 |
| Events-only trees k=30 | 1.585985 | 1.501982 | 0.493923 | — |

Tree and GRU scores are supplied full-validation references; smoke uses fewer machines.

![Training loss](figures/transformer_training_k30_events+gap+sensors+categories_d128_ff256_lr0.001_ep50.png)

Conclusion:

The best inner-validation epoch was 16 of 18 on mps.<br>
VAL-ALL loss is 1.490053, lower than the k=30 tree reference.<br>
VAL-TESTLIKE loss is 1.419208; its accuracy is 0.537416.<br>
Selection used only inner validation; main validation was scored after restoring best weights.
