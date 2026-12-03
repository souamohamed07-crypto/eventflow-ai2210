# Model progression on validation data

Lower log loss is better. The two losses in each row are paired from the same run. Accuracy is top-1 on VAL-ALL. Course baselines are marked in the figure. The three baseline accuracies were recalculated from the original validation fits, with both losses checked against the source commits. Ensemble accuracy was computed from the saved validation probabilities and the weights selected on INNER-VAL.

| Milestone | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | Source commit |
| --- | ---: | ---: | ---: | --- |
| Uniform guess | 2.639057 | 2.639057 | 5.057% | `0577e3b` |
| Transition table | 1.838629 | 1.738609 | 41.987% | `0577e3b` |
| Template logistic regression | 1.790722 | 1.695996 | 43.953% | `0577e3b` |
| Trees · 30 events | 1.585985 | 1.501982 | 49.392% | `145e45f` |
| Tuned trees · 30 events | 1.567182 | 1.492513 | 49.624% | `30ad573` |
| Tuned trees · time and current row | 1.526387 | 1.448089 | 50.617% | `b199b6d` |
| GRU · events only | 1.515271 | 1.447306 | 50.726% | `6486a02` |
| GRU · events + gap | 1.495206 | 1.422658 | 51.197% | `e95ea37` |
| GRU · + gap, sensors and categories | 1.481304 | 1.403923 | 51.582% | `e95ea37` |
| Transformer · events only | 1.532523 | 1.458740 | 50.282% | `6486a02` |
| Transformer · wide tuned | 1.488571 | 1.422810 | 51.573% | `40f43bc` |
| Ensemble · original deep pair | 1.474748 | 1.399666 | 51.881% | `422ae8d` |
| Ensemble · wide deep pair | 1.472769 | 1.400027 | 51.898% | `e747e70` |
| Ensemble · trees + deep pair | 1.472572 | 1.399480 | 51.926% | `e747e70` |

![Model progression on VAL-ALL](figures/model_progress.png)
