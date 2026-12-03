# Controlled GRU comparisons

All five new runs used the default GRU settings, the same machine split, and a 50-epoch cap with inner-validation early stopping. Full and no-categories references come from B-011. Events only comes from the longer B-010 run. Deltas are relative to the full k=30 model on VAL-ALL.

| Variant | Per-event inputs | History | Inner-val | Val-all | Val-testlike | Val-all accuracy | Δ vs full |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full model | gap + sensors + categories | 30 | 1.479431 | 1.481304 | 1.403923 | 51.582% | +0.000000 |
| No gap | sensors + categories | 30 | 1.500281 | 1.501893 | 1.430824 | 51.200% | +0.020589 |
| No sensors | gap + categories | 30 | 1.499365 | 1.500700 | 1.432219 | 50.949% | +0.019396 |
| No categories | gap + sensors | 30 | 1.481898 | 1.483412 | 1.414076 | 51.618% | +0.002108 |
| Events only | events | 30 | 1.514341 | 1.515271 | 1.447306 | 50.726% | +0.033967 |
| History 10 | gap + sensors + categories | 10 | 1.576408 | 1.576922 | 1.499185 | 49.426% | +0.095618 |
| History 20 | gap + sensors + categories | 20 | 1.519786 | 1.521187 | 1.442999 | 50.488% | +0.039883 |
| History 50 | gap + sensors + categories | 50 | 1.498198 | 1.500868 | 1.432757 | 51.097% | +0.019564 |

## Conclusion

- Single-group removals, in order of VAL-ALL loss increase: gap +0.020589, sensors +0.019396, categories +0.002108.
- Events only increased VAL-ALL loss by 0.033967 relative to the full k=30 model.
- The best observed history by VAL-ALL among 10, 20, 30 and 50 was 30 events (loss 1.481304).
- These are fixed-split comparisons. Each run used its own inner-validation stopping epoch.
