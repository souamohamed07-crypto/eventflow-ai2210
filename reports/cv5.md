# Machine-grouped five-fold comparison

All 6,500 training machines were assigned once to five shuffled folds (seed 2210). Deep model stopping used a separate 15% holdout from each training part. Settings were fixed for all folds. The ensemble applies 60% GRU and 40% time-since Transformer on matched held-out examples. Test-like cuts resample saved prefix lengths and have observed next events.

## Mean ± sample standard deviation across folds

| Model | Val-all loss | Val-testlike loss | Val-all accuracy | Val-testlike accuracy |
| --- | --- | --- | --- | --- |
| gru | 1.478082 ± 0.001860 | 1.437957 ± 0.020147 | 51.724% ± 0.094% | 53.838% ± 0.986% |
| transformer | 1.483751 ± 0.001851 | 1.440017 ± 0.019726 | 51.646% ± 0.113% | 53.866% ± 0.973% |
| trees | 1.524135 ± 0.002527 | 1.478619 ± 0.017998 | 50.611% ± 0.141% | 52.883% ± 0.882% |
| ensemble | 1.467934 ± 0.001365 | 1.426554 ± 0.019219 | 52.070% ± 0.101% | 54.143% ± 0.997% |

## Per-fold results

| Fold | Model | Best epoch | Val-all loss | Val-testlike loss | Val-all accuracy | Val-testlike accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | gru | 27 | 1.479920 | 1.403586 | 51.661% | 55.393% |
| 1 | gru | 20 | 1.478923 | 1.436955 | 51.823% | 54.183% |
| 2 | gru | 28 | 1.477024 | 1.451507 | 51.633% | 52.958% |
| 3 | gru | 19 | 1.475358 | 1.445745 | 51.828% | 53.152% |
| 4 | gru | 25 | 1.479184 | 1.451989 | 51.674% | 53.507% |
| 0 | transformer | 13 | 1.486108 | 1.408051 | 51.539% | 55.238% |
| 1 | transformer | 19 | 1.481762 | 1.435483 | 51.833% | 54.394% |
| 2 | transformer | 16 | 1.483040 | 1.455265 | 51.585% | 52.728% |
| 3 | transformer | 9 | 1.485271 | 1.455921 | 51.616% | 53.345% |
| 4 | transformer | 20 | 1.482572 | 1.445364 | 51.658% | 53.623% |
| 0 | trees | — | 1.526387 | 1.447532 | 50.617% | 54.351% |
| 1 | trees | — | 1.524192 | 1.479054 | 50.677% | 53.012% |
| 2 | trees | — | 1.524696 | 1.492094 | 50.474% | 52.499% |
| 3 | trees | — | 1.519868 | 1.487074 | 50.808% | 52.108% |
| 4 | trees | — | 1.525532 | 1.487340 | 50.477% | 52.444% |
| 0 | ensemble | — | 1.470160 | 1.393890 | 52.000% | 55.721% |
| 1 | ensemble | — | 1.468337 | 1.425121 | 52.192% | 54.394% |
| 2 | ensemble | — | 1.467190 | 1.441509 | 51.950% | 53.111% |
| 3 | ensemble | — | 1.466967 | 1.437017 | 52.151% | 53.886% |
| 4 | ensemble | — | 1.467015 | 1.435233 | 52.057% | 53.604% |

Fold 0 uses the same held-out machines as exploratory validation. Fold 0 test-like loss was 0.039–0.043 lower than the mean of folds 1–4 for the three standalone models. RECOVERY made up 32.800% of fold 0 test-like targets and 30.145%–31.477% in folds 1–4.

## Conclusion

- The GRU, Transformer and trees ranked in that order on VAL-ALL in all five folds.
- Best standalone counts by fold were gru 5, transformer 0, trees 0.
- The trees ranked third among standalone models in 5 of 5 folds.
- The fixed 60/40 ensemble beat the best standalone model in 5 of 5 folds.
