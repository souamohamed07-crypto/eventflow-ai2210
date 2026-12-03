# GRU calibration

Temperature **1.007256** was chosen by minimizing multiclass log loss on INNER-VAL. The reliability diagram uses ten equal-width top-confidence bins and shows occupied bins. ECE is the row-weighted mean absolute gap between bin accuracy and mean confidence.

| Split | Original loss | Scaled loss | Original ECE | Scaled ECE |
| --- | --- | --- | --- | --- |
| val_all | 1.481304 | 1.481294 | 0.004039 | 0.002640 |
| val_testlike | 1.403923 | 1.404077 | 0.017695 | 0.014991 |

![Top-class reliability diagram](figures/reliability_gru.png)
