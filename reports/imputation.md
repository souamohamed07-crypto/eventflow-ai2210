# Imputation experiment

A: Global median.
B: Event-type median.
C: Earlier reading + B fallback.
D: C + missing indicators.

Fixed B-001 machine splits and logistic settings; medians and indicator selection fit on TRAIN examples only. No test data read or evaluated.

Missing rates below are fractions of all event rows in each split.

| Sensor | TRAIN missing | TRAIN rate | VAL missing | VAL rate |
| --- | --- | --- | --- | --- |
| load_reading | 15115 | 0.015715 | 3717 | 0.015351 |
| temperature_reading | 14802 | 0.015390 | 3789 | 0.015648 |
| temp_probe_b | 15059 | 0.015657 | 3716 | 0.015346 |
| vibration_reading | 15110 | 0.015710 | 3714 | 0.015338 |
| vibration_probe_b | 15087 | 0.015686 | 3774 | 0.015586 |
| pressure_reading | 14860 | 0.015450 | 3658 | 0.015107 |
| power_draw | 14935 | 0.015528 | 3784 | 0.015627 |
| coolant_flow | 15010 | 0.015606 | 3769 | 0.015565 |
| control_signal | 14951 | 0.015544 | 3746 | 0.015470 |
| ambient_index | 0 | 0.000000 | 0 | 0.000000 |
| efficiency_estimate | 12201 | 0.012685 | 3029 | 0.012509 |
| acoustic_level | 12180 | 0.012663 | 3073 | 0.012691 |
| telemetry_ch_1 | 11785 | 0.012253 | 3089 | 0.012757 |
| telemetry_ch_2 | 12122 | 0.012603 | 3055 | 0.012617 |
| telemetry_ch_3 | 12077 | 0.012556 | 3136 | 0.012951 |
| telemetry_ch_4 | 12255 | 0.012741 | 2971 | 0.012270 |

Log loss (lower is better):

| Method | VAL-ALL | VAL-TESTLIKE |
| --- | --- | --- |
| A | 1.790722 | 1.695996 |
| B | 1.790593 | 1.695734 |
| C | 1.790185 | 1.695247 |
| D | 1.790264 | 1.695234 |

Reconstruction MAE (lower is better):

| Sensor | A | B | C | D |
| --- | --- | --- | --- | --- |
| Overall | 0.286708 | 0.279463 | 0.242534 | 0.242534 |
| load_reading | 0.171490 | 0.169400 | 0.105836 | 0.105836 |
| temperature_reading | 0.162215 | 0.151906 | 0.079762 | 0.079762 |
| temp_probe_b | 0.172095 | 0.161429 | 0.118922 | 0.118922 |
| vibration_reading | 0.219159 | 0.196348 | 0.094661 | 0.094661 |
| vibration_probe_b | 0.224932 | 0.203151 | 0.101430 | 0.101430 |
| pressure_reading | 0.121871 | 0.120150 | 0.089495 | 0.089495 |
| power_draw | 0.143239 | 0.140697 | 0.119614 | 0.119614 |
| coolant_flow | 0.221980 | 0.191671 | 0.080309 | 0.080309 |
| control_signal | 0.113340 | 0.111533 | 0.100584 | 0.100584 |
| ambient_index | 0.200001 | 0.199785 | 0.221561 | 0.221561 |
| efficiency_estimate | 0.208680 | 0.197599 | 0.201477 | 0.201477 |
| acoustic_level | 0.199007 | 0.197895 | 0.276416 | 0.276416 |
| telemetry_ch_1 | 0.792154 | 0.792290 | 1.139282 | 1.139282 |
| telemetry_ch_2 | 0.561390 | 0.561331 | 0.161582 | 0.161582 |
| telemetry_ch_3 | 0.676607 | 0.676791 | 0.454455 | 0.454455 |
| telemetry_ch_4 | 0.397484 | 0.397546 | 0.531838 | 0.531838 |

Seed 2210; hid 76443 known validation cells (2% per sensor, rounded), using the same mask for every method. Hidden values cannot supply history. Overall MAE pools cells across sensors in their original units; sensor scales differ. D fills identically to C.

C fallback among originally missing cells (D is identical):

| View | Fallback cells | Missing cells | Fallback rate |
| --- | --- | --- | --- |
| TRAIN examples | 1041 | 206358 | 0.005045 |
| VAL-ALL | 266 | 51757 | 0.005139 |

Runtime: 51.08 seconds.

Conclusion:

Method C has the lowest validation log loss across all prediction rows.
Method C has the lowest pooled reconstruction error; this does not guarantee the best predictions.
Use validation prediction loss to choose filling, and treat these small differences as evidence from one fixed split.
