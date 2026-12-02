# EventFlow exploratory summary

Descriptive training-data analysis. Test covariates are used only for prefix lengths and structural checks. Test-label frequencies are a final descriptive check through evaluate_on_test, never a model-selection input. Training aggregates below describe the full training CSV; baseline preprocessing is fitted only on its training split. Entropies use natural logarithms (nats); correlations use pairwise complete observations.

## Shapes and validation

Train: 1,203,963 rows × 26 columns; 6,500 sequences. Test: 138,828 rows × 26 columns; 900 sequences. Next-event training examples: 1,197,463. Split: 5200 train / 1300 validation sequences; 5225 test-like cuts (3–5 distinct cuts per sequence). Each cut stores a prefix row count; its target is the next row. Sampling uses the empirical test-length distribution conditioned on a following training event existing; duplicate sampled lengths are redrawn.

## Sequence lengths

| index | train_complete | test_prefix |
| --- | --- | --- |
| count | 6500 | 900 |
| mean | 185.23 | 154.25 |
| std | 38.101 | 37.573 |
| min | 120 | 90 |
| 5% | 126 | 96 |
| 25% | 152 | 120 |
| 50% | 185 | 155 |
| 75% | 219 | 188 |
| 95% | 244 | 212 |
| max | 250 | 220 |

## Training class frequencies

| index | count | fraction | next_event_fraction |
| --- | --- | --- | --- |
| COMPONENT_REPLACED | 60607 | 0.05034 | 0.050478 |
| CONTROL_ALERT | 11594 | 0.0096299 | 0.0093347 |
| COOLING_ACTIVATED | 66631 | 0.055343 | 0.055378 |
| COOLING_FAULT | 122527 | 0.10177 | 0.10223 |
| EMERGENCY_STOP | 50964 | 0.04233 | 0.042403 |
| LOAD_DECREASE | 27801 | 0.023091 | 0.02269 |
| LOAD_INCREASE | 44239 | 0.036744 | 0.03608 |
| MAINTENANCE_CHECK | 164955 | 0.13701 | 0.13705 |
| PRESSURE_WARNING | 17491 | 0.014528 | 0.014314 |
| RECOVERY | 319131 | 0.26507 | 0.2665 |
| ROUTINE_CHECK | 15621 | 0.012975 | 0.011938 |
| SENSOR_RESET | 21595 | 0.017937 | 0.017797 |
| TEMP_WARNING | 150564 | 0.12506 | 0.12541 |
| VIBRATION_WARNING | 130243 | 0.10818 | 0.1084 |

## Next-event transition matrix

Rows are previous events; columns are next events. Values are row probabilities.

| event_type | COMPONENT_REPLACED | CONTROL_ALERT | COOLING_ACTIVATED | COOLING_FAULT | EMERGENCY_STOP | LOAD_DECREASE | LOAD_INCREASE | MAINTENANCE_CHECK | PRESSURE_WARNING | RECOVERY | ROUTINE_CHECK | SENSOR_RESET | TEMP_WARNING | VIBRATION_WARNING |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMPONENT_REPLACED | 0.11996 | 0.01016 | 0.052191 | 0.0268 | 0.028971 | 0.029916 | 0.047202 | 0.094073 | 0.015248 | 0.42149 | 0.015679 | 0.020469 | 0.10228 | 0.015563 |
| CONTROL_ALERT | 0.052942 | 0.03102 | 0.042284 | 0.031453 | 0.041677 | 0.048869 | 0.071744 | 0.20128 | 0.03154 | 0.11853 | 0.022182 | 0.044277 | 0.14254 | 0.11966 |
| COOLING_ACTIVATED | 0.047188 | 0.0096757 | 0.10723 | 0.071513 | 0.051468 | 0.021913 | 0.028605 | 0.1412 | 0.013263 | 0.090201 | 0.010279 | 0.014001 | 0.17139 | 0.22207 |
| COOLING_FAULT | 0.015158 | 0.0024442 | 0.023417 | 0.56516 | 0.046785 | 0.0042323 | 0.0049213 | 0.18867 | 0.0031578 | 0.010351 | 0.0010007 | 0.0019603 | 0.095276 | 0.037459 |
| EMERGENCY_STOP | 0.052556 | 0.0094821 | 0.025627 | 0.083289 | 0.18404 | 0.0052832 | 0.056853 | 0.31279 | 0.013129 | 0.089834 | 0.0066237 | 0.0094033 | 0.030477 | 0.12061 |
| LOAD_DECREASE | 0.059954 | 0.023816 | 0.047848 | 0.0219 | 0.035778 | 0.054028 | 0.10802 | 0.10957 | 0.034187 | 0.17495 | 0.034115 | 0.037729 | 0.11644 | 0.14166 |
| LOAD_INCREASE | 0.059331 | 0.022406 | 0.043948 | 0.021656 | 0.041107 | 0.081078 | 0.073466 | 0.11623 | 0.032131 | 0.17338 | 0.030177 | 0.030132 | 0.1118 | 0.16316 |
| MAINTENANCE_CHECK | 0.09853 | 0.012106 | 0.062614 | 0.11729 | 0.025498 | 0.023273 | 0.037476 | 0.14765 | 0.016751 | 0.11879 | 0.011057 | 0.015519 | 0.15378 | 0.15966 |
| PRESSURE_WARNING | 0.052949 | 0.019985 | 0.038132 | 0.02791 | 0.042669 | 0.050307 | 0.068053 | 0.2049 | 0.038822 | 0.12048 | 0.018951 | 0.030839 | 0.14035 | 0.14564 |
| RECOVERY | 0.041008 | 0.0066838 | 0.013857 | 0.0077625 | 0.024209 | 0.019572 | 0.038024 | 0.036945 | 0.011434 | 0.73385 | 0.014311 | 0.011308 | 0.01521 | 0.025824 |
| ROUTINE_CHECK | 0.061728 | 0.027778 | 0.047389 | 0.016461 | 0.036844 | 0.06295 | 0.1115 | 0.098122 | 0.042181 | 0.19579 | 0.059799 | 0.045589 | 0.084426 | 0.10944 |
| SENSOR_RESET | 0.051242 | 0.011113 | 0.03599 | 0.015856 | 0.027853 | 0.047708 | 0.071561 | 0.094811 | 0.030503 | 0.13619 | 0.030689 | 0.25258 | 0.079513 | 0.11439 |
| TEMP_WARNING | 0.025357 | 0.0054079 | 0.15843 | 0.087534 | 0.034337 | 0.012859 | 0.012258 | 0.15487 | 0.0075577 | 0.021405 | 0.0038323 | 0.0069168 | 0.37981 | 0.089431 |
| VIBRATION_WARNING | 0.036536 | 0.0093154 | 0.058485 | 0.039376 | 0.064652 | 0.020606 | 0.026457 | 0.25828 | 0.015999 | 0.035695 | 0.0064521 | 0.013159 | 0.13338 | 0.28161 |

## Top transitions by count

| event_type | target | count | p_next_given_previous |
| --- | --- | --- | --- |
| RECOVERY | RECOVERY | 232657 | 0.73385 |
| COOLING_FAULT | COOLING_FAULT | 68904 | 0.56516 |
| TEMP_WARNING | TEMP_WARNING | 56888 | 0.37981 |
| VIBRATION_WARNING | VIBRATION_WARNING | 36488 | 0.28161 |
| VIBRATION_WARNING | MAINTENANCE_CHECK | 33466 | 0.25828 |
| MAINTENANCE_CHECK | VIBRATION_WARNING | 26192 | 0.15966 |
| COMPONENT_REPLACED | RECOVERY | 25431 | 0.42149 |
| MAINTENANCE_CHECK | TEMP_WARNING | 25228 | 0.15378 |
| MAINTENANCE_CHECK | MAINTENANCE_CHECK | 24223 | 0.14765 |
| TEMP_WARNING | COOLING_ACTIVATED | 23730 | 0.15843 |
| TEMP_WARNING | MAINTENANCE_CHECK | 23196 | 0.15487 |
| COOLING_FAULT | MAINTENANCE_CHECK | 23003 | 0.18867 |
| MAINTENANCE_CHECK | RECOVERY | 19488 | 0.11879 |
| MAINTENANCE_CHECK | COOLING_FAULT | 19242 | 0.11729 |
| VIBRATION_WARNING | TEMP_WARNING | 17282 | 0.13338 |
| MAINTENANCE_CHECK | COMPONENT_REPLACED | 16164 | 0.09853 |
| EMERGENCY_STOP | MAINTENANCE_CHECK | 15867 | 0.31279 |
| COOLING_ACTIVATED | VIBRATION_WARNING | 14735 | 0.22207 |
| TEMP_WARNING | VIBRATION_WARNING | 13395 | 0.089431 |
| TEMP_WARNING | COOLING_FAULT | 13111 | 0.087534 |

## Predictability from previous event

Marginal next-event entropy: 2.238883 nats. Conditional entropy H(next | previous): 1.835866 nats. Entropy reduction: 0.403016 nats. These are descriptive in-sample estimates, not validation log losses.

## Missing values and clustering

| index | overall_fraction | sequences_with_missing_fraction | sequence_rate_p50 | sequence_rate_p95 | sequence_rate_max | p_missing_given_previous_missing |
| --- | --- | --- | --- | --- | --- | --- |
| sequence_id | 0 | 0 | 0 | 0 | 0 | nan |
| event_index | 0 | 0 | 0 | 0 | 0 | nan |
| timestamp | 0 | 0 | 0 | 0 | 0 | nan |
| event_type | 0 | 0 | 0 | 0 | 0 | nan |
| subsystem | 0 | 0 | 0 | 0 | 0 | nan |
| severity | 0 | 0 | 0 | 0 | 0 | nan |
| shift_code | 0 | 0 | 0 | 0 | 0 | nan |
| operator_group | 0 | 0 | 0 | 0 | 0 | nan |
| device_family | 0 | 0 | 0 | 0 | 0 | nan |
| firmware_channel | 0 | 0 | 0 | 0 | 0 | nan |
| load_reading | 0.015642 | 0.932 | 0.014706 | 0.032787 | 0.067485 | 0.016979 |
| temperature_reading | 0.015442 | 0.93015 | 0.014599 | 0.031847 | 0.06015 | 0.015207 |
| temp_probe_b | 0.015594 | 0.93554 | 0.014599 | 0.032653 | 0.061644 | 0.016343 |
| vibration_reading | 0.015635 | 0.934 | 0.014706 | 0.032086 | 0.06993 | 0.014429 |
| vibration_probe_b | 0.015666 | 0.93631 | 0.014706 | 0.032086 | 0.068493 | 0.015494 |
| pressure_reading | 0.015381 | 0.93108 | 0.014286 | 0.032258 | 0.078125 | 0.015424 |
| power_draw | 0.015548 | 0.93323 | 0.014634 | 0.032714 | 0.08 | 0.015575 |
| coolant_flow | 0.015598 | 0.93108 | 0.014634 | 0.03252 | 0.066667 | 0.017067 |
| control_signal | 0.01553 | 0.93431 | 0.014563 | 0.031917 | 0.056452 | 0.015376 |
| ambient_index | 0 | 0 | 0 | 0 | 0 | nan |
| efficiency_estimate | 0.01265 | 0.89 | 0.012048 | 0.028002 | 0.06338 | 0.01149 |
| acoustic_level | 0.012669 | 0.89015 | 0.012195 | 0.027973 | 0.061538 | 0.01366 |
| telemetry_ch_1 | 0.012354 | 0.89231 | 0.011561 | 0.027397 | 0.054054 | 0.012909 |
| telemetry_ch_3 | 0.012636 | 0.90015 | 0.012048 | 0.027401 | 0.060606 | 0.011646 |
| telemetry_ch_4 | 0.012647 | 0.89123 | 0.012097 | 0.027778 | 0.057143 | 0.011502 |
| telemetry_ch_2 | 0.012606 | 0.902 | 0.012097 | 0.027972 | 0.058296 | 0.013382 |

Compare the adjacent-missing probability with the overall fraction: higher values suggest temporal blocks. The sequence-rate spread shows whether missingness concentrates in particular machines. NaN in the conditional column means there is no previous missing observation. Here adjacent missingness is close to overall missingness, with no strong evidence of temporal blocks. Affected sensors have missing values in most machines rather than only a small subset.

## Columns constant within a sequence

| index | constant_sequence_fraction | max_unique_per_sequence |
| --- | --- | --- |
| event_index | 0 | 250 |
| timestamp | 0 | 250 |
| event_type | 0 | 14 |
| subsystem | 0 | 6 |
| severity | 0 | 4 |
| shift_code | 0 | 3 |
| operator_group | 0 | 5 |
| device_family | 1 | 1 |
| firmware_channel | 1 | 1 |
| load_reading | 0 | 250 |
| temperature_reading | 0 | 250 |
| temp_probe_b | 0 | 250 |
| vibration_reading | 0 | 250 |
| vibration_probe_b | 0 | 250 |
| pressure_reading | 0 | 250 |
| power_draw | 0 | 250 |
| coolant_flow | 0 | 250 |
| control_signal | 0 | 250 |
| ambient_index | 0 | 250 |
| efficiency_estimate | 0 | 250 |
| acoustic_level | 0 | 250 |
| telemetry_ch_1 | 0 | 250 |
| telemetry_ch_3 | 0 | 250 |
| telemetry_ch_4 | 0 | 250 |
| telemetry_ch_2 | 0 | 250 |

## Categorical cardinalities

| index | train_unique | test_unique |
| --- | --- | --- |
| event_type | 14 | 14 |
| subsystem | 6 | 6 |
| severity | 4 | 4 |
| shift_code | 3 | 3 |
| operator_group | 5 | 5 |
| device_family | 4 | 4 |
| firmware_channel | 4 | 4 |

## Event type and subsystem

| event_type | nunique | first |
| --- | --- | --- |
| COMPONENT_REPLACED | 1 | General |
| CONTROL_ALERT | 1 | Control |
| COOLING_ACTIVATED | 1 | Cooling |
| COOLING_FAULT | 1 | Cooling |
| EMERGENCY_STOP | 1 | General |
| LOAD_DECREASE | 1 | Power |
| LOAD_INCREASE | 1 | Power |
| MAINTENANCE_CHECK | 1 | General |
| PRESSURE_WARNING | 1 | Hydraulics |
| RECOVERY | 1 | General |
| ROUTINE_CHECK | 1 | General |
| SENSOR_RESET | 1 | Control |
| TEMP_WARNING | 1 | Cooling |
| VIBRATION_WARNING | 1 | Motor |

Subsystem is determined by event_type in training: True.

## Sensor correlations and redundancy

Temperature pair Pearson r = 0.611471; vibration pair r = 0.795626. The complete matrix includes telemetry-to-reading and telemetry-to-telemetry correlations. High absolute correlations indicate possible redundant inputs.

| index | load_reading | temperature_reading | temp_probe_b | vibration_reading | vibration_probe_b | pressure_reading | power_draw | coolant_flow | control_signal | ambient_index | efficiency_estimate | acoustic_level | telemetry_ch_1 | telemetry_ch_2 | telemetry_ch_3 | telemetry_ch_4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| load_reading | 1 | 0.35063 | 0.33483 | 0.11351 | 0.10953 | 0.18308 | 0.59832 | -0.056132 | -0.016332 | 0.11494 | 0.0079353 | 0.075031 | 0.00057697 | 0.0050278 | 0.0052125 | 0.0020469 |
| temperature_reading | 0.35063 | 1 | 0.61147 | 0.33055 | 0.3249 | 0.2127 | 0.41253 | -0.45637 | -0.11749 | 0.041137 | -0.30908 | 0.10906 | 0.0013708 | 0.002181 | -0.0030174 | 0.0017181 |
| temp_probe_b | 0.33483 | 0.61147 | 1 | 0.30558 | 0.30076 | 0.19585 | 0.38915 | -0.41631 | -0.10666 | 0.041846 | -0.28034 | 0.10261 | 4.6144e-05 | -0.0016104 | -0.0013676 | 0.0016013 |
| vibration_reading | 0.11351 | 0.33055 | 0.30558 | 1 | 0.79563 | 0.34007 | 0.16143 | -0.33703 | -0.10314 | -0.0039869 | -0.38844 | 0.22327 | -0.00062603 | -0.00053419 | -8.091e-05 | 0.00036715 |
| vibration_probe_b | 0.10953 | 0.3249 | 0.30076 | 0.79563 | 1 | 0.33599 | 0.15611 | -0.33257 | -0.10165 | -0.0051917 | -0.38134 | 0.21826 | -4.6872e-05 | -0.0048024 | -2.4817e-05 | 0.00080269 |
| pressure_reading | 0.18308 | 0.2127 | 0.19585 | 0.34007 | 0.33599 | 1 | 0.18413 | -0.15584 | -0.0072524 | -0.0011444 | -0.18726 | 0.10126 | 2.7402e-05 | 0.0021562 | 0.0014826 | 0.0024422 |
| power_draw | 0.59832 | 0.41253 | 0.38915 | 0.16143 | 0.15611 | 0.18413 | 1 | -0.15009 | -0.039325 | 0.092986 | -0.068617 | 0.078992 | -5.1302e-05 | 0.0027129 | 0.0024652 | 0.00072852 |
| coolant_flow | -0.056132 | -0.45637 | -0.41631 | -0.33703 | -0.33257 | -0.15584 | -0.15009 | 1 | 0.18096 | -0.0067317 | 0.61233 | -0.093694 | 0.00022024 | 0.0055723 | -0.001777 | -0.00016654 |
| control_signal | -0.016332 | -0.11749 | -0.10666 | -0.10314 | -0.10165 | -0.0072524 | -0.039325 | 0.18096 | 1 | 0.00082346 | 0.13396 | -0.028523 | 4.9451e-06 | 0.0033593 | 0.0019665 | 0.00028854 |
| ambient_index | 0.11494 | 0.041137 | 0.041846 | -0.0039869 | -0.0051917 | -0.0011444 | 0.092986 | -0.0067317 | 0.00082346 | 1 | 0.0065739 | 0.0062432 | -0.0005512 | -0.0031366 | 0.019266 | -0.0012284 |
| efficiency_estimate | 0.0079353 | -0.30908 | -0.28034 | -0.38844 | -0.38134 | -0.18726 | -0.068617 | 0.61233 | 0.13396 | 0.0065739 | 1 | -0.10321 | -0.0016504 | 0.0049796 | -0.00060741 | -0.0011241 |
| acoustic_level | 0.075031 | 0.10906 | 0.10261 | 0.22327 | 0.21826 | 0.10126 | 0.078992 | -0.093694 | -0.028523 | 0.0062432 | -0.10321 | 1 | -0.0010242 | -0.0019724 | -2.8107e-05 | 0.00038309 |
| telemetry_ch_1 | 0.00057697 | 0.0013708 | 4.6144e-05 | -0.00062603 | -4.6872e-05 | 2.7402e-05 | -5.1302e-05 | 0.00022024 | 4.9451e-06 | -0.0005512 | -0.0016504 | -0.0010242 | 1 | 6.1839e-05 | -0.0011591 | -2.3237e-05 |
| telemetry_ch_2 | 0.0050278 | 0.002181 | -0.0016104 | -0.00053419 | -0.0048024 | 0.0021562 | 0.0027129 | 0.0055723 | 0.0033593 | -0.0031366 | 0.0049796 | -0.0019724 | 6.1839e-05 | 1 | 0.0010956 | -0.00095643 |
| telemetry_ch_3 | 0.0052125 | -0.0030174 | -0.0013676 | -8.091e-05 | -2.4817e-05 | 0.0014826 | 0.0024652 | -0.001777 | 0.0019665 | 0.019266 | -0.00060741 | -2.8107e-05 | -0.0011591 | 0.0010956 | 1 | 0.00079633 |
| telemetry_ch_4 | 0.0020469 | 0.0017181 | 0.0016013 | 0.00036715 | 0.00080269 | 0.0024422 | 0.00072852 | -0.00016654 | 0.00028854 | -0.0012284 | -0.0011241 | 0.00038309 | -2.3237e-05 | -0.00095643 | 0.00079633 | 1 |

## Strongest sensor correlations

| level_0 | level_1 | Pearson_r |
| --- | --- | --- |
| vibration_reading | vibration_probe_b | 0.79563 |
| coolant_flow | efficiency_estimate | 0.61233 |
| temperature_reading | temp_probe_b | 0.61147 |
| load_reading | power_draw | 0.59832 |
| temperature_reading | coolant_flow | -0.45637 |
| temp_probe_b | coolant_flow | -0.41631 |
| temperature_reading | power_draw | 0.41253 |
| temp_probe_b | power_draw | 0.38915 |
| vibration_reading | efficiency_estimate | -0.38844 |
| vibration_probe_b | efficiency_estimate | -0.38134 |
| load_reading | temperature_reading | 0.35063 |
| vibration_reading | pressure_reading | 0.34007 |

## Time gaps overall

| index | gap |
| --- | --- |
| count | 1.1975e+06 |
| mean | 1.1819 |
| std | 0.89987 |
| min | 0.05 |
| 1% | 0.093146 |
| 5% | 0.21034 |
| 50% | 0.95589 |
| 95% | 2.9252 |
| 99% | 4.3558 |
| max | 7.5 |

## Time gap before an event by its type

| event_type | count | mean | std | median | min | max |
| --- | --- | --- | --- | --- | --- | --- |
| COMPONENT_REPLACED | 60445 | 1.3084 | 0.9672 | 1.072 | 0.05 | 7.5 |
| CONTROL_ALERT | 11178 | 1.2221 | 0.9286 | 0.99283 | 0.05 | 7.5 |
| COOLING_ACTIVATED | 66313 | 1.3269 | 0.98134 | 1.0843 | 0.05 | 7.5 |
| COOLING_FAULT | 122412 | 1.0108 | 0.75776 | 0.82431 | 0.05 | 7.5 |
| EMERGENCY_STOP | 50776 | 1.3198 | 1.012 | 1.0589 | 0.05 | 7.5 |
| LOAD_DECREASE | 27170 | 1.1829 | 0.89684 | 0.9589 | 0.05 | 7.5 |
| LOAD_INCREASE | 43205 | 1.2627 | 0.9463 | 1.028 | 0.05 | 7.5 |
| MAINTENANCE_CHECK | 164116 | 1.1053 | 0.83352 | 0.89865 | 0.05 | 7.5 |
| PRESSURE_WARNING | 17141 | 1.2498 | 0.91687 | 1.0305 | 0.05 | 7.5 |
| RECOVERY | 319122 | 1.2654 | 0.94786 | 1.0303 | 0.05 | 7.5 |
| ROUTINE_CHECK | 14295 | 1.3964 | 1.0114 | 1.1564 | 0.05 | 7.5 |
| SENSOR_RESET | 21311 | 1.2789 | 0.94528 | 1.0478 | 0.05 | 7.5 |
| TEMP_WARNING | 150179 | 1.0847 | 0.83024 | 0.87636 | 0.05 | 7.5 |
| VIBRATION_WARNING | 129800 | 1.0811 | 0.83447 | 0.86884 | 0.05 | 7.5 |

Mean gap ranges from 1.01077 to 1.39642; type explains 1.45190% of gap variance (descriptive eta-squared). This measures association, not causation. The gap leading into the unknown next event is unavailable at prediction time and must never be used as an input.

## Monotonicity within sequences

| index | dataset | order | index_decreases | index_ties | timestamp_decreases | timestamp_ties | missing_index_or_time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | train | source order | 0 | 0 | 0 | 0 | 0 |
| 1 | train | sorted event_index | 0 | 0 | 0 | 0 | 0 |
| 2 | test | source order | 0 | 0 | 0 | 0 | 0 |
| 3 | test | sorted event_index | 0 | 0 | 0 | 0 | 0 |

## Current sensor means grouped by NEXT event

Only readings on the current row are grouped against its following event; no target-row sensors are used.

| target | load_reading | temperature_reading | temp_probe_b | vibration_reading | vibration_probe_b | pressure_reading | power_draw | coolant_flow | control_signal | ambient_index | efficiency_estimate | acoustic_level | telemetry_ch_1 | telemetry_ch_2 | telemetry_ch_3 | telemetry_ch_4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMPONENT_REPLACED | 0.5073 | 0.41083 | 0.41273 | 0.48148 | 0.48401 | 0.45181 | 0.40436 | 0.41137 | 0.97749 | -0.0035494 | 0.24725 | 0.14801 | -0.0018907 | -0.00044254 | 0.00020078 | -0.0015549 |
| CONTROL_ALERT | 0.50094 | 0.39394 | 0.39452 | 0.43532 | 0.4346 | 0.43557 | 0.39691 | 0.39977 | 0.95337 | -0.0015283 | 0.2355 | 0.13769 | -0.00040818 | 0.0019549 | -0.0010385 | -0.0059986 |
| COOLING_ACTIVATED | 0.56339 | 0.44755 | 0.45089 | 0.47968 | 0.47909 | 0.44593 | 0.44842 | 0.37781 | 0.9547 | 0.015496 | 0.22745 | 0.15112 | -0.0019376 | -0.00074663 | -0.00043138 | 0.00019773 |
| COOLING_FAULT | 0.53988 | 0.55026 | 0.54958 | 0.64074 | 0.63977 | 0.48568 | 0.45585 | 0.10248 | 0.92925 | -0.0060705 | 0.0040808 | 0.1864 | -0.00045646 | -0.0073059 | -0.0031159 | 0.0018063 |
| EMERGENCY_STOP | 0.53086 | 0.46777 | 0.46678 | 0.58952 | 0.58834 | 0.48684 | 0.43222 | 0.31365 | 0.96045 | 0.007163 | 0.14501 | 0.17407 | -0.00043273 | 0.0036033 | -0.0043231 | 0.0020652 |
| LOAD_DECREASE | 0.55563 | 0.38585 | 0.38829 | 0.40812 | 0.40823 | 0.43391 | 0.42929 | 0.41866 | 0.97644 | 0.021723 | 0.25765 | 0.13332 | 0.005971 | 0.0019927 | 0.011133 | 0.0026905 |
| LOAD_INCREASE | 0.4908 | 0.37796 | 0.37693 | 0.40075 | 0.39943 | 0.43348 | 0.38865 | 0.42719 | 0.97993 | -0.023668 | 0.2533 | 0.12604 | -0.0001599 | 0.002659 | -0.0012683 | -0.00094341 |
| MAINTENANCE_CHECK | 0.51638 | 0.46261 | 0.4613 | 0.5962 | 0.5953 | 0.47785 | 0.42135 | 0.30439 | 0.95477 | -0.0056342 | 0.14266 | 0.17408 | 0.0012521 | 0.0017154 | -0.0020948 | -0.0004913 |
| PRESSURE_WARNING | 0.52618 | 0.39792 | 0.3997 | 0.45341 | 0.44985 | 0.45849 | 0.41739 | 0.40642 | 0.96975 | 0.0017346 | 0.23094 | 0.14045 | -0.00088771 | 0.0022916 | -0.0037368 | 0.0025246 |
| RECOVERY | 0.52262 | 0.35815 | 0.35591 | 0.35142 | 0.35273 | 0.44103 | 0.40211 | 0.44651 | 1.0081 | -0.0063608 | 0.28117 | 0.11654 | 0.00085525 | -0.00025762 | -0.001883 | -0.0011715 |
| ROUTINE_CHECK | 0.48802 | 0.3513 | 0.35091 | 0.34049 | 0.34153 | 0.40561 | 0.38007 | 0.44885 | 0.9756 | 0.0010594 | 0.28265 | 0.1097 | -0.0095176 | 0.004069 | -0.0034433 | 0.0052894 |
| SENSOR_RESET | 0.49338 | 0.38545 | 0.38866 | 0.40189 | 0.39585 | 0.41656 | 0.39187 | 0.43916 | 0.99005 | -0.0035117 | 0.27292 | 0.12772 | 0.0038369 | -0.0022153 | -0.015237 | -0.0045041 |
| TEMP_WARNING | 0.59962 | 0.52152 | 0.52595 | 0.56156 | 0.56168 | 0.4725 | 0.48754 | 0.27576 | 0.94438 | 0.024672 | 0.15075 | 0.17143 | 0.002163 | 0.0016951 | 0.0050308 | -0.00020557 |
| VIBRATION_WARNING | 0.55141 | 0.43818 | 0.43789 | 0.61557 | 0.61187 | 0.48259 | 0.438 | 0.37994 | 0.96557 | -0.0015676 | 0.18383 | 0.18208 | 0.0068827 | 0.002682 | -0.0025417 | -1.2521e-05 |

## Between-next-class sensor mean ranges

| index | range_over_overall_std |
| --- | --- |
| coolant_flow | 1.2966 |
| efficiency_estimate | 1.0623 |
| vibration_reading | 1.0425 |
| vibration_probe_b | 1.0187 |
| temperature_reading | 0.94999 |
| temp_probe_b | 0.87704 |
| power_draw | 0.56347 |
| load_reading | 0.50672 |
| pressure_reading | 0.49119 |
| control_signal | 0.48738 |
| acoustic_level | 0.30457 |
| ambient_index | 0.19179 |
| telemetry_ch_3 | 0.032847 |
| telemetry_ch_4 | 0.02263 |
| telemetry_ch_2 | 0.016526 |
| telemetry_ch_1 | 0.016402 |

## Telemetry observation

Maximum absolute telemetry correlation with any other reading/channel: 0.01927. Telemetry channels show little linear redundancy or linear association with other readings; this does not rule out nonlinear or history-dependent information.

## Final descriptive test-label frequencies

| next_event | count | fraction |
| --- | --- | --- |
| COMPONENT_REPLACED | 50 | 0.055556 |
| CONTROL_ALERT | 6 | 0.0066667 |
| COOLING_ACTIVATED | 36 | 0.04 |
| COOLING_FAULT | 90 | 0.1 |
| EMERGENCY_STOP | 34 | 0.037778 |
| LOAD_DECREASE | 18 | 0.02 |
| LOAD_INCREASE | 29 | 0.032222 |
| MAINTENANCE_CHECK | 123 | 0.13667 |
| PRESSURE_WARNING | 12 | 0.013333 |
| RECOVERY | 283 | 0.31444 |
| ROUTINE_CHECK | 14 | 0.015556 |
| SENSOR_RESET | 12 | 0.013333 |
| TEMP_WARNING | 91 | 0.10111 |
| VIBRATION_WARNING | 102 | 0.11333 |

## Observations worth checking in future modelling

The strongest sensor association is ('vibration_reading', 'vibration_probe_b') (r=0.7956). The largest next-class mean separation is coolant_flow (1.2966 overall standard deviations). The highest missing rate is vibration_probe_b (1.57%). These associations are exploratory; future feature choices must be evaluated on validation, not on final test scores.

## Implications for modelling

- Keep entire machines in one split to avoid sharing machine-specific context.
- Use the saved test-like cuts to assess the same prefix setting as the final task.
- Previous-event transitions provide an interpretable baseline for the entropy reduction.
- Impute and scale from the training split only; examine missingness blocks before adding missingness features.
- Paired probes and correlated readings may carry redundant information; validate any simplification.
- Machine-constant categories may provide context, but identifiers must not become baseline features.
- Current sensor differences by next class motivate later history models; never use the unobserved next-event gap.
- Keep final test results as a sanity check and use validation for every modelling decision.

Runtime: 5.66 seconds.
