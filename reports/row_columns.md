# Current-row columns experiment

Groups accumulate in order. Lower log loss is better; accuracy is the top-1 share. Changes show loss deltas as ALL / TESTLIKE; negative values mean improvement.

| Run | Group added | Number of features | VAL-ALL loss | VAL-TESTLIKE loss | VAL-ALL accuracy | VAL-TESTLIKE accuracy | Change vs previous run | Change vs base | Fit time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| S0 | base | 30 | 1.585985 | 1.501982 | 0.493923 | 0.522679 | — | +0.000000 / +0.000000 | 120.79 |
| S1 | severity | 31 | 1.595585 | 1.511603 | 0.494114 | 0.526316 | +0.009600 / +0.009621 | +0.009600 / +0.009621 | 121.29 |
| S2 | primary sensors | 39 | 1.595194 | 1.510407 | 0.496643 | 0.524019 | -0.000392 / -0.001196 | +0.009208 / +0.008424 | 125.93 |
| S3 | other sensors | 47 | 1.599337 | 1.508745 | 0.496514 | 0.525167 | +0.004143 / -0.001661 | +0.013351 / +0.006763 | 133.65 |
| S4 | device metadata | 49 | 1.610101 | 1.532592 | 0.496199 | 0.525359 | +0.010764 / +0.023847 | +0.024115 / +0.030610 | 129.21 |
| S5 | shift and operator | 51 | 1.591048 | 1.522235 | 0.497174 | 0.530335 | -0.019053 / -0.010357 | +0.005063 / +0.020252 | 141.78 |
| S6 | subsystem | 52 | 1.600664 | 1.514788 | 0.496261 | 0.525933 | +0.009616 / -0.007447 | +0.014679 / +0.012806 | 151.90 |

Identical model settings for all seven runs: `{'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 31, 'early_stopping': False, 'random_state': 2210, 'categorical_features': 'from_dtype'}`.

Base inputs: event_type and event_lag_1 through event_lag_29, categorical, with NONE at machine starts. Added columns in order:

- S1 (severity): severity.
- S2 (primary sensors): temperature_reading, temp_probe_b, vibration_reading, vibration_probe_b, pressure_reading, coolant_flow, load_reading, power_draw.
- S3 (other sensors): control_signal, ambient_index, efficiency_estimate, acoustic_level, telemetry_ch_1, telemetry_ch_2, telemetry_ch_3, telemetry_ch_4.
- S4 (device metadata): device_family, firmware_channel.
- S5 (shift and operator): shift_code, operator_group.
- S6 (subsystem): subsystem.

All requested names match the data; no mapping was needed. Severity is numeric; device, firmware, shift, operator and subsystem are categorical, including the integer-valued shift_code. SensorImputer C medians and category vocabularies are fitted only on TRAIN examples. Sensor filling uses earlier observed readings within the machine, then TRAIN event-type medians (global median fallback). No missingness indicators are added. Causal filling and event lags are computed before selecting prefix endpoints, so VAL-TESTLIKE inputs use only each observed prefix. No test data is read or evaluated.

S0 differs from the B-006 VAL-ALL reference 1.585986 by -0.000001 (required tolerance 0.001). Total runtime: 975.28 seconds; fit times measure model.fit only.

Conclusion:

Groups that lower VAL-ALL loss when added: primary sensors, shift and operator.  
Groups that do not lower VAL-ALL loss: severity, other sensors, device metadata, subsystem.  
The best stopping point by VAL-ALL is S0, with loss 1.585985; VAL-TESTLIKE is lowest at S0 (1.501982).  
These are cumulative gains on one fixed split; each group is judged with all earlier groups already present.
