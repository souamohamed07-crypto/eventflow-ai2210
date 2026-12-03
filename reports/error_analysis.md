# GRU error analysis

VAL-ALL, using the B-011 GRU with gap, sensors and categories. Support is the number of observed next-event targets. Precision and recall use the top prediction. True-class probability and log loss average over rows with the given target.

| Event | Support | Log loss | Precision | Recall | Mean true-class probability |
| --- | --- | --- | --- | --- | --- |
| COMPONENT_REPLACED | 12179 | 2.478632 | 0.303196 | 0.091140 | 0.123237 |
| CONTROL_ALERT | 2295 | 4.106797 | — | 0.000000 | 0.022683 |
| COOLING_ACTIVATED | 13526 | 1.947606 | 0.386469 | 0.245379 | 0.216873 |
| COOLING_FAULT | 24102 | 0.911396 | 0.604670 | 0.760767 | 0.548597 |
| EMERGENCY_STOP | 9964 | 2.440057 | 0.333022 | 0.143015 | 0.150003 |
| LOAD_DECREASE | 5498 | 3.142879 | 0.189557 | 0.030375 | 0.062509 |
| LOAD_INCREASE | 8733 | 2.622749 | 0.198791 | 0.128020 | 0.101179 |
| MAINTENANCE_CHECK | 32961 | 1.630637 | 0.355643 | 0.305664 | 0.243865 |
| PRESSURE_WARNING | 3500 | 3.723824 | — | 0.000000 | 0.030944 |
| RECOVERY | 64860 | 0.464059 | 0.685595 | 0.936155 | 0.706382 |
| ROUTINE_CHECK | 2881 | 3.593219 | 0.157623 | 0.021173 | 0.043909 |
| SENSOR_RESET | 4399 | 2.557119 | 0.475274 | 0.364856 | 0.222660 |
| TEMP_WARNING | 30148 | 1.445608 | 0.406063 | 0.502057 | 0.308919 |
| VIBRATION_WARNING | 25795 | 1.638969 | 0.377606 | 0.432603 | 0.261578 |

## Most frequent incorrect top predictions

| True event | Top guess | Count |
| --- | --- | --- |
| MAINTENANCE_CHECK | TEMP_WARNING | 5427 |
| MAINTENANCE_CHECK | VIBRATION_WARNING | 5108 |
| MAINTENANCE_CHECK | COOLING_FAULT | 5009 |
| COMPONENT_REPLACED | RECOVERY | 4824 |
| COOLING_ACTIVATED | TEMP_WARNING | 4344 |
| VIBRATION_WARNING | MAINTENANCE_CHECK | 4224 |
| MAINTENANCE_CHECK | RECOVERY | 4044 |
| VIBRATION_WARNING | TEMP_WARNING | 3889 |
| LOAD_INCREASE | RECOVERY | 3688 |
| TEMP_WARNING | VIBRATION_WARNING | 3392 |

## Loss by observed prefix length

| Observed events | Rows | Log loss |
| --- | --- | --- |
| Under 30 | 37700 | 1.720247 |
| 30–89 | 78000 | 1.446054 |
| 90–250 | 125141 | 1.431292 |
| Over 250 | 0 | — |

## Rarest and most common classes

Groups are ranked by VAL-ALL target frequency. The group loss is weighted by row count.

| Group | Events | Rows | Log loss |
| --- | --- | --- | --- |
| Three rarest | CONTROL_ALERT, ROUTINE_CHECK, PRESSURE_WARNING | 8676 | 3.781760 |
| Three most common | TEMP_WARNING, MAINTENANCE_CHECK, RECOVERY | 127969 | 0.995776 |
