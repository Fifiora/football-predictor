# Model card

Backend: logistic. Evaluated on 4470 walk-forward predictions.

## Feature importance
| feature | log loss increase when shuffled |
|---|---|
| elo_diff | 0.02314 |
| dc_exp_away | 0.01534 |
| dc_exp_home | 0.01366 |
| form_shots_diff_home | 0.00948 |
| form_shots_diff_away | 0.00663 |
| dc_p_away | 0.00511 |
| dc_p_draw | 0.00169 |
| dc_p_home | 0.00131 |
| form_goals_against_away | 0.00022 |
| form_goals_for_away | 0.00022 |
| form_goals_for_home | 6e-05 |
| form_goals_against_home | -0.00022 |
| rest_days_away | -0.00033 |
| rest_days_home | -0.00154 |

## Calibration
| outcome | predicted range | matches | mean predicted | observed |
|---|---|---|---|---|
| home win | 0.0-0.2 | 386 | 0.146 | 0.135 |
| home win | 0.2-0.4 | 1508 | 0.311 | 0.301 |
| home win | 0.4-0.6 | 1674 | 0.491 | 0.468 |
| home win | 0.6-0.8 | 794 | 0.68 | 0.693 |
| home win | 0.8-1.0 | 108 | 0.847 | 0.861 |
| draw | 0.0-0.2 | 552 | 0.159 | 0.165 |
| draw | 0.2-0.4 | 3917 | 0.267 | 0.262 |
| draw | 0.4-0.6 | 1 | 0.402 | 0.0 |
| away win | 0.0-0.2 | 1392 | 0.13 | 0.142 |
| away win | 0.2-0.4 | 1924 | 0.292 | 0.302 |
| away win | 0.4-0.6 | 883 | 0.488 | 0.524 |
| away win | 0.6-0.8 | 251 | 0.67 | 0.657 |
| away win | 0.8-1.0 | 20 | 0.84 | 0.7 |

## Performance by league
| league | matches | log loss | RPS | top-pick accuracy |
|---|---|---|---|---|
| D1 | 773.0 | 0.9906 | 0.2019 | 0.534 |
| E0 | 963.0 | 1.005 | 0.2046 | 0.517 |
| F1 | 773.0 | 0.9865 | 0.2074 | 0.543 |
| I1 | 970.0 | 0.9799 | 0.196 | 0.529 |
| SP1 | 991.0 | 0.9712 | 0.1962 | 0.534 |

## Performance by team-strength tier
| tier | matches | log loss | RPS | top-pick accuracy |
|---|---|---|---|---|
| high | 1490.0 | 0.9259 | 0.1878 | 0.585 |
| low | 1490.0 | 1.0429 | 0.2127 | 0.475 |
| mid | 1490.0 | 0.9903 | 0.2022 | 0.532 |
