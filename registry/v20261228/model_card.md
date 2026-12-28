# Model card

Backend: logistic. Evaluated on 4482 walk-forward predictions.

## Feature importance
| feature | log loss increase when shuffled |
|---|---|
| elo_diff | 0.02638 |
| dc_exp_away | 0.01758 |
| dc_exp_home | 0.01479 |
| form_shots_diff_home | 0.00974 |
| form_shots_diff_away | 0.00427 |
| dc_p_away | 0.00333 |
| dc_p_home | 0.00266 |
| dc_p_draw | 0.00234 |
| form_goals_against_away | 9e-05 |
| form_goals_for_away | 8e-05 |
| form_goals_for_home | 2e-05 |
| form_goals_against_home | -0.00038 |
| rest_days_away | -0.00063 |
| rest_days_home | -0.00119 |

## Calibration
| outcome | predicted range | matches | mean predicted | observed |
|---|---|---|---|---|
| home win | 0.0-0.2 | 388 | 0.146 | 0.134 |
| home win | 0.2-0.4 | 1514 | 0.311 | 0.301 |
| home win | 0.4-0.6 | 1678 | 0.491 | 0.469 |
| home win | 0.6-0.8 | 794 | 0.68 | 0.693 |
| home win | 0.8-1.0 | 108 | 0.847 | 0.861 |
| draw | 0.0-0.2 | 552 | 0.159 | 0.165 |
| draw | 0.2-0.4 | 3929 | 0.267 | 0.262 |
| draw | 0.4-0.6 | 1 | 0.402 | 0.0 |
| away win | 0.0-0.2 | 1392 | 0.13 | 0.142 |
| away win | 0.2-0.4 | 1931 | 0.292 | 0.302 |
| away win | 0.4-0.6 | 887 | 0.488 | 0.525 |
| away win | 0.6-0.8 | 252 | 0.67 | 0.655 |
| away win | 0.8-1.0 | 20 | 0.84 | 0.7 |

## Performance by league
| league | matches | log loss | RPS | top-pick accuracy |
|---|---|---|---|---|
| D1 | 773.0 | 0.9906 | 0.2019 | 0.534 |
| E0 | 974.0 | 1.0051 | 0.2046 | 0.516 |
| F1 | 773.0 | 0.9865 | 0.2074 | 0.543 |
| I1 | 970.0 | 0.9799 | 0.196 | 0.529 |
| SP1 | 992.0 | 0.9709 | 0.1961 | 0.534 |

## Performance by team-strength tier
| tier | matches | log loss | RPS | top-pick accuracy |
|---|---|---|---|---|
| high | 1494.0 | 0.9268 | 0.188 | 0.584 |
| low | 1494.0 | 1.0429 | 0.2129 | 0.475 |
| mid | 1494.0 | 0.9894 | 0.2018 | 0.533 |
