# Model card

Backend: logistic. Evaluated on 4440 walk-forward predictions.

## Feature importance
| feature | log loss increase when shuffled |
|---|---|
| elo_diff | 0.02423 |
| dc_exp_away | 0.015 |
| dc_exp_home | 0.01361 |
| form_shots_diff_home | 0.00977 |
| form_shots_diff_away | 0.00738 |
| dc_p_away | 0.00482 |
| dc_p_draw | 0.00203 |
| dc_p_home | 0.00142 |
| form_goals_against_away | 0.00028 |
| form_goals_against_home | 0.00026 |
| form_goals_for_away | 0.00026 |
| form_goals_for_home | 8e-05 |
| rest_days_away | -0.00032 |
| rest_days_home | -0.0011 |

## Calibration
| outcome | predicted range | matches | mean predicted | observed |
|---|---|---|---|---|
| home win | 0.0-0.2 | 403 | 0.145 | 0.132 |
| home win | 0.2-0.4 | 1519 | 0.311 | 0.302 |
| home win | 0.4-0.6 | 1623 | 0.49 | 0.474 |
| home win | 0.6-0.8 | 779 | 0.68 | 0.689 |
| home win | 0.8-1.0 | 116 | 0.848 | 0.845 |
| draw | 0.0-0.2 | 565 | 0.158 | 0.166 |
| draw | 0.2-0.4 | 3874 | 0.268 | 0.261 |
| draw | 0.4-0.6 | 1 | 0.412 | 0.0 |
| away win | 0.0-0.2 | 1376 | 0.13 | 0.142 |
| away win | 0.2-0.4 | 1901 | 0.292 | 0.302 |
| away win | 0.4-0.6 | 871 | 0.487 | 0.526 |
| away win | 0.6-0.8 | 270 | 0.668 | 0.644 |
| away win | 0.8-1.0 | 22 | 0.838 | 0.727 |

## Performance by league
| league | matches | log loss | RPS | top-pick accuracy |
|---|---|---|---|---|
| D1 | 767.0 | 0.9885 | 0.201 | 0.533 |
| E0 | 950.0 | 1.0069 | 0.2063 | 0.521 |
| F1 | 780.0 | 0.9836 | 0.206 | 0.546 |
| I1 | 965.0 | 0.9781 | 0.1946 | 0.532 |
| SP1 | 978.0 | 0.9746 | 0.1974 | 0.533 |

## Performance by team-strength tier
| tier | matches | log loss | RPS | top-pick accuracy |
|---|---|---|---|---|
| high | 1480.0 | 0.9266 | 0.1886 | 0.588 |
| low | 1480.0 | 1.037 | 0.2108 | 0.482 |
| mid | 1480.0 | 0.9952 | 0.2031 | 0.528 |
