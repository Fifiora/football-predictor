# Model card

Backend: logistic. Evaluated on 4467 walk-forward predictions.

## Feature importance
| feature | log loss increase when shuffled |
|---|---|
| elo_diff | 0.02469 |
| dc_exp_home | 0.01575 |
| dc_exp_away | 0.01494 |
| form_shots_diff_home | 0.00955 |
| dc_p_away | 0.00563 |
| form_shots_diff_away | 0.00504 |
| dc_p_draw | 0.00224 |
| dc_p_home | 0.00189 |
| form_goals_against_away | 0.0004 |
| form_goals_for_away | 0.00013 |
| form_goals_for_home | 6e-05 |
| form_goals_against_home | -0.00011 |
| rest_days_away | -0.00043 |
| rest_days_home | -0.00116 |

## Calibration
| outcome | predicted range | matches | mean predicted | observed |
|---|---|---|---|---|
| home win | 0.0-0.2 | 396 | 0.146 | 0.136 |
| home win | 0.2-0.4 | 1516 | 0.31 | 0.303 |
| home win | 0.4-0.6 | 1659 | 0.491 | 0.468 |
| home win | 0.6-0.8 | 790 | 0.68 | 0.694 |
| home win | 0.8-1.0 | 106 | 0.847 | 0.858 |
| draw | 0.0-0.2 | 553 | 0.159 | 0.161 |
| draw | 0.2-0.4 | 3913 | 0.267 | 0.262 |
| draw | 0.4-0.6 | 1 | 0.403 | 0.0 |
| away win | 0.0-0.2 | 1379 | 0.13 | 0.141 |
| away win | 0.2-0.4 | 1914 | 0.292 | 0.301 |
| away win | 0.4-0.6 | 893 | 0.488 | 0.523 |
| away win | 0.6-0.8 | 260 | 0.669 | 0.65 |
| away win | 0.8-1.0 | 21 | 0.839 | 0.714 |

## Performance by league
| league | matches | log loss | RPS | top-pick accuracy |
|---|---|---|---|---|
| D1 | 768.0 | 0.9941 | 0.2027 | 0.53 |
| E0 | 963.0 | 1.0055 | 0.2052 | 0.519 |
| F1 | 783.0 | 0.9865 | 0.2072 | 0.543 |
| I1 | 966.0 | 0.9773 | 0.1951 | 0.532 |
| SP1 | 987.0 | 0.9735 | 0.1968 | 0.533 |

## Performance by team-strength tier
| tier | matches | log loss | RPS | top-pick accuracy |
|---|---|---|---|---|
| high | 1489.0 | 0.9272 | 0.1882 | 0.585 |
| low | 1489.0 | 1.0422 | 0.2128 | 0.476 |
| mid | 1489.0 | 0.9917 | 0.2022 | 0.532 |
