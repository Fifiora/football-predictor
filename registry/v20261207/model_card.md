# Model card

Backend: logistic. Evaluated on 4458 walk-forward predictions.

## Feature importance
| feature | log loss increase when shuffled |
|---|---|
| elo_diff | 0.0239 |
| dc_exp_home | 0.01546 |
| dc_exp_away | 0.01525 |
| form_shots_diff_home | 0.00896 |
| form_shots_diff_away | 0.00519 |
| dc_p_away | 0.00508 |
| dc_p_home | 0.00216 |
| dc_p_draw | 0.00193 |
| form_goals_against_away | 0.00057 |
| form_goals_for_away | 0.00033 |
| form_goals_for_home | 9e-05 |
| rest_days_away | -0.00015 |
| form_goals_against_home | -0.00025 |
| rest_days_home | -0.00121 |

## Calibration
| outcome | predicted range | matches | mean predicted | observed |
|---|---|---|---|---|
| home win | 0.0-0.2 | 399 | 0.145 | 0.133 |
| home win | 0.2-0.4 | 1512 | 0.31 | 0.304 |
| home win | 0.4-0.6 | 1637 | 0.49 | 0.467 |
| home win | 0.6-0.8 | 793 | 0.68 | 0.687 |
| home win | 0.8-1.0 | 117 | 0.849 | 0.838 |
| draw | 0.0-0.2 | 574 | 0.158 | 0.169 |
| draw | 0.2-0.4 | 3883 | 0.269 | 0.262 |
| draw | 0.4-0.6 | 1 | 0.411 | 0.0 |
| away win | 0.0-0.2 | 1402 | 0.13 | 0.146 |
| away win | 0.2-0.4 | 1901 | 0.292 | 0.305 |
| away win | 0.4-0.6 | 869 | 0.488 | 0.521 |
| away win | 0.6-0.8 | 264 | 0.669 | 0.652 |
| away win | 0.8-1.0 | 22 | 0.839 | 0.727 |

## Performance by league
| league | matches | log loss | RPS | top-pick accuracy |
|---|---|---|---|---|
| D1 | 767.0 | 0.9901 | 0.2014 | 0.533 |
| E0 | 961.0 | 1.0085 | 0.2065 | 0.518 |
| F1 | 780.0 | 0.984 | 0.2061 | 0.546 |
| I1 | 965.0 | 0.9804 | 0.1954 | 0.531 |
| SP1 | 985.0 | 0.9759 | 0.1979 | 0.532 |

## Performance by team-strength tier
| tier | matches | log loss | RPS | top-pick accuracy |
|---|---|---|---|---|
| high | 1486.0 | 0.9283 | 0.1884 | 0.585 |
| low | 1486.0 | 1.0398 | 0.212 | 0.48 |
| mid | 1486.0 | 0.9951 | 0.2033 | 0.53 |
