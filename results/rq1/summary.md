# RQ1 results: price elasticity of demand for the OTC pill

> **Simulated data.** These results show what the analysis produces; they are not findings about real people.

## Main model, overall and by subgroup

Covariate-adjusted OLS of purchase probability on randomly assigned price. Point elasticity at $20, delta-method 95% CIs.

| Subgroup | n | Elasticity | 95% CI low | 95% CI high | CI width |
|---|---|---|---|---|---|
| Overall | 6000 | -0.582 | -0.596 | -0.568 | 0.029 |
| Uninsured | 1113 | -0.728 | -0.761 | -0.694 | 0.068 |
| Insured | 4887 | -0.552 | -0.567 | -0.536 | 0.032 |
| Medicaid | 1330 | -0.628 | -0.658 | -0.597 | 0.061 |
| Private insurance | 3254 | -0.523 | -0.542 | -0.504 | 0.039 |
| Adolescents (15–19) | 799 | -0.708 | -0.745 | -0.670 | 0.074 |
| Adults (20–45) | 5201 | -0.563 | -0.579 | -0.548 | 0.031 |
| People of color | 2909 | -0.591 | -0.612 | -0.571 | 0.041 |
| White, non-Hispanic | 3091 | -0.574 | -0.594 | -0.553 | 0.040 |
| Black, non-Hispanic | 971 | -0.616 | -0.652 | -0.580 | 0.072 |
| Hispanic | 1253 | -0.609 | -0.639 | -0.578 | 0.061 |
| Prior: no method | 1106 | -0.697 | -0.731 | -0.663 | 0.068 |
| Prior: less-effective method | 1406 | -0.668 | -0.696 | -0.639 | 0.057 |
| Prior: more-effective method | 3488 | -0.518 | -0.537 | -0.500 | 0.037 |
| Rural | 1084 | -0.592 | -0.628 | -0.557 | 0.071 |

![Demand curve](demand_curve_overall.png)

![Elasticity by subgroup](elasticity_by_subgroup.png)

## Robustness across models (overall)

| Model | Elasticity | 95% CI low | 95% CI high | Zero-price effect |
|---|---|---|---|---|
| OLS (proposal) | -0.582 | -0.596 | -0.568 |  |
| OLS + $0 indicator | -0.570 | -0.586 | -0.554 | 0.028 |
| OLS, log price ($5-$40) | -0.532 | -0.550 | -0.513 |  |
| Ordinal logit | -0.635 | -0.655 | -0.615 |  |

The $0 arm sits 0.028 above the linear demand curve (SE 0.007), meaning demand rises beyond the price effect when the pill is free. The log-price model uses only the $5–$40 arms, because log(0) is undefined.

## Arc elasticities across the demand curve (overall)

| Price interval ($) | Arc elasticity | 95% CI low | 95% CI high |
|---|---|---|---|
| 0-5 | -0.061 | -0.071 | -0.052 |
| 5-10 | -0.165 | -0.202 | -0.125 |
| 10-20 | -0.390 | -0.438 | -0.337 |
| 20-30 | -0.869 | -0.985 | -0.758 |
| 30-40 | -1.558 | -1.767 | -1.358 |

Demand is inelastic at low prices and becomes elastic (|ε| > 1) above about $30.

## Sensitivity to the Likert-to-probability mapping (overall, main model)

| Mapping | Values (very unlikely → very likely) | Elasticity | 95% CI low | 95% CI high |
|---|---|---|---|---|
| proposal | 0.1, 0.3, 0.5, 0.7, 0.9 | -0.582 | -0.596 | -0.568 |
| equal_interval | 0.0, 0.25, 0.5, 0.75, 1.0 | -0.726 | -0.745 | -0.707 |
| conservative | 0.02, 0.1, 0.25, 0.45, 0.75 | -0.844 | -0.863 | -0.824 |

## Do groups differ in price sensitivity?

Price × group interaction in OLS. A negative difference means the first group loses more purchase probability per extra dollar.

| contrast | slope_difference | se | ci_low | ci_high | p_value |
|---|---|---|---|---|---|
| Uninsured vs insured | -0.0024 | 0.0004 | -0.0031 | -0.0017 | 0.0000 |
| Adolescents vs adults | -0.0022 | 0.0004 | -0.0029 | -0.0014 | 0.0000 |
| People of color vs White | 0.0001 | 0.0003 | -0.0005 | 0.0007 | 0.6719 |
| Prior non-users vs prior more-effective users | -0.0019 | 0.0004 | -0.0027 | -0.0011 | 0.0000 |
| Prior less-effective vs prior more-effective users | -0.0026 | 0.0004 | -0.0033 | -0.0019 | 0.0000 |

## Does the analysis recover the known truth?

Each model is compared with the value it should converge to under the simulation's known settings. The main OLS model targets the linear-fit elasticity. The ordinal logit targets the true local (point) elasticity.

In this one dataset, the share of subgroups whose 95% CI contains the truth is OLS (proposal): 53%, OLS + $0 indicator: 60%, Ordinal logit: 67%. All subgroups share the same random draw, so a single dataset can miss together. The repeated-simulation check below is the real test of the estimators.

| model | subgroup | true_elasticity | estimate | ci_low | ci_high | bias | ci_covers_truth |
|---|---|---|---|---|---|---|---|
| OLS (proposal) | overall | -0.557 | -0.582 | -0.596 | -0.568 | -0.025 | no |
| OLS + $0 indicator | overall | -0.547 | -0.570 | -0.586 | -0.554 | -0.023 | no |
| Ordinal logit | overall | -0.613 | -0.635 | -0.655 | -0.615 | -0.022 | no |
| OLS (proposal) | uninsured | -0.725 | -0.728 | -0.761 | -0.694 | -0.002 | yes |
| OLS + $0 indicator | uninsured | -0.706 | -0.702 | -0.738 | -0.665 | 0.004 | yes |
| Ordinal logit | uninsured | -0.885 | -0.855 | -0.915 | -0.796 | 0.030 | yes |
| OLS (proposal) | insured | -0.524 | -0.552 | -0.567 | -0.536 | -0.028 | no |
| OLS + $0 indicator | insured | -0.515 | -0.543 | -0.560 | -0.525 | -0.028 | no |
| Ordinal logit | insured | -0.562 | -0.595 | -0.616 | -0.574 | -0.033 | no |
| OLS (proposal) | medicaid | -0.631 | -0.628 | -0.658 | -0.597 | 0.004 | yes |
| OLS + $0 indicator | medicaid | -0.619 | -0.617 | -0.651 | -0.584 | 0.002 | yes |
| Ordinal logit | medicaid | -0.715 | -0.691 | -0.735 | -0.646 | 0.024 | yes |
| OLS (proposal) | private | -0.484 | -0.523 | -0.542 | -0.504 | -0.039 | no |
| OLS + $0 indicator | private | -0.476 | -0.515 | -0.537 | -0.494 | -0.039 | no |
| Ordinal logit | private | -0.506 | -0.561 | -0.585 | -0.537 | -0.055 | no |
| OLS (proposal) | adolescent_15_19 | -0.658 | -0.708 | -0.745 | -0.670 | -0.050 | no |
| OLS + $0 indicator | adolescent_15_19 | -0.641 | -0.700 | -0.739 | -0.660 | -0.058 | no |
| Ordinal logit | adolescent_15_19 | -0.776 | -0.820 | -0.885 | -0.755 | -0.044 | yes |
| OLS (proposal) | adult_20_45 | -0.543 | -0.563 | -0.579 | -0.548 | -0.020 | no |
| OLS + $0 indicator | adult_20_45 | -0.533 | -0.550 | -0.567 | -0.533 | -0.017 | yes |
| Ordinal logit | adult_20_45 | -0.591 | -0.611 | -0.631 | -0.590 | -0.020 | yes |
| OLS (proposal) | people_of_color | -0.581 | -0.591 | -0.612 | -0.571 | -0.011 | yes |
| OLS + $0 indicator | people_of_color | -0.569 | -0.576 | -0.599 | -0.553 | -0.007 | yes |
| Ordinal logit | people_of_color | -0.648 | -0.645 | -0.674 | -0.616 | 0.003 | yes |
| OLS (proposal) | white_nh | -0.536 | -0.574 | -0.594 | -0.553 | -0.037 | no |
| OLS + $0 indicator | white_nh | -0.526 | -0.564 | -0.586 | -0.541 | -0.037 | no |
| Ordinal logit | white_nh | -0.582 | -0.627 | -0.653 | -0.600 | -0.045 | no |
| OLS (proposal) | black_nh | -0.600 | -0.616 | -0.652 | -0.580 | -0.016 | yes |
| OLS + $0 indicator | black_nh | -0.586 | -0.610 | -0.650 | -0.570 | -0.024 | yes |
| Ordinal logit | black_nh | -0.674 | -0.684 | -0.737 | -0.632 | -0.010 | yes |
| OLS (proposal) | hispanic | -0.589 | -0.609 | -0.639 | -0.578 | -0.020 | yes |
| OLS + $0 indicator | hispanic | -0.577 | -0.592 | -0.626 | -0.559 | -0.015 | yes |
| Ordinal logit | hispanic | -0.662 | -0.666 | -0.711 | -0.622 | -0.004 | yes |
| OLS (proposal) | prior_none | -0.681 | -0.697 | -0.731 | -0.663 | -0.016 | yes |
| OLS + $0 indicator | prior_none | -0.656 | -0.677 | -0.715 | -0.640 | -0.022 | yes |
| Ordinal logit | prior_none | -0.806 | -0.811 | -0.868 | -0.755 | -0.005 | yes |
| OLS (proposal) | prior_less_effective | -0.611 | -0.668 | -0.696 | -0.639 | -0.056 | no |
| OLS + $0 indicator | prior_less_effective | -0.599 | -0.647 | -0.679 | -0.616 | -0.048 | no |
| Ordinal logit | prior_less_effective | -0.690 | -0.751 | -0.795 | -0.707 | -0.061 | no |
| OLS (proposal) | prior_more_effective | -0.505 | -0.518 | -0.537 | -0.500 | -0.014 | yes |
| OLS + $0 indicator | prior_more_effective | -0.499 | -0.512 | -0.532 | -0.491 | -0.013 | yes |
| Ordinal logit | prior_more_effective | -0.537 | -0.552 | -0.576 | -0.529 | -0.015 | yes |
| OLS (proposal) | rural | -0.571 | -0.592 | -0.628 | -0.557 | -0.021 | yes |
| OLS + $0 indicator | rural | -0.560 | -0.584 | -0.624 | -0.545 | -0.024 | yes |
| Ordinal logit | rural | -0.633 | -0.659 | -0.709 | -0.609 | -0.026 | yes |

## Repeated-simulation check (Monte Carlo)

The survey was re-simulated 200 times with new seeds (`python -m otcpill.validation`). If the estimators work, bias should be near zero, the reported SE should match the spread of estimates across datasets, and about 95% of CIs should contain the truth.

| model | subgroup | reps | mean_truth | bias | empirical_sd | mean_reported_se | coverage_95 |
|---|---|---|---|---|---|---|---|
| OLS (proposal) | overall | 200 | -0.5567 | -0.0001 | 0.0081 | 0.0074 | 0.9350 |
| OLS + $0 indicator | overall | 200 | -0.5458 | -0.0001 | 0.0091 | 0.0082 | 0.9400 |
| OLS (proposal) | uninsured | 200 | -0.7174 | -0.0015 | 0.0165 | 0.0174 | 0.9500 |
| OLS + $0 indicator | uninsured | 200 | -0.6985 | -0.0011 | 0.0178 | 0.0189 | 0.9600 |
| OLS (proposal) | adolescent_15_19 | 200 | -0.6642 | 0.0001 | 0.0206 | 0.0208 | 0.9650 |
| OLS + $0 indicator | adolescent_15_19 | 200 | -0.6473 | 0.0004 | 0.0226 | 0.0227 | 0.9600 |
| OLS (proposal) | people_of_color | 200 | -0.5789 | -0.0003 | 0.0109 | 0.0107 | 0.9450 |
| OLS + $0 indicator | people_of_color | 200 | -0.5671 | -0.0004 | 0.0125 | 0.0118 | 0.9550 |
| OLS (proposal) | prior_none | 200 | -0.6823 | -0.0012 | 0.0193 | 0.0179 | 0.9400 |
| OLS + $0 indicator | prior_none | 200 | -0.6575 | -0.0005 | 0.0209 | 0.0196 | 0.9500 |
| OLS (proposal) | prior_less_effective | 200 | -0.6106 | 0.0004 | 0.0154 | 0.0153 | 0.9700 |
| OLS + $0 indicator | prior_less_effective | 200 | -0.5977 | 0.0003 | 0.0175 | 0.0169 | 0.9600 |
