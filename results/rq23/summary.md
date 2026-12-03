# RQ2 and RQ3 results: uptake, pregnancies averted, and Medicaid cost–benefit

> **Simulated data and placeholder inputs.** Elasticities come from the simulated survey. Cohort shares marked PLACEHOLDER in `config/model.yaml` await the NSFG extract. These numbers show how the model works; they are not findings.

## Base case

One-year static cohort of 100,000 Medicaid enrollees ages 15–45. Elasticities come from RQ1 (OLS + $0 indicator): initiation elasticity for former non-users, upgrading elasticity for less-effective-method users. Costs count the subsidy for all projected users, not only new ones, which is conservative.

| Per 100,000 enrollees | Free ($0) | $5 | $10 |
|---|---|---|---|
| At-risk group | 25,000 | 25,000 | 25,000 |
| Baseline OTC users at $20 | 3,750 | 3,750 | 3,750 |
| Additional users (before calibration) | 2,848 | 1,867 | 1,245 |
| Additional users (calibrated) | 1,424 | 934 | 622 |
|   of whom initiators (no prior method) | 796 | 524 | 349 |
|   of whom switchers (less-effective method) | 628 | 410 | 273 |
| Total projected users | 5,174 | 4,684 | 4,372 |
| Pregnancies averted | 395 | 260 | 173 |
| Subsidy cost | $1,241,745 | $843,035 | $524,682 |
| Administrative cost | $62,087 | $42,152 | $26,234 |
| Total program cost | $1,303,833 | $885,187 | $550,917 |
| Benefit (Medicaid pregnancy costs avoided) | $5,138,934 | $3,378,203 | $2,252,136 |
| Net benefit | $3,835,102 | $2,493,016 | $1,701,219 |
| Benefit–cost ratio | 3.94 | 3.82 | 4.09 |
| Cost per pregnancy averted | $3,298 | $3,406 | $3,180 |

![Benefit–cost ratio by scenario](bcr_by_scenario.png)

## Probabilistic sensitivity analysis

5,000 joint draws of every input, including RQ1 elasticity uncertainty (truncated normal around each estimate).

| Scenario | Pregnancies averted (95% interval) | Net benefit (95% interval) | BCR (95% interval) | P(BCR > 1) |
|---|---|---|---|---|
| Free ($0) | 395 (162–779) | $3,819,116 ($1,008,871–$8,626,354) | 3.90 (1.92–6.55) | 100.0% |
| $5 | 259 (107–510) | $2,482,709 ($631,127–$5,647,999) | 3.79 (1.83–6.41) | 100.0% |
| $10 | 173 (71–340) | $1,694,401 ($451,055–$3,816,504) | 4.06 (1.95–6.96) | 100.0% |

![Cost-effectiveness plane](ce_plane.png)

## One-way sensitivity analysis

The benefit–cost ratio is most sensitive to: Annual pregnancy rate, no method; Medicaid cost per pregnancy (maternal, 2024 USD); Stated-preference calibration factor; Pill typical-use failure rate.

Some inputs do not move the ratio at all: Share of cohort at risk (sexually active, no or less-effective method); Baseline OTC pill uptake at $20. They scale costs and benefits by the same factor, so they change the size of the program (and net benefit) but not its return per dollar. See the net-benefit tornado.

![Tornado, BCR](tornado_bcr.png)

![Tornado, net benefit](tornado_net_benefit.png)

## Equity breakdown

Each group's at-risk share comes from NSFG (placeholders for now). Its price sensitivity is RQ1's subgroup elasticity relative to the overall estimate.

| Group | BCR, Free ($0) | BCR, $5 | BCR, $10 | Averted per 1,000 at risk, Free ($0) | Averted per 1,000 at risk, $5 | Averted per 1,000 at risk, $10 |
|---|---|---|---|---|---|---|
| Adolescents (15–19) | 4.48 | 4.48 | 4.86 | 18.97 | 12.76 | 8.51 |
| Adults (20–45) | 3.85 | 3.71 | 3.97 | 15.33 | 10.04 | 6.69 |
| People of color | 3.97 | 3.85 | 4.13 | 15.97 | 10.51 | 7.01 |
| White, non-Hispanic | 3.91 | 3.78 | 4.05 | 15.66 | 10.28 | 6.85 |

Medicaid enrollees are insured by definition, so insurance status is not a dimension of this cohort. Uninsured people would be covered by a separate program (for example, a state-funded subsidy), modeled as a future extension.
