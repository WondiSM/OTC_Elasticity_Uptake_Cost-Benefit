# How price shapes access to the OTC birth control pill

**Price elasticity, uptake modeling, and a Medicaid cost–benefit analysis of the over-the-counter (OTC) oral contraceptive pill**

> ⚠️ **This project uses simulated data.** The real survey data are not yet available. Every number shown here comes from a documented simulation (`config/simulation.yaml`). The code is written so the real data can be swapped in without changes.

## The question

In 2023 the FDA approved the first daily oral contraceptive sold without a prescription. At about $20 a month, out-of-pocket cost may be the next barrier to access, especially for uninsured people, adolescents, and people of color. Most Medicaid programs and insurers don't cover it. This project asks three questions:

1. **RQ1. Price elasticity.** How much does demand for the OTC pill respond to price, overall and by insurance status, age, race/ethnicity, and prior contraceptive method?
2. **RQ2. Uptake and pregnancies averted.** If Medicaid lowered the out-of-pocket price to $0, $5, or $10, how many more people would use the pill, and how many unintended pregnancies would be averted?
3. **RQ3. Cost–benefit.** From Medicaid's perspective, do subsidy costs pay for themselves through averted pregnancy costs? Which groups benefit most?

## Approach

| Step | Method | Status |
|---|---|---|
| Simulated survey | Stated-preference survey with randomized price ($0, $5, $10, $20, $30, $40) and a 5-point purchase-likelihood answer. n = 6,000, with known subgroup elasticities built in | ✅ |
| RQ1 | Likert → probability mapping, OLS and ordinal logit, point and arc elasticities, subgroup estimates and difference tests, zero-price effect, Monte Carlo check of bias and coverage | ✅ |
| RQ2 | Decision-analytic 1-year cohort model of 100,000 Medicaid enrollees (NSFG-based), stated-preference calibration, pregnancies averted | 🔜 |
| RQ3 | Medicaid cost–benefit analysis: benefit–cost ratios by subgroup, one-way (tornado) and probabilistic sensitivity analysis | 🔜 |
| Dashboard | Interactive Streamlit app for exploring price and policy scenarios | 🔜 |

## Repository layout

```
config/simulation.yaml     Simulation settings (every assumption in one place)
src/otcpill/simulate.py    Generates the simulated survey and its "answer key"
src/otcpill/subgroups.py   Shared subgroup definitions
src/otcpill/elasticity.py  RQ1 estimators (OLS, $0 indicator, log price, ordinal logit, arc)
src/otcpill/rq1.py         Runs RQ1 end to end: tables, figures, summary report
src/otcpill/validation.py  Monte Carlo check of bias and CI coverage
data/simulated/            Simulated survey (CSV) and true parameters (JSON)
results/rq1/               RQ1 output (CSV tables, figures, summary.md)
docs/data_dictionary.md    Variable definitions
tests/                     Automated checks
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m otcpill.simulate --config config/simulation.yaml --out data/simulated
python -m otcpill.validation --reps 200 --out results/rq1   # ~2 min
python -m otcpill.rq1 --truth data/simulated/true_parameters.json --out results/rq1
pytest
```

The simulation is seeded, so it reproduces the committed data exactly.

## The simulated data in brief

Each respondent sees one randomly assigned monthly price and says how likely they would be to buy the pill at that price. Behind each answer is a purchase probability that falls linearly with price. Respondents differ in price sensitivity: the slope is steeper for uninsured, adolescent, lower-income, and Black and Hispanic respondents, and for people not using any method before. When the pill is free, demand gets an additional bump (the "zero-price effect"). See [`docs/data_dictionary.md`](docs/data_dictionary.md) for variables, and `data/simulated/true_parameters.json` for the true elasticities the analysis should recover.

True elasticities at the $20 reference price (simulated):

| Group | Point elasticity |
|---|---|
| Overall | −0.61 |
| Uninsured | −0.89 |
| Adolescents (15–19) | −0.78 |
| People of color | −0.65 |
| Prior non-users | −0.81 |

## RQ1 results (simulated)

![Elasticity by subgroup](results/rq1/elasticity_by_subgroup.png)

- **Overall elasticity at $20: −0.58** (95% CI −0.60 to −0.57). Demand is inelastic at the current price, so a subsidy raises use, though less than proportionally.
- **Most price-sensitive groups:** uninsured (−0.73), adolescents (−0.71), and people not using any method before (−0.70). These are the groups a subsidy would reach most. Their differences from comparison groups are statistically significant. The gap between people of color and White respondents is small and not significant at this sample size.
- **Zero-price effect:** when the pill is free, demand is 2.8 percentage points higher than the price slope alone predicts.
- **The demand curve bends.** Arc elasticity rises from −0.06 ($0–$5) to −1.56 ($30–$40), so the response to a subsidy depends on where you start on the curve.
- **The estimators work.** Across 200 re-simulated datasets, bias is under 0.002 and 93–97% of 95% CIs contain the truth.
- **Robustness:** ordinal logit, log price on the $5–$40 arms, and alternative Likert mappings are reported in [`results/rq1/summary.md`](results/rq1/summary.md). The mapping choice moves the estimate the most (−0.58 to −0.84), which is worth flagging for real-data work.

## Author

Wondi Manalew: health economist (impact evaluation, cost–benefit analysis, causal inference).
