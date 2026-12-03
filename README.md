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
| RQ1 | Likert → probability mapping, OLS and ordinal logit, point and arc elasticities, subgroup estimates, zero-price effect, recovery of known truth | 🔜 |
| RQ2 | Decision-analytic 1-year cohort model of 100,000 Medicaid enrollees (NSFG-based), stated-preference calibration, pregnancies averted | 🔜 |
| RQ3 | Medicaid cost–benefit analysis: benefit–cost ratios by subgroup, one-way (tornado) and probabilistic sensitivity analysis | 🔜 |
| Dashboard | Interactive Streamlit app for exploring price and policy scenarios | 🔜 |

## Repository layout

```
config/simulation.yaml     Simulation settings (every assumption in one place)
src/otcpill/simulate.py    Generates the simulated survey and its "answer key"
src/otcpill/subgroups.py   Shared subgroup definitions
data/simulated/            Simulated survey (CSV) and true parameters (JSON)
docs/data_dictionary.md    Variable definitions
tests/                     Automated checks
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m otcpill.simulate --config config/simulation.yaml --out data/simulated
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

## Author

Wondi Manalew: health economist (impact evaluation, cost–benefit analysis, causal inference).
