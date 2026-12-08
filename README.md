# How price shapes access to the OTC birth control pill

**Price elasticity, uptake modeling, and a Medicaid cost–benefit analysis of the over-the-counter (OTC) oral contraceptive pill**

> ⚠️ **This project uses simulated data.** The real survey data are not yet available. Every number shown here comes from a documented simulation (`config/simulation.yaml`). The code is written so the real data can be swapped in without changes.

![Dashboard preview](docs/dashboard_preview.png)

**What this project shows:** a complete health-economics pipeline running from a randomized stated-preference price experiment to Medicaid budget impact. It covers causal estimation of price elasticity, validation against known truth, a decision-analytic cohort model, a cost–benefit analysis with one-way and probabilistic sensitivity analysis, and an interactive policy dashboard. Everything is reproducible from a single seed and covered by tests.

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
| RQ2 | Decision-analytic 1-year cohort model of 100,000 Medicaid enrollees, stated-preference calibration, pregnancies averted by initiators and switchers | ✅ (NSFG cohort shares pending) |
| RQ3 | Medicaid cost–benefit analysis: benefit–cost ratios overall and by subgroup, one-way (tornado) and probabilistic sensitivity analysis (5,000 draws) | ✅ |
| Dashboard | Interactive Streamlit app: pick a subsidy price, change any assumption, and see demand, pregnancies averted, benefit–cost ratio, uncertainty, and equity results update live | ✅ |

## Guided walkthrough

New to the code? Start with [`walkthrough/`](walkthrough/): a written [tutorial](walkthrough/TUTORIAL.md) and five executed notebooks that rebuild the simulated data, estimate the elasticities, and run the cost–benefit model step by step.

## Repository layout

```
config/simulation.yaml     Simulation settings (every assumption in one place)
config/model.yaml          RQ2/RQ3 inputs: base case, ranges, PSA distributions, sources
src/otcpill/simulate.py    Generates the simulated survey and its "answer key"
src/otcpill/subgroups.py   Shared subgroup definitions
src/otcpill/elasticity.py  RQ1 estimators (OLS, $0 indicator, log price, ordinal logit, arc)
src/otcpill/rq1.py         Runs RQ1 end to end: tables, figures, summary report
src/otcpill/validation.py  Monte Carlo check of bias and CI coverage
src/otcpill/cba.py         RQ2/RQ3 cohort model, one-way sensitivity, PSA
src/otcpill/rq23.py        Runs RQ2/RQ3 end to end: tables, figures, summary report
app/streamlit_app.py       Interactive dashboard
data/simulated/            Simulated survey (CSV) and true parameters (JSON)
results/rq1/               RQ1 output (CSV tables, figures, summary.md)
results/rq23/              RQ2/RQ3 output (CSV tables, figures, summary.md)
docs/data_dictionary.md    Variable definitions
tests/                     Automated checks
walkthrough/               Step-by-step tutorial and notebooks
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app]"
python -m otcpill.simulate --config config/simulation.yaml --out data/simulated
python -m otcpill.validation --reps 200 --out results/rq1   # ~2 min
python -m otcpill.rq1 --truth data/simulated/true_parameters.json --out results/rq1
python -m otcpill.rq23 --config config/model.yaml --out results/rq23
pytest
streamlit run app/streamlit_app.py   # dashboard at http://localhost:8501
```

The simulation is seeded, so it reproduces the committed data exactly.

### Put the dashboard online

The app is ready for [Streamlit Community Cloud](https://streamlit.io/cloud), which is free. Sign in with GitHub, choose **Create app**, pick this repository and branch, and set the main file path to `app/streamlit_app.py`. Dependencies install from `requirements.txt`.

### Switching to the real data

1. Put the real survey file in `data/real/`. That folder is git-ignored, so real data never get committed. Match the column names in [`docs/data_dictionary.md`](docs/data_dictionary.md).
2. Run `python -m otcpill.rq1 --data data/real/survey.csv --out results/rq1`, leaving out `--truth`.
3. Replace the `PLACEHOLDER` values in `config/model.yaml` with NSFG estimates, then run `python -m otcpill.rq23 --real-data`.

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

## RQ2 and RQ3 results (simulated data, placeholder cohort inputs)

![Benefit–cost ratio by scenario](results/rq23/bcr_by_scenario.png)

Per 100,000 Medicaid enrollees ages 15–45 over one year:

| | Free ($0) | $5 | $10 |
|---|---|---|---|
| Additional pill users (calibrated) | 1,424 | 934 | 622 |
| Pregnancies averted | 395 | 260 | 173 |
| Medicaid program cost | $1.30M | $0.89M | $0.55M |
| Net benefit | $3.84M | $2.49M | $1.70M |
| Benefit–cost ratio (95% PSA interval) | 3.9 (1.9–6.6) | 3.8 (1.8–6.4) | 4.1 (1.9–7.0) |

- **Every scenario pays for itself.** In 5,000 probabilistic draws, the benefit–cost ratio exceeds 1 in more than 99.9% of draws for every scenario.
- **Free averts the most pregnancies; $10 returns the most per dollar.** This is the policy trade-off between reach and efficiency.
- **The pregnancy rate among non-users, cost per pregnancy, and calibration factor drive the ratio.** Baseline uptake and at-risk share scale costs and benefits equally. They change the program's size but not its benefit–cost ratio.
- **Adolescents get the highest return** (BCR 4.5 at $5), because they are the most price-sensitive.
- The model reproduces the proposal's worked example exactly (`tests/test_cba.py`).

Full results: [`results/rq23/summary.md`](results/rq23/summary.md).

## Limitations and next steps

- **Simulated survey.** Results show the method, not the answer. The simulation's settings are illustrative.
- **NSFG cohort shares are placeholders** (at-risk share, method mix, age and race composition). The next step is to process the NSFG 2022–2023 public-use file.
- **Stated vs revealed preference.** Calibration handles hypothetical bias with a single factor (0.33–0.67). Validating against pharmacy sales data would be stronger.
- **One-year static model.** Continuation, discontinuation, and longer-run savings are not modeled. Benefits count only Medicaid maternal costs, which is a lower bound.
- **Possible extensions:** an R version, a payer scenario for uninsured people, and use of the survey's other price items (willingness to pay, response to a 25% price increase).

## Author

Wondi Manalew: health economist (impact evaluation, cost–benefit analysis, causal inference).
