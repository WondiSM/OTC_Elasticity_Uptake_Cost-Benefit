# Walkthrough tutorial: from a simulated price experiment to a Medicaid cost–benefit analysis

This tutorial explains every step of the project in plain prose, with the key lines of code and the figures they produce. It follows the same order as the analysis, and each section links to the notebook that runs the code live:

| Section | Notebook |
|---|---|
| [0. The big picture](#0-the-big-picture) | [`00_overview.ipynb`](00_overview.ipynb) |
| [1. The simulated survey](#1-the-simulated-survey) | [`01_simulated_survey.ipynb`](01_simulated_survey.ipynb) |
| [2. RQ1: price elasticity](#2-rq1-price-elasticity) | [`02_rq1_elasticities.ipynb`](02_rq1_elasticities.ipynb) |
| [3. RQ2 and RQ3: uptake and cost–benefit](#3-rq2-and-rq3-uptake-pregnancies-averted-and-cost-benefit) | [`03_rq23_cost_benefit.ipynb`](03_rq23_cost_benefit.ipynb) |
| [4. The dashboard and the tests](#4-the-dashboard-and-the-tests) | [`04_dashboard_and_tests.ipynb`](04_dashboard_and_tests.ipynb) |

> ⚠️ **Simulated data.** All numbers come from a simulation and placeholder cohort inputs. They show how the method works; they are not findings.

**How to use this.** Read a section here for the "why", then open the notebook to see the "how" with live output. To run the notebooks yourself:

```bash
pip install -e ".[dev,app]" jupyterlab
jupyter lab walkthrough/
```

---

## 0. The big picture

Three questions, each feeding the next:

1. **RQ1.** How much does demand for the OTC pill respond to price, overall and by subgroup?
2. **RQ2.** If Medicaid cut the out-of-pocket price from $20 to $0, $5, or $10, how many more people would use the pill, and how many pregnancies would be averted?
3. **RQ3.** Do the subsidy's costs pay for themselves through averted Medicaid pregnancy costs?

```
config/simulation.yaml → simulate.py → survey CSV (+ answer key)
                                    → elasticity.py / rq1.py → RQ1 elasticities
config/model.yaml ───────────────────→ cba.py / rq23.py      → RQ2/RQ3 results
                                    → app/streamlit_app.py (live)
```

Two design choices run through the code:

* **Assumptions live in YAML, not code.** `config/simulation.yaml` describes the simulated world; `config/model.yaml` gives every cost–benefit input a base value, a range, a PSA distribution, and a source.
* **The analysis doesn't know the data are simulated.** `rq1.py` reads a CSV with the real survey's column names. When the real data arrive, you point `--data` at them and drop `--truth`.

Each analysis has a **module of pure functions** (`elasticity.py`, `cba.py`) that you can test and reuse, and a **runner** (`rq1.py`, `rq23.py`) that loops over subgroups or scenarios and writes files.

---

## 1. The simulated survey

*Code: `src/otcpill/simulate.py`. Notebook: [`01_simulated_survey.ipynb`](01_simulated_survey.ipynb).*

### Why simulate, and why write down the DGP

The real survey isn't ready. A simulation lets us build and test the whole pipeline now, and because we write down the data-generating process (DGP) ourselves, we know the **true** elasticities. That turns "the model ran" into "the model recovered the right answer", which is the strongest evidence you can give that the code works.

### Step 1: respondents (`draw_respondents`)

Characteristics are drawn in a deliberate order so realistic correlations appear:

**age → race/ethnicity → income (shifted by race) → insurance (by income) → rural → purchase channel (by insurance and age) → prior method (by channel)**

Income uses a log-odds shift. Adding 0.45 to the log share of the two lowest brackets for Black respondents multiplies those shares by e^0.45 ≈ 1.57 before renormalizing:

```python
logit = np.log(base_shares)
logit[:2] += shift                         # two lowest income brackets
income[idx] = _choice(rng, levels, np.exp(logit), idx.size)   # _choice renormalizes
```

The chain matters for the analysis: subgroups overlap (the uninsured are lower-income on average), which is the kind of confounding the adjusted models have to handle in real data.

### Step 2: randomize price

```python
df["price_assigned"] = rng.permutation(np.resize([0, 5, 10, 20, 30, 40], len(df)))
```

`np.resize` repeats the six arms to exactly 1,000 each, and `permutation` shuffles them. This is complete randomization with equal allocation. Because price is independent of everything else, the difference in mean outcomes across arms identifies the price effect by itself. The notebook shows a balance table to confirm it.

### Step 3: each person's demand (`demand_parameters`, `latent_probability`)

$$p_i(P) = \text{clip}\big(a_i - b_i P + 0.06\cdot\mathbb 1[P=0],\ 0.02,\ 0.98\big)$$

* **Intercept** $a_i$ = 0.80 + shifts for prior method and channel + N(0, 0.12) heterogeneity.
* **Slope** $b_i$ = 0.015 × exp(sum of log-slope shifts). Shifts are multiplicative: uninsured ×1.25, adolescent ×1.20, prior non-user ×1.11, lowest income ×1.11, Black or Hispanic ×1.06, and so on. Multiplicative shifts keep every slope positive.
* **Zero-price effect:** +0.06 when the pill is free, beyond the linear trend.

![Intercepts and slopes](figures/01_intercepts_slopes.png)

### Step 4: from probability to a Likert answer (`draw_likert`)

```python
z = p + rng.normal(0, 0.18, size=p.shape)
code = np.searchsorted([0.2, 0.4, 0.6, 0.8], z) + 1     # 1 = very unlikely ... 5 = very likely
```

This latent-variable-plus-cutpoints structure is exactly what an ordered logit assumes, which is why RQ1 uses ordinal logit as a robustness check.

![Likert answers by price](figures/01_likert_by_price.png)

The notebook rebuilds the data step by step with the same seed and confirms it is **identical** to the committed `data/simulated/survey_simulated.csv`.

### Step 5: the answer key (`true_parameters`)

The analysis maps answers back to probabilities (0.1, 0.3, 0.5, 0.7, 0.9). That mapping squeezes the ends: someone with p = 0.98 can at most report 0.9.

![The Likert squeeze](figures/01_likert_squeeze.png)

So the demand curve the analysis sees is a bent version of the latent one, and "the true elasticity" needs a precise definition. The answer key (`data/simulated/true_parameters.json`) stores several, each the target of a particular estimator:

| Field | Meaning | Targeted by |
|---|---|---|
| `point_elasticity_at_ref` | Local derivative at $20 × 20 / Q(20) (overall −0.61) | Ordinal logit |
| `linear_elasticity_all_prices` | What a straight-line fit over all arms converges to (−0.56) | OLS (proposal) |
| `linear_elasticity_positive_prices` | Same on $5–$40 only (−0.55) | OLS + $0 indicator |
| `arc_elasticities` | Midpoint elasticity between adjacent arms | Arc estimator |
| `zero_price_effect` | Extra demand at $0 on the analysis scale (0.033) | $0 indicator |

Computing these uses a closed form for the expected mapped answer: the probability of each Likert bin is Φ((c_k − p)/σ) − Φ((c_{k−1} − p)/σ), times the mapped values.

![True demand by group](figures/01_true_demand_by_group.png)

---

## 2. RQ1: price elasticity

*Code: `src/otcpill/elasticity.py`, `src/otcpill/rq1.py`, `src/otcpill/validation.py`. Notebook: [`02_rq1_elasticities.ipynb`](02_rq1_elasticities.ipynb).*

### The outcome and the raw data

`add_outcome` maps Likert codes to `q` ∈ {0.1, …, 0.9} and adds a `zero_price` dummy. Then the simplest, model-free view: mean `q` in each price arm (`arm_means`). Under randomization these are unbiased estimates of average demand at each price.

![Arm means vs truth](figures/02_arm_means.png)

### The main model: adjusted OLS

$$q_i = \alpha + \beta P_i + X_i'\gamma + \varepsilon_i$$

with income, insurance, race/ethnicity (categorical), age, and rural as covariates, and **HC1 robust standard errors** (the bounded outcome is heteroskedastic by construction). The formula is built with patsy:

```
q ~ price_assigned + C(household_income) + C(insurance) + C(race_ethnicity) + age + rural
```

The price coefficient is about −0.0146: each extra dollar lowers purchase probability by 1.5 points. Because price is randomized, the unadjusted model gives almost the same slope; covariates only tighten the SE slightly.

**Elasticity at $20.** $\varepsilon = \beta \cdot 20 / \hat Q(20)$, where $\hat Q(20)$ is the mean prediction with every respondent's price set to $20. The code rebuilds the design matrix at $20 using patsy's saved `design_info` (`_design_at_price`) and averages it into $\bar x$, so $\hat Q(20) = \bar x'\hat\theta$.

**Delta-method SE.** $\varepsilon$ is a nonlinear function of the whole coefficient vector, because $\hat Q(20)$ depends on all of it. With gradient $\nabla g = -\beta\cdot 20\,\bar x / Q^2 + (20/Q)\,e_k$:

```python
grad = -beta * p_ref * xbar / q_ref**2
grad[k] += p_ref / q_ref
elas_se = np.sqrt(grad @ V @ grad)
```

The notebook computes this by hand and matches the package to five decimals: **−0.582 (SE 0.007)**. Demand is inelastic at $20, so a 10% price cut raises purchase probability by about 5.8%.

### The zero-price effect

Adding the $0 dummy means the slope comes only from the $5–$40 arms, and the dummy measures how far the $0 arm sits above that line.

![Zero-price effect](figures/02_zero_price.png)

The estimate is +0.028 (SE 0.007), close to the true 0.033. Why not the 0.06 in the config? Because 0.06 is on the latent scale; at $0 most people are already near the top of the Likert scale, where it squeezes. **This model (`OLS + $0 indicator`) is the one RQ2/RQ3 uses.**

### Robustness models

* **Log price** ($q = \alpha + \beta \log P$, so $\varepsilon = \beta/Q$). Log(0) is undefined, so it uses only $5–$40 rather than inventing a near-zero price. Estimate −0.53.
* **Ordinal logit** (statsmodels `OrderedModel`). Predicted category probabilities × the mapping give $\hat Q(P)$ on the same scale; the elasticity is a numerical derivative at $20 with a delta-method SE from a numerical gradient. It targets the **local** elasticity: −0.635 vs truth −0.613.
* **Arc elasticities** between adjacent arms, with bootstrap CIs (1,000 resamples per arm, vectorized). They grow from −0.06 ($0–$5) to −1.56 ($30–$40): demand becomes elastic above about $30. With linear demand, $\varepsilon = \beta P/Q$ grows in magnitude as P rises and Q falls, so one number "at $20" doesn't describe the whole curve.

### Subgroups and difference tests

Each subgroup (`subgroups.py`) refits the model on its rows. `covariate_terms` drops covariates that become constant inside a subgroup (e.g. insurance among the uninsured).

![Elasticity by subgroup](figures/02_forest.png)

Non-overlapping CIs aren't a test, so `slope_difference_tests` stacks two groups and tests the price × group interaction. Uninsured, adolescents, and prior non-users or less-effective users are significantly more price-sensitive (p < 0.001). The people-of-color vs White gap is small in the DGP and not detectable at n = 6,000 (p = 0.67), a useful power lesson for the real survey.

### Likert mapping sensitivity

| Mapping | Values | Elasticity |
|---|---|---|
| proposal | 0.1 … 0.9 | −0.58 |
| equal interval | 0 … 1 | −0.73 |
| conservative | 0.02 … 0.75 | −0.84 |

The mapping moves the estimate more than any model choice, because the elasticity divides by the level $\hat Q(20)$, which the mapping sets.

### Does it recover the truth?

`truth_recovery` compares each model with its own target. In this one dataset, some CIs miss (e.g. overall). That's expected: all subgroups share one random draw and tend to miss together. The real test is `validation.py`, which re-simulates the survey 200 times: bias is essentially zero, reported SEs match the spread of estimates, and **95% CI coverage is 93–97%**. The estimators work.

---

## 3. RQ2 and RQ3: uptake, pregnancies averted, and cost–benefit

*Code: `src/otcpill/cba.py`, `src/otcpill/rq23.py`. Inputs: `config/model.yaml`. Notebook: [`03_rq23_cost_benefit.ipynb`](03_rq23_cost_benefit.ipynb).*

> Several cohort inputs (at-risk share, method mix, subgroup shares) are **PLACEHOLDERs** until the NSFG 2022–2023 file is processed. The model's structure won't change; the numbers will.

A static, one-year cohort model of 100,000 Medicaid enrollees ages 15–45. RQ1 supplies two elasticities: **initiation** (`prior_none`, −0.68) and **upgrading** (`prior_less_effective`, −0.65).

### The model, step by step ($5 scenario)

| Step | Calculation | Result |
|---|---|---|
| 1. At risk | 100,000 × 0.25, split 55% no method / 45% less-effective | 13,750 + 11,250 |
| 2. Baseline OTC users at $20 | at risk × 0.15 | 3,750 |
| 3. Demand response | %ΔQ = ε × (P − 20)/20 = ε × (−75%) | +50.8% / +48.5% |
| | additional users (stated preference) | 1,867 |
| 4. Calibration | × 0.5 for hypothetical bias | 934 (524 initiators, 410 switchers) |
| 5. Pregnancies averted | initiators × (0.50 − 0.09) + switchers × (0.20 − 0.09) | 260 |
| 6. Cost | ($20 − $5) × 12 × **all** 4,684 users + 5% admin | $885,187 |
| 7. Benefit | 260 × $13,000 | $3,378,203 |
| | Net benefit, BCR | $2.49M, **3.82** |

Notes on each step:

* **Step 3** uses the fact that with linear demand, %ΔQ = ε × %ΔP exactly (ε measured at $20). At $0 the zero-price coefficient divided by $\hat Q(20)$ is added as an extra percent. The survey gives the *proportional* response; the cohort inputs give the *level*.
* **Step 6** pays the subsidy to everyone, including people who would have bought at $20 anyway. That's the realistic, conservative choice and the main cost driver.
* **Step 7** counts only Medicaid maternal costs, a lower bound on societal benefit.

```python
r = cba.run_model(5, params, **cba._demand_args(el, cfg), **cba._model_kwargs(cfg))
```

The notebook does each step by hand and matches `run_model` exactly. It also reproduces the proposal's worked example (ε = −1.57: 2,208 users, 640 averted, BCR 7.39), which `tests/test_cba.py` enforces.

**A property worth knowing:** risk share and baseline uptake multiply both costs and benefits, so they change net benefit but **not** the BCR.

### Base case and the price sweep

| | Free ($0) | $5 | $10 |
|---|---|---|---|
| Additional users | 1,424 | 934 | 622 |
| Pregnancies averted | 395 | 260 | 173 |
| Program cost | $1.30M | $0.89M | $0.55M |
| Net benefit | $3.84M | $2.49M | $1.70M |
| BCR | 3.94 | 3.82 | 4.09 |

![Price sweep](figures/03_price_sweep.png)

**Reach vs efficiency.** Free averts the most pregnancies; $10 returns the most per dollar. Why? Write the price cut as c = 20 − P. Additional users (and benefits) grow with c, but cost is c × (baseline + additional users), and the additional-user part grows with c². So BCR ∝ 1/(baseline + const·c), which falls as the cut deepens. Free breaks the pattern slightly because the zero-price effect adds users at no extra subsidy per user.

### Equity

Each group's elasticities are scaled by its RQ1 sensitivity relative to overall (ε_g/ε_overall), and the at-risk population by its placeholder share. Adolescents (ratio 1.23) get the highest BCR (4.48 at $5) and the most pregnancies averted per 1,000 at risk. Subsidy per user is the same for everyone, so a bigger demand response means more benefit per dollar.

### One-way sensitivity (tornado)

Each input moves alone to its low and high value; RQ1 elasticities move across their 95% CIs.

![Tornado](figures/03_tornado.png)

The pregnancy rate without a method, the cost per pregnancy, and the calibration factor dominate. Risk share and baseline uptake don't move the BCR at all (the scale property). The RQ1 elasticities hardly matter because n = 6,000 estimates them precisely. Even at the low end of every range the BCR stays above 2.

### Probabilistic sensitivity analysis

All inputs are drawn together, 5,000 times, and the vectorized model runs once on the arrays. Distributions come from method of moments:

* **Beta** for probabilities: c = m(1−m)/s² − 1, α = mc, β = (1−m)c.
* **Gamma** for costs: shape (m/s)², scale m/shape.
* **Uniform** for calibration (we don't know which value in 0.33–0.67 is likelier).
* **Truncated normal** for elasticities (estimate ± SE, kept negative), which carries RQ1's uncertainty into RQ3.

![PSA inputs](figures/03_psa_inputs.png)

![PSA results](figures/03_psa_results.png)

BCR 95% intervals are about 1.8–6.4 at $5, and in every scenario more than 99.9% of draws have BCR > 1. The width of the interval says where better data would pay off: pregnancy risk without a method and calibration.

---

## 4. The dashboard and the tests

*Code: `app/streamlit_app.py`, `tests/`. Notebook: [`04_dashboard_and_tests.ipynb`](04_dashboard_and_tests.ipynb).*

### How the dashboard works

```bash
streamlit run app/streamlit_app.py
```

A Streamlit app is a script that **re-runs from top to bottom whenever a widget changes**. A slider returns its current value, and everything below it recomputes. Slow steps (reading CSVs, the PSA) are cached with `@st.cache_data`; `cba.run_model` is fast arithmetic and runs on every interaction.

The sidebar builds one slider per parameter in `config/model.yaml`, using its low–high range and base value, so adding a parameter to the YAML adds a slider. Then one call drives the headline metrics:

```python
res = run_model(price, params, **demand_kwargs())
```

The tabs reuse the same function: a price sweep ($0–$19), the PSA and a live tornado, and the equity breakdown. The dashboard isn't a separate model; it's a UI on `cba.run_model`. The notebook proves this by driving the real app headlessly with Streamlit's `AppTest` and showing its metrics equal the notebook's numbers.

### What the tests guarantee

`pytest` runs 24 tests in about 5 seconds. Grouped by step:

* **Data** (`test_simulate.py`): same seed gives identical data, equal allocation, covariate balance across arms, demand slopes down, true elasticities ordered as designed, a plain OLS lands near the truth.
* **RQ1** (`test_elasticity.py`): Likert mapping, main model near the truth, sane delta-method SE, positive zero-price effect, log model drops the $0 arm, ordinal logit runs, arc elasticities grow with price, uninsured more sensitive, Monte Carlo loop runs.
* **RQ2/RQ3** (`test_cba.py`): reproduces the proposal's worked example, zero-price effect only at $0, BCR invariant to scale inputs, vectorized inputs, cheaper price averts more pregnancies, reproducible PSA.

Reading the tests is a fast way to learn what each function promises.

---

## Next steps with real data

1. Put the survey in `data/real/` (git-ignored) using the columns in `docs/data_dictionary.md`, then run `python -m otcpill.rq1 --data data/real/survey.csv --out results/rq1` (no `--truth`).
2. Replace the PLACEHOLDER values in `config/model.yaml` with NSFG estimates and run `python -m otcpill.rq23`.
3. Re-run the notebooks: they call the package, so they update automatically.
