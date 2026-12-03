# Data dictionary: simulated survey (`data/simulated/survey_simulated.csv`)

One row per respondent. **All values are simulated** from `config/simulation.yaml`; no real person's data is included. The layout mirrors the real stated-preference survey so the analysis can later run on real data without changes.

Eligibility in the real survey (ages 15–45, obtaining oral contraceptive pills by prescription or over the counter, able to become pregnant, not wanting pregnancy in the next year) is assumed to hold for everyone in the simulated file.

| Column | Type | Values | Notes |
|---|---|---|---|
| `respondent_id` | string | `R00001` … | Unique ID |
| `recruitment_source` | category | `pharmacy_chain`, `brand_website`, `research_panel` | Generic labels for the recruitment channels |
| `state` | category | 42 two-letter state codes | Weighted roughly by population |
| `rural` | 0/1 | | 1 = rural county of residence |
| `age` | integer | 15–45 | |
| `adolescent` | 0/1 | | 1 = age 15–19 |
| `race_ethnicity` | category | `white_nh`, `black_nh`, `hispanic`, `asian_nh`, `other_multiracial_nh` | `nh` = non-Hispanic |
| `household_income` | category | `<25k`, `25-49k`, `50-74k`, `75-99k`, `100k+` | Annual household income (USD) |
| `insurance` | category | `private`, `medicaid`, `uninsured`, `other` | |
| `channel` | category | `otc`, `rx` | How pills were obtained at the index visit |
| `prior_method` | category | `none`, `less_effective`, `more_effective` | Method used just before the index visit. Less effective = condoms or emergency contraception. More effective = prescription pill, injectable, IUD, or implant |
| `price_assigned` | integer | 0, 5, 10, 20, 30, 40 | Randomly assigned monthly out-of-pocket price (USD), equal allocation |
| `purchase_likelihood` | category | `very_unlikely` … `very_likely` | Answer to: "If the OTC pill were priced at $[X] per month, paid fully out of pocket, how likely would you be to purchase it for your own use?" |
| `purchase_likelihood_code` | integer | 1–5 | 1 = very unlikely, 5 = very likely |

## Companion file: `data/simulated/true_parameters.json`

The "answer key" implied by the simulation settings, for each analytic subgroup (defined in `src/otcpill/subgroups.py`). Outcomes are on the analysis scale, with Likert answers mapped to purchase probabilities of 0.1 / 0.3 / 0.5 / 0.7 / 0.9.

| Field | Meaning |
|---|---|
| `expected_purchase_prob_by_price` | True mean purchase probability at each price arm |
| `point_elasticity_at_ref` | True point elasticity of demand at the $20 reference price (local derivative) |
| `linear_elasticity_all_prices` | What the proposal's estimator, β × P / Q̂(P) from a linear fit across all six arms, converges to |
| `linear_elasticity_positive_prices` | Same, fitting only the $5–$40 arms (the target when a $0 indicator is included) |
| `arc_elasticities` | True midpoint arc elasticities between adjacent price arms |
| `zero_price_effect` | Extra demand at $0 beyond what the price slope predicts |

The point and linear elasticities differ on purpose. The Likert scale squeezes responses near its ends, so a straight line fitted across $0–$40 differs from the local slope at $20. Comparing the two shows how much the choice of estimator matters.
