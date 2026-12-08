# Walkthrough

A guided tour of the whole project, in the order the analysis runs. Two formats cover the same material:

* **[TUTORIAL.md](TUTORIAL.md)**: a written tutorial with the key code excerpts and figures. Read it on GitHub, no setup needed.
* **Notebooks**: run the real package code step by step, with the data, tables, and figures saved in the outputs.

| Notebook | What you learn |
|---|---|
| [00_overview.ipynb](00_overview.ipynb) | The research questions, how the pieces connect, the repository map |
| [01_simulated_survey.ipynb](01_simulated_survey.ipynb) | How the simulated survey is generated (rebuilt step by step and checked against the committed CSV), and the "answer key" |
| [02_rq1_elasticities.ipynb](02_rq1_elasticities.ipynb) | OLS, delta method by hand, $0 indicator, log price, ordinal logit, arc elasticities, subgroup tests, mapping sensitivity, truth recovery, Monte Carlo |
| [03_rq23_cost_benefit.ipynb](03_rq23_cost_benefit.ipynb) | The Medicaid cohort model by hand, base case, price sweep, equity, tornado, PSA |
| [04_dashboard_and_tests.ipynb](04_dashboard_and_tests.ipynb) | How the Streamlit app works (driven headlessly), and what each test guarantees |

## Run the notebooks

```bash
pip install -e ".[dev,app]" jupyterlab
jupyter lab walkthrough/
```

Each notebook finds the repository root on its own, so it works from any folder. Notebook 02 runs a short 30-replication Monte Carlo (about 15 seconds); everything else runs in seconds.

> ⚠️ All results come from simulated data and placeholder cohort inputs. They show how the method works, not real findings.
