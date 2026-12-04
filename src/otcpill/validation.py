"""Monte Carlo check of the RQ1 estimators: bias and confidence-interval coverage.

A single simulated dataset can land a few standard errors from the truth by
chance, and every subgroup shares that draw. To judge the estimators
themselves, this module re-simulates the survey many times with different
seeds and summarizes, for each subgroup:

* mean bias of the elasticity estimate relative to its true target,
* the empirical standard deviation of the estimates vs the mean reported SE,
* the share of 95% confidence intervals that contain the truth (target: ~95%).

Run from the repository root::

    python -m otcpill.validation --reps 200 --out results/rq1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from otcpill.elasticity import add_outcome, ols_elasticity
from otcpill.simulate import load_config, simulate

DEFAULT_SUBGROUPS = [
    "overall", "uninsured", "adolescent_15_19", "people_of_color",
    "prior_none", "prior_less_effective",
]

SPECS = {
    "OLS (proposal)": ({}, "linear_elasticity_all_prices"),
    "OLS + $0 indicator": ({"zero_indicator": True}, "linear_elasticity_positive_prices"),
}


def monte_carlo(cfg: dict, reps: int = 200, subgroups: list[str] | None = None) -> pd.DataFrame:
    subgroups = subgroups or DEFAULT_SUBGROUPS
    rows = []
    for r in range(reps):
        c = {**cfg, "seed": int(cfg["seed"]) + 1000 + r}
        raw, truth = simulate(c)
        df = add_outcome(raw)
        for sg in subgroups:
            for model, (kwargs, target) in SPECS.items():
                e = ols_elasticity(df, sg, **kwargs).as_row()
                t = truth["subgroups"][sg][target]
                rows.append({
                    "rep": r, "model": model, "subgroup": sg, "truth": t,
                    "estimate": e["elasticity"], "se": e["elasticity_se"],
                    "covered": e["ci_low"] <= t <= e["ci_high"],
                })
    return pd.DataFrame(rows)


def summarize(draws: pd.DataFrame) -> pd.DataFrame:
    draws = draws.assign(error=draws["estimate"] - draws["truth"])
    g = draws.groupby(["model", "subgroup"], sort=False)
    out = g.agg(
        reps=("rep", "nunique"),
        mean_truth=("truth", "mean"),
        mean_estimate=("estimate", "mean"),
        bias=("error", "mean"),
        empirical_sd=("estimate", "std"),
        mean_reported_se=("se", "mean"),
        coverage_95=("covered", "mean"),
    ).reset_index()
    # Monte Carlo standard error of the coverage estimate
    out["coverage_mcse"] = np.sqrt(out["coverage_95"] * (1 - out["coverage_95"]) / out["reps"])
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/simulation.yaml")
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--out", default="results/rq1")
    args = parser.parse_args(argv)

    draws = monte_carlo(load_config(args.config), reps=args.reps)
    summary = summarize(draws)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "monte_carlo_validation.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
