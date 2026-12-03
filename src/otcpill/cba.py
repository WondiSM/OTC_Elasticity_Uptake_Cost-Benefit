"""RQ2 and RQ3: uptake, pregnancies averted, and Medicaid cost-benefit.

A static one-year cohort model of Medicaid enrollees ages 15-45, following the
study proposal (Appendix C and D):

1. **At-risk group:** cohort x share sexually active with no or a less-effective
   method, split into former non-users and less-effective users.
2. **Baseline OTC users at $20:** at-risk group x baseline uptake.
3. **Demand response:** with linear demand,
   %dQ = elasticity x %dP, plus the zero-price effect (as a % of demand at $20)
   when the price is $0. Former non-users use the initiation elasticity;
   less-effective users use the upgrading elasticity (both from RQ1).
4. **Calibration:** stated-preference responses overstate real purchases, so
   additional users are scaled by a calibration factor.
5. **Pregnancies averted:** additional users x (pregnancy rate before - pill
   typical-use failure rate).
6. **Costs (Medicaid perspective):** (retail price - out-of-pocket price) x 12
   months x *all* projected users (conservative), plus administrative cost.
7. **Benefits:** pregnancies averted x Medicaid cost per pregnancy.

Every function is vectorized: pass arrays of parameter draws to run the
probabilistic sensitivity analysis in one call.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ArrayLike = float | np.ndarray


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_model_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def base_params(cfg: dict[str, Any]) -> dict[str, float]:
    return {k: float(v["base"]) for k, v in cfg["parameters"].items()}


@dataclass
class DemandInputs:
    """RQ1 elasticity inputs for one subgroup."""

    elasticity: float
    elasticity_se: float
    zero_price_effect: float
    zero_price_effect_se: float
    q_ref: float


def load_elasticities(rq1_csv: str | Path, model: str) -> dict[str, DemandInputs]:
    """Read RQ1 estimates (``elasticity_all_models.csv``) for one model."""
    df = pd.read_csv(rq1_csv)
    df = df[df["model"] == model]
    if df.empty:
        raise ValueError(f"No rows for model {model!r} in {rq1_csv}")
    out = {}
    for r in df.itertuples(index=False):
        zpe = r.zero_price_effect if not pd.isna(r.zero_price_effect) else 0.0
        zse = r.zero_price_effect_se if not pd.isna(r.zero_price_effect_se) else 0.0
        out[r.subgroup] = DemandInputs(r.elasticity, r.elasticity_se, zpe, zse, r.q_ref)
    return out


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
def pct_change_demand(price: float, ref_price: float, elasticity: ArrayLike,
                      zero_shift: ArrayLike) -> ArrayLike:
    """Percent change in demand from ``ref_price`` to ``price`` under linear demand."""
    pct_dp = (price - ref_price) / ref_price
    return elasticity * pct_dp + (zero_shift if price == 0 else 0.0)


def run_model(
    price: float,
    p: dict[str, ArrayLike],
    eps_none: ArrayLike,
    eps_less: ArrayLike,
    zero_shift_none: ArrayLike = 0.0,
    zero_shift_less: ArrayLike = 0.0,
    *,
    cohort_size: float = 100_000,
    ref_price: float = 20.0,
    months: float = 12.0,
    risk_scale: ArrayLike = 1.0,
) -> dict[str, ArrayLike]:
    """Project uptake, pregnancies averted, costs, and benefits for one price.

    ``risk_scale`` restricts the at-risk group to a subgroup's share of it
    (1.0 = everyone).
    """
    at_risk = cohort_size * p["risk_share"] * risk_scale
    n_none = at_risk * p["share_none_in_risk"]
    n_less = at_risk - n_none

    base_none = n_none * p["baseline_uptake"]
    base_less = n_less * p["baseline_uptake"]

    dq_none = pct_change_demand(price, ref_price, eps_none, zero_shift_none)
    dq_less = pct_change_demand(price, ref_price, eps_less, zero_shift_less)

    add_raw_none = base_none * dq_none
    add_raw_less = base_less * dq_less
    add_none = add_raw_none * p["calibration"]
    add_less = add_raw_less * p["calibration"]

    averted_none = add_none * (p["preg_rate_none"] - p["pill_failure"])
    averted_less = add_less * (p["preg_rate_less"] - p["pill_failure"])
    averted = averted_none + averted_less

    total_users = base_none + base_less + add_none + add_less
    subsidy = (ref_price - price) * months * total_users
    admin = subsidy * p["admin_rate"]
    cost = subsidy + admin
    benefit = averted * p["cost_per_pregnancy"]
    net = benefit - cost
    with np.errstate(divide="ignore", invalid="ignore"):
        bcr = np.where(cost > 0, benefit / cost, np.nan)
        cost_per_averted = np.where(averted > 0, cost / averted, np.nan)

    return {
        "at_risk": at_risk,
        "baseline_users": base_none + base_less,
        "additional_users_uncalibrated": add_raw_none + add_raw_less,
        "additional_users": add_none + add_less,
        "additional_initiators": add_none,
        "additional_switchers": add_less,
        "total_users": total_users,
        "pregnancies_averted": averted,
        "pregnancies_averted_initiators": averted_none,
        "pregnancies_averted_switchers": averted_less,
        "subsidy_cost": subsidy,
        "admin_cost": admin,
        "total_cost": cost,
        "benefit": benefit,
        "net_benefit": net,
        "bcr": bcr,
        "cost_per_pregnancy_averted": cost_per_averted,
    }


def _demand_args(el: dict[str, DemandInputs], cfg: dict[str, Any], ratio: ArrayLike = 1.0,
                 eps: dict[str, ArrayLike] | None = None) -> dict[str, ArrayLike]:
    """Elasticity and zero-price arguments for :func:`run_model`."""
    keys = cfg["elasticity_subgroups"]
    e_none, e_less = el[keys["none"]], el[keys["less_effective"]]
    eps = eps or {"none": e_none.elasticity, "less": e_less.elasticity,
                  "z_none": e_none.zero_price_effect, "z_less": e_less.zero_price_effect}
    return {
        "eps_none": eps["none"] * ratio,
        "eps_less": eps["less"] * ratio,
        "zero_shift_none": eps["z_none"] / e_none.q_ref,
        "zero_shift_less": eps["z_less"] / e_less.q_ref,
    }


def _model_kwargs(cfg: dict[str, Any]) -> dict[str, float]:
    return {"cohort_size": cfg["cohort_size"], "ref_price": cfg["reference_price"],
            "months": cfg["months_of_use"]}


# ---------------------------------------------------------------------------
# Base case, equity breakdown
# ---------------------------------------------------------------------------
def base_case(cfg: dict[str, Any], el: dict[str, DemandInputs]) -> pd.DataFrame:
    p = base_params(cfg)
    rows = []
    for name, price in cfg["scenarios"].items():
        res = run_model(price, p, **_demand_args(el, cfg), **_model_kwargs(cfg))
        rows.append({"scenario": name, "price": price, **{k: float(v) for k, v in res.items()}})
    return pd.DataFrame(rows)


def equity_breakdown(cfg: dict[str, Any], el: dict[str, DemandInputs]) -> pd.DataFrame:
    p = base_params(cfg)
    overall = el[cfg["elasticity_subgroups"]["overall"]].elasticity
    rows = []
    for group, g in cfg["equity_groups"].items():
        ratio = el[group].elasticity / overall
        for name, price in cfg["scenarios"].items():
            res = run_model(price, p, **_demand_args(el, cfg, ratio=ratio),
                            risk_scale=g["share_of_risk"], **_model_kwargs(cfg))
            rows.append({"group": group, "label": g["label"], "scenario": name,
                         "price": price, "elasticity_ratio": ratio,
                         **{k: float(v) for k, v in res.items()}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# One-way sensitivity (tornado)
# ---------------------------------------------------------------------------
def one_way(cfg: dict[str, Any], el: dict[str, DemandInputs], outcome: str = "bcr",
            ) -> pd.DataFrame:
    base = base_params(cfg)
    keys = cfg["elasticity_subgroups"]
    rows = []
    for name, price in cfg["scenarios"].items():
        base_val = float(run_model(price, base, **_demand_args(el, cfg),
                                   **_model_kwargs(cfg))[outcome])

        def run(p=base, eps=None):
            return float(run_model(price, p, **_demand_args(el, cfg, eps=eps),
                                   **_model_kwargs(cfg))[outcome])

        for key, spec in cfg["parameters"].items():
            lo = run({**base, key: spec["low"]})
            hi = run({**base, key: spec["high"]})
            rows.append({"scenario": name, "parameter": spec["label"],
                         "low_input": spec["low"], "high_input": spec["high"],
                         "outcome_at_low": lo, "outcome_at_high": hi, "base": base_val})
        # RQ1 elasticities: vary across their 95% confidence intervals.
        for which, label in (("none", "Initiation elasticity (RQ1, 95% CI)"),
                             ("less_effective", "Upgrading elasticity (RQ1, 95% CI)")):
            e = el[keys[which]]
            short = "none" if which == "none" else "less"
            default = {"none": el[keys["none"]].elasticity,
                       "less": el[keys["less_effective"]].elasticity,
                       "z_none": el[keys["none"]].zero_price_effect,
                       "z_less": el[keys["less_effective"]].zero_price_effect}
            lo_e, hi_e = e.elasticity + 1.96 * e.elasticity_se, e.elasticity - 1.96 * e.elasticity_se
            rows.append({"scenario": name, "parameter": label,
                         "low_input": lo_e, "high_input": hi_e,
                         "outcome_at_low": run(eps={**default, short: lo_e}),
                         "outcome_at_high": run(eps={**default, short: hi_e}),
                         "base": base_val})
    out = pd.DataFrame(rows)
    out["swing"] = (out["outcome_at_high"] - out["outcome_at_low"]).abs()
    return out.sort_values(["scenario", "swing"], ascending=[True, False]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Probabilistic sensitivity analysis
# ---------------------------------------------------------------------------
def _draw(spec: dict[str, Any], n: int, rng: np.random.Generator) -> np.ndarray:
    psa = spec["psa"]
    mean = float(spec["base"])
    dist = psa["dist"]
    if dist == "fixed":
        return np.full(n, mean)
    if dist == "uniform":
        return rng.uniform(spec["low"], spec["high"], n)
    sd = float(psa["sd"])
    if dist == "beta":
        # Method of moments
        common = mean * (1 - mean) / sd**2 - 1
        return rng.beta(mean * common, (1 - mean) * common, n)
    if dist == "gamma":
        shape = (mean / sd) ** 2
        return rng.gamma(shape, mean / shape, n)
    raise ValueError(f"Unknown PSA distribution {dist!r}")


def psa(cfg: dict[str, Any], el: dict[str, DemandInputs], draws: int | None = None,
        seed: int | None = None) -> pd.DataFrame:
    """Monte Carlo draws of every input, including RQ1 elasticity uncertainty."""
    n = int(draws or cfg["psa"]["draws"])
    rng = np.random.default_rng(seed if seed is not None else cfg["psa"]["seed"])
    p = {k: _draw(spec, n, rng) for k, spec in cfg["parameters"].items()}

    keys = cfg["elasticity_subgroups"]
    e_none, e_less = el[keys["none"]], el[keys["less_effective"]]
    eps = {
        # Elasticities stay negative; truncated normal around the RQ1 estimate.
        "none": -stats.truncnorm.rvs(
            (0 - -e_none.elasticity) / e_none.elasticity_se, np.inf,
            loc=-e_none.elasticity, scale=e_none.elasticity_se, size=n, random_state=rng),
        "less": -stats.truncnorm.rvs(
            (0 - -e_less.elasticity) / e_less.elasticity_se, np.inf,
            loc=-e_less.elasticity, scale=e_less.elasticity_se, size=n, random_state=rng),
        "z_none": rng.normal(e_none.zero_price_effect, e_none.zero_price_effect_se, n),
        "z_less": rng.normal(e_less.zero_price_effect, e_less.zero_price_effect_se, n),
    }
    frames = []
    for name, price in cfg["scenarios"].items():
        res = run_model(price, p, **_demand_args(el, cfg, eps=eps), **_model_kwargs(cfg))
        frames.append(pd.DataFrame({"draw": np.arange(n), "scenario": name, "price": price,
                                    **res}))
    return pd.concat(frames, ignore_index=True)


def summarize_psa(draws: pd.DataFrame) -> pd.DataFrame:
    outcomes = ["pregnancies_averted", "total_cost", "benefit", "net_benefit", "bcr",
                "cost_per_pregnancy_averted"]
    rows = []
    for name, g in draws.groupby("scenario", sort=False):
        row = {"scenario": name}
        for o in outcomes:
            row[f"{o}_mean"] = g[o].mean()
            row[f"{o}_p2.5"] = g[o].quantile(0.025)
            row[f"{o}_p97.5"] = g[o].quantile(0.975)
        row["prob_bcr_above_1"] = (g["bcr"] > 1).mean()
        rows.append(row)
    return pd.DataFrame(rows)
