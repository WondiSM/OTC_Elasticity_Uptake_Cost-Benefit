"""Simulate a stand-in dataset for the OTC pill stated-preference price survey.

The simulated data mirror the structure of the real survey: one row per
respondent, a randomly assigned monthly out-of-pocket price, a five-point
Likert purchase-likelihood answer, and the covariates used for adjustment and
subgroup analysis. Because we write down the data-generating process (DGP),
we also know the *true* price sensitivity of every subgroup, which lets the
analysis code demonstrate that it recovers known answers.

Run from the repository root::

    python -m otcpill.simulate --config config/simulation.yaml --out data/simulated
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

from otcpill.subgroups import SUBGROUPS, subgroup_mask

SURVEY_COLUMNS = [
    "respondent_id",
    "recruitment_source",
    "state",
    "rural",
    "age",
    "adolescent",
    "race_ethnicity",
    "household_income",
    "insurance",
    "channel",
    "prior_method",
    "price_assigned",
    "purchase_likelihood",
    "purchase_likelihood_code",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _normalize(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p / p.sum()


def _choice(rng: np.random.Generator, levels: list[str], probs, size: int) -> np.ndarray:
    return rng.choice(np.asarray(levels, dtype=object), size=size, p=_normalize(probs))


# ---------------------------------------------------------------------------
# Respondent characteristics
# ---------------------------------------------------------------------------
def draw_respondents(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    """Draw respondent covariates (everything except price and the outcome)."""
    n = int(cfg["n_respondents"])

    # Age: pick a band, then a whole-year age uniformly within it.
    bands = np.asarray(cfg["age_bands"], dtype=float)
    band_idx = rng.choice(len(bands), size=n, p=_normalize(bands[:, 2]))
    lo, hi = bands[band_idx, 0], bands[band_idx, 1]
    age = np.floor(lo + rng.random(n) * (hi - lo + 1)).astype(int)
    adolescent = (age <= cfg["adolescent_max_age"]).astype(int)

    race_levels = list(cfg["race_ethnicity"])
    race = _choice(rng, race_levels, list(cfg["race_ethnicity"].values()), n)

    # Income bracket, with lower brackets more likely for some groups.
    inc_cfg = cfg["household_income"]
    inc_levels = inc_cfg["levels"]
    base_logit = np.log(np.asarray(inc_cfg["base_shares"], dtype=float))
    income = np.empty(n, dtype=object)
    for r in race_levels:
        idx = np.flatnonzero(race == r)
        shift = inc_cfg["logodds_shift_by_race"].get(r, 0.0)
        logit = base_logit.copy()
        logit[:2] += shift
        income[idx] = _choice(rng, inc_levels, np.exp(logit), idx.size)

    # Insurance conditional on income.
    ins_cfg = cfg["insurance"]
    insurance = np.empty(n, dtype=object)
    for lvl in inc_levels:
        idx = np.flatnonzero(income == lvl)
        insurance[idx] = _choice(rng, ins_cfg["levels"], ins_cfg["by_income"][lvl], idx.size)

    rural = (rng.random(n) < cfg["rural_share"]).astype(int)

    # Purchase channel at the index visit.
    ch = cfg["channel"]
    p_otc = (
        ch["otc_base"]
        + ch["otc_bump_uninsured"] * (insurance == "uninsured")
        + ch["otc_bump_adolescent"] * adolescent
    )
    p_otc = np.minimum(p_otc, 0.95)
    channel = np.where(rng.random(n) < p_otc, "otc", "rx").astype(object)

    # Method used before the index visit, by channel.
    pm = cfg["prior_method"]
    prior = np.empty(n, dtype=object)
    for c in ("otc", "rx"):
        idx = np.flatnonzero(channel == c)
        prior[idx] = _choice(rng, pm["levels"], pm["by_channel"][c], idx.size)

    rs = cfg["recruitment_source"]
    source = _choice(rng, rs["levels"], rs["shares"], n)

    states = list(cfg["states"])
    state = _choice(rng, states, list(cfg["states"].values()), n)

    return pd.DataFrame(
        {
            "respondent_id": [f"R{i:05d}" for i in range(1, n + 1)],
            "recruitment_source": source,
            "state": state,
            "rural": rural,
            "age": age,
            "adolescent": adolescent,
            "race_ethnicity": race,
            "household_income": income,
            "insurance": insurance,
            "channel": channel,
            "prior_method": prior,
        }
    )


# ---------------------------------------------------------------------------
# Demand model
# ---------------------------------------------------------------------------
def demand_parameters(
    df: pd.DataFrame, cfg: dict[str, Any], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Individual demand intercepts ``a_i`` and price slopes ``b_i``."""
    d = cfg["demand"]
    n = len(df)

    a = np.full(n, d["intercept"], dtype=float)
    for var, shifts in d["intercept_shifts"].items():
        a += df[var].map(shifts).fillna(0.0).to_numpy(dtype=float)
    a += rng.normal(0.0, d["intercept_sd"], size=n)

    log_shift = np.zeros(n)
    for var, shifts in d["log_slope_shifts"].items():
        if isinstance(shifts, dict):
            log_shift += df[var].map(shifts).fillna(0.0).to_numpy(dtype=float)
        else:  # binary indicator column
            log_shift += shifts * df[var].to_numpy(dtype=float)
    b = d["slope_base"] * np.exp(log_shift)
    return a, b


def latent_probability(
    a: np.ndarray, b: np.ndarray, price, cfg: dict[str, Any], zero_bonus: bool = True
) -> np.ndarray:
    """Latent purchase probability ``p_i(P)`` (clipped to [p_min, p_max])."""
    d = cfg["demand"]
    price = np.asarray(price, dtype=float)
    p = a - b * price
    if zero_bonus:
        p = p + d["zero_price_bonus"] * (price == 0)
    return np.clip(p, d["p_min"], d["p_max"])


def expected_mapped_likert(p: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """E[mapped Likert value | latent probability p], in closed form.

    The Likert answer is the bin of ``p + N(0, sd)`` defined by the cutpoints,
    and each bin is mapped to the purchase probability used in the analysis.
    """
    lk = cfg["likert"]
    cuts = np.concatenate(([-np.inf], lk["cutpoints"], [np.inf]))
    values = np.asarray(lk["probability_map"], dtype=float)
    p = np.asarray(p, dtype=float)[..., None]
    cdf = norm.cdf((cuts - p) / lk["noise_sd"])
    probs = np.diff(cdf, axis=-1)
    return probs @ values


def draw_likert(p: np.ndarray, cfg: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """Draw a Likert category code (1 = very unlikely ... 5 = very likely)."""
    lk = cfg["likert"]
    z = p + rng.normal(0.0, lk["noise_sd"], size=p.shape)
    return np.searchsorted(lk["cutpoints"], z) + 1


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------
def _linear_projection(prices: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(prices, q, 1)
    return float(intercept), float(slope)


def true_parameters(
    df: pd.DataFrame, a: np.ndarray, b: np.ndarray, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Population-truth demand quantities for every subgroup.

    The outcome scale is the *mapped* Likert purchase probability, which is
    what the analysis models. "Truth" is defined for the simulated respondents
    themselves (a sample average over their covariates), so it is exactly the
    quantity a correctly specified estimator should converge to.
    """
    arms = np.asarray(cfg["price_arms"], dtype=float)
    p_ref = float(cfg["reference_price"])
    positive = arms[arms > 0]
    eps = 0.01

    out: dict[str, Any] = {}
    for name in SUBGROUPS:
        m = subgroup_mask(df, name).to_numpy()
        if m.sum() == 0:
            continue
        am, bm = a[m], b[m]

        def eq(price: float, bonus: bool = True) -> float:
            p = latent_probability(am, bm, np.full(am.shape, price), cfg, zero_bonus=bonus)
            return float(expected_mapped_likert(p, cfg).mean())

        q_arms = np.array([eq(p) for p in arms])
        q_ref = eq(p_ref)
        slope_point = (eq(p_ref + eps) - eq(p_ref - eps)) / (2 * eps)

        int_all, slope_all = _linear_projection(arms, q_arms)
        q_pos = np.array([eq(p) for p in positive])
        int_pos, slope_pos = _linear_projection(positive, q_pos)

        arc = {}
        for p1, p2, q1, q2 in zip(arms[:-1], arms[1:], q_arms[:-1], q_arms[1:]):
            pct_q = (q2 - q1) / ((q1 + q2) / 2)
            pct_p = (p2 - p1) / ((p1 + p2) / 2)
            arc[f"{int(p1)}-{int(p2)}"] = round(pct_q / pct_p, 4)

        out[name] = {
            "n": int(m.sum()),
            "expected_purchase_prob_by_price": {
                str(int(p)): round(q, 4) for p, q in zip(arms, q_arms)
            },
            "point_elasticity_at_ref": round(slope_point * p_ref / q_ref, 4),
            # Targets of the proposal's estimator: eps = beta * P / Qhat(P),
            # where beta is the linear slope and Qhat the linear fit at P.
            "linear_slope_all_prices": round(slope_all, 5),
            "linear_elasticity_all_prices": round(
                slope_all * p_ref / (int_all + slope_all * p_ref), 4
            ),
            "linear_slope_positive_prices": round(slope_pos, 5),
            "linear_elasticity_positive_prices": round(
                slope_pos * p_ref / (int_pos + slope_pos * p_ref), 4
            ),
            "arc_elasticities": arc,
            "zero_price_effect": round(eq(0.0, bonus=True) - eq(0.0, bonus=False), 4),
        }
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def simulate(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return (survey data, truth dictionary) for a configuration."""
    rng = np.random.default_rng(cfg["seed"])
    df = draw_respondents(cfg, rng)

    # Complete randomization with equal allocation across price arms.
    arms = np.asarray(cfg["price_arms"])
    df["price_assigned"] = rng.permutation(np.resize(arms, len(df)))

    a, b = demand_parameters(df, cfg, rng)
    p = latent_probability(a, b, df["price_assigned"].to_numpy(), cfg)
    code = draw_likert(p, cfg, rng)
    levels = np.asarray(cfg["likert"]["levels"], dtype=object)
    df["purchase_likelihood_code"] = code
    df["purchase_likelihood"] = levels[code - 1]

    truth = {
        "description": (
            "True demand quantities implied by config/simulation.yaml for the simulated "
            "respondents. Outcome scale: Likert answer mapped to purchase probability."
        ),
        "seed": cfg["seed"],
        "n_respondents": int(cfg["n_respondents"]),
        "price_arms": [int(x) for x in arms],
        "reference_price": cfg["reference_price"],
        "likert_probability_map": dict(
            zip(cfg["likert"]["levels"], cfg["likert"]["probability_map"])
        ),
        "subgroups": true_parameters(df, a, b, cfg),
    }
    return df[SURVEY_COLUMNS], truth


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/simulation.yaml")
    parser.add_argument("--out", default="data/simulated")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    df, truth = simulate(cfg)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "survey_simulated.csv", index=False)
    with open(out / "true_parameters.json", "w", encoding="utf-8") as fh:
        json.dump(truth, fh, indent=2)

    overall = truth["subgroups"]["overall"]
    print(f"Wrote {len(df):,} respondents to {out / 'survey_simulated.csv'}")
    print(f"True point elasticity at ${cfg['reference_price']}: "
          f"{overall['point_elasticity_at_ref']}")


if __name__ == "__main__":
    main()
