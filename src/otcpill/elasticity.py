"""RQ1: price elasticity of demand for the OTC pill.

Estimates follow the study proposal:

* The Likert purchase-likelihood answer is mapped to a purchase probability
  (very likely = 0.9 ... very unlikely = 0.1). Alternative mappings are run as
  sensitivity checks.
* **Main model (proposal):** OLS of purchase probability on randomly assigned
  price, adjusted for income, insurance, race/ethnicity, age, and rural
  residence, with heteroskedasticity-robust (HC1) standard errors. Point
  elasticity at the $20 reference price is ``beta * 20 / Qhat(20)``, where
  ``Qhat(20)`` is the mean predicted purchase probability with every
  respondent's price set to $20. Its standard error comes from the delta method.
* **Zero-price model:** adds an indicator for the $0 arm, so the price slope is
  identified from the $5-$40 arms and the indicator measures any extra jump in
  demand when the pill is free.
* **Ordinal logit:** respects the ordered Likert outcome. Elasticity is computed
  on the same mapped-probability scale, by numeric derivative, with a
  delta-method standard error.
* **Log-price model (robustness):** ``log(price)`` is undefined at $0, so this
  model uses only the $5-$40 arms. No arbitrary near-zero price is substituted.
* **Arc elasticities** between adjacent price arms come from unadjusted arm
  means (valid under randomization), with bootstrap confidence intervals.

Every model is run overall and within each subgroup in
:mod:`otcpill.subgroups`. Interaction models test whether price sensitivity
differs between groups.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.miscmodels.ordinal_model import OrderedModel

from otcpill.subgroups import SUBGROUPS, subgroup_mask

REFERENCE_PRICE = 20.0
Z95 = norm.ppf(0.975)

LIKERT_CODES = [1, 2, 3, 4, 5]  # very unlikely ... very likely

# Likert -> purchase probability. "proposal" is the base case.
MAPPINGS: dict[str, list[float]] = {
    "proposal": [0.10, 0.30, 0.50, 0.70, 0.90],
    "equal_interval": [0.00, 0.25, 0.50, 0.75, 1.00],
    # Discounts stated intent, as purchase-intent studies find people
    # over-state how likely they are to buy.
    "conservative": [0.02, 0.10, 0.25, 0.45, 0.75],
}

# Adjustment covariates named in the proposal. Categorical variables use C().
COVARIATES: dict[str, str] = {
    "household_income": "C(household_income)",
    "insurance": "C(insurance)",
    "race_ethnicity": "C(race_ethnicity)",
    "age": "age",
    "rural": "rural",
}

# Group contrasts for the interaction tests: (label, group, comparison)
CONTRASTS: list[tuple[str, str, str]] = [
    ("Uninsured vs insured", "uninsured", "insured"),
    ("Adolescents vs adults", "adolescent_15_19", "adult_20_45"),
    ("People of color vs White", "people_of_color", "white_nh"),
    ("Prior non-users vs prior more-effective users", "prior_none", "prior_more_effective"),
    ("Prior less-effective vs prior more-effective users", "prior_less_effective",
     "prior_more_effective"),
]


@dataclass
class ElasticityEstimate:
    model: str
    subgroup: str
    n: int
    slope: float
    slope_se: float
    q_ref: float
    elasticity: float
    elasticity_se: float
    zero_price_effect: float = np.nan
    zero_price_effect_se: float = np.nan

    def as_row(self) -> dict:
        row = self.__dict__.copy()
        row["ci_low"] = self.elasticity - Z95 * self.elasticity_se
        row["ci_high"] = self.elasticity + Z95 * self.elasticity_se
        row["ci_width"] = row["ci_high"] - row["ci_low"]
        return row


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def add_outcome(df: pd.DataFrame, mapping: str = "proposal") -> pd.DataFrame:
    """Add the mapped purchase probability ``q`` and a $0-arm indicator."""
    out = df.copy()
    out["q"] = out["purchase_likelihood_code"].map(dict(zip(LIKERT_CODES, MAPPINGS[mapping])))
    out["zero_price"] = (out["price_assigned"] == 0).astype(int)
    return out


def covariate_terms(df: pd.DataFrame) -> list[str]:
    """Covariates that vary within ``df`` (a subgroup can make some constant)."""
    return [term for col, term in COVARIATES.items() if df[col].nunique() > 1]


def fit_ols(formula: str, d: pd.DataFrame):
    """OLS with HC1 robust SEs. Returns (results, design_info)."""
    y, x = patsy.dmatrices(formula, d, return_type="dataframe")
    res = sm.OLS(y.iloc[:, 0], x).fit(cov_type="HC1")
    return res, x.design_info


def _design_at_price(design_info, df: pd.DataFrame, price: float, price_term: str) -> np.ndarray:
    """Design matrix with every respondent's price set to ``price``."""
    d = df.copy()
    d["price_assigned"] = price
    d["zero_price"] = int(price == 0)
    if price_term == "log_price":
        d["log_price"] = np.log(price)
    (x,) = patsy.build_design_matrices([design_info], d, return_type="matrix")
    return np.asarray(x)


# ---------------------------------------------------------------------------
# Linear models (OLS)
# ---------------------------------------------------------------------------
def ols_elasticity(
    df: pd.DataFrame,
    subgroup: str = "overall",
    zero_indicator: bool = False,
    log_price: bool = False,
    p_ref: float = REFERENCE_PRICE,
) -> ElasticityEstimate:
    """Covariate-adjusted OLS elasticity at ``p_ref`` with a delta-method SE."""
    d = df[subgroup_mask(df, subgroup)]
    if log_price:
        d = d[d["price_assigned"] > 0].copy()
        d["log_price"] = np.log(d["price_assigned"])
        price_term = "log_price"
    else:
        price_term = "price_assigned"
    rhs = [price_term] + (["zero_price"] if zero_indicator else []) + covariate_terms(d)
    res, design_info = fit_ols("q ~ " + " + ".join(rhs), d)

    b = res.params.to_numpy()
    v = res.cov_params().to_numpy()
    k = list(res.params.index).index(price_term)
    x_ref = _design_at_price(design_info, d, p_ref, price_term)
    xbar = x_ref.mean(axis=0)
    q_ref = float(xbar @ b)
    beta = b[k]

    # Elasticity and its gradient with respect to the coefficient vector.
    if log_price:
        # q = a + beta*log(P)  =>  dq/dP = beta/P  =>  e = beta / q
        elas = beta / q_ref
        grad = -beta * xbar / q_ref**2
        grad[k] += 1.0 / q_ref
    else:
        elas = beta * p_ref / q_ref
        grad = -beta * p_ref * xbar / q_ref**2
        grad[k] += p_ref / q_ref
    elas_se = float(np.sqrt(grad @ v @ grad))

    model = "OLS, log price ($5-$40)" if log_price else (
        "OLS + $0 indicator" if zero_indicator else "OLS (proposal)")
    est = ElasticityEstimate(
        model=model, subgroup=subgroup, n=int(res.nobs), slope=float(beta),
        slope_se=float(np.sqrt(v[k, k])), q_ref=q_ref, elasticity=float(elas),
        elasticity_se=elas_se,
    )
    if zero_indicator:
        est.zero_price_effect = float(res.params["zero_price"])
        est.zero_price_effect_se = float(res.bse["zero_price"])
    return est


# ---------------------------------------------------------------------------
# Ordinal logit
# ---------------------------------------------------------------------------
def ordinal_elasticity(
    df: pd.DataFrame,
    subgroup: str = "overall",
    mapping: str = "proposal",
    p_ref: float = REFERENCE_PRICE,
    h: float = 0.5,
) -> ElasticityEstimate:
    """Ordinal-logit elasticity on the mapped-probability scale."""
    d = df[subgroup_mask(df, subgroup)]
    formula = " + ".join(["price_assigned"] + covariate_terms(d))
    x = patsy.dmatrix(formula, d, return_type="dataframe").drop(columns="Intercept")
    y = pd.Categorical(d["purchase_likelihood_code"], categories=LIKERT_CODES, ordered=True)
    model = OrderedModel(y, x, distr="logit")
    res = model.fit(method="bfgs", disp=False, maxiter=2000)
    values = np.asarray(MAPPINGS[mapping])
    price_col = list(x.columns).index("price_assigned")
    xa = x.to_numpy()

    def expected_q(params: np.ndarray, price: float) -> float:
        xp = xa.copy()
        xp[:, price_col] = price
        return float((model.predict(params, exog=xp) @ values).mean())

    def elasticity(params: np.ndarray) -> float:
        slope = (expected_q(params, p_ref + h) - expected_q(params, p_ref - h)) / (2 * h)
        return slope * p_ref / expected_q(params, p_ref)

    params = res.params.to_numpy()
    elas = elasticity(params)
    # Delta method with a numeric gradient.
    step = 1e-4
    grad = np.array([
        (elasticity(params + step * e) - elasticity(params - step * e)) / (2 * step)
        for e in np.eye(len(params))
    ])
    elas_se = float(np.sqrt(grad @ res.cov_params().to_numpy() @ grad))
    q_ref = expected_q(params, p_ref)
    return ElasticityEstimate(
        model="Ordinal logit", subgroup=subgroup, n=int(res.nobs),
        slope=elas * q_ref / p_ref, slope_se=elas_se * q_ref / p_ref, q_ref=q_ref,
        elasticity=elas, elasticity_se=elas_se,
    )


# ---------------------------------------------------------------------------
# Arc elasticities (unadjusted arm means, bootstrap CIs)
# ---------------------------------------------------------------------------
def arc_elasticities(
    df: pd.DataFrame, subgroup: str = "overall", n_boot: int = 1000, seed: int = 1
) -> pd.DataFrame:
    d = df[subgroup_mask(df, subgroup)]
    arms = np.sort(d["price_assigned"].unique())
    groups = [d.loc[d["price_assigned"] == p, "q"].to_numpy() for p in arms]

    def arcs(means: np.ndarray) -> np.ndarray:
        q1, q2 = means[..., :-1], means[..., 1:]
        p1, p2 = arms[:-1], arms[1:]
        return ((q2 - q1) / ((q1 + q2) / 2)) / ((p2 - p1) / ((p1 + p2) / 2))

    point = arcs(np.array([g.mean() for g in groups]))
    rng = np.random.default_rng(seed)
    boot_means = np.column_stack([
        rng.choice(g, size=(n_boot, g.size), replace=True).mean(axis=1) for g in groups
    ])
    boot = arcs(boot_means)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        "subgroup": subgroup,
        "interval": [f"{int(a)}-{int(b)}" for a, b in zip(arms[:-1], arms[1:])],
        "arc_elasticity": point,
        "ci_low": lo,
        "ci_high": hi,
    })


def arm_means(df: pd.DataFrame, subgroup: str = "overall") -> pd.DataFrame:
    d = df[subgroup_mask(df, subgroup)]
    g = d.groupby("price_assigned")["q"]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["se"] = out["std"] / np.sqrt(out["count"])
    out["ci_low"] = out["mean"] - Z95 * out["se"]
    out["ci_high"] = out["mean"] + Z95 * out["se"]
    out.insert(0, "subgroup", subgroup)
    return out.drop(columns="std").rename(columns={"price_assigned": "price", "count": "n"})


# ---------------------------------------------------------------------------
# Do groups differ in price sensitivity?
# ---------------------------------------------------------------------------
def slope_difference_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Price x group interaction in an OLS model of the two groups combined."""
    rows = []
    for label, group, comparison in CONTRASTS:
        in_g = subgroup_mask(df, group)
        in_c = subgroup_mask(df, comparison)
        d = df[in_g | in_c].copy()
        d["grp"] = in_g[in_g | in_c].astype(int)
        # Leave out covariates that define the groups (e.g. insurance for
        # uninsured vs insured); they would be collinear with ``grp``.
        terms = [
            COVARIATES[c] for c in COVARIATES
            if d[c].nunique() > 1 and d.groupby(c)["grp"].nunique().max() > 1
        ]
        rhs = ["price_assigned * grp"] + terms
        res, _ = fit_ols("q ~ " + " + ".join(rhs), d)
        term = "price_assigned:grp"
        rows.append({
            "contrast": label,
            "slope_difference": res.params[term],
            "se": res.bse[term],
            "ci_low": res.conf_int().loc[term, 0],
            "ci_high": res.conf_int().loc[term, 1],
            "p_value": res.pvalues[term],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Comparison with the simulation's known answers
# ---------------------------------------------------------------------------
TRUTH_TARGETS = {
    "OLS (proposal)": "linear_elasticity_all_prices",
    "OLS + $0 indicator": "linear_elasticity_positive_prices",
    "Ordinal logit": "point_elasticity_at_ref",
}


def truth_recovery(estimates: pd.DataFrame, truth: dict) -> pd.DataFrame:
    """Compare linear-model estimates with the simulation's true targets."""
    rows = []
    for _, r in estimates.iterrows():
        key = TRUTH_TARGETS.get(r["model"])
        sg = truth["subgroups"].get(r["subgroup"])
        if key is None or sg is None:
            continue
        t = sg[key]
        rows.append({
            "model": r["model"],
            "subgroup": r["subgroup"],
            "true_elasticity": t,
            "estimate": r["elasticity"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
            "bias": r["elasticity"] - t,
            "ci_covers_truth": bool(r["ci_low"] <= t <= r["ci_high"]),
            "true_point_elasticity": sg["point_elasticity_at_ref"],
        })
    return pd.DataFrame(rows)
