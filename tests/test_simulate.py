from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from otcpill.simulate import SURVEY_COLUMNS, expected_mapped_likert, load_config, simulate

CONFIG = Path(__file__).resolve().parents[1] / "config" / "simulation.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def sim(cfg):
    return simulate(cfg)


def test_reproducible(cfg, sim):
    df2, truth2 = simulate(cfg)
    pd.testing.assert_frame_equal(sim[0], df2)
    assert sim[1] == truth2


def test_structure(cfg, sim):
    df, _ = sim
    assert list(df.columns) == SURVEY_COLUMNS
    assert len(df) == cfg["n_respondents"]
    assert df["respondent_id"].is_unique
    assert df["age"].between(15, 45).all()
    assert set(df["purchase_likelihood_code"]) <= {1, 2, 3, 4, 5}
    assert set(df["purchase_likelihood"]) <= set(cfg["likert"]["levels"])
    assert df["state"].nunique() <= 42


def test_equal_allocation(cfg, sim):
    df, _ = sim
    counts = df["price_assigned"].value_counts()
    assert set(counts.index) == set(cfg["price_arms"])
    assert counts.max() - counts.min() <= 1


def test_randomization_balance(sim):
    """Price is assigned independently of covariates."""
    df, _ = sim
    share_uninsured = df.groupby("price_assigned")["insurance"].apply(
        lambda s: (s == "uninsured").mean()
    )
    assert share_uninsured.max() - share_uninsured.min() < 0.06


def test_demand_slopes_down(sim):
    df, truth = sim
    q = df["purchase_likelihood_code"].map({1: 0.1, 2: 0.3, 3: 0.5, 4: 0.7, 5: 0.9})
    means = q.groupby(df["price_assigned"]).mean().sort_index()
    assert np.all(np.diff(means.to_numpy()) < 0)
    for name, sg in truth["subgroups"].items():
        assert sg["point_elasticity_at_ref"] < 0, name
        assert sg["zero_price_effect"] > 0, name


def test_truth_ordering(sim):
    """Groups facing more financial barriers are built to be more price sensitive."""
    s = sim[1]["subgroups"]
    el = {k: v["point_elasticity_at_ref"] for k, v in s.items()}
    assert el["uninsured"] < el["insured"]
    assert el["adolescent_15_19"] < el["adult_20_45"]
    assert el["people_of_color"] < el["white_nh"]
    assert el["prior_none"] < el["prior_less_effective"] < el["prior_more_effective"]


def test_simple_ols_recovers_truth(sim):
    """A plain linear fit on the simulated data lands near its known target."""
    df, truth = sim
    q = df["purchase_likelihood_code"].map({1: 0.1, 2: 0.3, 3: 0.5, 4: 0.7, 5: 0.9})
    slope, intercept = np.polyfit(df["price_assigned"], q, 1)
    est = slope * 20 / (intercept + slope * 20)
    target = truth["subgroups"]["overall"]["linear_elasticity_all_prices"]
    assert abs(est - target) < 0.05


def test_expected_mapped_likert_is_monotone(cfg):
    p = np.linspace(0, 1, 101)
    e = expected_mapped_likert(p, cfg)
    assert np.all(np.diff(e) > 0)
    assert e.min() >= 0.1 and e.max() <= 0.9
