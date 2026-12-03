from pathlib import Path

import numpy as np
import pytest

from otcpill.elasticity import (
    add_outcome,
    arc_elasticities,
    ols_elasticity,
    ordinal_elasticity,
    slope_difference_tests,
)
from otcpill.simulate import load_config, simulate
from otcpill.validation import monte_carlo, summarize

CONFIG = Path(__file__).resolve().parents[1] / "config" / "simulation.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def data(cfg):
    raw, truth = simulate(cfg)
    return add_outcome(raw), truth


def test_outcome_mapping(data):
    df, _ = data
    assert set(df["q"].round(2)) == {0.1, 0.3, 0.5, 0.7, 0.9}
    assert df["zero_price"].sum() == (df["price_assigned"] == 0).sum()


def test_main_ols_near_truth(data):
    df, truth = data
    for sg in ["overall", "uninsured", "prior_none"]:
        e = ols_elasticity(df, sg)
        target = truth["subgroups"][sg]["linear_elasticity_all_prices"]
        assert e.elasticity < 0
        assert abs(e.elasticity - target) < 4 * e.elasticity_se + 0.01, sg


def test_delta_method_se_is_sane(data):
    df, _ = data
    e = ols_elasticity(df, "overall")
    assert 0 < e.elasticity_se < 0.05
    assert e.as_row()["ci_low"] < e.elasticity < e.as_row()["ci_high"]


def test_zero_price_indicator(data):
    df, _ = data
    e = ols_elasticity(df, "overall", zero_indicator=True)
    assert e.zero_price_effect > 0
    assert e.zero_price_effect / e.zero_price_effect_se > 2


def test_log_price_drops_zero_arm(data):
    df, _ = data
    e = ols_elasticity(df, "overall", log_price=True)
    assert e.n == int((df["price_assigned"] > 0).sum())
    assert e.elasticity < 0


def test_ordinal_logit(data):
    df, truth = data
    e = ordinal_elasticity(df, "overall")
    assert abs(e.elasticity - truth["subgroups"]["overall"]["point_elasticity_at_ref"]) < 0.06


def test_arc_elasticities_grow_with_price(data):
    df, _ = data
    arcs = arc_elasticities(df, n_boot=200)
    assert len(arcs) == 5
    assert np.all(np.diff(arcs["arc_elasticity"].to_numpy()) < 0)
    assert (arcs["ci_low"] <= arcs["arc_elasticity"]).all()


def test_uninsured_more_price_sensitive(data):
    df, _ = data
    t = slope_difference_tests(df).set_index("contrast")
    assert t.loc["Uninsured vs insured", "slope_difference"] < 0
    assert t.loc["Uninsured vs insured", "p_value"] < 0.05


def test_monte_carlo_runs(cfg):
    s = summarize(monte_carlo(cfg, reps=3, subgroups=["overall"]))
    assert set(s["model"]) == {"OLS (proposal)", "OLS + $0 indicator"}
    assert (s["bias"].abs() < 0.05).all()
