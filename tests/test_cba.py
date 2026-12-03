from pathlib import Path

import numpy as np
import pytest

from otcpill.cba import (
    DemandInputs,
    base_case,
    base_params,
    load_model_config,
    one_way,
    psa,
    run_model,
    summarize_psa,
)

ROOT = Path(__file__).resolve().parents[1]

# Inputs of the worked example in the study proposal (Appendix C and D).
PROPOSAL = {
    "risk_share": 0.25, "share_none_in_risk": 0.60, "baseline_uptake": 0.15,
    "calibration": 0.50, "preg_rate_none": 0.50, "preg_rate_less": 0.20,
    "pill_failure": 0.09, "cost_per_pregnancy": 13000, "admin_rate": 0.05,
}


@pytest.mark.parametrize("price, users, averted, cost, bcr", [
    (5, 2208, 640, 1_126_062, 7.39),
    (10, 1472, 427, 657_972, 8.44),
])
def test_reproduces_proposal_worked_example(price, users, averted, cost, bcr):
    r = run_model(price, PROPOSAL, eps_none=-1.57, eps_less=-1.57)
    assert r["additional_users"] == pytest.approx(users, rel=0.002)
    assert r["pregnancies_averted"] == pytest.approx(averted, rel=0.005)
    assert r["total_cost"] == pytest.approx(cost, rel=0.002)
    assert r["bcr"] == pytest.approx(bcr, rel=0.01)


def test_zero_price_effect_only_applies_at_zero():
    a = run_model(5, PROPOSAL, -0.6, -0.6, zero_shift_none=0.1, zero_shift_less=0.1)
    b = run_model(5, PROPOSAL, -0.6, -0.6)
    assert a["additional_users"] == pytest.approx(b["additional_users"])
    c = run_model(0, PROPOSAL, -0.6, -0.6, zero_shift_none=0.1, zero_shift_less=0.1)
    d = run_model(0, PROPOSAL, -0.6, -0.6)
    assert c["additional_users"] > d["additional_users"]


def test_bcr_does_not_depend_on_scale_inputs():
    """Baseline uptake and at-risk share scale costs and benefits equally."""
    base = run_model(5, PROPOSAL, -0.7, -0.6)
    for key in ("baseline_uptake", "risk_share"):
        alt = run_model(5, {**PROPOSAL, key: PROPOSAL[key] * 1.7}, -0.7, -0.6)
        assert alt["bcr"] == pytest.approx(base["bcr"])
        assert alt["net_benefit"] == pytest.approx(base["net_benefit"] * 1.7)


def test_vectorized_inputs():
    p = {k: np.full(4, v) for k, v in PROPOSAL.items()}
    r = run_model(10, p, np.array([-0.5, -0.6, -0.7, -0.8]), -0.6)
    assert r["pregnancies_averted"].shape == (4,)
    assert np.all(np.diff(r["pregnancies_averted"]) > 0)


@pytest.fixture(scope="module")
def cfg_el():
    cfg = load_model_config(ROOT / "config" / "model.yaml")
    el = {
        "overall": DemandInputs(-0.57, 0.008, 0.03, 0.007, 0.50),
        "prior_none": DemandInputs(-0.68, 0.02, 0.04, 0.02, 0.45),
        "prior_less_effective": DemandInputs(-0.65, 0.016, 0.03, 0.02, 0.51),
    }
    return cfg, el


def test_base_case_and_one_way(cfg_el):
    cfg, el = cfg_el
    b = base_case(cfg, el)
    assert list(b["scenario"]) == list(cfg["scenarios"])
    assert (b["pregnancies_averted"] > 0).all()
    # Cheaper out-of-pocket price -> more pregnancies averted
    assert b.sort_values("price")["pregnancies_averted"].is_monotonic_decreasing
    ow = one_way(cfg, el)
    assert set(ow["scenario"]) == set(cfg["scenarios"])
    assert (ow["swing"] >= 0).all()
    assert base_params(cfg)["calibration"] == 0.5


def test_psa_reproducible(cfg_el):
    cfg, el = cfg_el
    a = summarize_psa(psa(cfg, el, draws=500, seed=1))
    b = summarize_psa(psa(cfg, el, draws=500, seed=1))
    assert a.equals(b)
    assert a["prob_bcr_above_1"].between(0, 1).all()
    assert (a["bcr_p2.5"] < a["bcr_mean"]).all() and (a["bcr_mean"] < a["bcr_p97.5"]).all()
