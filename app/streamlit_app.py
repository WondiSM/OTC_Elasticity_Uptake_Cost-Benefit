"""Interactive dashboard: OTC pill price elasticity, uptake, and Medicaid cost-benefit.

Run locally from the repository root::

    streamlit run app/streamlit_app.py

The dashboard reads the RQ1 estimates in ``results/rq1/`` and recomputes the
RQ2/RQ3 model live as you move the sliders.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from otcpill.cba import (  # noqa: E402
    load_elasticities,
    load_model_config,
    psa,
    run_model,
)

RQ1 = ROOT / "results" / "rq1"
MODEL_CFG = ROOT / "config" / "model.yaml"

# Reference palette, light mode
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"

SUBGROUP_LABELS = {
    "overall": "Overall",
    "uninsured": "Uninsured",
    "insured": "Insured",
    "medicaid": "Medicaid",
    "private": "Private insurance",
    "adolescent_15_19": "Adolescents (15–19)",
    "adult_20_45": "Adults (20–45)",
    "people_of_color": "People of color",
    "white_nh": "White, non-Hispanic",
    "black_nh": "Black, non-Hispanic",
    "hispanic": "Hispanic",
    "prior_none": "Prior: no method",
    "prior_less_effective": "Prior: less-effective method",
    "prior_more_effective": "Prior: more-effective method",
    "rural": "Rural",
}

st.set_page_config(page_title="OTC pill: price, uptake, and Medicaid value",
                   layout="wide")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data
def load_rq1() -> dict[str, pd.DataFrame]:
    return {
        "models": pd.read_csv(RQ1 / "elasticity_all_models.csv"),
        "means": pd.read_csv(RQ1 / "arm_means.csv"),
        "arcs": pd.read_csv(RQ1 / "arc_elasticities.csv"),
        "contrasts": pd.read_csv(RQ1 / "subgroup_differences.csv"),
    }


@st.cache_data
def load_cfg() -> dict:
    return load_model_config(MODEL_CFG)


rq1 = load_rq1()
cfg = load_cfg()
el = load_elasticities(RQ1 / "elasticity_all_models.csv", cfg["elasticity_model"])
keys = cfg["elasticity_subgroups"]
REF = float(cfg["reference_price"])


def layout(fig: go.Figure, title: str, height: int = 380, **kw) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 15, "color": INK}},
        template="simple_white", height=height, margin={"l": 10, "r": 10, "t": 60, "b": 10},
        font={"color": INK}, hoverlabel={"bgcolor": "white"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "right", "x": 1},
        **kw,
    )
    fig.update_xaxes(showgrid=False, linecolor=INK_2)
    fig.update_yaxes(gridcolor=GRID, linecolor=INK_2)
    return fig


# ---------------------------------------------------------------------------
# Sidebar: policy and assumptions
# ---------------------------------------------------------------------------
st.sidebar.header("Policy")
price = st.sidebar.slider("Out-of-pocket price under the subsidy ($/month)", 0, 19, 5,
                          help="Retail price is $20. Medicaid pays the difference.")

st.sidebar.header("Assumptions")
st.sidebar.caption("Defaults are the base case in `config/model.yaml`. "
                   "Ranges match its sensitivity ranges.")
params: dict[str, float] = {}
for key, spec in cfg["parameters"].items():
    lo, hi, base = float(spec["low"]), float(spec["high"]), float(spec["base"])
    if key == "cost_per_pregnancy":
        params[key] = float(st.sidebar.slider(spec["label"], int(lo), int(hi), int(base),
                                              step=500, format="$%d"))
    else:
        params[key] = st.sidebar.slider(spec["label"], lo, hi, base, step=0.005,
                                        format="%.3f", help=spec["source"])

st.sidebar.header("Price sensitivity (from RQ1)")
use_override = st.sidebar.checkbox("Override RQ1 elasticities")
eps_none = el[keys["none"]].elasticity
eps_less = el[keys["less_effective"]].elasticity
if use_override:
    eps_none = st.sidebar.slider("Initiation elasticity (non-users)", -2.0, -0.1,
                                 float(round(eps_none, 2)), 0.01)
    eps_less = st.sidebar.slider("Upgrading elasticity (less-effective users)", -2.0, -0.1,
                                 float(round(eps_less, 2)), 0.01)


def demand_kwargs(e_none=eps_none, e_less=eps_less, ratio: float = 1.0) -> dict:
    n, s = el[keys["none"]], el[keys["less_effective"]]
    return {"eps_none": e_none * ratio, "eps_less": e_less * ratio,
            "zero_shift_none": n.zero_price_effect / n.q_ref,
            "zero_shift_less": s.zero_price_effect / s.q_ref,
            "cohort_size": cfg["cohort_size"], "ref_price": REF,
            "months": cfg["months_of_use"]}


res = run_model(price, params, **demand_kwargs())

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("How price shapes access to the OTC birth control pill")
st.markdown(
    "Price elasticity of demand (RQ1), projected uptake and pregnancies averted (RQ2), and a "
    "Medicaid cost–benefit analysis (RQ3) of subsidizing the over-the-counter oral "
    "contraceptive pill, which retails for about **$20 a month**."
)
st.warning("**Simulated data.** Real survey data are not yet available, and cohort shares "
           "are placeholders pending NSFG. The numbers show how the analysis works. "
           "They are not findings.", icon="⚠️")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pregnancies averted", f"{res['pregnancies_averted']:,.0f}",
          help="Per 100,000 Medicaid enrollees ages 15–45, one year")
c2.metric("Medicaid program cost", f"${res['total_cost'] / 1e6:,.2f}M")
c3.metric("Net benefit to Medicaid", f"${res['net_benefit'] / 1e6:,.2f}M")
c4.metric("Benefit–cost ratio", f"{res['bcr']:.2f}",
          help="Medicaid pregnancy costs avoided per $1 spent on the subsidy")
st.caption(f"At **${price}/month** out of pocket (a ${REF - price:.0f} monthly subsidy), "
           f"{res['additional_users']:,.0f} more people use the pill, "
           f"{res['additional_initiators']:,.0f} of them starting from no method.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Demand (RQ1)", "Price scenarios (RQ2–RQ3)", "Uncertainty", "Equity", "Methods"])

# ---------------------------------------------------------------------------
# Tab 1: demand
# ---------------------------------------------------------------------------
with tab1:
    left, right = st.columns([1, 1])
    with left:
        sg = st.selectbox("Group", list(SUBGROUP_LABELS), format_func=SUBGROUP_LABELS.get)
        m = rq1["means"][rq1["means"]["subgroup"] == sg]
        est = rq1["models"][(rq1["models"]["subgroup"] == sg)
                            & (rq1["models"]["model"] == "OLS + $0 indicator")].iloc[0]
        fig = go.Figure()
        grid = np.linspace(5, 40, 50)
        fit = est["q_ref"] + est["slope"] * (grid - REF)
        fig.add_trace(go.Scatter(x=grid, y=fit, mode="lines", name="Linear demand ($5–$40)",
                                 line={"color": BLUE, "width": 2}, opacity=0.45,
                                 hovertemplate="$%{x:.0f}: %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=m["price"], y=m["mean"], mode="markers", name="Mean at each price (95% CI)",
            marker={"color": BLUE, "size": 10, "line": {"color": "white", "width": 1.5}},
            error_y={"type": "data", "symmetric": False, "array": m["ci_high"] - m["mean"],
                     "arrayminus": m["mean"] - m["ci_low"], "color": BLUE, "thickness": 2,
                     "width": 0},
            customdata=m[["n"]],
            hovertemplate="$%{x}: %{y:.3f} (n=%{customdata[0]})<extra></extra>"))
        layout(fig, f"Purchase probability by price: {SUBGROUP_LABELS[sg]}",
               yaxis={"range": [0, 1], "title": "Purchase probability"},
               xaxis={"title": "Monthly price (randomly assigned)", "tickprefix": "$",
                      "tickvals": list(m["price"])})
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            f"Elasticity at $20: **{est['elasticity']:.2f}** "
            f"(95% CI {est['ci_low']:.2f} to {est['ci_high']:.2f}). "
            f"Zero-price effect: **{est['zero_price_effect']:+.3f}** "
            f"(SE {est['zero_price_effect_se']:.3f}).")

    with right:
        model = st.radio("Model", ["OLS (proposal)", "OLS + $0 indicator", "Ordinal logit",
                                   "OLS, log price ($5-$40)"], horizontal=True)
        d = rq1["models"][rq1["models"]["model"] == model].copy()
        d["label"] = d["subgroup"].map(SUBGROUP_LABELS)
        d = d.iloc[::-1]
        fig = go.Figure(go.Scatter(
            x=d["elasticity"], y=d["label"], mode="markers",
            marker={"color": BLUE, "size": 10, "line": {"color": "white", "width": 1.5}},
            error_x={"type": "data", "symmetric": False, "array": d["ci_high"] - d["elasticity"],
                     "arrayminus": d["elasticity"] - d["ci_low"], "color": BLUE,
                     "thickness": 2, "width": 0},
            customdata=d[["ci_low", "ci_high", "n"]],
            hovertemplate="%{y}: %{x:.3f} (%{customdata[0]:.3f} to %{customdata[1]:.3f}),"
                          " n=%{customdata[2]}<extra></extra>"))
        fig.add_vline(x=float(d.loc[d["subgroup"] == "overall", "elasticity"].iloc[0]),
                      line_dash="dot", line_color=INK_2)
        layout(fig, "Price elasticity at $20 by group (more negative = more sensitive)",
               height=520, xaxis={"title": "Elasticity", "showgrid": True, "gridcolor": GRID},
               showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    a = rq1["arcs"][rq1["arcs"]["subgroup"] == sg]
    with st.expander("Arc elasticities and group differences"):
        st.dataframe(a.drop(columns="subgroup").round(3), hide_index=True)
        st.dataframe(rq1["contrasts"].round(4), hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2: price sweep
# ---------------------------------------------------------------------------
with tab2:
    prices = np.arange(0, 20)
    sweep = pd.DataFrame([{"price": p, **{k: float(v) for k, v in
                                          run_model(p, params, **demand_kwargs()).items()}}
                          for p in prices])
    l, r = st.columns(2)
    with l:
        fig = go.Figure(go.Bar(
            x=sweep["price"], y=sweep["pregnancies_averted"],
            marker={"color": [ORANGE if p == price else BLUE for p in sweep["price"]],
                    "cornerradius": 4},
            hovertemplate="$%{x}: %{y:,.0f} pregnancies averted<extra></extra>"))
        layout(fig, "Pregnancies averted per 100,000 enrollees",
               xaxis={"title": "Out-of-pocket price", "tickprefix": "$"},
               yaxis={"title": "Pregnancies averted"}, showlegend=False, bargap=0.15)
        st.plotly_chart(fig, use_container_width=True)
    with r:
        fig = go.Figure(go.Scatter(
            x=sweep["price"], y=sweep["bcr"], mode="lines+markers",
            line={"color": BLUE, "width": 2}, marker={"size": 8},
            hovertemplate="$%{x}: BCR %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[price], y=[float(res["bcr"])], mode="markers",
                                 marker={"color": ORANGE, "size": 13,
                                         "line": {"color": "white", "width": 2}},
                                 hoverinfo="skip"))
        fig.add_hline(y=1, line_dash="dot", line_color=INK_2,
                      annotation_text="break-even", annotation_position="bottom right")
        layout(fig, "Benefit–cost ratio", showlegend=False,
               xaxis={"title": "Out-of-pocket price", "tickprefix": "$"},
               yaxis={"title": "Benefit per $1 of cost", "rangemode": "tozero"})
        st.plotly_chart(fig, use_container_width=True)
    st.caption("Orange marks the price chosen in the sidebar. Lower prices reach more people. "
               "The benefit–cost ratio shows the return on each dollar.")

    show = sweep[sweep["price"].isin([0, 5, 10, price])].copy()
    show = show[["price", "additional_users", "pregnancies_averted", "total_cost", "benefit",
                 "net_benefit", "bcr", "cost_per_pregnancy_averted"]]
    show.columns = ["Price ($)", "Additional users", "Pregnancies averted", "Program cost ($)",
                    "Benefit ($)", "Net benefit ($)", "BCR", "Cost per pregnancy averted ($)"]
    st.dataframe(show.style.format({c: "{:,.0f}" for c in show.columns if c != "BCR"}
                                   | {"BCR": "{:.2f}"}), hide_index=True)

# ---------------------------------------------------------------------------
# Tab 3: uncertainty
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("Probabilistic sensitivity analysis: every input is drawn from its "
                "distribution in `config/model.yaml`, including the RQ1 elasticity "
                "uncertainty, at the base-case means. The sidebar sliders do not apply here.")
    n_draws = st.select_slider("Draws", [1000, 2000, 5000], value=2000)

    @st.cache_data
    def run_psa(n: int, p: int) -> pd.DataFrame:
        c = {**cfg, "scenarios": {f"${p}": p}}
        return psa(c, el, draws=n)

    dr = run_psa(n_draws, price)
    l, r = st.columns(2)
    with l:
        fig = go.Figure(go.Histogram(x=dr["bcr"], nbinsx=50, marker={"color": BLUE},
                                     hovertemplate="BCR %{x}: %{y} draws<extra></extra>"))
        fig.add_vline(x=1, line_dash="dot", line_color=INK_2)
        layout(fig, f"Benefit–cost ratio at ${price}: {n_draws:,} draws", showlegend=False,
               xaxis={"title": "Benefit–cost ratio", "rangemode": "tozero"},
               yaxis={"title": "Draws"})
        st.plotly_chart(fig, use_container_width=True)
    with r:
        st.metric("Probability Medicaid saves money (BCR > 1)", f"{(dr['bcr'] > 1).mean():.1%}")
        st.metric("BCR, 95% interval",
                  f"{dr['bcr'].quantile(.025):.2f} to {dr['bcr'].quantile(.975):.2f}")
        st.metric("Pregnancies averted, 95% interval",
                  f"{dr['pregnancies_averted'].quantile(.025):,.0f} to "
                  f"{dr['pregnancies_averted'].quantile(.975):,.0f}")

    st.subheader("One-way sensitivity")
    outcome = st.radio("Outcome", ["bcr", "net_benefit"], horizontal=True,
                       format_func={"bcr": "Benefit–cost ratio",
                                    "net_benefit": "Net benefit"}.get)
    base_v = float(run_model(price, params, **demand_kwargs())[outcome])
    rows = []
    for key, spec in cfg["parameters"].items():
        lo = float(run_model(price, {**params, key: spec["low"]}, **demand_kwargs())[outcome])
        hi = float(run_model(price, {**params, key: spec["high"]}, **demand_kwargs())[outcome])
        rows.append((spec["label"], lo, hi))
    tor = pd.DataFrame(rows, columns=["parameter", "low", "high"])
    tor["swing"] = (tor["high"] - tor["low"]).abs()
    tor = tor[tor["swing"] > 0.02 * abs(base_v)].sort_values("swing")
    scale = 1e6 if outcome == "net_benefit" else 1
    fig = go.Figure()
    fig.add_trace(go.Bar(y=tor["parameter"], x=(tor["low"] - base_v) / scale, base=base_v / scale,
                         orientation="h", name="Input at low end", marker_color=BLUE,
                         hovertemplate="%{y}: %{x:.2f}<extra>low</extra>"))
    fig.add_trace(go.Bar(y=tor["parameter"], x=(tor["high"] - base_v) / scale,
                         base=base_v / scale, orientation="h", name="Input at high end",
                         marker_color=ORANGE, hovertemplate="%{y}: %{x:.2f}<extra>high</extra>"))
    fig.add_vline(x=base_v / scale, line_color=INK)
    layout(fig, "Which assumptions move the result most?", height=420, barmode="overlay",
           xaxis={"title": "Benefit–cost ratio" if outcome == "bcr" else "Net benefit ($M)",
                  "showgrid": True, "gridcolor": GRID})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Assumptions that move the result by less than 2% are hidden. Baseline uptake "
               "and the at-risk share scale costs and benefits equally, so they change net "
               "benefit but not the benefit–cost ratio.")

# ---------------------------------------------------------------------------
# Tab 4: equity
# ---------------------------------------------------------------------------
with tab4:
    overall = el[keys["overall"]].elasticity
    rows = []
    for g, spec in cfg["equity_groups"].items():
        ratio = el[g].elasticity / overall
        r_ = run_model(price, params, **demand_kwargs(ratio=ratio),
                       risk_scale=spec["share_of_risk"])
        rows.append({"Group": spec["label"], "Elasticity at $20": el[g].elasticity,
                     "Averted per 1,000 at risk": float(r_["pregnancies_averted"]
                                                        / r_["at_risk"] * 1000),
                     "Pregnancies averted": float(r_["pregnancies_averted"]),
                     "BCR": float(r_["bcr"])})
    eqd = pd.DataFrame(rows)
    l, r = st.columns(2)
    for col, metric, fmt in ((l, "Averted per 1,000 at risk", ".1f"), (r, "BCR", ".2f")):
        with col:
            fig = go.Figure(go.Bar(x=eqd[metric], y=eqd["Group"], orientation="h",
                                   marker={"color": BLUE, "cornerradius": 4},
                                   text=eqd[metric].map(lambda v: format(v, fmt)),
                                   textposition="outside",
                                   hovertemplate="%{y}: %{x:" + fmt + "}<extra></extra>"))
            layout(fig, f"{metric} at ${price}", showlegend=False,
                   yaxis={"autorange": "reversed"},
                   xaxis={"title": metric, "range": [0, eqd[metric].max() * 1.18]})
            st.plotly_chart(fig, use_container_width=True)
    st.dataframe(eqd.style.format({"Elasticity at $20": "{:.3f}",
                                   "Averted per 1,000 at risk": "{:.1f}",
                                   "Pregnancies averted": "{:,.0f}", "BCR": "{:.2f}"}),
                 hide_index=True)
    st.caption("Each group's price sensitivity is its RQ1 elasticity relative to the overall "
               "estimate. Its share of the at-risk population is a placeholder until the NSFG "
               "extract is processed.")

# ---------------------------------------------------------------------------
# Tab 5: methods
# ---------------------------------------------------------------------------
with tab5:
    st.markdown(f"""
**Data.** Simulated stated-preference survey of 6,000 oral contraceptive users ages 15–45.
Each respondent sees one randomly assigned monthly price ($0, $5, $10, $20, $30, $40) and rates
how likely they would be to buy the pill (5-point scale). The simulation has known "true"
elasticities, so the analysis can show it recovers them.

**RQ1, price elasticity.** Likert answers are mapped to purchase probabilities (0.1–0.9).
Covariate-adjusted OLS with HC1 standard errors. Point elasticity at $20 = β × 20 / Q̂(20),
with a delta-method CI. A $0 indicator captures the zero-price effect, and ordinal logit and a
log-price model are robustness checks. Across 200 re-simulated surveys, 95% CI coverage is
93–97%.

**RQ2, uptake.** A one-year cohort of 100,000 Medicaid enrollees. The at-risk group (no method
or a less-effective method) responds to the price cut through the RQ1 elasticity: initiation
elasticity for non-users, upgrading elasticity for less-effective users. Stated-preference
demand is scaled by a calibration factor. Pregnancies averted = new users × (pregnancy rate
before − pill failure rate).

**RQ3, cost–benefit.** Medicaid perspective. Cost = (${REF:.0f} − price) × 12 months × all
projected users + administrative cost. Benefit = pregnancies averted × Medicaid cost per
pregnancy. Uncertainty is assessed with one-way sensitivity analysis and a probabilistic
sensitivity analysis.

Code, tests, and full reports: see the repository README.
""")
