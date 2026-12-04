"""Run the full RQ1 price-elasticity analysis and write tables, figures, and a summary.

Run from the repository root::

    python -m otcpill.rq1 --data data/simulated/survey_simulated.csv \\
        --truth data/simulated/true_parameters.json --out results/rq1

``--truth`` is optional. Leave it out when running on real data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from otcpill.elasticity import (  # noqa: E402
    MAPPINGS,
    REFERENCE_PRICE,
    add_outcome,
    arc_elasticities,
    arm_means,
    ols_elasticity,
    ordinal_elasticity,
    slope_difference_tests,
    truth_recovery,
)
from otcpill.subgroups import SUBGROUPS  # noqa: E402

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

# Reference palette (light mode): slot 1 blue for estimates; text inks for truth/labels.
BLUE = "#257de0"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e5e5e5"


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _footnote(fig, text: str) -> None:
    fig.text(0.01, 0.01, text, fontsize=8, color=INK_2, ha="left", va="bottom")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_demand_curve(means: pd.DataFrame, est, path: Path, simulated: bool) -> None:
    m = means[means["subgroup"] == "overall"]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    _style(ax)

    # Linear demand fitted on the $5-$40 arms (model with a $0 indicator),
    # extended to $0 so the zero-price jump shows as the gap above the line.
    grid = np.linspace(5, 40, 100)
    line = lambda x: est.q_ref + est.slope * (x - REFERENCE_PRICE)  # noqa: E731
    ax.plot(grid, line(grid), color=BLUE, linewidth=2, alpha=0.45,
            label="Linear demand fitted on \\$5–\\$40")
    ax.plot([0, 5], [line(0), line(5)], color=BLUE, linewidth=2, alpha=0.45, linestyle="--")
    ax.errorbar(m["price"], m["mean"], yerr=[m["mean"] - m["ci_low"], m["ci_high"] - m["mean"]],
                fmt="o", color=BLUE, markersize=7, capsize=0, elinewidth=2,
                markeredgecolor="white", markeredgewidth=1.5,
                label="Mean at each price (95% CI)")

    ax.annotate(f"Free: {est.zero_price_effect:+.3f} above the line\n(the zero-price effect)",
                xy=(0, float(m.loc[m["price"] == 0, "mean"].iloc[0])),
                xytext=(6, 0.86), fontsize=9, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 1})
    ax.set_xticks(m["price"])
    ax.set_xticklabels([f"${int(p)}" for p in m["price"]])
    ax.set_xlabel("Monthly out-of-pocket price (randomly assigned)", color=INK)
    ax.set_ylabel("Purchase probability", color=INK)
    ax.set_ylim(0, 1)
    ax.set_title("Demand for the OTC pill falls as price rises", color=INK,
                 loc="left", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    note = f"Elasticity at ${int(REFERENCE_PRICE)} from the \\$5–\\$40 fit: {est.elasticity:.2f} " \
           f"(95% CI {est.as_row()['ci_low']:.2f} to {est.as_row()['ci_high']:.2f})."
    if simulated:
        note = "SIMULATED DATA. " + note
    _footnote(fig, note)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_forest(main: pd.DataFrame, recovery: pd.DataFrame | None, path: Path,
                simulated: bool) -> None:
    d = main[main["model"] == "OLS (proposal)"].copy()
    d["label"] = d["subgroup"].map(SUBGROUP_LABELS)
    d = d.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))

    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.hlines(y, d["ci_low"], d["ci_high"], color=BLUE, linewidth=2)
    ax.plot(d["elasticity"], y, "o", color=BLUE, markersize=8, markeredgecolor="white",
            markeredgewidth=1.5, label="Estimate (95% CI)")
    if recovery is not None and not recovery.empty:
        r = recovery[recovery["model"] == "OLS (proposal)"].set_index("subgroup")
        ax.plot(d["subgroup"].map(r["true_elasticity"]), y, "D", markerfacecolor="none",
                markeredgecolor=INK, markersize=7, markeredgewidth=1.5,
                label="True value (simulation)")
    overall = float(d.loc[d["subgroup"] == "overall", "elasticity"].iloc[0])
    ax.axvline(overall, color=INK_2, linewidth=1, linestyle=":")
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"])
    ax.set_xlabel(f"Price elasticity of demand at ${int(REFERENCE_PRICE)} "
                  "(more negative = more price sensitive)", color=INK)
    ax.set_title("Who is most sensitive to price?", color=INK, loc="left",
                 fontsize=12, fontweight="bold", pad=28)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=9)
    note = "Covariate-adjusted OLS, HC1 robust SEs, delta-method CIs. Dotted line: overall."
    if simulated:
        note = "SIMULATED DATA. " + note
    _footnote(fig, note)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------
def _md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_summary(out: Path, main: pd.DataFrame, models: pd.DataFrame, mapping: pd.DataFrame,
                  contrasts: pd.DataFrame, arcs: pd.DataFrame, recovery: pd.DataFrame | None,
                  simulated: bool) -> None:
    ols = main[main["model"] == "OLS (proposal)"].copy()
    ols["Subgroup"] = ols["subgroup"].map(SUBGROUP_LABELS)
    t1 = ols[["Subgroup", "n", "elasticity", "ci_low", "ci_high", "ci_width"]].rename(
        columns={"elasticity": "Elasticity", "ci_low": "95% CI low", "ci_high": "95% CI high",
                 "ci_width": "CI width"})

    ov = models[models["subgroup"] == "overall"][
        ["model", "elasticity", "ci_low", "ci_high", "zero_price_effect"]].rename(
        columns={"model": "Model", "elasticity": "Elasticity", "ci_low": "95% CI low",
                 "ci_high": "95% CI high", "zero_price_effect": "Zero-price effect"})

    arcs_o = arcs[arcs["subgroup"] == "overall"][["interval", "arc_elasticity", "ci_low",
                                                  "ci_high"]]
    arcs_o = arcs_o.rename(columns={"interval": "Price interval ($)",
                                    "arc_elasticity": "Arc elasticity",
                                    "ci_low": "95% CI low", "ci_high": "95% CI high"})

    zero = models[(models["subgroup"] == "overall") & (models["model"] == "OLS + $0 indicator")]
    z = zero.iloc[0]
    lines = [
        "# RQ1 results: price elasticity of demand for the OTC pill",
        "",
    ]
    if simulated:
        lines += ["> **Simulated data.** These results show what the analysis produces; "
                  "they are not findings about real people.", ""]
    lines += [
        "## Main model, overall and by subgroup",
        "",
        f"Covariate-adjusted OLS of purchase probability on randomly assigned price. "
        f"Point elasticity at ${int(REFERENCE_PRICE)}, delta-method 95% CIs.",
        "",
        _md_table(t1),
        "",
        "![Demand curve](demand_curve_overall.png)",
        "",
        "![Elasticity by subgroup](elasticity_by_subgroup.png)",
        "",
        "## Robustness across models (overall)",
        "",
        _md_table(ov),
        "",
        f"The $0 arm sits {z['zero_price_effect']:.3f} above the linear demand curve "
        f"(SE {z['zero_price_effect_se']:.3f}), meaning demand rises beyond the price effect "
        "when the pill is free. The log-price model uses only the $5–$40 arms, because "
        "log(0) is undefined.",
        "",
        "## Arc elasticities across the demand curve (overall)",
        "",
        _md_table(arcs_o),
        "",
        "Demand is inelastic at low prices and becomes elastic (|ε| > 1) above about $30.",
        "",
        "## Sensitivity to the Likert-to-probability mapping (overall, main model)",
        "",
        _md_table(mapping),
        "",
        "## Do groups differ in price sensitivity?",
        "",
        "Price × group interaction in OLS. A negative difference means the first group "
        "loses more purchase probability per extra dollar.",
        "",
        _md_table(contrasts, floatfmt="{:.4f}"),
        "",
    ]
    if recovery is not None and not recovery.empty:
        cov = recovery.groupby("model")["ci_covers_truth"].mean()
        lines += [
            "## Does the analysis recover the known truth?",
            "",
            "Each model is compared with the value it should converge to under the "
            "simulation's known settings. The main OLS model targets the linear-fit "
            "elasticity. The ordinal logit targets the true local (point) elasticity.",
            "",
            "In this one dataset, the share of subgroups whose 95% CI contains the truth is "
            + ", ".join(f"{k}: {v:.0%}" for k, v in cov.items()) + ". "
            "All subgroups share the same random draw, so a single dataset can miss together. "
            "The repeated-simulation check below is the real test of the estimators.",
            "",
            _md_table(recovery[["model", "subgroup", "true_elasticity", "estimate",
                                "ci_low", "ci_high", "bias", "ci_covers_truth"]]),
            "",
        ]
    mc_path = out / "monte_carlo_validation.csv"
    if mc_path.exists():
        mc = pd.read_csv(mc_path)
        mc = mc[["model", "subgroup", "reps", "mean_truth", "bias", "empirical_sd",
                 "mean_reported_se", "coverage_95"]]
        lines += [
            "## Repeated-simulation check (Monte Carlo)",
            "",
            f"The survey was re-simulated {int(mc['reps'].max())} times with new seeds "
            "(`python -m otcpill.validation`). If the estimators work, bias should be near "
            "zero, the reported SE should match the spread of estimates across datasets, "
            "and about 95% of CIs should contain the truth.",
            "",
            _md_table(mc, floatfmt="{:.4f}"),
            "",
        ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run(data: Path, out: Path, truth_path: Path | None = None) -> dict[str, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(data)
    df = add_outcome(raw, "proposal")
    truth = json.loads(truth_path.read_text()) if truth_path else None

    rows = []
    for sg in SUBGROUPS:
        rows.append(ols_elasticity(df, sg).as_row())
        rows.append(ols_elasticity(df, sg, zero_indicator=True).as_row())
        rows.append(ols_elasticity(df, sg, log_price=True).as_row())
        rows.append(ordinal_elasticity(df, sg).as_row())
    models = pd.DataFrame(rows)
    main = models[models["model"] == "OLS (proposal)"].reset_index(drop=True)

    mapping = pd.DataFrame([
        {"Mapping": name, "Values (very unlikely → very likely)": ", ".join(map(str, vals)),
         **{k: v for k, v in ols_elasticity(add_outcome(raw, name)).as_row().items()
            if k in ("elasticity", "ci_low", "ci_high")}}
        for name, vals in MAPPINGS.items()
    ]).rename(columns={"elasticity": "Elasticity", "ci_low": "95% CI low",
                       "ci_high": "95% CI high"})

    arcs = pd.concat([arc_elasticities(df, sg) for sg in SUBGROUPS], ignore_index=True)
    means = pd.concat([arm_means(df, sg) for sg in SUBGROUPS], ignore_index=True)
    contrasts = slope_difference_tests(df)
    recovery = truth_recovery(models, truth) if truth else None

    models.to_csv(out / "elasticity_all_models.csv", index=False)
    main.to_csv(out / "elasticity_main.csv", index=False)
    mapping.to_csv(out / "mapping_sensitivity.csv", index=False)
    arcs.to_csv(out / "arc_elasticities.csv", index=False)
    means.to_csv(out / "arm_means.csv", index=False)
    contrasts.to_csv(out / "subgroup_differences.csv", index=False)
    if recovery is not None:
        recovery.to_csv(out / "truth_recovery.csv", index=False)

    simulated = truth is not None
    plot_demand_curve(means, ols_elasticity(df, "overall", zero_indicator=True),
                      out / "demand_curve_overall.png", simulated)
    plot_forest(main, recovery, out / "elasticity_by_subgroup.png", simulated)
    write_summary(out, main, models, mapping, contrasts, arcs, recovery, simulated)
    return {"models": models, "main": main, "arcs": arcs, "contrasts": contrasts,
            "recovery": recovery}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/simulated/survey_simulated.csv")
    parser.add_argument("--truth", default=None, help="true_parameters.json (simulated data only)")
    parser.add_argument("--out", default="results/rq1")
    args = parser.parse_args(argv)
    res = run(Path(args.data), Path(args.out), Path(args.truth) if args.truth else None)
    o = res["main"].set_index("subgroup").loc["overall"]
    print(f"Overall elasticity at ${int(REFERENCE_PRICE)}: {o['elasticity']:.3f} "
          f"(95% CI {o['ci_low']:.3f} to {o['ci_high']:.3f}). Results in {args.out}/")


if __name__ == "__main__":
    main()
