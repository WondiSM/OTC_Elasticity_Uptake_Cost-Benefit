"""Run RQ2 (uptake, pregnancies averted) and RQ3 (Medicaid cost-benefit) end to end.

Reads RQ1 elasticity estimates, runs the base case, the equity breakdown,
one-way sensitivity analysis, and the probabilistic sensitivity analysis (PSA),
then writes tables, figures, and a summary report.

Run from the repository root (after ``python -m otcpill.rq1``)::

    python -m otcpill.rq23 --config config/model.yaml \\
        --rq1 results/rq1/elasticity_all_models.csv --out results/rq23
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from otcpill.cba import (  # noqa: E402
    base_case,
    equity_breakdown,
    load_elasticities,
    load_model_config,
    one_way,
    psa,
    summarize_psa,
)
from otcpill.rq1 import BLUE, GRID, INK, INK_2, _md_table, _style  # noqa: E402

ORANGE = "#f47230"
AQUA = "#00b894"
SCENARIO_COLORS = [BLUE, ORANGE, AQUA]  # palette slots 1-3 (validated all-pairs)


def _esc(s: str) -> str:
    """Escape $ so matplotlib does not read it as math."""
    return s.replace("$", r"\$")


def _money(x: float) -> str:
    return f"${x:,.0f}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_bcr(base: pd.DataFrame, summ: pd.DataFrame, path: Path, note: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    s = summ.set_index("scenario")
    names = list(base["scenario"])[::-1]
    y = np.arange(len(names))
    lo = [s.loc[n, "bcr_p2.5"] for n in names]
    hi = [s.loc[n, "bcr_p97.5"] for n in names]
    b = base.set_index("scenario").loc[names, "bcr"]
    ax.hlines(y, lo, hi, color=BLUE, linewidth=2, label="95% PSA interval")
    ax.plot(b, y, "o", color=BLUE, markersize=9, markeredgecolor="white",
            markeredgewidth=1.5, label="Base case")
    for yi, n, bv in zip(y, names, b):
        ax.annotate(f"{bv:.1f}   P(BCR>1) = {s.loc[n, 'prob_bcr_above_1']:.0%}",
                    xy=(s.loc[n, "bcr_p97.5"], yi), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.axvline(1, color=INK_2, linewidth=1, linestyle=":")
    ax.text(1, -0.55, " break-even (BCR = 1)", color=INK_2, fontsize=8, va="center")
    ax.set_ylim(-0.8, len(names) - 0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([_esc(f"{n} out of pocket") for n in names])
    ax.set_xlim(0, max(hi) * 1.45)
    ax.set_xlabel("Benefit–cost ratio (Medicaid perspective)", color=INK)
    ax.set_title("Every subsidy scenario saves Medicaid money", color=INK, loc="left",
                 fontsize=12, fontweight="bold", pad=22)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=9)
    fig.text(0.01, 0.01, note, fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_tornado(ow: pd.DataFrame, scenario: str, outcome_label: str, path: Path,
                 note: str, fmt=lambda v: f"{v:.1f}", scale: float = 1.0) -> None:
    d = ow[ow["scenario"] == scenario].copy()
    base = float(d["base"].iloc[0])
    # Drop inputs that barely move the outcome (< 2% of base, low to high).
    d = d[d["swing"] > 0.02 * abs(base)].sort_values("swing")
    for c in ("outcome_at_low", "outcome_at_high"):
        d[c] = d[c] / scale
    base = base / scale
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(d) + 1.6), dpi=150)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    h = 0.62
    ax.barh(y, d["outcome_at_low"] - base, left=base, height=h, color=BLUE,
            label="Input at low end of range", edgecolor="white", linewidth=2)
    ax.barh(y, d["outcome_at_high"] - base, left=base, height=h, color=ORANGE,
            label="Input at high end of range", edgecolor="white", linewidth=2)
    ax.axvline(base, color=INK, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([_esc(p) for p in d["parameter"]], fontsize=9)
    ax.set_xlabel(_esc(f"{outcome_label} (base case {fmt(base)})"), color=INK)
    ax.set_title(_esc(f"One-way sensitivity, {scenario} scenario"),
                 color=INK, loc="left", fontsize=12, fontweight="bold", pad=22)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=9)
    fig.text(0.01, 0.01, note, fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_ce_plane(draws: pd.DataFrame, path: Path, note: str, n_show: int = 800) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for color, (name, g) in zip(SCENARIO_COLORS, draws.groupby("scenario", sort=False)):
        g = g.iloc[:n_show]
        ax.scatter(g["pregnancies_averted"], g["total_cost"] / 1e6, s=10, color=color,
                   alpha=0.35, linewidths=0, label=_esc(f"{name} out of pocket"))
    xmax = draws["pregnancies_averted"].quantile(0.995)
    xs = np.linspace(0, xmax, 50)
    # Break-even line: cost = pregnancies averted x base cost per pregnancy
    ax.plot(xs, xs * 13000 / 1e6, color=INK_2, linewidth=1, linestyle=":")
    ymax = draws["total_cost"].quantile(0.995) / 1e6 * 1.1
    ax.text(ymax * 1e6 / 13000 * 0.97, ymax * 0.97,
            _esc("break-even at $13,000 per pregnancy:\npoints to the right save money"),
            color=INK_2, fontsize=8, ha="left", va="top")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Pregnancies averted per 100,000 Medicaid enrollees", color=INK)
    ax.set_ylabel(_esc("Medicaid program cost ($ millions)"), color=INK)
    ax.set_title("Probabilistic sensitivity analysis: 5,000 draws per scenario", color=INK,
                 loc="left", fontsize=12, fontweight="bold")
    leg = ax.legend(frameon=False, loc="lower right", fontsize=9, markerscale=2)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.text(0.01, 0.01, note, fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def write_summary(out: Path, cfg: dict, base: pd.DataFrame, eq: pd.DataFrame,
                  ow: pd.DataFrame, summ: pd.DataFrame, simulated: bool) -> None:
    t = base.set_index("scenario")
    rows = [
        ("At-risk group", "at_risk", "{:,.0f}"),
        ("Baseline OTC users at $20", "baseline_users", "{:,.0f}"),
        ("Additional users (before calibration)", "additional_users_uncalibrated", "{:,.0f}"),
        ("Additional users (calibrated)", "additional_users", "{:,.0f}"),
        ("  of whom initiators (no prior method)", "additional_initiators", "{:,.0f}"),
        ("  of whom switchers (less-effective method)", "additional_switchers", "{:,.0f}"),
        ("Total projected users", "total_users", "{:,.0f}"),
        ("Pregnancies averted", "pregnancies_averted", "{:,.0f}"),
        ("Subsidy cost", "subsidy_cost", "${:,.0f}"),
        ("Administrative cost", "admin_cost", "${:,.0f}"),
        ("Total program cost", "total_cost", "${:,.0f}"),
        ("Benefit (Medicaid pregnancy costs avoided)", "benefit", "${:,.0f}"),
        ("Net benefit", "net_benefit", "${:,.0f}"),
        ("Benefit–cost ratio", "bcr", "{:.2f}"),
        ("Cost per pregnancy averted", "cost_per_pregnancy_averted", "${:,.0f}"),
    ]
    scen = list(cfg["scenarios"])
    table = pd.DataFrame([[label] + [fmt.format(t.loc[s, col]) for s in scen]
                          for label, col, fmt in rows], columns=["Per 100,000 enrollees"] + scen)

    s = summ.set_index("scenario")
    psa_t = pd.DataFrame([{
        "Scenario": n,
        "Pregnancies averted (95% interval)":
            f"{s.loc[n, 'pregnancies_averted_mean']:,.0f} "
            f"({s.loc[n, 'pregnancies_averted_p2.5']:,.0f}–"
            f"{s.loc[n, 'pregnancies_averted_p97.5']:,.0f})",
        "Net benefit (95% interval)":
            f"{_money(s.loc[n, 'net_benefit_mean'])} "
            f"({_money(s.loc[n, 'net_benefit_p2.5'])}–{_money(s.loc[n, 'net_benefit_p97.5'])})",
        "BCR (95% interval)": f"{s.loc[n, 'bcr_mean']:.2f} ({s.loc[n, 'bcr_p2.5']:.2f}–"
                              f"{s.loc[n, 'bcr_p97.5']:.2f})",
        "P(BCR > 1)": f"{s.loc[n, 'prob_bcr_above_1']:.1%}",
    } for n in scen])

    eq_t = eq.pivot_table(index="label", columns="scenario", values="bcr", sort=False)[scen]
    eq_t.columns = [f"BCR, {c}" for c in eq_t.columns]
    eq_pa = eq.assign(per1000=eq["pregnancies_averted"] / eq["at_risk"] * 1000).pivot_table(
        index="label", columns="scenario", values="per1000", sort=False)[scen]
    eq_pa.columns = [f"Averted per 1,000 at risk, {c}" for c in eq_pa.columns]
    eq_t = eq_t.join(eq_pa).reset_index().rename(columns={"label": "Group"})

    top = ow[ow["scenario"] == "$5"].head(4)["parameter"].tolist()
    zero = ow[(ow["swing"] < 1e-9) & (ow["scenario"] == "$5")]["parameter"].tolist()

    lines = ["# RQ2 and RQ3 results: uptake, pregnancies averted, and Medicaid cost–benefit", ""]
    if simulated:
        lines += ["> **Simulated data and placeholder inputs.** Elasticities come from the "
                  "simulated survey. Cohort shares marked PLACEHOLDER in `config/model.yaml` "
                  "await the NSFG extract. These numbers show how the model works; they are "
                  "not findings.", ""]
    lines += [
        "## Base case",
        "",
        "One-year static cohort of 100,000 Medicaid enrollees ages 15–45. Elasticities come "
        f"from RQ1 ({cfg['elasticity_model']}): initiation elasticity for former non-users, "
        "upgrading elasticity for less-effective-method users. Costs count the subsidy for "
        "all projected users, not only new ones, which is conservative.",
        "",
        _md_table(table),
        "",
        "![Benefit–cost ratio by scenario](bcr_by_scenario.png)",
        "",
        "## Probabilistic sensitivity analysis",
        "",
        f"{cfg['psa']['draws']:,} joint draws of every input, including RQ1 elasticity "
        "uncertainty (truncated normal around each estimate).",
        "",
        _md_table(psa_t),
        "",
        "![Cost-effectiveness plane](ce_plane.png)",
        "",
        "## One-way sensitivity analysis",
        "",
        "The benefit–cost ratio is most sensitive to: " + "; ".join(top) + ".",
        "",
        "Some inputs do not move the ratio at all: " + "; ".join(zero) + ". "
        "They scale costs and benefits by the same factor, so they change the size of the "
        "program (and net benefit) but not its return per dollar. See the net-benefit "
        "tornado.",
        "",
        "![Tornado, BCR](tornado_bcr.png)",
        "",
        "![Tornado, net benefit](tornado_net_benefit.png)",
        "",
        "## Equity breakdown",
        "",
        "Each group's at-risk share comes from NSFG (placeholders for now). Its price "
        "sensitivity is RQ1's subgroup elasticity relative to the overall estimate.",
        "",
        _md_table(eq_t, floatfmt="{:.2f}"),
        "",
        "Medicaid enrollees are insured by definition, so insurance status is not a "
        "dimension of this cohort. Uninsured people would be covered by a separate "
        "program (for example, a state-funded subsidy), modeled as a future extension.",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run(config: Path, rq1_csv: Path, out: Path, simulated: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_model_config(config)
    el = load_elasticities(rq1_csv, cfg["elasticity_model"])

    base = base_case(cfg, el)
    eq = equity_breakdown(cfg, el)
    ow_bcr = one_way(cfg, el, "bcr")
    ow_net = one_way(cfg, el, "net_benefit")
    draws = psa(cfg, el)
    summ = summarize_psa(draws)

    base.to_csv(out / "base_case.csv", index=False)
    eq.to_csv(out / "equity_breakdown.csv", index=False)
    ow_bcr.to_csv(out / "one_way_bcr.csv", index=False)
    ow_net.to_csv(out / "one_way_net_benefit.csv", index=False)
    summ.to_csv(out / "psa_summary.csv", index=False)

    note = ("SIMULATED DATA, PLACEHOLDER COHORT INPUTS. " if simulated else "") + \
        "Per 100,000 Medicaid enrollees ages 15–45, 1-year horizon."
    plot_bcr(base, summ, out / "bcr_by_scenario.png", _esc(note))
    plot_tornado(ow_bcr, "$5", "Benefit–cost ratio", out / "tornado_bcr.png", _esc(note))
    plot_tornado(ow_net, "$5", "Net benefit, $ millions",
                 out / "tornado_net_benefit.png", _esc(note),
                 fmt=lambda v: f"${v:.2f}M", scale=1e6)
    plot_ce_plane(draws, out / "ce_plane.png", _esc(note))
    write_summary(out, cfg, base, eq, ow_bcr, summ, simulated)
    return {"base": base, "equity": eq, "one_way": ow_bcr, "psa": summ}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/model.yaml")
    parser.add_argument("--rq1", default="results/rq1/elasticity_all_models.csv")
    parser.add_argument("--out", default="results/rq23")
    parser.add_argument("--real-data", action="store_true",
                        help="Drop the 'simulated' labels (only when inputs are real)")
    args = parser.parse_args(argv)
    res = run(Path(args.config), Path(args.rq1), Path(args.out), simulated=not args.real_data)
    b = res["base"].set_index("scenario")
    for s in b.index:
        print(f"{s:>10}: {b.loc[s, 'pregnancies_averted']:,.0f} pregnancies averted, "
              f"BCR {b.loc[s, 'bcr']:.2f}")
    print(f"Results in {args.out}/")


if __name__ == "__main__":
    main()
