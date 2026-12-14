"""Risk-aversion sweep: E2E vs PTO for the point and Gaussian models across gamma.

Collects the newest finished run per model and gamma under outputs/ (any subfolder),
with the main run's cost, seed 7 and the default depth. gamma 5 is the main experiment.
Writes outputs/sweep_<timestamp>/sweep.csv plus sweep.png and sweep.pdf.
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from compare import LABELS, PALETTE, paired_tests, run_name
from matplotlib.ticker import FuncFormatter, PercentFormatter
from plot_results import INK, style

MODELS = ["baseline_pto", "baseline_e2e", "gaussian_pto", "gaussian_e2e"]


def collect(root, cost, first_test):
    runs = {}
    # Timestamped folder names sort chronologically, so the newest run wins.
    for returns in sorted(root.rglob("*_returns.csv"), key=lambda p: p.parent.name):
        name = (run_name(returns.parent) or "").split("_gamma")[0]
        summary = returns.with_name(returns.name.replace("_returns.csv", ".csv"))
        if name not in MODELS or not summary.is_file():
            continue
        s = pd.read_csv(summary).iloc[0]
        if (s.cost != cost or str(s.seeds) != "7" or s.get("depth", 3) not in (3, None)
                or str(s.first_test) != first_test):
            continue
        runs[(name, float(s.risk_aversion))] = (s, pd.read_csv(returns))
    return runs


def sweep(runs, output):
    rows = []
    for gamma in sorted({g for _, g in runs}):
        here = {name: runs[(name, gamma)] for name in MODELS if (name, gamma) in runs}
        tests = paired_tests({n: r.portfolio.to_numpy() for n, (_, r) in here.items()}, 12)
        tests = tests.set_index("e2e") if len(tests) else tests
        for name, (s, _) in here.items():
            row = {"run": name, "gamma": gamma, **{k: s[k] for k in (
                "cagr", "sharpe_ratio", "annualized_excess_volatility", "ew_active_return",
                "ew_active_tstat", "turnover", "holdings", "effective_n", "max_weight")}}
            if name in getattr(tests, "index", []):
                t = tests.loc[name]
                row.update(e2e_minus_pto=t.annualized_difference, nw_tstat=t.nw_tstat,
                           p_value=t.p_value)
            rows.append(row)
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output / "sweep.csv", index=False)

    colors = dict(zip(MODELS, [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for name in MODELS:
        part = table[table.run == name]
        style_args = {"color": colors[name], "marker": "o", "linewidth": 2,
                          "linestyle": "-" if name.endswith("e2e") else "--", "label": LABELS[name]}
        axes[0].plot(part.gamma, part.ew_active_return, **style_args)
        axes[2].plot(part.gamma, part.holdings, **style_args)
    for name in ("baseline_e2e", "gaussian_e2e"):
        part = table[(table.run == name) & table.e2e_minus_pto.notna()]
        half = 1.96 * part.e2e_minus_pto / part.nw_tstat  # 95% interval from the NW t
        axes[1].errorbar(part.gamma, part.e2e_minus_pto, yerr=half.abs(), color=colors[name],
                         marker="o", linewidth=2, capsize=3,
                         label=LABELS[name].replace(" E2E", ""))
    for ax, label in zip(axes, ("Active return vs equal weight",
                                "E2E $-$ PTO return (95% CI)", "Holdings (weights > 0.1%)")):
        ax.set_xscale("log")
        ax.set_xticks(sorted(table.gamma.unique()))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.minorticks_off()
        ax.set_xlabel(r"Risk aversion $\gamma$", color=INK)
        style(ax, label)
    for ax in axes[:2]:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.axhline(0, color=INK, linewidth=0.8)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "sweep.png", dpi=150)
    fig.savefig(output / "sweep.pdf")
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--cost", type=float, default=0.0025)
    parser.add_argument("--first-test", default="2006-01-01")
    args = parser.parse_args()
    runs = collect(args.root, args.cost, args.first_test)
    if not runs:
        raise SystemExit(f"no matching runs under {args.root}")
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"Saved {sweep(runs, args.root / f'sweep_{stamp}')}")
