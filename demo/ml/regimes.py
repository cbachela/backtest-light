"""Bull/bear regime analysis of the main runs: LaTeX table and figure.

Bear months lie between a peak and the next trough of a decline of at least 20% in the
equal-weight index (full panel history); all other months are bull months.
Usage (from backtest-light): python demo/ml/regimes.py outputs/2026-11-27
Writes regime_table.tex and regimes_cumulative.png into that folder.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def bear_months(ew):
    """20% peak-to-trough rule on the wealth index of monthly returns ew."""
    wealth = (1 + ew).cumprod().to_numpy()
    state, ext, ext_i, peak_i = "bull", wealth[0], 0, 0
    bear = np.zeros(len(wealth), bool)
    for i, w in enumerate(wealth):
        if state == "bull":
            if w >= ext:
                ext, ext_i = w, i
            elif w <= 0.8 * ext:
                state, ext, ext_i, peak_i = "bear", w, i, ext_i
        elif w <= ext:
            ext, ext_i = w, i
        elif w >= 1.2 * ext:
            bear[peak_i + 1 : ext_i + 1] = True
            state, ext, ext_i = "bull", w, i
    if state == "bear":
        bear[peak_i + 1 : ext_i + 1] = True
    return pd.Series(bear, index=ew.index)


def newey_west(y, X):
    """OLS coefficients and Newey-West t-statistics, bandwidth 4(n/100)^(2/9)."""
    n = len(y)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    lags = int(4 * (n / 100) ** (2 / 9))
    inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for k in range(1, lags + 1):
        G = (X[k:] * e[k:, None]).T @ (X[:-k] * e[:-k, None])
        S += (1 - k / (lags + 1)) * (G + G.T)
    return b, b / np.sqrt(np.diag(inv @ S @ inv))


def main(folder):
    data = np.load(ROOT / "data/monthly.npz", allow_pickle=False)
    off, targets = data["offsets"], data["targets"]
    ew_all = pd.Series(
        [targets[off[i] : off[i + 1]].mean() for i in range(len(off) - 1)],
        index=pd.to_datetime(data["dates"]),
    )
    runs = {
        p.name.replace("_returns.csv", ""): pd.read_csv(p, parse_dates=["date"]).set_index("date")
        for p in folder.glob("*/*_returns.csv")
    }
    R = pd.DataFrame({k: v.portfolio for k, v in runs.items()})
    ew = runs["baseline_e2e"].equal_weight
    bull = ~bear_months(ew_all).reindex(R.index).to_numpy()

    def key(base, s):
        return f"gaussian_{s}_ensemble5" if base == "ens" else f"{base}_{s}"

    def fmt(x):
        return "0.0" if round(100 * x, 1) == 0 else ("$-$" if x < 0 else "$+$") + f"{abs(100 * x):.1f}"

    def tfmt(t):
        return f"({t:.2f})".replace("(-", "($-$")

    lines = [f"    Equal weight (return) & {fmt(12 * ew[bull].mean())} & {fmt(12 * ew[~bull].mean())} & & \\\\",
             "    \\addlinespace"]
    groups = (("Point forecasts", "baseline"), ("Gaussian forecasts", "gaussian"),
              ("Gaussian ensemble (5 members)", "ens"))
    for title, base in groups:
        lines.append(f"    \\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for s in ("pto", "e2e"):
            a = (R[key(base, s)] - ew).to_numpy()
            lines.append(f"    \\quad {s.upper()} & {fmt(12 * a[bull].mean())} & {fmt(12 * a[~bull].mean())} & & \\\\")
        d = (R[key(base, "e2e")] - R[key(base, "pto")]).to_numpy()
        one = np.ones((len(d), 1))
        b, t = newey_west(d, np.column_stack([one, (~bull).astype(float)]))
        bb, tb = newey_west(d[bull], one[bull])
        br, tr = newey_west(d[~bull], one[~bull])
        lines.append(f"    \\quad E2E $-$ PTO & {fmt(12 * bb[0])} {tfmt(tb[0])} & {fmt(12 * br[0])} "
                     f"{tfmt(tr[0])} & {fmt(12 * b[1])} & {tfmt(t[1])} \\\\")
        lines.append("    \\addlinespace")
    body = "\n".join(lines[:-1])
    (folder / "regime_table.tex").write_text(f"""\\begin{{table}}[htbp]
  \\centering
  \\footnotesize
  \\begin{{tabular}}{{l rr rr}}
    \\toprule
    & Bull & Bear & \\multicolumn{{2}}{{c}}{{Bear $-$ bull}} \\\\
    \\cmidrule(lr){{4-5}}
    & ({int(bull.sum())} months) & ({int((~bull).sum())} months) & Diff. & $t_{{\\mathrm{{NW}}}}$ \\\\
    \\midrule
{body}
    \\bottomrule
  \\end{{tabular}}
  \\caption{{Performance in bull and bear markets, net of the runs' transaction costs. Bear months
  lie between a peak and the following trough of a decline of at least 20\\% in the equal-weight
  index, dated over its full history; all other months are bull months. Annualized percent; PTO
  and E2E rows are active returns relative to equal weight. E2E $-$ PTO rows give Newey--West
  $t$-statistics in parentheses; the last two columns come from a regression on a bear indicator.}}
  \\label{{tab:regimes}}
\\end{{table}}
""")

    # Figure: bear months shaded; cumulative active returns per forecast model.
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "legend.title_fontsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    when = pd.DatetimeIndex(pd.to_datetime(runs["baseline_e2e"].label_end) - pd.Timedelta(days=1))
    starts = when - pd.offsets.MonthBegin(1)
    # One panel per forecast model: cumulative active return of PTO (dashed) and E2E (solid).
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.6), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=0.12))
    models = (("Point forecasts", "baseline"), ("Gaussian forecasts", "gaussian"),
              ("Gaussian ensemble (5 members)", "ens"))
    for ax, (title, base) in zip(axes, models):
        i = 0
        while i < len(bull):
            if bull[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(bull) and not bull[j + 1]:
                j += 1
            ax.axvspan(starts[i], when[j], color="#dcdcdc", lw=0, zorder=0)
            i = j + 1
        for s, style, color in (("pto", "--", "#2a78d6"), ("e2e", "-", "#eb6834")):
            cum = 100 * np.cumsum((R[key(base, s)] - ew).to_numpy())
            ax.plot(when, cum, ls=style, color=color, lw=1.6, label=s.upper())
        ax.axhline(0, color="#3b3b3b", lw=0.8)
        ax.text(0.01, 0.95, title, transform=ax.transAxes, va="top", fontsize=9)
    axes[1].set_ylabel("Cumulative return over equal weight (percentage points)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.82), ncol=2)
    axes[-1].set_xlim(when[0] - pd.Timedelta(days=60), when[-1] + pd.Timedelta(days=60))
    fig.savefig(folder / "regimes_cumulative.png")
    plt.close(fig)
    print(f"Saved {folder / 'regime_table.tex'} and {folder / 'regimes_cumulative.png'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
