"""Rank IC of JKP characteristics vs next-month excess return, pre-test period only.

Universe mirrors prepare_jkp: issue flags, positive me, finite rvol_252d, 20% size
screen, finite target. Uses raw characteristics; missing values are left out of the IC.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from btlight.data.jkp import FEATURES, ISSUE_FLAGS, size_screen


def universe(path, columns, start, end, size_fraction=0.2):
    base = ["eom", "id", *ISSUE_FLAGS, "me", "rvol_252d", "ret_exc_lead1m"]
    rows = pd.read_parquet(path, columns=list(dict.fromkeys(base + columns))).reset_index(drop=True)
    rows["eom"] = pd.to_datetime(rows.eom)
    rows = rows.loc[rows.eom.between(pd.Timestamp(start), pd.Timestamp(end))]
    rows = rows.loc[rows[list(ISSUE_FLAGS)].eq(1).all(axis=1)]
    rows = rows.loc[np.isfinite(rows.me) & rows.me.gt(0) & np.isfinite(rows.rvol_252d)]
    rows["id"] = rows.id.astype("int64").astype(str)
    rows = rows.loc[~size_screen(rows, size_fraction)]
    rows = rows.loc[np.isfinite(rows.ret_exc_lead1m)].copy()
    rows["target"] = rows.ret_exc_lead1m.clip(lower=-1)
    return rows.loc[rows.groupby("eom").id.transform("size").ge(10)]


def newey_west_t(x):
    """t-stat of the mean with Bartlett weights, bandwidth 4(n/100)^(2/9) as in compare.py."""
    x = np.asarray(x, float)
    n = len(x)
    lags = int(4 * (n / 100) ** (2 / 9))
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(var / n)


def monthly_ic(rows, feature, min_obs=20):
    """Spearman correlation per month on rows where the feature is available."""
    def one(g):
        g = g[[feature, "target"]].dropna()
        return g[feature].rank().corr(g.target.rank()) if len(g) >= min_obs else np.nan
    return rows.groupby("eom").apply(one, include_groups=False).dropna()


def residual(rows, feature, controls):
    """Cross-sectional residual of the feature's rank on the controls' ranks (missing -> 0)."""
    def one(g):
        y = g[feature].rank(pct=True)
        ok = y.notna()
        if ok.sum() < 30:
            return pd.Series(np.nan, index=g.index)
        X = g[controls].rank(pct=True).sub(0.5).fillna(0).to_numpy()
        X = np.c_[np.ones(len(g)), X][ok.to_numpy()]
        beta, *_ = np.linalg.lstsq(X, y[ok].to_numpy(), rcond=None)
        out = pd.Series(np.nan, index=g.index)
        out[ok] = y[ok].to_numpy() - X @ beta
        return out
    return rows.groupby("eom", group_keys=False).apply(one, include_groups=False)


def summary(ic, coverage):
    return {
        "months": len(ic),
        "mean_ic": ic.mean(),
        "nw_t": newey_west_t(ic),
        "positive_share": (ic > 0).mean(),
        "coverage": coverage,
        "ic_1991_1998": ic[ic.index < "1999-01-01"].mean(),
        "ic_1999_2005": ic[ic.index >= "1999-01-01"].mean(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("data/market and jkp/df_jkp.parquet"))
    parser.add_argument("--features", nargs="+", required=True)
    # Last signal month whose label ends before the first test month (2006-01).
    parser.add_argument("--start", default="1990-12-31")
    parser.add_argument("--end", default="2005-11-30")
    parser.add_argument("--residual", action="store_true", help="also IC net of the 27 FEATURES")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    controls = list(FEATURES)
    rows = universe(args.source, args.features + controls, args.start, args.end)
    print(f"{len(rows):,} rows, {rows.eom.nunique()} months, {rows.eom.min():%Y-%m} to {rows.eom.max():%Y-%m}")

    table = {}
    for f in args.features:
        coverage = rows[f].notna().groupby(rows.eom).mean().mean()
        table[f] = summary(monthly_ic(rows, f), coverage)
        if args.residual:
            others = [c for c in controls if c != f]
            rows[f + "_resid"] = residual(rows, f, others)
            r = summary(monthly_ic(rows, f + "_resid"), coverage)
            table[f] |= {"resid_ic": r["mean_ic"], "resid_nw_t": r["nw_t"]}
    table = pd.DataFrame(table).T
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(table)
        corr = rows.groupby("eom")[args.features].corr(method="spearman").groupby(level=1).mean()
        print("\nAverage monthly rank correlations:\n", corr.loc[args.features, args.features])
    if args.output:
        table.to_csv(args.output)


if __name__ == "__main__":
    main()
