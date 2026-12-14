"""Hindsight oracle run, saved in the standard run format so compare.py can read it.

The oracle solves the same allocation problem as the models (gamma, cost, 10% cap,
historical diagonal risk) with realized returns in place of forecasts, over the same
test months. It is a reference point, not a strategy.

    uv run python demo/ml/oracle.py --panel data/monthly.npz --cost 0.0025 --horizon full
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
from btlight.data.panel import DynamicPanel, load_data
from btlight.ml.training.portfolio_data import experiment_splits, period_returns, summarize
from btlight.optimization.oracle import oracle_weights
from plot_results import plot_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, help="Prepared dynamic NPZ")
    parser.add_argument("--horizon", choices=["full", "greedy"], default="full")
    parser.add_argument("--risk-aversion", type=float, default=5.0)
    parser.add_argument("--cost", type=float, default=0.0)
    # Window settings only pick the test months; they match train.py's defaults.
    parser.add_argument("--first-test", default="2006-01-01")
    parser.add_argument("--train-months", type=int)
    parser.add_argument("--validation-months", type=int, default=60)
    parser.add_argument("--test-months", type=int, default=12)
    args = parser.parse_args()

    panel = load_data(args.panel)
    if not isinstance(panel, DynamicPanel):
        raise SystemExit("the oracle supports dynamic panels only")
    windows = {"train_months": args.train_months, "validation_months": args.validation_months,
               "test_months": args.test_months}
    test = np.concatenate([ids for *_, ids in experiment_splits(
        panel, args.first_test, range(len(panel.dates)), **windows)])
    days = [panel.day(t) for t in test]
    weights, turnover = oracle_weights(
        [panel.targets[d] for d in days],
        [np.sqrt(panel.risk_variance[d]) for d in days],  # same risk as the decision loss
        [panel.asset_index[d] for d in days],
        risk_aversion=args.risk_aversion, cost=args.cost, horizon=args.horizon,
    )
    records = [(t, w, args.cost * u) for t, w, u in zip(test, weights, turnover)]

    name = f"oracle_{args.horizon}"
    if args.risk_aversion != 5:
        name += f"_gamma{args.risk_aversion:g}"
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S-%f_%z")
    folder = Path("outputs") / f"{stamp}_{name}"
    folder.mkdir(parents=True)
    summary = summarize(panel, records).assign(
        model=f"Oracle ({args.horizon})", strategy="oracle", horizon=args.horizon,
        risk_aversion=args.risk_aversion, cost=args.cost, turnover=np.mean(turnover),
        holdings=np.mean([(w > 1e-3).sum() for w in weights]),
    )
    summary.to_csv(folder / f"{name}.csv", index=False)
    returns_path = folder / f"{name}_returns.csv"
    period_returns(panel, records).assign(turnover=turnover).to_csv(returns_path, index=False)
    plot_run(returns_path, folder / f"{name}_results.png")
    print(summary.T.to_string(header=False))
    print(f"Saved {folder}")


if __name__ == "__main__":
    main()
