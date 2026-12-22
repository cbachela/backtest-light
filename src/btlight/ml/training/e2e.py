"""Walk-forward backtest: refit a fresh model per window and trade the test months.

run() builds each window's network, trains it with fit() (forecast loss, then the
decision loss for E2E), allocates on the held-out months and summarizes performance.
It also runs PTO models (forecast loss only) and the equal-weight benchmark.
"""

import math

import torch

from btlight.data.panel import DynamicPanel
from btlight.ml.model.ensemble import GaussianEnsemble, marginal_quantile, mixture_nll
from btlight.ml.model.return_predictor import (
    GaussianReturnPredictor,
    ReturnPredictor,
    gaussian_nll,
)
from btlight.ml.training.allocation import ALPHA_IC, allocate, predict
from btlight.ml.training.exports import save_distributions, save_point_forecasts
from btlight.ml.training.fit import fit
from btlight.ml.training.portfolio_data import (
    align_holdings,
    average,
    experiment_splits,
    forecast_diagnostics,
    period_returns,
    periods_per_year,
    plain,
    portfolio_diagnostics,
    summarize,
)

# Illustrative one-way cost (10 basis points) for the after-cost return column.
NET_COST = 1e-3
ASSET_CAP = 0.1
Z_95 = 1.959963984540054


def run(
    panel,
    *,
    epochs=100,
    pretrain=True,
    risk_aversion=1.0,
    cost=0.0,
    first_test="2014-01-01",
    train_months=39,
    validation_months=9,
    test_months=3,
    smoke=False,
    prediction="point",
    members=1,
    finetune=True,
    initial_variance=1e-4,
    variance_floor=1e-8,
    nll_weight=1e-3,
    distribution_output=None,
    forecast_output=None,
    executed_exits=None,
    log=None,
    vol_anchor=True,
    seed=7,
    depth=3,
):
    if not isinstance(panel, DynamicPanel):
        raise TypeError("run() expects a DynamicPanel")
    if isinstance(members, bool) or not isinstance(members, int) or members < 1:
        raise ValueError("members must be a positive integer")
    if members != 1 and prediction != "gaussian":
        raise ValueError("multiple members require Gaussian prediction")
    if prediction not in {"point", "gaussian", "equal_weight"}:
        raise ValueError("prediction must be point, gaussian or equal_weight")
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("cost must be finite and nonnegative")
    equal_weight = prediction == "equal_weight"
    probabilistic = prediction == "gaussian"
    if not equal_weight and not pretrain and not finetune:
        raise ValueError("enable pretraining or E2E fine-tuning")
    if probabilistic and (not math.isfinite(nll_weight) or nll_weight <= 0):
        raise ValueError("nll_weight must be finite and positive")
    if distribution_output is not None and not probabilistic:
        raise ValueError("distribution_output requires gaussian prediction")
    if forecast_output is not None and prediction != "point":
        raise ValueError("forecast_output requires point prediction")
    strategy = "equal_weight" if equal_weight else ("e2e" if finetune else "pto")
    pretrain = pretrain and not equal_weight
    n_features = panel.features.shape[-1]

    def new_model():
        if probabilistic:
            return GaussianReturnPredictor(
                n_features, depth, initial_variance=initial_variance, variance_floor=variance_floor
            ).double()
        return ReturnPredictor(n_features, depth).double()

    if log:
        log(
            "run_start",
            prediction=None if equal_weight else prediction,
            finetune=finetune and not equal_weight,
            pretrain=pretrain,
            max_epochs=epochs,
            risk_aversion=0.0 if equal_weight else risk_aversion,
            alpha_ic=None if equal_weight else ALPHA_IC,
            vol_anchor=probabilistic and vol_anchor,
            cost=cost,
            first_test=first_test,
            initial_variance=initial_variance if probabilistic else None,
            variance_floor=variance_floor if probabilistic else None,
            nll_weight=(nll_weight if strategy == "e2e" else 0.0) if probabilistic else None,
            covariance_model=None if equal_weight else (
                "diagonal-plus-low-rank" if members > 1 else "diagonal"
            ),
            asset_cap=None if equal_weight else ASSET_CAP,
            members=members,
            seed=seed,
            depth=None if equal_weight else depth,
            member_seeds=list(range(seed, seed + members)),
            dtype="float64",
            torch_threads=1,
            solver=None if equal_weight else "Clarabel",
            smoke=smoke,
            features=int(n_features),
            assets=len(panel.assets),
            dates=len(panel.dates),
            data_start=str(panel.dates[0]),
            data_end=str(panel.dates[-1]),
            train_months="expanding" if train_months is None else train_months,
            validation_months=validation_months,
            test_months=test_months,
            architecture=None if equal_weight else str(new_model()),
        )

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    settings = {"risk_aversion": risk_aversion, "cost": cost, "nll_weight": nll_weight,
                    "vol_anchor": vol_anchor, "executed_exits": executed_exits}
    forecast_loss = "nll" if probabilistic else "mse"
    schedule = {
        "e2e": f"{forecast_loss.upper()} pretraining, then E2E" if pretrain
        else "E2E from initialization",
        "pto": f"{forecast_loss.upper()} training only, then allocation",
        "equal_weight": "Equal weight; no training",
    }[strategy]

    records, test_stats, window_rows = [], [], []
    export_records, nll_scores = [], []
    # Test holdings persist across windows even though each network is refitted.
    previous = torch.zeros(0, dtype=torch.float64)
    previous_ids, previous_end = [], None
    windows = {"train_months": train_months, "validation_months": validation_months,
                   "test_months": test_months}
    for window, train, val, test in experiment_splits(panel, first_test, smoke, **windows):
        for dates in (train, val, test):
            panel.validate_portfolio_dates(dates)
        if log:
            log("window_start", window=window, splits={
                name: {"dates": len(ids), "start": str(panel.dates[ids[0]]),
                       "end": str(panel.dates[ids[-1]])}
                for name, ids in (("train", train), ("validation", val), ("test", test))
            })
        print(f"{window}: {schedule} ({prediction})", flush=True)

        # Refit from initialization using only this window's train/validation dates.
        model = None
        if not equal_weight:
            fitted = []
            for member in range(members):
                member_seed = seed + member
                if members > 1:
                    # Each member gets its own seed in every window.
                    torch.manual_seed(member_seed)

                def member_log(event, **fields):
                    if members > 1:
                        fields = dict(member=member + 1, seed=member_seed, **fields)  # noqa: B023
                    log(event, **fields)

                network = new_model()
                stage_args = {"settings": settings, "epochs": epochs, "window": window,
                                  "log": member_log if log else None}
                if pretrain:
                    fit(network, panel, train, val, forecast_loss, **stage_args)
                if strategy == "e2e":
                    fit(network, panel, train, val, "e2e", **stage_args)
                fitted.append(network)
            model = GaussianEnsemble(fitted).eval() if members > 1 else fitted[0]

        first = len(records)
        with torch.no_grad():
            for t in test:
                sl = panel.day(t)
                if previous_end is not None and panel.entry_dates[sl][0] != previous_end:
                    raise ValueError("Nonconsecutive execution between test windows")
                previous_end = panel.label_end[sl][0]
                current_ids = panel.asset_index[sl].tolist()
                previous, exit_weight = align_holdings(
                    previous_ids, previous, current_ids,
                    () if executed_exits is None else executed_exits.get(t, ()),
                )
                previous_ids = current_ids
                weights, forecast, date_stats = trade(panel, t, model, previous, settings)
                if probabilistic:
                    nll_scores.append(date_stats["test_nll_per_asset"])
                if probabilistic or forecast_output is not None:
                    export_records.append(export_record(t, forecast, weights))

                # Approximate turnover from weight changes, without return-drift adjustment.
                turnover = ((weights - previous).abs().sum() + exit_weight).item() / 2
                records.append((t, weights.numpy(), cost * turnover))
                test_stats.append({
                    **portfolio_diagnostics(weights.numpy(), previous.numpy(), exit_weight.item()),
                    **date_stats,
                })
                previous = weights

        # One results row per retraining window, e.g. per test year.
        row = {"window": window, "observations": len(records) - first}
        if len(records) - first >= 2:
            row.update(plain(summarize(panel, records[first:]).iloc[0].to_dict()))
        row.update(average(test_stats[first:]))
        window_rows.append(row)
        if log:
            log("window_end", **row)

    if distribution_output is not None:
        save_distributions(distribution_output, panel, export_records, nll_scores,
                           seed, members, strategy)
    if forecast_output is not None:
        save_point_forecasts(forecast_output, panel, export_records, strategy)
    if equal_weight:
        name = "Equal weight"
    elif probabilistic:
        name = f"Gaussian ensemble ({members})" if members > 1 else "Gaussian"
        name += f" {strategy.upper()}"
    else:
        name = f"Point {strategy.upper()}"
    columns = {
        "model": name,
        "strategy": strategy,
        "risk_aversion": 0.0 if equal_weight else risk_aversion,
        "alpha_ic": None if equal_weight else ALPHA_IC,
        "vol_anchor": probabilistic and vol_anchor,
        "cost": cost,
        "smoke": smoke,
        "pretrain": pretrain,
        "depth": None if equal_weight else depth,
        "seeds": None if equal_weight else ";".join(str(seed + m) for m in range(members)),
        "first_test": first_test,
        "train_months": "expanding" if train_months is None else train_months,
        "validation_months": validation_months,
        "test_months": test_months,
        "max_epochs": None if equal_weight else epochs,
    }
    if probabilistic:
        columns.update(
            prediction=prediction,
            members=members,
            nll_weight=nll_weight if strategy == "e2e" else 0.0,
            initial_variance=initial_variance,
            variance_floor=variance_floor,
            covariance_model="diagonal-plus-low-rank" if members > 1 else "diagonal",
        )
    return summary(panel, records, test_stats, window_rows, columns)


def trade(panel, t, model, previous, settings):
    """Weights for one test month, plus forecast diagnostics; model=None is equal weight."""
    sl = panel.day(t)
    if model is None:
        return torch.full_like(previous, 1 / (sl.stop - sl.start)), None, {}
    features = torch.tensor(panel.features[sl], dtype=torch.float64)
    forecast = predict(model, features)
    reference = torch.as_tensor(panel.risk_variance[sl], dtype=torch.float64).sqrt()
    # Allocation uses rescaled inputs, raw forecasts stay in scores and exports.
    weights = allocate(forecast, reference, previous, settings["risk_aversion"],
                       settings["cost"], settings["vol_anchor"])
    stats = forecast_diagnostics(forecast.mean.numpy(), panel.targets[sl],
                                 None if forecast.variance is None else forecast.variance.numpy())
    if forecast.variance is not None:
        nll, coverage = score(forecast, torch.tensor(panel.targets[sl], dtype=torch.float64))
        stats.update(test_nll_per_asset=nll, marginal_coverage_95=coverage)
    return weights, forecast, stats


def score(forecast, realized):
    """Test NLL per asset and the share of returns inside the central 95% interval."""
    if forecast.components is not None:
        nll = mixture_nll(forecast.components, realized).item()
        lower = marginal_quantile(forecast.components, 0.025)
        upper = marginal_quantile(forecast.components, 0.975)
        inside = (realized >= lower) & (realized <= upper)
    else:
        nll = gaussian_nll(forecast.distribution, realized).item()
        inside = ((realized - forecast.mean) / forecast.volatility).abs() <= Z_95
    return nll, inside.double().mean().item()


def export_record(t, forecast, weights):
    record = {"t": t, "mean": forecast.mean.numpy(), "weights": weights.numpy()}
    if forecast.variance is not None:
        record["variance"] = forecast.variance.numpy()
        if forecast.components is not None:
            record["member_mean"] = torch.stack([d.mean for d in forecast.components]).numpy()
            record["member_variance"] = torch.stack(
                [d.variance for d in forecast.components]).numpy()
        else:
            record["member_mean"] = record["mean"][None]
            record["member_variance"] = record["variance"][None]
    return record


def summary(panel, records, test_stats, window_rows, columns):
    """One-row performance table; per-window rows and monthly returns travel in attrs."""
    result = summarize(panel, records)
    overall = average(test_stats)
    # After-cost comparison for runs trained without costs; turnover is one-way.
    result["annualized_excess_return_net_10bp"] = (
        result.annualized_excess_return - periods_per_year(panel) * NET_COST * overall["turnover"]
    )
    result = result.assign(**overall, **columns)
    result.attrs["windows"] = window_rows
    result.attrs["returns"] = period_returns(panel, records).assign(
        turnover=[row["turnover"] for row in test_stats]
    )
    return result
