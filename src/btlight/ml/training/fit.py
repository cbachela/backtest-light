"""One training stage for one network: forecast-loss pretraining or E2E fine-tuning."""

from copy import deepcopy
from functools import lru_cache
from time import perf_counter

import torch

from btlight.ml.model.return_predictor import GaussianReturnPredictor, gaussian_nll
from btlight.ml.training.allocation import allocate, portfolio_layer, predict
from btlight.ml.training.portfolio_data import (
    align_holdings,
    average,
    forecast_diagnostics,
    portfolio_diagnostics,
)

# 8 months inside minibatch, 10 epochs without improvement trigger early stopping.
# larger batches did not have a positive effect on convergence or IC in my experiments.
BATCH_DATES = 8
PATIENCE = 10


def train_pass(model, panel, dates, mode, settings, optimizer=None):
    """One chronological pass over `dates`; updates the model when an optimizer is given.

    Each mini-batch is BATCH_DATES consecutive months. In E2E mode the holdings link
    the months within a mini-batch, so gradients flow through the previous weights;
    between mini-batches the holdings carry over as constants (truncated backpropagation).

    A forward pass is one month. 
    
    The batch dimension is n_t (number of assets in month t), not the number of months.

    This means BatchNorm normalizes across n_t stocks of 1 month, effectively
    standardizing the features within one cross-section when training. Otherwise
    BatchNorm would normalize across multiple dates which is incorrect.
    """
    training = optimizer is not None
    model.train(training)
    probabilistic = isinstance(model, GaussianReturnPredictor)
    previous, previous_ids = None, []  # each pass starts from cash
    total, stats = 0.0, []

    @lru_cache(maxsize=4)
    def cross_section(t):
        """
        Data is initially stored as a flat array.
        
        This function takes t months and returns the rows:
        X_t (features), 
        y_t (targets), and 
        factor_t (risk factor) for that month.

        For all assets available in that cross-section.
        """
        sl = panel.day(t)
        return (
            torch.as_tensor(panel.features[sl], dtype=torch.float64),
            torch.as_tensor(panel.targets[sl], dtype=torch.float64),
            torch.as_tensor(panel.risk_variance[sl], dtype=torch.float64).sqrt(),
        )

    for offset in range(0, len(dates), BATCH_DATES):
        batch = dates[offset : offset + BATCH_DATES]
        if training:
            optimizer.zero_grad(set_to_none=True)
        losses = []
        for t in batch:
            x, y, factor = cross_section(t)
            forecast = predict(model, x)
            nll = gaussian_nll(forecast.distribution, y) if probabilistic else None
            # Monitoring only: exposes inflated means or lost ranking skill per epoch.
            stats.append(forecast_diagnostics(
                forecast.mean.detach().numpy(), y.numpy(),
                forecast.variance.detach().numpy() if probabilistic else None,
            ))

            # Pretraining never constructs or solves an allocation problem.
            if mode != "e2e":
                losses.append(nll if probabilistic else (forecast.mean - y).square().mean())
                continue

            # Match holdings by asset ID, including confirmed sales of departing assets.
            current_ids = panel.asset_index[panel.day(t)].tolist()
            exit_weight = x.new_zeros(())
            if previous is None:
                previous = x.new_zeros(len(y))
            else:
                exits = settings["executed_exits"]
                previous, exit_weight = align_holdings(
                    previous_ids, previous, current_ids, () if exits is None else exits.get(t, ())
                )
            previous_ids = current_ids

            weights = allocate(forecast, factor, previous, settings["risk_aversion"],
                               settings["cost"], settings["vol_anchor"])
            layer = portfolio_layer(len(y), settings["risk_aversion"], settings["cost"], 0)
            # Score risk with the historical factor, independent of the predicted volatility.
            terms = layer.loss_terms(weights, y, factor, previous)
            terms["cost_term"] = terms["cost_term"] + layer.cost / 2 * exit_weight
            if probabilistic:
                # Retain a forecast-fitting term alongside the portfolio objective.
                terms["nll_term"] = settings["nll_weight"] * nll
            losses.append(sum(terms.values()))
            stats[-1].update(
                portfolio_diagnostics(
                    weights.detach().numpy(), previous.detach().numpy(), exit_weight.item()
                ),
                **{name: value.item() for name, value in terms.items()},
            )
            previous = weights

        objective = torch.stack(losses).mean()
        if not torch.isfinite(objective):
            raise RuntimeError("nonfinite training/validation loss")
        if training:
            objective.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all()
                   for p in model.parameters()):
                raise RuntimeError("nonfinite gradient")
            optimizer.step()
        total += objective.item() * len(batch)
        if previous is not None:
            previous = previous.detach()
    return total / len(dates), stats


def fit(model, panel, train, validation, mode, settings, epochs, log=None, window=None):
    """Train with early stopping on the validation loss and keep the best epoch.

    mode is "mse" or "nll" (forecast loss) or "e2e" (decision loss through the QP).
    settings holds risk_aversion, cost, nll_weight, vol_anchor and executed_exits.
    """
    forecast_loss = "nll" if isinstance(model, GaussianReturnPredictor) else "mse"
    if mode not in {forecast_loss, "e2e"}:
        raise ValueError(f"mode must be {forecast_loss} or e2e for this model")
    if epochs < 1 or not len(train) or not len(validation):
        raise ValueError("need positive epochs and nonempty training/validation dates")
    for dates in (train, validation):
        panel.validate_portfolio_dates(dates)

    learning_rate = 1e-4 if settings["risk_aversion"] < 1 else 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    if log:
        log("stage_start", window=window, stage=mode, learning_rate=learning_rate,
            optimizer="Adam", batch_dates=BATCH_DATES, patience=PATIENCE, max_epochs=epochs)

    history, best, best_state, best_epoch, stale = [], float("inf"), None, None, 0
    stage_started = perf_counter()
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        train_loss, train_stats = train_pass(model, panel, train, mode, settings, optimizer)
        with torch.no_grad():
            val_loss, val_stats = train_pass(model, panel, validation, mode, settings)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
        if val_loss < best:
            best, best_state, best_epoch, stale = val_loss, deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if log:
            log("epoch", window=window, stage=mode, epoch=epoch,
                seconds=perf_counter() - started, train_loss=train_loss,
                validation_loss=val_loss, **average(train_stats, "train_"),
                **average(val_stats, "validation_"))
        if stale >= PATIENCE:
            break

    # Use the best validation epoch rather than the final training epoch.
    model.load_state_dict(best_state)
    model.eval()
    if log:
        log("stage_end", window=window, stage=mode, epochs_completed=len(history),
            best_epoch=best_epoch, best_validation_loss=best,
            early_stopped=stale >= PATIENCE, seconds=perf_counter() - stage_started)
    return history
