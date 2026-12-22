import pytest

pytest.importorskip("torch")
pytest.importorskip("cvxpylayers")

import numpy as np
import torch
from btlight.data.panel import synthetic_panel
from btlight.ml.training.portfolio_data import experiment_splits, rolling_splits
from btlight.optimization.differentiable import PortfolioLayer
from btlight.ml.training.e2e import run


def test_paper_example_and_gradient():
    x = torch.tensor([[0.3, 0.1], [0.35, 0.2], [0.1, 0.9], [0.2, 1.0]], dtype=torch.float64)
    realized = torch.tensor([0.32, 0.39, 0.92, 1.04], dtype=torch.float64)
    covariance = torch.tensor(
        [
            [0.0064, 0.00288, 0, 0],
            [0.00288, 0.0144, 0, 0.0084],
            [0, 0, 0.36, 0.294],
            [0, 0.0084, 0.294, 0.49],
        ],
        dtype=torch.float64,
    )
    factor = torch.linalg.cholesky(covariance).T
    previous = torch.full((4,), 0.25, dtype=torch.float64)
    # Wang Section 3.1, Table 1: independently reported utilities.
    for eta, expected in [(10, [0.3197, 0.3201, 0.3190]), (1, [0.6284, 0.6253, 0.6290])]:
        layer = PortfolioLayer(4, eta, cap=1.0)
        utilities = []
        for tilt in ([1, 1], [1.05, 0.95], [0.95, 1.05]):
            mu = x @ (torch.tensor([0.652, 0.927], dtype=torch.float64) * torch.tensor(tilt))
            weights = layer(mu, factor, previous)
            utilities.append(-layer.loss(weights, realized, factor, previous).item())
        np.testing.assert_allclose(utilities, expected, atol=1e-4)
    layer = PortfolioLayer(3, cap=0.8)
    mu = torch.tensor([0.02, 0.03, 0.015], dtype=torch.float64, requires_grad=True)
    factor = torch.eye(3, dtype=torch.float64) * 0.3
    previous = torch.ones(3, dtype=torch.float64) / 3
    assert torch.autograd.gradcheck(
        lambda m: layer(m, factor, previous), (mu,), eps=1e-4, atol=2e-3, rtol=2e-2
    )
    weights = layer(mu, factor, previous)
    assert weights.min() >= -1e-7 and weights.max() <= 0.8 + 1e-7
    assert abs(weights.sum().item() - 1) < 1e-7


def test_expanding_splits_purge_labels():
    panel = synthetic_panel()
    splits = list(rolling_splits(
        panel, "2010-01-01", train_months=None, validation_months=12, test_months=12
    ))
    (_, train, val, test), (_, later_train, _, _) = splits[:2]

    def label_end(ids):
        return np.array([panel.label_end[panel.day(t)].max() for t in ids])

    assert train[0] == later_train[0] == 0 and len(later_train) > len(train)
    assert (label_end(train) < np.datetime64("2009-01-01")).all()
    assert (label_end(val) < np.datetime64("2010-01-01")).all()
    assert panel.dates[test[0]] >= np.datetime64("2010-01-01")
    assert panel.dates[test[-1]] < np.datetime64("2011-01-01")


def test_e2e_runs():
    result = run(synthetic_panel(), epochs=1, smoke=True)
    assert result.observations.iloc[0] == 3
    # Long-only, fully invested and capped at 10%: at least ten effective positions.
    assert 10 - 1e-6 <= result.effective_n.iloc[0] and result.max_weight.iloc[0] <= 0.1 + 1e-6
    assert result.annualized_excess_return_net_10bp.iloc[0] == pytest.approx(
        result.annualized_excess_return.iloc[0] - 12 * 1e-3 * result.turnover.iloc[0]
    )
    returns = result.attrs["returns"]
    assert result.ew_active_return.iloc[0] == pytest.approx(
        (returns.portfolio - returns.equal_weight).mean() * 12
    )
    assert np.isfinite(result.select_dtypes(include="number").to_numpy()).all()


def test_performance_and_relative_metrics():
    from btlight.ml.training.portfolio_data import performance, relative

    r = np.array([0.1, -0.05, 0.02, 0.03])
    stats = performance(r, 12)
    assert stats["annualized_excess_return"] == pytest.approx(r.mean() * 12)
    assert stats["cagr"] == pytest.approx(np.prod(1 + r) ** 3 - 1)
    assert stats["sharpe_ratio"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(12))
    assert stats["max_drawdown_excess"] == pytest.approx(0.05)
    assert stats["hit_rate"] == 0.75 and stats["worst_period"] == -0.05
    # A leveraged copy of the benchmark: beta 2, zero alpha; active = benchmark itself.
    b = r / 2
    rel = relative(r, b, 12, "ew_")
    assert rel["ew_beta"] == pytest.approx(2) and rel["ew_alpha"] == pytest.approx(0, abs=1e-12)
    assert rel["ew_tracking_error"] == pytest.approx(b.std(ddof=1) * np.sqrt(12))
    assert rel["ew_information_ratio"] == pytest.approx(b.mean() / b.std(ddof=1) * np.sqrt(12))
    assert rel["ew_cumulative_relative"] == pytest.approx(np.prod(1 + r) / np.prod(1 + b) - 1)
    assert rel["ew_hit_rate"] == 0.75


def test_equal_weight_returns_without_training_or_solver(monkeypatch):
    import btlight.ml.training.e2e as training

    def unexpected(*args, **kwargs):
        raise AssertionError("Equal weight must not train or solve")

    monkeypatch.setattr(training, "fit", unexpected)
    monkeypatch.setattr(training, "allocate", unexpected)
    panel = synthetic_panel()
    _, _, _, test = next(experiment_splits(panel, "2014-01-01", smoke=True))
    result = run(panel, prediction="equal_weight", smoke=True)
    returns = [panel.targets[panel.day(t)].mean() for t in test]
    assert result.annualized_excess_return.iloc[0] == pytest.approx(np.mean(returns) * 12)
