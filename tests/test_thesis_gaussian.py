import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cvxpylayers")

from btlight.data.panel import synthetic_panel
from btlight.ml.model.return_predictor import GaussianReturnPredictor, gaussian_nll
from btlight.ml.training.e2e import run
from btlight.optimization.differentiable import PortfolioLayer


def test_gaussian_density_and_variance_floor():
    model = GaussianReturnPredictor(2, depth=0, initial_variance=0.02).double()
    x = torch.eye(2, dtype=torch.float64)
    distribution = model.predict_distribution(x)
    torch.testing.assert_close(distribution.variance, torch.full((2,), 0.02, dtype=torch.float64))
    y = torch.tensor([0.1, -0.2], dtype=torch.float64)
    residual = (y - distribution.mean).detach().numpy()
    reference = np.mean(np.log(2 * np.pi * 0.02) + residual**2 / 0.02) / 2
    np.testing.assert_allclose(gaussian_nll(distribution, y).detach(), reference)
    with torch.no_grad():
        model.variance_head.bias.fill_(-1000)
    assert (model.predict_distribution(x).variance >= model.variance_floor * (1 - 1e-12)).all()
    with pytest.raises(ValueError, match="initial_variance"):
        GaussianReturnPredictor(2, initial_variance=1e-9)


def test_volatility_gradient_through_portfolio_matches_finite_differences():
    mu = torch.tensor([0.02, 0.01], dtype=torch.float64, requires_grad=True)
    variance = torch.tensor([0.04, 0.06], dtype=torch.float64, requires_grad=True)
    previous = torch.full((2,), 0.5, dtype=torch.float64)
    layer = PortfolioLayer(2, cap=0.9, diagonal=True)

    def allocate(mean, var):
        return layer(mean, var.sqrt(), previous)

    assert torch.autograd.gradcheck(allocate, (mu, variance), eps=1e-5, atol=2e-3, rtol=2e-2)
    assert ((allocate(mu, variance) > 0.05) & (allocate(mu, variance) < 0.85)).all()

    model = GaussianReturnPredictor(2, depth=0, initial_variance=0.04).double()
    distribution = model.predict_distribution(torch.eye(2, dtype=torch.float64))
    weights = layer(distribution.mean, distribution.stddev, previous)
    realized = torch.tensor([0.1, -0.1], dtype=torch.float64)
    fixed_factor = torch.full((2,), 0.2, dtype=torch.float64)
    # No likelihood term here: verify the allocation path reaches both heads.
    layer.loss(weights, realized, fixed_factor, previous).backward()
    for head in (model.network[-1], model.variance_head):
        assert torch.isfinite(head.weight.grad).all()
        assert head.weight.grad.abs().sum() > 1e-8


def test_gaussian_nll_gradient_learns_larger_variance_for_larger_errors():
    model = GaussianReturnPredictor(2, depth=0, initial_variance=0.01).double()
    x = torch.eye(2, dtype=torch.float64)
    with torch.no_grad():
        model.network[-1].weight.zero_()
    distribution = model.predict_distribution(x)
    gaussian_nll(distribution, torch.tensor([0.01, 0.3], dtype=torch.float64)).backward()
    # Gradient descent reduces variance for the small error and increases it for the large one.
    assert model.variance_head.weight.grad[0, 0] > 0
    assert model.variance_head.weight.grad[0, 1] < 0


def test_gaussian_training_and_forecast_diagnostics(tmp_path):
    path = tmp_path / "distribution.npz"
    result = run(
        synthetic_panel(),
        epochs=1,
        smoke=True,
        prediction="gaussian",
        distribution_output=path,
    )
    assert result.observations.iloc[0] == 3
    assert np.isfinite(result.select_dtypes(include="number").to_numpy()).all()
    with np.load(path, allow_pickle=False) as saved:
        offsets = saved["offsets"]
        assert len(offsets) == 4 and (np.diff(offsets) == 20).all()
        assert (saved["variance"] > 0).all()
        assert not np.allclose(saved["variance"], 1e-4, rtol=1e-6, atol=0)
        residual = saved["targets"] - saved["mean"]
        terms = np.log(2 * np.pi * saved["variance"]) + residual**2 / saved["variance"]
        expected_nll = [terms[a:b].mean() / 2 for a, b in zip(offsets[:-1], offsets[1:])]
        np.testing.assert_allclose(saved["nll_per_asset"], expected_nll, rtol=1e-8)
        weights = saved["weights"]
        np.testing.assert_allclose(np.add.reduceat(weights, offsets[:-1]), 1, atol=1e-6)
        assert (weights >= -1e-6).all() and (weights <= 0.1 + 1e-6).all()
