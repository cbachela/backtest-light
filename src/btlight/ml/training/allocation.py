"""From model outputs to portfolio weights: forecasts, input scaling and the QP layer.

Training and testing both go through predict() and allocation_inputs(), so the
allocator sees forecasts prepared the same way in both.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch

from btlight.ml.model.ensemble import GaussianEnsemble, mixture_moments
from btlight.ml.model.return_predictor import GaussianReturnPredictor
from btlight.optimization.differentiable import PortfolioLayer

# Assumed rank skill for scaling standardized means (Grinold: alpha = IC x vol x score).
ALPHA_IC = 0.05


@dataclass
class Forecast:
    """One cross-section of forecasts; the risk properties are None for point models."""

    mean: torch.Tensor
    distribution: object = None  # single Gaussian network
    components: list | None = None  # ensemble members
    within: torch.Tensor | None = None  # ensembles: average member variance
    disagreement: torch.Tensor | None = None  # ensembles: [members, assets]

    # Properties, not fields: computed where they are used, as the training graph expects.
    @property
    def volatility(self):
        """Volatility the allocator uses as risk."""
        if self.distribution is not None:
            return self.distribution.stddev
        return None if self.within is None else self.within.sqrt()

    @property
    def variance(self):
        """Predictive variance used for scoring."""
        if self.distribution is not None:
            return self.distribution.variance
        return None if self.within is None else self.within + self.disagreement.square().sum(0)


def predict(model, features):
    """Forecast one date's assets with a point, Gaussian or ensemble model."""
    if isinstance(model, GaussianEnsemble):
        components = model.predict_components(features)
        mean, within, disagreement = mixture_moments(components)
        return Forecast(mean, components=components, within=within, disagreement=disagreement)
    if isinstance(model, GaussianReturnPredictor):
        distribution = model.predict_distribution(features)
        return Forecast(distribution.mean, distribution=distribution)
    return Forecast(model(features))


def asset_volatility(factor):
    """Per-asset volatility from a diagonal vector or a factor with cov = F^T F."""
    return factor if factor.dim() == 1 else factor.norm(dim=0)


def allocation_inputs(mu, factor, reference, disagreement=None, vol_anchor=True):
    """Fix the scale of means to the allocator so they're not influenced by arbitrary scaling.

    With sum(w) = 1, scaling mu by k acts like gamma / k and scaling all sigma by k like
    gamma / k^2, so E2E could otherwise tune its own risk aversion. `reference` is the
    historical risk factor; it sets both levels. Plain torch ops keep gradients.
    """
    level = asset_volatility(reference).median()
    # Variance epsilon keeps constant-forecast dates finite, including gradients.
    scale = ALPHA_IC * level / (mu.var(correction=0) + 1e-16).sqrt()
    mu = (mu - mu.mean()) * scale
    if vol_anchor:
        factor = factor * (level / asset_volatility(factor).median())
    if disagreement is not None:
        # Member means are in mean units, so they follow the mean rescaling.
        disagreement = disagreement * scale
    return mu, factor, disagreement


@lru_cache(maxsize=16)
def portfolio_layer(assets, risk_aversion, cost, disagreement_rank=0):
    """Building a cvxpy layer is slow and the universe size changes, so reuse them."""
    return PortfolioLayer(
        assets, risk_aversion, cost=cost, diagonal=True, disagreement_rank=disagreement_rank
    )


def allocate(forecast, reference, previous, risk_aversion, cost, vol_anchor=True):
    """Solve the allocation problem for one date; gradients flow back to the forecast.

    Point forecasts use the historical volatility `reference` as risk; Gaussian
    forecasts use their own volatility, plus the members' disagreement for ensembles.
    """
    volatility = forecast.volatility
    factor = reference if volatility is None else volatility
    mu, factor, disagreement = allocation_inputs(
        forecast.mean, factor, reference, forecast.disagreement, vol_anchor
    )
    rank = 0 if disagreement is None else len(disagreement)
    layer = portfolio_layer(len(mu), risk_aversion, cost, rank)
    if disagreement is None:
        return layer(mu, factor, previous)
    return layer(mu, factor, previous, disagreement)
