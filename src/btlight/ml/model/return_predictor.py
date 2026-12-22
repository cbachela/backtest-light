"""Map one date's asset features to return forecasts using a shared network.

ReturnPredictor supplies point forecasts. 
GaussianReturnPredictor adds a positive return-variance head.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ReturnPredictor(nn.Module):
    """Wang Appendix A.2.1 backbone: one shared network applied to every asset."""

    def __init__(self, features: int, depth: int = 3):
        super().__init__()
        if features < 1 or depth not in range(6):
            raise ValueError("features must be positive; depth must be 0 (linear) through 5")
        # depth=0 gives a linear predictor.
        layers = []
        if depth:
            layers.append(nn.LayerNorm(features))
            for width in (32, 16, 8, 4, 2)[:depth]:
                layers.extend(
                    [nn.Linear(features, width), nn.ReLU(), nn.BatchNorm1d(width), nn.Dropout(0.05)]
                )
                features = width
        layers.append(nn.Linear(features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features):
        # One complete date cross-section: [assets, features].
        return self.network(features).squeeze(-1)


class GaussianReturnPredictor(ReturnPredictor):
    """Single heteroscedastic Gaussian network (Lakshminarayanan et al., 2017).

    Variance describes returns, not parameter uncertainty.
    """

    def __init__(self, features, depth=3, *, initial_variance=1e-4, variance_floor=1e-8):
        super().__init__(features, depth)
        if not (math.isfinite(variance_floor) and variance_floor > 0):
            raise ValueError("variance_floor must be finite and positive")
        if not (math.isfinite(initial_variance) and initial_variance > variance_floor):
            raise ValueError("initial_variance must exceed variance_floor and be finite")
        self.initial_variance = initial_variance
        self.variance_floor = variance_floor
        self.variance_head = nn.Linear(self.network[-1].in_features, 1)
        nn.init.zeros_(self.variance_head.weight)
        nn.init.zeros_(self.variance_head.bias)
        # Keep initial mean forecasts in daily-return units.
        nn.init.normal_(self.network[-1].weight, std=1e-3)
        nn.init.zeros_(self.network[-1].bias)

    def predict_moments(self, features):
        """Per-asset mean and variance."""
        # Share hidden features between the mean and variance heads.
        hidden = self.network[:-1](features)
        mean = self.network[-1](hidden).squeeze(-1)
        score = self.variance_head(hidden).squeeze(-1)
        # Softplus keeps variance positive and starts it at initial_variance.
        variance = self.variance_floor + (
            (self.initial_variance - self.variance_floor) * F.softplus(score) / math.log(2)
        )
        return mean, variance

    def predict_distribution(self, features):
        """Gaussian forecast with independent asset returns (diagonal covariance)."""
        mean, variance = self.predict_moments(features)
        return torch.distributions.Independent(torch.distributions.Normal(mean, variance.sqrt()), 1)


def gaussian_nll(distribution, realized):
    """Negative log-likelihood per asset, including the normalizing constant."""
    return -distribution.log_prob(realized) / distribution.event_shape[0]
