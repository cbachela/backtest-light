"""Save test-period forecasts and weights as packed .npz files.

Cross-sections differ in size, so per-asset arrays are concatenated over dates and
`offsets` marks where each date starts, as in DynamicPanel.
"""

import math
from pathlib import Path

import numpy as np


def _packed(panel, records, **arrays):
    ids = [r["t"] for r in records]
    return dict(
        dates=panel.dates[ids],
        offsets=np.r_[0, np.cumsum([len(r["mean"]) for r in records])],
        asset_index=np.concatenate([panel.asset_index[panel.day(t)] for t in ids]),
        assets=panel.assets,
        mean=np.concatenate([r["mean"] for r in records]),
        weights=np.concatenate([r["weights"] for r in records]),
        targets=np.concatenate([panel.targets[panel.day(t)] for t in ids]),
        **arrays,
    )


def save_distributions(path, panel, records, nll, seed, members, strategy):
    """Gaussian forecasts: mixture moments, member moments and the test NLL per date."""
    member_mean = [r["member_mean"] for r in records]
    member_variance = [r["member_variance"] for r in records]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **_packed(
        panel,
        records,
        member_mean=np.concatenate(member_mean, axis=1),
        member_variance=np.concatenate(member_variance, axis=1),
        member_seeds=np.arange(seed, seed + members),
        mixture_weights=np.full(members, 1 / members),
        nll_per_asset=np.asarray(nll),
        variance=np.concatenate([r["variance"] for r in records]),
        within_variance=np.concatenate([v.mean(0) for v in member_variance]),
        disagreement_factor=np.concatenate([
            (m - r["mean"]) / math.sqrt(members) for m, r in zip(member_mean, records)
        ], axis=1),
        interpretation=f"dynamic Gaussian {strategy.upper()}; diagonal member covariance "
        "plus ensemble disagreement; confirmed exits only",
    ))


def save_point_forecasts(path, panel, records, strategy):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **_packed(
        panel, records, interpretation=f"point {strategy.upper()} mean forecasts and weights"
    ))
