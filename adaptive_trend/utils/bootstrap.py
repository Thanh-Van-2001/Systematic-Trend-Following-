"""Block-bootstrap inference for Sharpe ratio and rolling Sharpe computation.

Implements the stationary block bootstrap of Politis & Romano (1994) for
dependent return series.  Block resampling preserves serial correlation that
would bias ordinary i.i.d. bootstrap confidence intervals.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import NDArray

# Annualisation factor: 4 six-hour epochs per day x 365 days.
EPOCHS_PER_YEAR: int = 1460


def block_bootstrap_sharpe(
    returns: NDArray[np.float64],
    block_size: int = 10,
    n_reps: int = 5000,
    conf: float = 0.95,
    seed: int | None = None,
) -> Tuple[float, float, float, float]:
    """Block-bootstrap confidence interval and *p*-value for annualised Sharpe.

    Parameters
    ----------
    returns : 1-D array
        Per-epoch (6 h) portfolio returns.
    block_size : int
        Number of consecutive observations in each block.
    n_reps : int
        Bootstrap replications.
    conf : float
        Confidence level for the two-sided interval (e.g. 0.95).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    sharpe_mean : float
        Mean annualised Sharpe across bootstrap replications.
    ci_lower : float
        Lower bound of the *conf*-level confidence interval.
    ci_upper : float
        Upper bound of the *conf*-level confidence interval.
    p_positive : float
        Fraction of bootstrap replications where Sharpe > 0.
    """
    returns = np.asarray(returns, dtype=np.float64).ravel()
    n = len(returns)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0

    rng = np.random.default_rng(seed)

    # Pre-compute number of blocks we need to fill *n* observations.
    n_blocks = int(np.ceil(n / block_size))

    sharpe_dist = np.empty(n_reps, dtype=np.float64)

    for i in range(n_reps):
        # Draw random block start indices uniformly from [0, n - block_size].
        max_start = max(n - block_size, 1)
        starts = rng.integers(0, max_start, size=n_blocks)

        # Concatenate blocks and trim to length *n*.
        indices = np.concatenate(
            [np.arange(s, min(s + block_size, n)) for s in starts]
        )[:n]
        boot_returns = returns[indices]

        mu = boot_returns.mean()
        sigma = boot_returns.std(ddof=1)
        if sigma < 1e-15:
            sharpe_dist[i] = 0.0
        else:
            sharpe_dist[i] = (mu / sigma) * np.sqrt(EPOCHS_PER_YEAR)

    alpha = 1.0 - conf
    ci_lower = float(np.percentile(sharpe_dist, 100 * alpha / 2))
    ci_upper = float(np.percentile(sharpe_dist, 100 * (1 - alpha / 2)))
    sharpe_mean = float(sharpe_dist.mean())
    p_positive = float(np.mean(sharpe_dist > 0))

    return sharpe_mean, ci_lower, ci_upper, p_positive


def compute_rolling_sharpe(
    returns: NDArray[np.float64],
    window: int = 30 * 4,
) -> NDArray[np.float64]:
    """Compute rolling annualised Sharpe ratio (rf = 0).

    Parameters
    ----------
    returns : 1-D array
        Per-epoch (6 h) portfolio returns.
    window : int
        Lookback in epochs.  Default 120 = 30 days x 4 epochs/day.

    Returns
    -------
    rolling_sharpe : 1-D array of same length as *returns*.
        Leading entries that lack a full window are set to ``np.nan``.
    """
    returns = np.asarray(returns, dtype=np.float64).ravel()
    n = len(returns)
    rolling_sharpe = np.full(n, np.nan, dtype=np.float64)

    if n < window:
        return rolling_sharpe

    # Cumulative sums for online mean/variance (Welford not needed; window is
    # small enough for the two-pass approach via slicing).
    for t in range(window - 1, n):
        chunk = returns[t - window + 1 : t + 1]
        mu = chunk.mean()
        sigma = chunk.std(ddof=1)
        if sigma < 1e-15:
            rolling_sharpe[t] = 0.0
        else:
            rolling_sharpe[t] = (mu / sigma) * np.sqrt(EPOCHS_PER_YEAR)

    return rolling_sharpe
