"""Performance metrics matching Section 4.3 of the paper.

All statistics assume 6-hour epoch returns with annualisation factor
``EPOCHS_PER_YEAR = 1460`` (4 epochs/day x 365 days).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from adaptive_trend.utils.bootstrap import EPOCHS_PER_YEAR, block_bootstrap_sharpe

# ---------------------------------------------------------------------------
# Data-class for storing a complete metrics report
# ---------------------------------------------------------------------------


@dataclass
class PerformanceMetrics:
    """Compute and store portfolio performance statistics.

    Instantiate with a 1-D array of per-epoch (6 h) returns, then access
    attributes for individual metrics or call :meth:`summary` for a dict.

    Parameters
    ----------
    returns : 1-D array-like
        Simple (arithmetic) per-epoch portfolio returns.
    risk_free : float
        Risk-free rate *per epoch*.  Default ``0.0`` (paper convention).
    bootstrap_seed : int or None
        Seed forwarded to :func:`block_bootstrap_sharpe`.
    """

    returns: NDArray[np.float64] = field(repr=False)
    risk_free: float = 0.0
    bootstrap_seed: Optional[int] = None

    # -- Cached on first access --
    _cache: Dict[str, object] = field(default_factory=dict, init=False, repr=False)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:
        self.returns = np.asarray(self.returns, dtype=np.float64).ravel()
        if len(self.returns) == 0:
            raise ValueError("returns array must be non-empty")

    # ------------------------------------------------------------------ #
    # Core return helpers
    # ------------------------------------------------------------------ #
    @property
    def excess_returns(self) -> NDArray[np.float64]:
        return self.returns - self.risk_free

    @property
    def n_epochs(self) -> int:
        return len(self.returns)

    @property
    def n_years(self) -> float:
        return self.n_epochs / EPOCHS_PER_YEAR

    # ------------------------------------------------------------------ #
    # Risk / return metrics
    # ------------------------------------------------------------------ #
    @property
    def cagr(self) -> float:
        """Compound annual growth rate."""
        cumulative = np.prod(1.0 + self.returns)
        if cumulative <= 0:
            return -1.0
        return float(cumulative ** (1.0 / max(self.n_years, 1e-9)) - 1.0)

    @property
    def annualized_sharpe(self) -> float:
        """Annualised Sharpe ratio (rf = 0 unless overridden)."""
        er = self.excess_returns
        mu = er.mean()
        sigma = er.std(ddof=1)
        if sigma < 1e-15:
            return 0.0
        return float((mu / sigma) * np.sqrt(EPOCHS_PER_YEAR))

    @property
    def sortino(self) -> float:
        """Annualised Sortino ratio (downside deviation denominator)."""
        er = self.excess_returns
        mu = er.mean()
        downside = er[er < 0]
        if len(downside) < 2:
            return 0.0
        dd = np.sqrt(np.mean(downside ** 2))
        if dd < 1e-15:
            return 0.0
        return float((mu / dd) * np.sqrt(EPOCHS_PER_YEAR))

    @property
    def max_drawdown(self) -> float:
        """Maximum drawdown (positive number, e.g. 0.25 = 25 %)."""
        cum = np.cumprod(1.0 + self.returns)
        running_max = np.maximum.accumulate(cum)
        drawdowns = 1.0 - cum / running_max
        return float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    @property
    def calmar(self) -> float:
        """Calmar ratio: CAGR / max drawdown."""
        mdd = self.max_drawdown
        if mdd < 1e-15:
            return 0.0
        return float(self.cagr / mdd)

    # ------------------------------------------------------------------ #
    # Trade-level metrics
    # ------------------------------------------------------------------ #
    @property
    def win_rate(self) -> float:
        """Fraction of positive-return epochs."""
        if self.n_epochs == 0:
            return 0.0
        return float(np.mean(self.returns > 0))

    @property
    def win_loss_ratio(self) -> float:
        """Mean winning return / mean losing return (magnitude ratio)."""
        wins = self.returns[self.returns > 0]
        losses = self.returns[self.returns < 0]
        if len(wins) == 0 or len(losses) == 0:
            return 0.0
        return float(np.mean(wins) / np.abs(np.mean(losses)))

    @property
    def profit_factor(self) -> float:
        """Sum of positive returns / sum of absolute negative returns."""
        gains = self.returns[self.returns > 0].sum()
        losses = np.abs(self.returns[self.returns < 0].sum())
        if losses < 1e-15:
            return float("inf") if gains > 0 else 0.0
        return float(gains / losses)

    # ------------------------------------------------------------------ #
    # Break-even fee
    # ------------------------------------------------------------------ #
    @property
    def break_even_fee_bps(self) -> float:
        """One-way fee (in bps) that would reduce CAGR to zero.

        Computed by binary search on the per-epoch return after subtracting
        ``2 * fee`` per epoch (round-trip cost for full turnover per epoch).
        This provides an upper bound; actual break-even depends on turnover.
        """
        if self.cagr <= 0:
            return 0.0

        lo, hi = 0.0, 500.0  # bps
        for _ in range(80):
            mid = (lo + hi) / 2.0
            fee_per_epoch = mid / 10_000.0  # bps -> fraction
            adj_returns = self.returns - 2.0 * fee_per_epoch
            cum = np.prod(1.0 + adj_returns)
            if cum > 1.0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2.0

    # ------------------------------------------------------------------ #
    # Bootstrap Sharpe inference
    # ------------------------------------------------------------------ #
    @property
    def bootstrap_sharpe(
        self,
    ) -> Tuple[float, float, float, float]:
        """Block-bootstrap Sharpe: (mean, ci_lo, ci_hi, p_positive)."""
        key = "_bootstrap_sharpe"
        if key not in self._cache:
            self._cache[key] = block_bootstrap_sharpe(
                self.excess_returns,
                block_size=10,
                n_reps=5000,
                conf=0.95,
                seed=self.bootstrap_seed,
            )
        return self._cache[key]  # type: ignore[return-value]

    @property
    def p_sharpe_positive(self) -> float:
        """Probability that the true Sharpe > 0 from bootstrap distribution."""
        return self.bootstrap_sharpe[3]

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    def summary(self) -> Dict[str, float]:
        """Return all metrics as a flat dictionary."""
        sr_mean, sr_lo, sr_hi, p_pos = self.bootstrap_sharpe
        return {
            "cagr": self.cagr,
            "annualized_sharpe": self.annualized_sharpe,
            "sortino": self.sortino,
            "calmar": self.calmar,
            "max_drawdown": self.max_drawdown,
            "win_rate": self.win_rate,
            "win_loss_ratio": self.win_loss_ratio,
            "profit_factor": self.profit_factor,
            "break_even_fee_bps": self.break_even_fee_bps,
            "bootstrap_sharpe_mean": sr_mean,
            "bootstrap_sharpe_ci_lower": sr_lo,
            "bootstrap_sharpe_ci_upper": sr_hi,
            "p_sharpe_positive": p_pos,
            "n_epochs": float(self.n_epochs),
            "n_years": self.n_years,
        }

    def __str__(self) -> str:  # pragma: no cover
        lines = [f"  {k:30s}: {v:>12.4f}" for k, v in self.summary().items()]
        return "PerformanceMetrics(\n" + "\n".join(lines) + "\n)"
