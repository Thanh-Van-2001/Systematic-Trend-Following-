"""
PortfolioConstructor: regime-conditioned long/short allocation
(Section 3.6).

w_long  = 0.70 - 0.20 * gamma_Bear    (Eq. 6a)
w_short = 0.30 + 0.20 * gamma_Bear    (Eq. 6b)

Constraints:
  - 6 % per-position cap
  - <= 2x gross leverage
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PortfolioConstructor:
    """Regime-conditioned portfolio allocation.

    Parameters
    ----------
    position_cap : float
        Maximum absolute weight per position (default 0.06 = 6 %).
    max_gross_leverage : float
        Upper bound on sum of absolute weights (default 2.0).
    sharpe_window : int
        Rolling window for Sharpe ratio ranking (default 30 epochs).
    w_long_base : float
        Base long-side budget (default 0.70).
    w_short_base : float
        Base short-side budget (default 0.30).
    bear_tilt : float
        Regime tilt magnitude applied to long/short budgets (default 0.20).
    """

    def __init__(
        self,
        position_cap: float = 0.06,
        max_gross_leverage: float = 2.0,
        sharpe_window: int = 30,
        w_long_base: float = 0.70,
        w_short_base: float = 0.30,
        bear_tilt: float = 0.20,
    ) -> None:
        self.position_cap = position_cap
        self.max_gross_leverage = max_gross_leverage
        self.sharpe_window = sharpe_window
        self.w_long_base = w_long_base
        self.w_short_base = w_short_base
        self.bear_tilt = bear_tilt

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def construct(
        self,
        signals: dict[str, float],
        sharpe_ratios: dict[str, float],
        posteriors: np.ndarray,
    ) -> dict[str, float]:
        """Build a portfolio weight vector for the current epoch.

        Parameters
        ----------
        signals : dict[str, float]
            Per-asset trend signal in ``{-1, 0, +1}`` keyed by ticker.
        sharpe_ratios : dict[str, float]
            30-day rolling Sharpe ratio per asset.
        posteriors : np.ndarray, shape (K,)
            Regime posteriors ordered [Bear, Neutral, Bull].

        Returns
        -------
        dict[str, float]
            Target portfolio weights keyed by ticker.  Non-selected
            assets are omitted (weight = 0 implicitly).
        """
        posteriors = np.asarray(posteriors, dtype=np.float64)
        gamma_bear = posteriors[0]

        # ----------------------------------------------------------
        # 1. Regime-conditioned side budgets (Eq. 6)
        # ----------------------------------------------------------
        w_long = self.w_long_base - self.bear_tilt * gamma_bear
        w_short = self.w_short_base + self.bear_tilt * gamma_bear

        # ----------------------------------------------------------
        # 2. Eligibility via Sharpe sign + signal direction
        # ----------------------------------------------------------
        long_candidates: dict[str, float] = {}
        short_candidates: dict[str, float] = {}

        for ticker, sig in signals.items():
            sr = sharpe_ratios.get(ticker, 0.0)
            if sig > 0 and sr > 0:
                long_candidates[ticker] = sr
            elif sig < 0 and sr < 0:
                short_candidates[ticker] = abs(sr)  # magnitude for ranking

        # ----------------------------------------------------------
        # 3. Rank and allocate within each side
        # ----------------------------------------------------------
        long_weights = self._allocate_side(
            long_candidates, budget=w_long, positive=True
        )
        short_weights = self._allocate_side(
            short_candidates, budget=w_short, positive=False
        )

        # Merge
        weights = {**long_weights, **short_weights}

        # ----------------------------------------------------------
        # 4. Apply per-position cap
        # ----------------------------------------------------------
        weights = self._apply_position_cap(weights)

        # ----------------------------------------------------------
        # 5. Enforce gross leverage constraint
        # ----------------------------------------------------------
        weights = self._enforce_leverage(weights)

        return weights

    def construct_from_dataframes(
        self,
        signals: pd.Series,
        sharpe_ratios: pd.Series,
        posteriors: np.ndarray,
    ) -> pd.Series:
        """Convenience wrapper accepting pandas objects.

        Parameters
        ----------
        signals : pd.Series
            Signal per asset.
        sharpe_ratios : pd.Series
            Rolling Sharpe per asset.
        posteriors : np.ndarray, shape (K,)

        Returns
        -------
        pd.Series
            Portfolio weights indexed by ticker.
        """
        sig_dict = signals.to_dict()
        sr_dict = sharpe_ratios.to_dict()
        w_dict = self.construct(sig_dict, sr_dict, posteriors)
        return pd.Series(w_dict, dtype=np.float64).reindex(signals.index, fill_value=0.0)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _allocate_side(
        candidates: dict[str, float],
        budget: float,
        positive: bool,
    ) -> dict[str, float]:
        """Equal-weight allocation within a side, ranked by |Sharpe|.

        All eligible assets on a given side receive equal share of the
        side budget.
        """
        if not candidates:
            return {}

        n = len(candidates)
        per_asset = budget / n
        sign = 1.0 if positive else -1.0
        return {ticker: sign * per_asset for ticker in candidates}

    def _apply_position_cap(self, weights: dict[str, float]) -> dict[str, float]:
        """Clip each weight to ``[-position_cap, +position_cap]``."""
        capped: dict[str, float] = {}
        for ticker, w in weights.items():
            capped[ticker] = float(np.clip(w, -self.position_cap, self.position_cap))
        return capped

    def _enforce_leverage(self, weights: dict[str, float]) -> dict[str, float]:
        """Rescale proportionally if gross leverage exceeds the cap."""
        if not weights:
            return weights

        gross = sum(abs(w) for w in weights.values())
        if gross <= self.max_gross_leverage:
            return weights

        scale = self.max_gross_leverage / gross
        logger.debug(
            "Gross leverage %.3f exceeds cap %.1f; rescaling by %.4f",
            gross,
            self.max_gross_leverage,
            scale,
        )
        return {ticker: w * scale for ticker, w in weights.items()}
