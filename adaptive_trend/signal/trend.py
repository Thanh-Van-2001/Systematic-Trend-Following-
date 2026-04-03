"""
TrendSignal and SoftInterpolator: regime-adaptive trend-following signals
(Section 3.4).

ROC(n)_{i,t} = (C_{i,t} - C_{i,t-n}) / C_{i,t-n}       (Eq. 3)
n_soft       = sum_k gamma_{tk} * n_k                     (Eq. 4)
alpha_soft   = sum_k gamma_{tk} * alpha_k                 (Eq. 5)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ======================================================================
# SoftInterpolator
# ======================================================================


@dataclass
class SoftInterpolator:
    """Regime-conditioned soft parameter interpolation (Eqs. 4 & 5).

    Given posterior probabilities ``gamma = [gamma_Bear, gamma_Neutral,
    gamma_Bull]``, interpolate the ROC look-back ``n`` and the stop-loss
    multiplier ``alpha`` between regime-specific anchor values.

    Parameters
    ----------
    n_bear, n_neutral, n_bull : int
        ROC look-back periods per regime.
    alpha_bear, alpha_neutral, alpha_bull : float
        ATR stop-loss multipliers per regime.
    """

    n_bear: int = 16
    n_neutral: int = 12
    n_bull: int = 8

    alpha_bear: float = 2.5
    alpha_neutral: float = 2.0
    alpha_bull: float = 1.5

    # Convenience arrays built post-init
    _n_vec: np.ndarray = field(init=False, repr=False)
    _alpha_vec: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._n_vec = np.array(
            [self.n_bear, self.n_neutral, self.n_bull], dtype=np.float64
        )
        self._alpha_vec = np.array(
            [self.alpha_bear, self.alpha_neutral, self.alpha_bull], dtype=np.float64
        )

    def interpolate_n(self, gamma: np.ndarray) -> float:
        """Compute soft ROC look-back ``n_soft`` (Eq. 4).

        Parameters
        ----------
        gamma : np.ndarray, shape (K,)
            Posterior probabilities [Bear, Neutral, Bull].

        Returns
        -------
        float
        """
        gamma = np.asarray(gamma, dtype=np.float64)
        return float(gamma @ self._n_vec)

    def interpolate_alpha(self, gamma: np.ndarray) -> float:
        """Compute soft stop-loss multiplier ``alpha_soft`` (Eq. 5).

        Parameters
        ----------
        gamma : np.ndarray, shape (K,)

        Returns
        -------
        float
        """
        gamma = np.asarray(gamma, dtype=np.float64)
        return float(gamma @ self._alpha_vec)


# ======================================================================
# TrendSignal
# ======================================================================


class TrendSignal:
    """Regime-adaptive trend signal generator.

    Parameters
    ----------
    tau : float
        Noise filter threshold for ROC (default 0.002 = 0.2 %).
    interpolator : SoftInterpolator | None
        Interpolator instance; if ``None`` a default one is created.
    """

    def __init__(
        self,
        tau: float = 0.002,
        interpolator: SoftInterpolator | None = None,
    ) -> None:
        self.tau = tau
        self.interpolator = interpolator or SoftInterpolator()

    # ------------------------------------------------------------------
    # Signal computation
    # ------------------------------------------------------------------

    def compute_signal(
        self,
        prices: pd.DataFrame,
        posteriors: np.ndarray,
    ) -> pd.DataFrame:
        """Compute filtered trend signals for all assets.

        Parameters
        ----------
        prices : pd.DataFrame
            Close prices with shape ``(T, M)`` (assets in columns).
        posteriors : np.ndarray, shape (T, K)
            Per-epoch posterior probabilities (ordered Bear/Neutral/Bull).

        Returns
        -------
        pd.DataFrame
            Signal matrix with same shape as *prices*.  Values are in
            ``{-1, 0, +1}``.
        """
        prices = prices.copy()
        T, M = prices.shape
        posteriors = np.atleast_2d(posteriors)
        if posteriors.shape[0] == 1 and T > 1:
            # Broadcast a single posterior across all epochs
            posteriors = np.tile(posteriors, (T, 1))

        signals = pd.DataFrame(
            np.zeros((T, M), dtype=np.float64),
            index=prices.index,
            columns=prices.columns,
        )

        for t in range(T):
            gamma_t = posteriors[t]
            n_soft = self.interpolator.interpolate_n(gamma_t)
            n = max(1, int(round(n_soft)))

            if t < n:
                continue  # insufficient history

            roc = self._roc(prices, t, n)
            signals.iloc[t] = np.where(
                np.abs(roc) > self.tau, np.sign(roc), 0.0
            )

        return signals

    def compute_stop_loss(
        self,
        prices: pd.DataFrame,
        atr: pd.DataFrame,
        posteriors: np.ndarray,
    ) -> pd.DataFrame:
        """Compute regime-adaptive trailing stop-loss levels.

        stop_t = C_t - alpha_soft * ATR_t   (long)
        stop_t = C_t + alpha_soft * ATR_t   (short)

        For simplicity this method returns the *distance* (always
        positive): ``alpha_soft * ATR_t``.  The caller decides the
        direction based on position sign.

        Parameters
        ----------
        prices : pd.DataFrame, shape (T, M)
        atr : pd.DataFrame, shape (T, M)
            ATR values per asset.
        posteriors : np.ndarray, shape (T, K)

        Returns
        -------
        pd.DataFrame
            Stop-loss distance for each (epoch, asset).
        """
        T = prices.shape[0]
        posteriors = np.atleast_2d(posteriors)
        if posteriors.shape[0] == 1 and T > 1:
            posteriors = np.tile(posteriors, (T, 1))

        alpha_series = np.array(
            [self.interpolator.interpolate_alpha(posteriors[t]) for t in range(T)]
        )
        # Broadcast alpha (T,) across M assets
        stop_dist = atr.multiply(alpha_series, axis=0)
        return stop_dist

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _roc(prices: pd.DataFrame, t: int, n: int) -> np.ndarray:
        """Rate of change for all assets at epoch *t* with look-back *n*.

        ROC(n)_{i,t} = (C_{i,t} - C_{i,t-n}) / C_{i,t-n}
        """
        current = prices.iloc[t].values.astype(np.float64)
        lagged = prices.iloc[t - n].values.astype(np.float64)
        # Guard against zero prices
        with np.errstate(divide="ignore", invalid="ignore"):
            roc = np.where(lagged != 0, (current - lagged) / lagged, 0.0)
        return roc
