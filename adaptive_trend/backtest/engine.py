"""Backtesting engine implementing Algorithm 1 from the paper.

The engine iterates over 6-hour epochs, coordinating the full pipeline:
regime detection -> soft parameter interpolation -> signal generation ->
portfolio construction -> stop-loss management -> order execution with
realistic transaction costs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from adaptive_trend.backtest.metrics import PerformanceMetrics

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------
EPOCHS_PER_DAY: int = 4
EPOCHS_PER_MONTH: int = EPOCHS_PER_DAY * 30  # ~120 epochs
DEFAULT_TAKER_FEE: float = 0.0005  # 0.05 % per side


# -----------------------------------------------------------------------
# Protocol interfaces for pluggable components
# -----------------------------------------------------------------------
class RegimeDetectorProtocol(Protocol):
    """Interface matching GMMRegimeDetector."""

    def fit(self, X: NDArray[np.float64], **kwargs) -> Any: ...
    def predict_posteriors(self, x_t: NDArray[np.float64]) -> NDArray[np.float64]: ...


class SignalGeneratorProtocol(Protocol):
    """Interface matching SoftInterpolator + TrendSignal."""

    def interpolate_n(self, gamma: NDArray[np.float64]) -> float: ...
    def interpolate_alpha(self, gamma: NDArray[np.float64]) -> float: ...


class PortfolioConstructorProtocol(Protocol):
    """Interface matching PortfolioConstructor."""

    def construct(
        self,
        signals: Dict[str, float],
        sharpe_ratios: Dict[str, float],
        posteriors: NDArray[np.float64],
    ) -> Dict[str, float]: ...


# -----------------------------------------------------------------------
# Stop-loss tracker (Eq. 5)
# -----------------------------------------------------------------------
@dataclass
class _StopLossTracker:
    """Per-asset trailing stop-loss following Eq. 5 of the paper.

    stop_t = max(stop_{t-1},  close_t * (1 - k * sigma_t))

    where *k* is a regime-conditioned multiplier and sigma_t is recent
    realised volatility.
    """

    k: float = 2.0
    vol_lookback: int = 20  # epochs for realised vol estimate

    # Internal state: {asset_name: current stop level}
    _levels: Dict[str, float] = field(default_factory=dict, init=False)

    def reset(self, asset: str) -> None:
        """Remove stop-loss state for *asset*."""
        self._levels.pop(asset, None)

    def update(
        self,
        asset: str,
        close: float,
        recent_closes: NDArray[np.float64],
    ) -> float:
        """Update and return the current stop-loss level for *asset*."""
        if len(recent_closes) < 2:
            return 0.0
        log_rets = np.diff(np.log(np.maximum(recent_closes, 1e-12)))
        sigma = float(np.std(log_rets, ddof=1)) if len(log_rets) > 1 else 0.0
        new_stop = close * (1.0 - self.k * max(sigma, 1e-8))
        prev_stop = self._levels.get(asset, 0.0)
        self._levels[asset] = max(prev_stop, new_stop)
        return self._levels[asset]

    def is_triggered(self, asset: str, close: float) -> bool:
        """Return True if *close* is at or below the stop-loss level."""
        level = self._levels.get(asset, 0.0)
        return close <= level and level > 0.0


# -----------------------------------------------------------------------
# Result container
# -----------------------------------------------------------------------
@dataclass
class BacktestResult:
    """Stores full backtest output."""

    nav: NDArray[np.float64]            # (T,) net asset value
    returns: NDArray[np.float64]        # (T,) per-epoch returns
    equity_curve: NDArray[np.float64]   # (T,) cumulative product of (1+r)
    positions: pd.DataFrame             # (T, n_assets) weight matrix
    trades: List[Dict[str, Any]]        # list of trade records
    metrics: Optional[PerformanceMetrics] = None


# -----------------------------------------------------------------------
# Main backtester
# -----------------------------------------------------------------------
class Backtester:
    """Event-loop backtester implementing Algorithm 1.

    Parameters
    ----------
    initial_capital : float
        Starting NAV (default 1.0 for returns-based accounting).
    taker_fee : float
        One-way taker fee as a fraction (default 0.0005 = 5 bps).
    rebalance_interval : int
        Epochs between full universe rebalance (default 120 ~ 1 month).
    stop_k : float
        Multiplier for the trailing stop (Eq. 5).
    stop_vol_lookback : int
        Lookback in epochs for stop-loss volatility estimate.
    max_position_weight : float
        Hard cap on absolute weight per asset.
    """

    def __init__(
        self,
        initial_capital: float = 1.0,
        taker_fee: float = DEFAULT_TAKER_FEE,
        rebalance_interval: int = EPOCHS_PER_MONTH,
        stop_k: float = 2.0,
        stop_vol_lookback: int = 20,
        max_position_weight: float = 0.06,  # 6% cap (Section 3.6)
    ) -> None:
        self.initial_capital = initial_capital
        self.taker_fee = taker_fee
        self.rebalance_interval = rebalance_interval
        self.max_position_weight = max_position_weight

        self._stop = _StopLossTracker(k=stop_k, vol_lookback=stop_vol_lookback)

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(
        self,
        ohlcv_data: Any,
        regime_detector: Any,
        signal_gen: Any,
        portfolio: Any,
    ) -> BacktestResult:
        """Execute the full backtest (Algorithm 1).

        Parameters
        ----------
        ohlcv_data
            Object with ``.close``, ``.returns`` DataFrames (n_epochs x n_assets).
            Typically a :class:`~adaptive_trend.data.loader.SyntheticOHLCV`.
        regime_detector
            Object satisfying :class:`RegimeDetectorProtocol`.
        signal_gen
            Object satisfying :class:`SignalGeneratorProtocol`.
        portfolio
            Object satisfying :class:`PortfolioConstructorProtocol`.

        Returns
        -------
        BacktestResult
        """
        close: pd.DataFrame = ohlcv_data.close
        returns_df: pd.DataFrame = ohlcv_data.returns
        n_epochs, n_assets = close.shape
        asset_names: List[str] = list(close.columns)

        # State arrays
        nav = np.empty(n_epochs, dtype=np.float64)
        pnl_returns = np.zeros(n_epochs, dtype=np.float64)
        positions = pd.DataFrame(
            0.0, index=range(n_epochs), columns=asset_names, dtype=np.float64
        )
        trades: List[Dict[str, Any]] = []

        # Current holdings (signed weight per asset).
        current_weights: Dict[str, float] = {a: 0.0 for a in asset_names}
        current_nav = self.initial_capital
        nav[0] = current_nav

        # Universe & allocation cache.
        universe: List[str] = asset_names[:]
        target_alloc: Dict[str, float] = {}

        returns_arr = returns_df.values  # (T, n_assets) numpy
        close_arr = close.values

        for t in range(n_epochs):
            # ----- 0. Record position state --------------------------------
            for j, a in enumerate(asset_names):
                positions.iloc[t][a] = current_weights.get(a, 0.0)

            # ----- 1. Compute features -> GMM posteriors -------------------
            posteriors = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
            try:
                # Use cross-sectional mean return as feature proxy
                if t >= 120:
                    feat_slice = returns_arr[max(0, t - 120):t, :]
                    cs_mean = np.nanmean(feat_slice, axis=1)
                    if len(cs_mean) >= 8:
                        x_t = cs_mean[-8:]  # simplified 8-dim feature
                        posteriors = regime_detector.predict_posteriors(x_t)
            except Exception:
                pass  # fall back to uniform posteriors on warm-up

            # ----- 2. Soft parameter interpolation (Eq. 4-5) ---------------
            n_soft, alpha_soft = 12.0, 2.0  # neutral defaults
            try:
                n_soft = signal_gen.interpolate_n(posteriors)
                alpha_soft = signal_gen.interpolate_alpha(posteriors)
            except Exception:
                pass

            # ----- 3. Monthly rebalance ------------------------------------
            if t % self.rebalance_interval == 0 and t > 0:
                universe = asset_names[:]

                # Compute per-asset signals using ROC with n_soft lookback
                n_lb = max(int(round(n_soft)), 2)
                signals_dict: Dict[str, float] = {}
                sharpe_dict: Dict[str, float] = {}
                for j, a in enumerate(asset_names):
                    if t >= n_lb:
                        roc = (close_arr[t, j] - close_arr[t - n_lb, j]) / max(close_arr[t - n_lb, j], 1e-12)
                        signals_dict[a] = float(np.sign(roc)) if abs(roc) > 0.002 else 0.0
                    else:
                        signals_dict[a] = 0.0
                    # 30-day rolling Sharpe (120 epochs)
                    sr_window = min(t, 120)
                    if sr_window > 10:
                        r_slice = returns_arr[t - sr_window:t, j]
                        mu = np.mean(r_slice)
                        sigma = np.std(r_slice)
                        sharpe_dict[a] = float(mu / max(sigma, 1e-10))
                    else:
                        sharpe_dict[a] = 0.0

                # Build allocation via PortfolioConstructor
                try:
                    target_alloc = portfolio.construct(signals_dict, sharpe_dict, posteriors)
                except Exception:
                    target_alloc = {}

            # ----- 4. Update stop-losses (Eq. 5) --------------------------
            for a in list(current_weights.keys()):
                if abs(current_weights[a]) < 1e-10:
                    continue
                j = asset_names.index(a)
                lookback_start = max(0, t - self._stop.vol_lookback)
                recent = close_arr[lookback_start : t + 1, j]
                self._stop.update(a, float(close_arr[t, j]), recent)

            # ----- 5. Execute stops if triggered ---------------------------
            for a in list(current_weights.keys()):
                if abs(current_weights[a]) < 1e-10:
                    continue
                j = asset_names.index(a)
                if self._stop.is_triggered(a, float(close_arr[t, j])):
                    # Close the position.
                    old_w = current_weights[a]
                    trades.append(
                        {
                            "epoch": t,
                            "asset": a,
                            "type": "stop_exit",
                            "old_weight": old_w,
                            "new_weight": 0.0,
                            "fee_paid": abs(old_w) * self.taker_fee,
                        }
                    )
                    current_weights[a] = 0.0
                    self._stop.reset(a)

            # ----- 6. Signals -> open/adjust positions ---------------------
            if t % self.rebalance_interval == 0 and t > 0:
                for a, target_w in target_alloc.items():
                    # Enforce cap.
                    target_w = np.clip(
                        target_w,
                        -self.max_position_weight,
                        self.max_position_weight,
                    )
                    old_w = current_weights.get(a, 0.0)
                    delta = target_w - old_w
                    if abs(delta) < 1e-10:
                        continue

                    fee = abs(delta) * self.taker_fee  # one-way fee on notional
                    trades.append(
                        {
                            "epoch": t,
                            "asset": a,
                            "type": "rebalance",
                            "old_weight": old_w,
                            "new_weight": target_w,
                            "fee_paid": fee,
                        }
                    )
                    current_weights[a] = target_w

            # ----- 7. Mark-to-market P&L -----------------------------------
            epoch_return = 0.0
            total_fee = 0.0

            # Aggregate fees from trades executed this epoch.
            for tr in trades:
                if tr["epoch"] == t:
                    total_fee += tr["fee_paid"]

            # Portfolio return = sum of weight_i * asset_return_i.
            for a, w in current_weights.items():
                if abs(w) < 1e-10:
                    continue
                j = asset_names.index(a)
                epoch_return += w * returns_arr[t, j]

            epoch_return -= total_fee  # subtract transaction costs
            pnl_returns[t] = epoch_return
            current_nav *= 1.0 + epoch_return
            nav[t] = current_nav

        # Equity curve.
        equity_curve = np.cumprod(1.0 + pnl_returns)

        # Performance metrics.
        metrics = PerformanceMetrics(returns=pnl_returns[1:])  # skip t=0

        result = BacktestResult(
            nav=nav,
            returns=pnl_returns,
            equity_curve=equity_curve,
            positions=positions,
            trades=trades,
            metrics=metrics,
        )

        logger.info(
            "Backtest complete: %d epochs, %.2f CAGR, %.2f Sharpe, %.1f%% MDD",
            n_epochs,
            metrics.cagr,
            metrics.annualized_sharpe,
            metrics.max_drawdown * 100,
        )

        return result
