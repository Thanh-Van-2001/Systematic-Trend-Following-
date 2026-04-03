"""
RegimeFeatureBuilder: constructs the 8-dimensional feature vector for GMM
regime detection (Section 3.2, Eq. 1).

x_t = [r^(1), r^(5), r^(10), sigma^(20), sigma^(60),
       ATR_hat^(14), Skew^(30), Kurt^(30)]

All features are rolling z-score standardised with a 120-epoch window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class RegimeFeatureBuilder:
    """Build the regime feature vector from multi-asset OHLCV data.

    Parameters
    ----------
    zscore_window : int
        Look-back window for z-score standardisation (default 120).
    """

    FEATURE_NAMES: list[str] = [
        "r1",
        "r5",
        "r10",
        "sigma20",
        "sigma60",
        "atr14_norm",
        "skew30",
        "kurt30",
    ]

    def __init__(self, zscore_window: int = 120) -> None:
        self.zscore_window = zscore_window

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Compute the full 8-dim feature matrix from multi-asset OHLCV data.

        Parameters
        ----------
        ohlcv : pd.DataFrame
            Must have a two-level column index ``(asset, field)`` where
            *field* is one of ``{'open', 'high', 'low', 'close', 'volume'}``.
            The row index represents time epochs (e.g. 8-hour bars).

        Returns
        -------
        pd.DataFrame
            Shape ``(T, 8)`` with columns matching ``FEATURE_NAMES``.
            Rows with insufficient history are dropped (NaN-free output).
        """
        closes = self._extract_field(ohlcv, "close")
        highs = self._extract_field(ohlcv, "high")
        lows = self._extract_field(ohlcv, "low")

        log_ret = np.log(closes / closes.shift(1))

        raw = pd.DataFrame(index=ohlcv.index)
        raw["r1"] = self._cross_mean_return(log_ret, 1)
        raw["r5"] = self._cross_mean_return(log_ret, 5)
        raw["r10"] = self._cross_mean_return(log_ret, 10)
        raw["sigma20"] = self._cross_realized_vol(log_ret, 20)
        raw["sigma60"] = self._cross_realized_vol(log_ret, 60)
        raw["atr14_norm"] = self._normalized_atr(highs, lows, closes, 14)
        raw["skew30"] = self._rolling_skew(log_ret, 30)
        raw["kurt30"] = self._rolling_kurt(log_ret, 30)

        features = self._zscore_standardise(raw)
        return features.dropna().reset_index(drop=True)

    # ------------------------------------------------------------------
    # Feature computation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_field(ohlcv: pd.DataFrame, field: str) -> pd.DataFrame:
        """Pull one OHLCV field for all assets."""
        if isinstance(ohlcv.columns, pd.MultiIndex):
            return ohlcv.xs(field, axis=1, level=1)
        raise ValueError(
            "ohlcv must have MultiIndex columns (asset, field). "
            f"Got: {type(ohlcv.columns)}"
        )

    @staticmethod
    def _cross_mean_return(log_ret: pd.DataFrame, n: int) -> pd.Series:
        """Equal-weighted n-period mean log return across all assets.

        r^(n)_t = (1/M) * sum_i  (1/n) * sum_{k=0}^{n-1} r_{i, t-k}
        """
        rolling_mean = log_ret.rolling(window=n).mean()  # per-asset
        return rolling_mean.mean(axis=1)  # cross-sectional average

    @staticmethod
    def _cross_realized_vol(log_ret: pd.DataFrame, n: int) -> pd.Series:
        """Cross-sectional realised volatility over n periods.

        sigma^(n)_t = std across assets of each asset's n-period vol.
        We compute per-asset rolling std, then take the cross-sectional
        mean to get a universe-level volatility measure.
        """
        per_asset_vol = log_ret.rolling(window=n).std()
        return per_asset_vol.mean(axis=1)

    @staticmethod
    def _normalized_atr(
        highs: pd.DataFrame,
        lows: pd.DataFrame,
        closes: pd.DataFrame,
        n: int,
    ) -> pd.Series:
        """Universe-averaged ATR normalised by price.

        ATR_hat^(n) = mean_i [ ATR_i(n) / C_i ]
        """
        prev_close = closes.shift(1)
        tr = pd.DataFrame(index=highs.index, columns=highs.columns, dtype=float)
        tr[:] = np.maximum(
            highs.values - lows.values,
            np.maximum(
                np.abs(highs.values - prev_close.values),
                np.abs(lows.values - prev_close.values),
            ),
        )
        atr = tr.rolling(window=n).mean()
        atr_norm = atr / closes
        return atr_norm.mean(axis=1)

    @staticmethod
    def _rolling_skew(log_ret: pd.DataFrame, n: int) -> pd.Series:
        """Rolling skewness of cross-sectional mean returns."""
        cross_mean = log_ret.mean(axis=1)
        return cross_mean.rolling(window=n).skew()

    @staticmethod
    def _rolling_kurt(log_ret: pd.DataFrame, n: int) -> pd.Series:
        """Rolling excess kurtosis of cross-sectional mean returns."""
        cross_mean = log_ret.mean(axis=1)
        return cross_mean.rolling(window=n).kurt()

    # ------------------------------------------------------------------
    # Standardisation
    # ------------------------------------------------------------------

    def _zscore_standardise(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Rolling z-score: z_t = (x_t - mu_w) / sigma_w."""
        rolling_mean = raw.rolling(window=self.zscore_window, min_periods=self.zscore_window).mean()
        rolling_std = raw.rolling(window=self.zscore_window, min_periods=self.zscore_window).std()
        # Clamp std to avoid division by zero
        rolling_std = rolling_std.replace(0, np.nan)
        return (raw - rolling_mean) / rolling_std
