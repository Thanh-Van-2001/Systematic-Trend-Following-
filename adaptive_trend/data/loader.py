"""Data loading and synthetic data generation for backtesting.

The synthetic generator produces multi-asset OHLCV data with Markov-switching
regimes that match the statistical properties described in the paper:
annualised volatility ~80 %, distinct bull / neutral / bear states with
realistic transition dynamics and correlation structure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

# Annualisation factor: 4 six-hour epochs per day x 365 days.
EPOCHS_PER_YEAR: int = 1460

# -----------------------------------------------------------------------
# Regime parameters (per-epoch)
# -----------------------------------------------------------------------
# Each tuple: (mean_return_per_epoch, vol_per_epoch)
# Target annualised vol ~80 % -> per-epoch sigma ~ 80%/sqrt(1460) ~ 2.09 %.
_REGIME_PARAMS: Dict[str, Tuple[float, float]] = {
    "bull": (0.0006, 0.018),     # mild positive drift, lower vol
    "neutral": (0.0000, 0.021),  # zero drift, moderate vol
    "bear": (-0.0004, 0.028),    # negative drift, higher vol
}

# Markov transition matrix (rows = from, cols = to; bull/neutral/bear).
# Calibrated so the mean duration of each state is ~200-400 epochs
# (~2-4 days worth of 6-h bars).
_TRANSITION: NDArray[np.float64] = np.array(
    [
        [0.996, 0.003, 0.001],  # from bull
        [0.002, 0.995, 0.003],  # from neutral
        [0.001, 0.003, 0.996],  # from bear
    ]
)
_REGIME_NAMES: List[str] = ["bull", "neutral", "bear"]


@dataclass
class SyntheticOHLCV:
    """Container for generated data returned by :meth:`DataLoader.generate_synthetic`."""

    close: pd.DataFrame        # (n_epochs, n_assets) close prices
    open: pd.DataFrame         # (n_epochs, n_assets) open prices
    high: pd.DataFrame         # (n_epochs, n_assets) high prices
    low: pd.DataFrame          # (n_epochs, n_assets) low prices
    volume: pd.DataFrame       # (n_epochs, n_assets) synthetic volume
    returns: pd.DataFrame      # (n_epochs, n_assets) simple returns
    regimes: pd.DataFrame      # (n_epochs, n_assets) regime label indices
    asset_names: List[str]


class DataLoader:
    """Load, generate, and split OHLCV data for the backtester.

    The class is stateless: every method is either a classmethod or takes
    explicit inputs.  This makes it easy to swap in real exchange feeds later.
    """

    # ------------------------------------------------------------------ #
    # Synthetic data generation
    # ------------------------------------------------------------------ #
    @staticmethod
    def generate_synthetic(
        n_assets: int = 82,
        n_epochs: int = 3500,
        seed: int = 42,
    ) -> SyntheticOHLCV:
        """Create realistic crypto OHLCV with regime switches.

        Parameters
        ----------
        n_assets : int
            Number of synthetic assets (paper uses 82).
        n_epochs : int
            Number of 6-hour epochs.
        seed : int
            Numpy random seed for reproducibility.

        Returns
        -------
        SyntheticOHLCV
            Dataclass containing DataFrames for OHLCV, returns, and true
            regime labels.
        """
        rng = np.random.default_rng(seed)
        asset_names = [f"ASSET_{i:03d}" for i in range(n_assets)]

        # -- 1. Generate per-asset regime sequences via Markov chain --------
        regime_indices = np.empty((n_epochs, n_assets), dtype=np.int32)
        cum_trans = np.cumsum(_TRANSITION, axis=1)

        for j in range(n_assets):
            state = rng.integers(0, 3)
            for t in range(n_epochs):
                regime_indices[t, j] = state
                u = rng.random()
                state = int(np.searchsorted(cum_trans[state], u))

        # -- 2. Generate correlated returns ----------------------------------
        # Base correlation from a common market factor (strength ~0.30).
        market_factor = rng.normal(0, 1, size=n_epochs)

        returns = np.empty((n_epochs, n_assets), dtype=np.float64)
        for j in range(n_assets):
            for t in range(n_epochs):
                rname = _REGIME_NAMES[regime_indices[t, j]]
                mu_e, sigma_e = _REGIME_PARAMS[rname]
                # Idiosyncratic noise + market factor.
                idio = rng.normal(0, 1)
                factor_loading = 0.30 + 0.05 * rng.normal()
                z = factor_loading * market_factor[t] + np.sqrt(
                    1 - factor_loading ** 2
                ) * idio
                returns[t, j] = mu_e + sigma_e * z

        # -- 3. Construct OHLCV from returns --------------------------------
        close = np.empty_like(returns)
        close[0, :] = 100.0 * (1.0 + returns[0, :])
        for t in range(1, n_epochs):
            close[t, :] = close[t - 1, :] * (1.0 + returns[t, :])

        # Synthetic open / high / low around close.
        noise_hl = np.abs(rng.normal(0, 0.005, size=close.shape))
        high = close * (1.0 + noise_hl)
        low = close * (1.0 - noise_hl)
        open_ = close * (1.0 + rng.normal(0, 0.002, size=close.shape))

        # Ensure OHLC consistency.
        high = np.maximum(high, np.maximum(open_, close))
        low = np.minimum(low, np.minimum(open_, close))

        # Synthetic volume: log-normal, correlated with absolute return.
        base_vol = rng.lognormal(mean=15, sigma=1.0, size=close.shape)
        volume = base_vol * (1.0 + 5.0 * np.abs(returns))

        # -- 4. Pack into DataFrames ----------------------------------------
        idx = pd.RangeIndex(n_epochs, name="epoch")

        return SyntheticOHLCV(
            close=pd.DataFrame(close, index=idx, columns=asset_names),
            open=pd.DataFrame(open_, index=idx, columns=asset_names),
            high=pd.DataFrame(high, index=idx, columns=asset_names),
            low=pd.DataFrame(low, index=idx, columns=asset_names),
            volume=pd.DataFrame(volume, index=idx, columns=asset_names),
            returns=pd.DataFrame(returns, index=idx, columns=asset_names),
            regimes=pd.DataFrame(regime_indices, index=idx, columns=asset_names),
            asset_names=asset_names,
        )

    # ------------------------------------------------------------------ #
    # Train / validation / test splits
    # ------------------------------------------------------------------ #
    @staticmethod
    def split_stages(
        data: SyntheticOHLCV,
        stage1_frac: float = 0.50,
        stage2_frac: float = 0.25,
    ) -> Tuple[SyntheticOHLCV, SyntheticOHLCV, SyntheticOHLCV]:
        """Split data into Stage 1 (in-sample), Stage 2 (validation), Stage 3 (OOS).

        Parameters
        ----------
        data : SyntheticOHLCV
            Full dataset.
        stage1_frac : float
            Fraction for Stage 1 (default 50 %).
        stage2_frac : float
            Fraction for Stage 2 (default 25 %).  Stage 3 gets the remainder.

        Returns
        -------
        stage1, stage2, stage3 : tuple of SyntheticOHLCV
        """
        n = len(data.close)
        s1_end = int(n * stage1_frac)
        s2_end = int(n * (stage1_frac + stage2_frac))

        def _slice(d: SyntheticOHLCV, start: int, end: int) -> SyntheticOHLCV:
            return SyntheticOHLCV(
                close=d.close.iloc[start:end].reset_index(drop=True),
                open=d.open.iloc[start:end].reset_index(drop=True),
                high=d.high.iloc[start:end].reset_index(drop=True),
                low=d.low.iloc[start:end].reset_index(drop=True),
                volume=d.volume.iloc[start:end].reset_index(drop=True),
                returns=d.returns.iloc[start:end].reset_index(drop=True),
                regimes=d.regimes.iloc[start:end].reset_index(drop=True),
                asset_names=d.asset_names,
            )

        stage1 = _slice(data, 0, s1_end)
        stage2 = _slice(data, s1_end, s2_end)
        stage3 = _slice(data, s2_end, n)
        return stage1, stage2, stage3

    # ------------------------------------------------------------------ #
    # Convenience: build close-only frame from external CSVs (stub)
    # ------------------------------------------------------------------ #
    @staticmethod
    def from_csv(
        directory: str,
        glob_pattern: str = "*.csv",
        price_col: str = "close",
        time_col: str = "timestamp",
    ) -> pd.DataFrame:
        """Load close prices from a directory of per-asset CSVs.

        Each CSV is expected to have at least *time_col* and *price_col*.
        Files are joined on the time index (outer join, forward-filled).

        Parameters
        ----------
        directory : str
            Path to directory containing CSV files.
        glob_pattern : str
            Glob for selecting files.
        price_col, time_col : str
            Column names inside each CSV.

        Returns
        -------
        pd.DataFrame
            (n_epochs, n_assets) close-price DataFrame.
        """
        import pathlib

        csvs = sorted(pathlib.Path(directory).glob(glob_pattern))
        if not csvs:
            raise FileNotFoundError(f"No files matching {glob_pattern} in {directory}")

        frames: Dict[str, pd.Series] = {}
        for fp in csvs:
            df = pd.read_csv(fp, parse_dates=[time_col])
            df = df.set_index(time_col).sort_index()
            name = fp.stem
            frames[name] = df[price_col]

        combined = pd.DataFrame(frames)
        combined = combined.sort_index().ffill()
        return combined
