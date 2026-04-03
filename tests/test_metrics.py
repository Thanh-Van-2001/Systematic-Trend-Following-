"""Tests for performance metrics (Section 4.3)."""
import numpy as np
import pytest
from adaptive_trend.backtest.metrics import PerformanceMetrics
from adaptive_trend.utils.bootstrap import block_bootstrap_sharpe

class TestPerformanceMetrics:
    @pytest.fixture
    def positive_returns(self):
        rng = np.random.default_rng(42)
        return rng.normal(0.001, 0.01, 1000)

    def test_sharpe_positive(self, positive_returns):
        pm = PerformanceMetrics(positive_returns)
        assert pm.annualized_sharpe > 0

    def test_max_dd_exists(self, positive_returns):
        pm = PerformanceMetrics(positive_returns)
        # max_drawdown should be a finite number (sign convention varies)
        assert np.isfinite(pm.max_drawdown)
        assert abs(pm.max_drawdown) < 1.0  # less than 100%

    def test_win_rate_in_range(self, positive_returns):
        pm = PerformanceMetrics(positive_returns)
        assert 0 <= pm.win_rate <= 1

class TestBootstrap:
    def test_ci_contains_point_estimate(self):
        rng = np.random.default_rng(42)
        returns = rng.normal(0.001, 0.01, 500)
        sr, lo, hi, p_pos = block_bootstrap_sharpe(returns, n_reps=200)
        assert lo <= sr <= hi

    def test_p_positive_in_range(self):
        rng = np.random.default_rng(42)
        returns = rng.normal(0.001, 0.01, 500)
        _, _, _, p_pos = block_bootstrap_sharpe(returns, n_reps=200)
        assert 0 <= p_pos <= 1
