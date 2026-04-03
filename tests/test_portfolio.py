"""Tests for portfolio construction (Section 3.6)."""
import numpy as np
import pytest
from adaptive_trend.portfolio.constructor import PortfolioConstructor

class TestPortfolioConstructor:
    def test_allocation_pure_bull(self):
        pc = PortfolioConstructor()
        signals = {"BTC": 1.0, "ETH": 1.0, "SOL": -1.0}
        sharpes = {"BTC": 1.5, "ETH": 0.8, "SOL": -0.5}
        gamma = np.array([0.0, 0.0, 1.0])  # pure bull
        weights = pc.construct(signals, sharpes, gamma)
        # Total long should be ~0.70, total short ~0.30
        long_sum = sum(w for w in weights.values() if w > 0)
        short_sum = sum(abs(w) for w in weights.values() if w < 0)
        assert long_sum <= 0.70 + 0.01
        assert short_sum <= 0.30 + 0.01

    def test_allocation_pure_bear(self):
        pc = PortfolioConstructor()
        signals = {"BTC": 1.0, "ETH": -1.0}
        sharpes = {"BTC": 1.0, "ETH": -1.0}
        gamma = np.array([1.0, 0.0, 0.0])  # pure bear
        weights = pc.construct(signals, sharpes, gamma)
        # Bear: long budget = 0.50, short budget = 0.50
        long_sum = sum(w for w in weights.values() if w > 0)
        short_sum = sum(abs(w) for w in weights.values() if w < 0)
        assert long_sum <= 0.50 + 0.01
        assert short_sum <= 0.50 + 0.01

    def test_position_cap_respected(self):
        pc = PortfolioConstructor()
        signals = {f"A{i}": 1.0 for i in range(20)}
        sharpes = {f"A{i}": 1.0 for i in range(20)}
        gamma = np.array([0.0, 0.0, 1.0])
        weights = pc.construct(signals, sharpes, gamma)
        for w in weights.values():
            assert abs(w) <= 0.06 + 1e-6
