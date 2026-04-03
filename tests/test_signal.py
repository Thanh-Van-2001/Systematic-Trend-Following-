"""Tests for trend signal and soft interpolation (Section 3.4)."""
import numpy as np
import pytest
from adaptive_trend.signal.trend import TrendSignal, SoftInterpolator

class TestSoftInterpolator:
    def test_pure_bull(self):
        interp = SoftInterpolator()
        gamma = np.array([0.0, 0.0, 1.0])  # [bear, neutral, bull]
        assert interp.interpolate_n(gamma) == pytest.approx(8.0)
        assert interp.interpolate_alpha(gamma) == pytest.approx(1.5)

    def test_pure_bear(self):
        interp = SoftInterpolator()
        gamma = np.array([1.0, 0.0, 0.0])
        assert interp.interpolate_n(gamma) == pytest.approx(16.0)
        assert interp.interpolate_alpha(gamma) == pytest.approx(2.5)

    def test_mixed_posteriors(self):
        interp = SoftInterpolator()
        gamma = np.array([0.0, 0.49, 0.51])
        n = interp.interpolate_n(gamma)
        assert n == pytest.approx(0.49 * 12 + 0.51 * 8, abs=0.01)

    def test_paper_example(self):
        """Paper: gamma_Bull=0.51, gamma_Neutral=0.49 -> n~9.96."""
        interp = SoftInterpolator()
        gamma = np.array([0.0, 0.49, 0.51])
        n = interp.interpolate_n(gamma)
        assert n == pytest.approx(0.51 * 8 + 0.49 * 12, abs=0.01)
