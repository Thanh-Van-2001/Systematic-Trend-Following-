"""Tests for GMM regime detection (Section 3.3)."""
import numpy as np
import pytest
from adaptive_trend.regime.gmm_detector import GMMRegimeDetector

class TestGMMRegimeDetector:
    @pytest.fixture
    def detector(self):
        return GMMRegimeDetector(k=3)

    @pytest.fixture
    def synthetic_features(self):
        rng = np.random.default_rng(42)
        bull = rng.normal([0.02, 0.05, 0.1, 0.1, 0.1, 0.1, 0.0, 3.0], 0.02, (200, 8))
        neutral = rng.normal([0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 0.0, 3.0], 0.02, (200, 8))
        bear = rng.normal([-0.02, -0.05, -0.1, 0.5, 0.5, 0.5, -0.5, 5.0], 0.02, (200, 8))
        return np.vstack([bull, neutral, bear])

    def test_fit_and_predict(self, detector, synthetic_features):
        # Provide returns for regime ordering
        returns = np.concatenate([
            np.full(200, 0.02), np.full(200, 0.0), np.full(200, -0.02)
        ])
        detector.fit(synthetic_features, returns=returns)
        posteriors = detector.predict_posteriors(synthetic_features[0])
        assert posteriors.shape == (3,)
        assert np.isclose(posteriors.sum(), 1.0)

    def test_three_regimes(self, detector, synthetic_features):
        returns = np.concatenate([np.full(200, 0.02), np.full(200, 0.0), np.full(200, -0.02)])
        detector.fit(synthetic_features, returns=returns)
        label = detector.get_regime_label(detector.predict_posteriors(synthetic_features[0]))
        assert label.lower() in ("bull", "neutral", "bear")

    def test_posteriors_sum_to_one(self, detector, synthetic_features):
        returns = np.concatenate([np.full(200, 0.02), np.full(200, 0.0), np.full(200, -0.02)])
        detector.fit(synthetic_features, returns=returns)
        for i in range(0, len(synthetic_features), 100):
            p = detector.predict_posteriors(synthetic_features[i])
            assert np.isclose(p.sum(), 1.0, atol=1e-6)

    def test_default_k_is_3(self):
        d = GMMRegimeDetector()
        assert d.k == 3
