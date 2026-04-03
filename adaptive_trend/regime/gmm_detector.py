"""
GMMRegimeDetector: Gaussian Mixture Model regime classification
(Section 3.3).

p(x_t) = sum_{k=1}^{K} pi_k * N(x_t | mu_k, Sigma_k)   (Eq. 2)

Regimes are ordered by mean portfolio return:
  Bear (lowest) < Neutral < Bull (highest)
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)


class GMMRegimeDetector:
    """Fit a GMM on regime features and produce posterior probabilities.

    Parameters
    ----------
    k : int
        Number of mixture components (default 3).
    fit_window : int
        Rolling training window in epochs (default 1008 = 252 days * 4 epochs/day).
    refit_interval : int
        Re-estimation cadence in epochs (default 28 = weekly at 4 epochs/day).
    k_range : tuple[int, int]
        Range for automatic model selection (default (2, 6), inclusive).
    model_selection : str
        Information criterion for choosing K: ``'bic'`` or ``'aic'``.
    covariance_type : str
        Covariance parameterisation passed to ``GaussianMixture``.
    n_init : int
        Number of EM initialisations per fit (default 5).
    random_state : int | None
        Seed for reproducibility.
    """

    REGIME_LABELS: list[str] = ["Bear", "Neutral", "Bull"]

    def __init__(
        self,
        k: int = 3,
        fit_window: int = 1008,
        refit_interval: int = 28,
        k_range: tuple[int, int] = (2, 6),
        model_selection: Literal["bic", "aic"] = "bic",
        covariance_type: str = "full",
        n_init: int = 5,
        random_state: int | None = 42,
    ) -> None:
        self.k = k
        self.fit_window = fit_window
        self.refit_interval = refit_interval
        self.k_range = k_range
        self.model_selection = model_selection
        self.covariance_type = covariance_type
        self.n_init = n_init
        self.random_state = random_state

        self._gmm: GaussianMixture | None = None
        # Mapping from sklearn component index -> ordered regime index
        self._order: np.ndarray | None = None
        # Mean return per component (used for ordering)
        self._mean_returns: np.ndarray | None = None
        self._epochs_since_fit: int = 0

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        returns: np.ndarray | None = None,
        auto_select_k: bool = False,
    ) -> "GMMRegimeDetector":
        """Fit the GMM on feature matrix *X*.

        Parameters
        ----------
        X : np.ndarray, shape (T, D)
            Feature matrix (should already be z-scored).
        returns : np.ndarray, shape (T,), optional
            Contemporaneous portfolio returns used to order regimes by
            mean return.  If ``None``, regimes are ordered by the first
            feature dimension (assumed to be short-horizon mean return).
        auto_select_k : bool
            If ``True``, sweep ``k_range`` and pick K minimising the
            chosen information criterion.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        T = X.shape[0]
        # Use at most the trailing fit_window observations
        if T > self.fit_window:
            X_fit = X[-self.fit_window :]
            ret_fit = returns[-self.fit_window :] if returns is not None else None
        else:
            X_fit = X
            ret_fit = returns

        if auto_select_k:
            self.k = self._select_k(X_fit)
            logger.info("Auto-selected K=%d via %s", self.k, self.model_selection)

        gmm = GaussianMixture(
            n_components=self.k,
            covariance_type=self.covariance_type,
            n_init=self.n_init,
            random_state=self.random_state,
            max_iter=300,
        )
        gmm.fit(X_fit)
        self._gmm = gmm

        # Order components: Bear (lowest mean return) -> Bull (highest)
        self._order = self._order_regimes(gmm, X_fit, ret_fit)
        self._epochs_since_fit = 0
        return self

    def should_refit(self) -> bool:
        """Return ``True`` when enough epochs have elapsed for a refit."""
        self._epochs_since_fit += 1
        return self._epochs_since_fit >= self.refit_interval

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_posteriors(self, x_t: np.ndarray) -> np.ndarray:
        """Compute posterior (responsibility) probabilities gamma_tk.

        Parameters
        ----------
        x_t : np.ndarray, shape (D,) or (T, D)
            Feature vector(s) for the current epoch.

        Returns
        -------
        np.ndarray, shape (K,) or (T, K)
            Posterior probabilities ordered as [Bear, Neutral, Bull].
        """
        if self._gmm is None:
            raise RuntimeError("GMMRegimeDetector has not been fitted yet.")

        x_t = np.atleast_2d(x_t)
        raw_posteriors = self._gmm.predict_proba(x_t)  # (T, K_internal)
        # Re-order columns to Bear < Neutral < Bull
        ordered = raw_posteriors[:, self._order]
        if ordered.shape[0] == 1:
            return ordered.ravel()
        return ordered

    def get_regime_label(self, gamma: np.ndarray) -> str:
        """Return the label of the dominant regime.

        Parameters
        ----------
        gamma : np.ndarray, shape (K,)
            Posterior probabilities (ordered).

        Returns
        -------
        str
            One of ``'Bear'``, ``'Neutral'``, ``'Bull'``.
        """
        gamma = np.asarray(gamma)
        if gamma.ndim != 1 or gamma.shape[0] < 2:
            raise ValueError(f"Expected 1-D gamma with K>=2 entries, got shape {gamma.shape}")
        # When K != 3, the last is still the most bullish
        idx = int(np.argmax(gamma))
        if idx < len(self.REGIME_LABELS):
            return self.REGIME_LABELS[idx]
        return f"Regime_{idx}"

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def feature_importance_permutation(
        self,
        X: np.ndarray,
        n_permutations: int = 10,
    ) -> np.ndarray:
        """Estimate per-feature importance via permutation of log-likelihood.

        For each feature dimension *d*, shuffle that column
        ``n_permutations`` times, compute the mean decrease in average
        log-likelihood, and report the result.

        Parameters
        ----------
        X : np.ndarray, shape (T, D)
        n_permutations : int

        Returns
        -------
        np.ndarray, shape (D,)
            Importance score for each feature (higher = more important).
        """
        if self._gmm is None:
            raise RuntimeError("GMMRegimeDetector has not been fitted yet.")

        X = np.asarray(X, dtype=np.float64)
        baseline_ll = self._gmm.score(X)
        rng = np.random.default_rng(self.random_state)
        D = X.shape[1]
        importance = np.zeros(D)

        for d in range(D):
            deltas = np.zeros(n_permutations)
            for p in range(n_permutations):
                X_perm = X.copy()
                rng.shuffle(X_perm[:, d])
                deltas[p] = baseline_ll - self._gmm.score(X_perm)
            importance[d] = deltas.mean()

        return importance

    # ------------------------------------------------------------------
    # Model selection
    # ------------------------------------------------------------------

    def _select_k(self, X: np.ndarray) -> int:
        """Choose K in ``k_range`` that minimises BIC or AIC."""
        best_k = self.k
        best_score = np.inf

        k_lo, k_hi = self.k_range
        for k_candidate in range(k_lo, k_hi + 1):
            gmm = GaussianMixture(
                n_components=k_candidate,
                covariance_type=self.covariance_type,
                n_init=self.n_init,
                random_state=self.random_state,
                max_iter=300,
            )
            gmm.fit(X)
            score = gmm.bic(X) if self.model_selection == "bic" else gmm.aic(X)
            logger.debug("K=%d  %s=%.2f", k_candidate, self.model_selection.upper(), score)
            if score < best_score:
                best_score = score
                best_k = k_candidate

        return best_k

    # ------------------------------------------------------------------
    # Regime ordering
    # ------------------------------------------------------------------

    @staticmethod
    def _order_regimes(
        gmm: GaussianMixture,
        X: np.ndarray,
        returns: np.ndarray | None,
    ) -> np.ndarray:
        """Return component indices sorted by ascending mean return.

        If explicit *returns* are provided, compute the weighted average
        return per component.  Otherwise fall back to sorting by the
        first feature dimension of each component mean (assumed to be
        the short-horizon mean return ``r^(1)``).
        """
        K = gmm.n_components

        if returns is not None:
            posteriors = gmm.predict_proba(X)  # (T, K)
            # Weighted mean return per component
            mean_ret = np.zeros(K)
            for k in range(K):
                weights = posteriors[:, k]
                denom = weights.sum()
                if denom > 0:
                    mean_ret[k] = (weights * returns).sum() / denom
                else:
                    mean_ret[k] = gmm.means_[k, 0]
        else:
            # Use first feature dim of component means as proxy
            mean_ret = gmm.means_[:, 0].copy()

        return np.argsort(mean_ret)  # ascending: Bear first
