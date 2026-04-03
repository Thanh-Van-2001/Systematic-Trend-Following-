# AdaptiveTrend

**Systematic Trend-Following with ML-Guided Regime Detection and Adaptive Portfolio Construction: Evidence from Live Cryptocurrency Trading**

## Overview

AdaptiveTrend integrates an unsupervised GMM for real-time market regime classification with a volatility-adaptive trend-following engine and rolling Sharpe-based cross-sectional asset selection across 82 crypto perpetual futures.

**Key results (19 months live on Binance Futures):**
- Sharpe 1.46 [95% CI: 0.08, 2.92], p(SR>0) = 98%
- CAGR 21.59%, MaxDD -10.42%
- Break-even fee 0.40%/side (8x safety margin)

## Architecture

```
6-hour Epoch Loop (Algorithm 1):

1. Feature Vector x_t (8-dim):  [r1, r5, r10, vol20, vol60, ATR14, Skew30, Kurt30]
2. GMM Regime Detection (K=3):  gamma_tk posteriors -> Bull/Neutral/Bear
3. Soft Parameter Interpolation: n_soft = sum(gamma * n_k), alpha_soft = sum(gamma * alpha_k)
4. Trend Signal:                 ROC(n_soft) with tau=0.2% noise filter
5. Stop-Loss:                    Trailing ATR(14) * alpha_soft
6. Portfolio:                    Sharpe-ranked long/short, regime-conditioned 70/30
```

## Three-Stage Evaluation

| Stage | Period | Purpose |
|-------|--------|---------|
| S1 Design | 2021-2022 | Hyperparameter selection |
| S2 Backtest | Jan 2023 - Jun 2024 | Out-of-sample, frozen params |
| S3 Live | Jul 2024 - Feb 2026 | Real capital, Binance Futures |

## Installation

```bash
pip install -e ".[dev]"
```

## Experiments

```bash
python experiments/run_backtest.py        # Table 1
python experiments/run_ablation.py        # Table 4
python experiments/run_live_summary.py    # Table 2
```

## Tests

```bash
pytest tests/ -v
```

## License

MIT
