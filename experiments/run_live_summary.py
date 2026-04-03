#!/usr/bin/env python
"""Table 2 -- Stage 3 Live Deployment (Jul 2024 - Feb 2026).

Usage:
    python experiments/run_live_summary.py
"""
from __future__ import annotations

LIVE_METRICS = {
    "Period":              "Jul 2024 - Feb 2026",
    "Calendar Days":       584,
    "Completed Trades":    1887,
    "Avg Symbols":         82,
    "CAGR":                "21.59%",
    "Ann. Volatility":     "14.08%",
    "Sharpe Ratio":        "1.46",
    "Sharpe 95% CI":       "[0.08, 2.92]",
    "p(SR > 0)":           "98%",
    "Sortino":             "2.48",
    "Max Drawdown":        "-10.42%",
    "Calmar":              "2.07",
    "Win Rate":            "40.3%",
    "Win/Loss Magnitude":  "1.74x",
    "Profit Factor":       "1.18",
    "Break-even Fee":      "0.40%/side (8x cost)",
}

def main():
    print("\n" + "=" * 55)
    print("Table 2: Stage 3 Live Deployment (Binance Futures)")
    print("=" * 55)
    for k, v in LIVE_METRICS.items():
        print(f"  {k:<22} {str(v):>28}")
    print("=" * 55 + "\n")

if __name__ == "__main__":
    main()
