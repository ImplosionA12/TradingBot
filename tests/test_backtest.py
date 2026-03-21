"""
Tests for the backtesting engine.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
import numpy as np
from trading.backtest import _evaluate_bar, _calc_costs, _compile_stats


def _make_hist(n=250, start_price=100, trend=0.001):
    """Generate synthetic OHLCV data for testing."""
    dates = pd.bdate_range(start="2025-01-01", periods=n)
    np.random.seed(42)
    prices = [start_price]
    for _ in range(n - 1):
        change = np.random.normal(trend, 0.02)
        prices.append(prices[-1] * (1 + change))

    close = pd.Series(prices, index=dates, name="Close")
    high = close * (1 + np.random.uniform(0, 0.02, n))
    low = close * (1 - np.random.uniform(0, 0.02, n))
    volume = pd.Series(np.random.randint(100000, 1000000, n), index=dates, name="Volume")

    return pd.DataFrame({
        "Close": close,
        "High": high,
        "Low": low,
        "Volume": volume,
    })


class TestEvaluateBar:
    def test_returns_none_for_early_bars(self):
        hist = _make_hist(100)
        assert _evaluate_bar(hist, 10) is None

    def test_returns_dict_or_none_for_valid_bar(self):
        hist = _make_hist(250)
        result = _evaluate_bar(hist, 200)
        assert result is None or isinstance(result, dict)

    def test_signal_has_stop_and_target(self):
        hist = _make_hist(250, trend=0.005)
        # Try multiple bars to find a signal
        for i in range(200, 250):
            result = _evaluate_bar(hist, i)
            if result and result["signal"] in ("BUY", "STRONG BUY"):
                assert "stop_loss" in result
                assert "target" in result
                assert result["stop_loss"] < hist["Close"].iloc[i]
                assert result["target"] > hist["Close"].iloc[i]
                break


class TestCalcCosts:
    def test_costs_positive(self):
        costs = _calc_costs(100.0, 110.0, 10)
        assert costs > 0

    def test_costs_scale_with_quantity(self):
        c1 = _calc_costs(100.0, 110.0, 10)
        c2 = _calc_costs(100.0, 110.0, 20)
        assert c2 > c1

    def test_costs_zero_qty(self):
        # Should still calculate, qty=0 gives 0
        costs = _calc_costs(100.0, 110.0, 0)
        assert costs == 0.0


class TestCompileStats:
    def test_no_trades(self):
        stats = _compile_stats("TEST.NS", "1y", 100000, 100000, [], [])
        assert stats["total_trades"] == 0
        assert stats["total_return_pct"] == 0.0

    def test_with_trades(self):
        trades = [
            {"net_pnl": 500, "costs": 20, "gross_pnl": 520},
            {"net_pnl": -200, "costs": 15, "gross_pnl": -185},
            {"net_pnl": 300, "costs": 18, "gross_pnl": 318},
        ]
        equity = [
            {"date": "2025-01-01", "equity": 100000},
            {"date": "2025-06-01", "equity": 100500},
            {"date": "2025-07-01", "equity": 100300},
            {"date": "2025-12-01", "equity": 100600},
        ]
        stats = _compile_stats("TEST.NS", "1y", 100000, 100600, trades, equity)
        assert stats["total_trades"] == 3
        assert stats["wins"] == 2
        assert stats["losses"] == 1
        assert stats["win_rate"] == 66.7
        assert stats["total_pnl"] == 600.0
        assert stats["profit_factor"] > 0

    def test_max_drawdown(self):
        equity = [
            {"date": "2025-01-01", "equity": 100000},
            {"date": "2025-03-01", "equity": 110000},
            {"date": "2025-06-01", "equity": 99000},  # 10% drawdown from 110k
            {"date": "2025-12-01", "equity": 105000},
        ]
        trades = [{"net_pnl": 5000, "costs": 100, "gross_pnl": 5100}]
        stats = _compile_stats("TEST.NS", "1y", 100000, 105000, trades, equity)
        assert stats["max_drawdown_pct"] == 10.0

    def test_all_losses(self):
        trades = [
            {"net_pnl": -100, "costs": 10, "gross_pnl": -90},
            {"net_pnl": -200, "costs": 10, "gross_pnl": -190},
        ]
        equity = [{"date": "2025-01-01", "equity": 99700}]
        stats = _compile_stats("TEST.NS", "1y", 100000, 99700, trades, equity)
        assert stats["win_rate"] == 0.0
        assert stats["total_pnl"] == -300.0
