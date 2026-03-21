"""
Tests for evening scanner setup detection: oversold bounce, breakout, news catalyst.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from agents.evening_scanner import (
    _check_oversold_bounce, _check_breakout, _check_news_catalyst,
    _news_catalysts,
)
import agents.evening_scanner as scanner_mod


@pytest.fixture
def base_result():
    """Base stock result dict with minimal data."""
    return {
        "ticker": "TEST.NS",
        "tech_score": 6,
        "fund_score": 7,
        "setups": [],
        "setup_score": 0,
        "rsi": None,
        "price_vs_ma200": None,
        "volume_ratio": None,
        "current_price": None,
        "high_period": None,
        "bb_upper": None,
        "pct_from_period_high": None,
        "macd_histogram": None,
        "macd_line": None,
        "macd_signal": None,
    }


class TestOversoldBounce:
    def test_detects_oversold_bounce(self, base_result):
        base_result.update(rsi=25, price_vs_ma200="above", volume_ratio=1.6, fund_score=7)
        _check_oversold_bounce(base_result)
        assert len(base_result["setups"]) == 1
        assert base_result["setups"][0]["type"] == "OVERSOLD_BOUNCE"
        assert base_result["setup_score"] > 0

    def test_rsi_too_high(self, base_result):
        base_result.update(rsi=40, price_vs_ma200="above", volume_ratio=2.0, fund_score=7)
        _check_oversold_bounce(base_result)
        assert len(base_result["setups"]) == 0

    def test_below_ma200_rejected(self, base_result):
        base_result.update(rsi=25, price_vs_ma200="below", volume_ratio=2.0, fund_score=7)
        _check_oversold_bounce(base_result)
        assert len(base_result["setups"]) == 0

    def test_weak_fundamentals_rejected(self, base_result):
        base_result.update(rsi=25, price_vs_ma200="above", volume_ratio=2.0, fund_score=4)
        _check_oversold_bounce(base_result)
        assert len(base_result["setups"]) == 0


class TestBreakout:
    def test_detects_breakout(self, base_result):
        base_result.update(
            current_price=100, high_period=101, pct_from_period_high=-1.0,
            volume_ratio=1.5, macd_histogram=0.5, macd_line=1.0, macd_signal=0.8,
            fund_score=6,
        )
        _check_breakout(base_result)
        assert len(base_result["setups"]) == 1
        assert base_result["setups"][0]["type"] == "BREAKOUT"

    def test_no_volume_rejected(self, base_result):
        base_result.update(
            current_price=100, high_period=101, pct_from_period_high=-1.0,
            volume_ratio=0.8, fund_score=6,
        )
        _check_breakout(base_result)
        assert len(base_result["setups"]) == 0

    def test_far_from_high_rejected(self, base_result):
        base_result.update(
            current_price=90, high_period=100, pct_from_period_high=-10.0,
            volume_ratio=1.5, fund_score=6,
        )
        _check_breakout(base_result)
        assert len(base_result["setups"]) == 0


class TestNewsCatalyst:
    def test_detects_positive_catalyst(self, base_result):
        base_result.update(ticker="RELIANCE.NS", tech_score=6)
        scanner_mod._news_catalysts = {
            "RELIANCE.NS": {
                "sentiment_score": 7,
                "catalyst": "Strong quarterly results",
                "headline": "Reliance Q3 profit beats estimates",
                "mention_count": 3,
            }
        }
        _check_news_catalyst(base_result)
        assert len(base_result["setups"]) == 1
        assert base_result["setups"][0]["type"] == "NEWS_CATALYST"
        assert base_result["setup_score"] >= 4

    def test_negative_sentiment_ignored(self, base_result):
        base_result.update(ticker="TCS.NS", tech_score=6)
        scanner_mod._news_catalysts = {
            "TCS.NS": {"sentiment_score": -3, "catalyst": "Weak guidance", "headline": "", "mention_count": 1}
        }
        _check_news_catalyst(base_result)
        assert len(base_result["setups"]) == 0

    def test_low_tech_score_ignored(self, base_result):
        base_result.update(ticker="INFY.NS", tech_score=4)
        scanner_mod._news_catalysts = {
            "INFY.NS": {"sentiment_score": 8, "catalyst": "Big deal win", "headline": "", "mention_count": 2}
        }
        _check_news_catalyst(base_result)
        assert len(base_result["setups"]) == 0

    def test_no_catalyst_no_setup(self, base_result):
        base_result.update(ticker="WIPRO.NS", tech_score=7)
        scanner_mod._news_catalysts = {}
        _check_news_catalyst(base_result)
        assert len(base_result["setups"]) == 0

    def test_multiple_mentions_bonus(self, base_result):
        base_result.update(ticker="HDFC.NS", tech_score=7)
        scanner_mod._news_catalysts = {
            "HDFC.NS": {"sentiment_score": 5, "catalyst": "Rate cut benefit", "headline": "", "mention_count": 4}
        }
        _check_news_catalyst(base_result)
        assert base_result["setup_score"] >= 5  # 3 (sentiment) + 2 (mentions)
