"""
Comprehensive tests for the Python scoring engine.
Covers technical, fundamental, sentiment scoring, signal/confidence determination,
risk levels, integration, support/resistance, market regime, and professional filters.
"""
import sys
import os
import pytest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.python_engine import TradingEngine


@pytest.fixture
def engine():
    return TradingEngine()


# ===========================================================================
# Technical Scoring (25+ tests)
# ===========================================================================

class TestTechnicalScoring:
    """Test _calculate_technical_score with various indicator combinations."""

    def test_none_tech_returns_5(self, engine):
        score, reasons, *_ = engine._calculate_technical_score(None)
        assert score == 5
        assert "No technical data" in reasons[0]

    def test_empty_tech_returns_5(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({})
        assert score == 5

    # --- RSI ---
    def test_rsi_oversold_below_30(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({"rsi": 25})
        assert score == 8  # 5 + 3
        assert any("oversold" in r for r in reasons)

    def test_rsi_low_30_to_40(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({"rsi": 35})
        assert score == 6  # 5 + 1
        assert any("low" in r.lower() for r in reasons)

    def test_rsi_overbought_above_70(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({"rsi": 75})
        assert score == 2  # 5 - 3
        assert any("overbought" in r for r in reasons)

    def test_rsi_elevated_60_to_70(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({"rsi": 65})
        assert score == 4  # 5 - 1
        assert any("elevated" in r.lower() for r in reasons)

    def test_rsi_neutral_no_change(self, engine):
        score, *_ = engine._calculate_technical_score({"rsi": 50})
        assert score == 5

    def test_rsi_exactly_30(self, engine):
        """RSI=30 should be in the 30-40 range, +1."""
        score, *_ = engine._calculate_technical_score({"rsi": 30})
        assert score == 6

    def test_rsi_exactly_70(self, engine):
        """RSI=70 should be in the 60-70 range, -1."""
        score, *_ = engine._calculate_technical_score({"rsi": 70})
        assert score == 4

    def test_rsi_none_no_effect(self, engine):
        score, *_ = engine._calculate_technical_score({"rsi": None})
        assert score == 5

    # --- MACD ---
    def test_macd_bullish(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({"macd_histogram": 0.5})
        assert score == 7  # 5 + 2
        assert any("MACD bullish" in r for r in reasons)

    def test_macd_bearish(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({"macd_histogram": -0.3})
        assert score == 3  # 5 - 2
        assert any("MACD bearish" in r for r in reasons)

    def test_macd_zero_is_bearish(self, engine):
        """MACD histogram exactly 0 -> not > 0, so bearish branch."""
        score, *_ = engine._calculate_technical_score({"macd_histogram": 0})
        assert score == 3

    def test_macd_none_no_effect(self, engine):
        score, *_ = engine._calculate_technical_score({"macd_histogram": None})
        assert score == 5

    def test_macd_fresh_crossover_bonus(self, engine):
        """MACD just crossed bullish (histogram positive but close to signal line) -> +2 bonus."""
        score, reasons, *_ = engine._calculate_technical_score({
            "macd_histogram": 0.01,
            "macd_line": 1.0,
            "macd_signal": 0.99,  # Very close -> fresh crossover
        })
        assert score == 9  # 5 + 2 (bullish) + 2 (crossover bonus)
        assert any("crossover" in r.lower() for r in reasons)

    # --- Volume (upgraded thresholds) ---
    def test_volume_spike_above_3x(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({"volume_ratio": 3.5})
        assert score == 7  # 5 + 2
        assert any("spike" in r.lower() for r in reasons)

    def test_volume_high_above_2x(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({"volume_ratio": 2.5})
        assert score == 6  # 5 + 1
        assert any("volume" in r.lower() for r in reasons)

    def test_volume_below_average(self, engine):
        """Volume < 1.0x average -> score -1 (upgraded from 0.5x threshold)."""
        score, reasons, *_ = engine._calculate_technical_score({"volume_ratio": 0.8})
        assert score == 4  # 5 - 1
        assert any("below-average" in r.lower() or "Below-average" in r for r in reasons)

    def test_volume_low_below_05x(self, engine):
        """Volume < 0.5x (also < 1.0x) still gets -1."""
        score, reasons, *_ = engine._calculate_technical_score({"volume_ratio": 0.3})
        assert score == 4  # 5 - 1

    def test_volume_normal_no_effect(self, engine):
        """Volume between 1.0x and 2.0x -> no effect."""
        score, *_ = engine._calculate_technical_score({"volume_ratio": 1.5})
        assert score == 5

    def test_volume_none_no_effect(self, engine):
        score, *_ = engine._calculate_technical_score({"volume_ratio": None})
        assert score == 5

    def test_volume_exactly_1x_no_penalty(self, engine):
        """Volume exactly 1.0x -> not below average."""
        score, *_ = engine._calculate_technical_score({"volume_ratio": 1.0})
        assert score == 5

    # --- Bollinger Bands ---
    def test_below_lower_bb(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({
            "current_price": 100, "bb_lower": 105, "bb_upper": 120
        })
        assert score == 7  # 5 + 2
        assert any("Below lower BB" in r for r in reasons)

    def test_above_upper_bb(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({
            "current_price": 125, "bb_lower": 100, "bb_upper": 120
        })
        assert score == 3  # 5 - 2
        assert any("Above upper BB" in r for r in reasons)

    def test_within_bb_no_effect(self, engine):
        score, *_ = engine._calculate_technical_score({
            "current_price": 110, "bb_lower": 100, "bb_upper": 120
        })
        assert score == 5

    # --- Moving Averages ---
    def test_above_ma50_and_ma200(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({
            "price_vs_ma50": "above", "price_vs_ma200": "above"
        })
        assert score == 6  # 5 + 1
        assert any("MA50 & MA200" in r for r in reasons)

    def test_below_ma50_and_ma200(self, engine):
        score, reasons, *_ = engine._calculate_technical_score({
            "price_vs_ma50": "below", "price_vs_ma200": "below"
        })
        assert score == 4  # 5 - 1
        assert any("Below" in r and "MA" in r for r in reasons)

    def test_mixed_ma_no_effect(self, engine):
        score, *_ = engine._calculate_technical_score({
            "price_vs_ma50": "above", "price_vs_ma200": "below"
        })
        assert score == 5

    # --- Clamping ---
    def test_clamp_at_10(self, engine):
        """All bullish indicators should clamp at 10."""
        score, *_ = engine._calculate_technical_score({
            "rsi": 20, "macd_histogram": 1.0, "volume_ratio": 4.0,
            "current_price": 90, "bb_lower": 95,
            "price_vs_ma50": "above", "price_vs_ma200": "above",
        })
        assert score == 10

    def test_clamp_at_0(self, engine):
        """All bearish indicators should clamp at 0."""
        score, *_ = engine._calculate_technical_score({
            "rsi": 80, "macd_histogram": -1.0, "volume_ratio": 0.2,
            "current_price": 130, "bb_upper": 120,
            "price_vs_ma50": "below", "price_vs_ma200": "below",
        })
        assert score == 0

    # --- Combinations ---
    def test_rsi_oversold_macd_bullish(self, engine):
        score, *_ = engine._calculate_technical_score({"rsi": 25, "macd_histogram": 0.5})
        assert score == 10  # 5 + 3 + 2 = 10

    def test_rsi_overbought_macd_bearish(self, engine):
        score, *_ = engine._calculate_technical_score({"rsi": 75, "macd_histogram": -0.5})
        assert score == 0  # 5 - 3 - 2 = 0

    # --- Tech flags ---
    def test_rsi_oversold_macd_bearish_sets_flag(self, engine):
        """RSI oversold + MACD bearish should set conflict flag."""
        engine._calculate_technical_score({"rsi": 25, "macd_histogram": -0.3})
        assert engine._tech_flags["rsi_oversold_macd_bearish"] is True

    def test_rsi_oversold_macd_bullish_no_flag(self, engine):
        """RSI oversold + MACD bullish should NOT set conflict flag."""
        engine._calculate_technical_score({"rsi": 25, "macd_histogram": 0.5})
        assert engine._tech_flags["rsi_oversold_macd_bearish"] is False

    def test_low_volume_sets_flag(self, engine):
        """Volume < 1.0x sets low_volume flag."""
        engine._calculate_technical_score({"volume_ratio": 0.7})
        assert engine._tech_flags["low_volume"] is True

    def test_normal_volume_no_flag(self, engine):
        engine._calculate_technical_score({"volume_ratio": 1.5})
        assert engine._tech_flags["low_volume"] is False


# ===========================================================================
# Fundamental Scoring (15+ tests)
# ===========================================================================

class TestFundamentalScoring:
    """Test _calculate_fundamental_score with various fundamental data."""

    def test_none_fund_returns_5(self, engine):
        score, reasons = engine._calculate_fundamental_score(None)
        assert score == 5
        assert "No fundamental data" in reasons[0]

    def test_empty_fund_returns_5(self, engine):
        score, _ = engine._calculate_fundamental_score({})
        assert score == 5

    # --- P/E ---
    def test_low_pe(self, engine):
        score, reasons = engine._calculate_fundamental_score({"pe_ratio": 10})
        assert score == 8  # 5 + 3
        assert any("Low P/E" in r for r in reasons)

    def test_high_pe(self, engine):
        score, reasons = engine._calculate_fundamental_score({"pe_ratio": 50})
        assert score == 2  # 5 - 3
        assert any("High P/E" in r for r in reasons)

    def test_moderate_pe_no_effect(self, engine):
        score, _ = engine._calculate_fundamental_score({"pe_ratio": 25})
        assert score == 5

    def test_pe_none(self, engine):
        score, _ = engine._calculate_fundamental_score({"pe_ratio": None})
        assert score == 5

    # --- Revenue Growth ---
    def test_strong_revenue_growth(self, engine):
        score, reasons = engine._calculate_fundamental_score({"revenue_growth": 0.25})
        assert score == 7  # 5 + 2
        assert any("Strong revenue" in r for r in reasons)

    def test_good_revenue_growth(self, engine):
        score, reasons = engine._calculate_fundamental_score({"revenue_growth": 0.15})
        assert score == 6  # 5 + 1

    def test_negative_revenue(self, engine):
        score, reasons = engine._calculate_fundamental_score({"revenue_growth": -0.05})
        assert score == 3  # 5 - 2
        assert any("declining" in r.lower() for r in reasons)

    # --- Debt/Equity (yfinance % format) ---
    def test_low_debt(self, engine):
        score, reasons = engine._calculate_fundamental_score({"debt_to_equity": 30})
        assert score == 7  # 5 + 2
        assert any("Low debt" in r for r in reasons)

    def test_moderate_debt(self, engine):
        score, reasons = engine._calculate_fundamental_score({"debt_to_equity": 80})
        assert score == 6  # 5 + 1

    def test_high_debt(self, engine):
        score, reasons = engine._calculate_fundamental_score({"debt_to_equity": 250})
        assert score == 3  # 5 - 2
        assert any("High debt" in r for r in reasons)

    # --- ROE ---
    def test_excellent_roe(self, engine):
        score, reasons = engine._calculate_fundamental_score({"roe": 0.25})
        assert score == 7  # 5 + 2
        assert any("Excellent ROE" in r for r in reasons)

    def test_good_roe(self, engine):
        score, reasons = engine._calculate_fundamental_score({"roe": 0.18})
        assert score == 6  # 5 + 1

    def test_weak_roe(self, engine):
        score, reasons = engine._calculate_fundamental_score({"roe": 0.03})
        assert score == 3  # 5 - 2
        assert any("Weak ROE" in r for r in reasons)

    def test_all_none_fields_returns_5(self, engine):
        score, _ = engine._calculate_fundamental_score({
            "pe_ratio": None, "revenue_growth": None,
            "debt_to_equity": None, "roe": None,
        })
        assert score == 5

    def test_all_bullish_fundamentals(self, engine):
        score, _ = engine._calculate_fundamental_score({
            "pe_ratio": 10, "revenue_growth": 0.25,
            "debt_to_equity": 30, "roe": 0.25,
        })
        assert score == 10  # 5 + 3 + 2 + 2 + 2 = 14 -> clamp 10

    def test_all_bearish_fundamentals(self, engine):
        score, _ = engine._calculate_fundamental_score({
            "pe_ratio": 60, "revenue_growth": -0.10,
            "debt_to_equity": 300, "roe": 0.02,
        })
        assert score == 0  # 5 - 3 - 2 - 2 - 2 = -4 -> clamp 0


# ===========================================================================
# Sentiment Scoring (10+ tests)
# ===========================================================================

class TestSentimentScoring:
    """Test _calculate_sentiment_score with various news + volume data."""

    def test_no_news_returns_5(self, engine):
        score, reasons = engine._calculate_sentiment_score(None, None)
        assert score == 5
        assert "No news data" in reasons[0]

    def test_no_data_available_returns_5(self, engine):
        score, _ = engine._calculate_sentiment_score({"data_available": False}, None)
        assert score == 5

    def test_strong_positive_sentiment(self, engine):
        score, reasons = engine._calculate_sentiment_score(
            {"score": 0.5, "data_available": True, "positive": 5, "negative": 0, "total": 5}, None)
        assert score == 8  # 5 + 3
        assert any("Strong positive" in r for r in reasons)

    def test_mild_positive_sentiment(self, engine):
        score, _ = engine._calculate_sentiment_score(
            {"score": 0.2, "data_available": True, "positive": 3, "negative": 1, "total": 5}, None)
        assert score == 6  # 5 + 1

    def test_strong_negative_sentiment(self, engine):
        score, reasons = engine._calculate_sentiment_score(
            {"score": -0.5, "data_available": True, "positive": 0, "negative": 5, "total": 5}, None)
        assert score == 2  # 5 - 3
        assert any("Strong negative" in r for r in reasons)

    def test_mild_negative_sentiment(self, engine):
        score, _ = engine._calculate_sentiment_score(
            {"score": -0.2, "data_available": True, "positive": 1, "negative": 3, "total": 5}, None)
        assert score == 4  # 5 - 1

    def test_neutral_sentiment_no_change(self, engine):
        score, _ = engine._calculate_sentiment_score(
            {"score": 0.05, "data_available": True, "positive": 2, "negative": 2, "total": 5}, None)
        assert score == 5

    def test_volume_confirms_positive(self, engine):
        score, reasons = engine._calculate_sentiment_score(
            {"score": 0.5, "data_available": True, "positive": 5, "negative": 0, "total": 5}, 2.5)
        assert score == 9  # 5 + 3 + 1
        assert any("Volume confirms" in r for r in reasons)

    def test_volume_confirms_negative(self, engine):
        score, reasons = engine._calculate_sentiment_score(
            {"score": -0.5, "data_available": True, "positive": 0, "negative": 5, "total": 5}, 2.5)
        assert score == 1  # 5 - 3 - 1 (volume confirms bearish)
        assert any("Volume confirms" in r for r in reasons)

    def test_low_volume_no_confirmation(self, engine):
        score, _ = engine._calculate_sentiment_score(
            {"score": 0.5, "data_available": True, "positive": 5, "negative": 0, "total": 5}, 1.5)
        assert score == 8  # No volume confirmation at 1.5x

    def test_article_count_in_reasons(self, engine):
        _, reasons = engine._calculate_sentiment_score(
            {"score": 0.3, "data_available": True, "positive": 3, "negative": 1, "total": 5}, None)
        assert any("out of 5 articles" in r for r in reasons)


# ===========================================================================
# Signal + Confidence with Professional Filters (25+ tests)
# ===========================================================================

class TestSignalAndConfidence:
    """Test _determine_signal with professional filters."""

    def test_buy_signal_all_filters_pass(self, engine):
        """BUY when total>=7, tech>=6, above EMA200, MACD ok, VIX ok."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        tech_data = {"price_vs_ema200": "above"}
        regime = {"vix": 15, "vix_level": "NORMAL", "score_adjustment": 0}
        signal, _ = engine._determine_signal(7.5, 7, tech_data, regime)
        assert signal == "BUY"

    def test_strong_buy_signal(self, engine):
        """STRONG BUY when total>=8.5, tech>=7, all filters pass, VIX<20."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        tech_data = {"price_vs_ema200": "above"}
        regime = {"vix": 12, "vix_level": "LOW", "score_adjustment": 0}
        signal, _ = engine._determine_signal(9.0, 8, tech_data, regime)
        assert signal == "STRONG BUY"

    def test_watch_when_below_ema200(self, engine):
        """Price below EMA200 -> WATCH instead of BUY."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        tech_data = {"price_vs_ema200": "below"}
        regime = {"vix": 15, "vix_level": "NORMAL", "score_adjustment": 0}
        signal, _ = engine._determine_signal(7.5, 7, tech_data, regime)
        assert signal == "WATCH"

    def test_watch_when_vix_high(self, engine):
        """VIX >= 25 -> WATCH instead of BUY."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        tech_data = {"price_vs_ema200": "above"}
        regime = {"vix": 28, "vix_level": "HIGH", "score_adjustment": 0}
        signal, _ = engine._determine_signal(7.5, 7, tech_data, regime)
        assert signal == "WATCH"

    def test_watch_when_macd_bearish_conflict(self, engine):
        """RSI oversold + MACD bearish -> WATCH instead of BUY."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": True}
        tech_data = {"price_vs_ema200": "above"}
        regime = {"vix": 15, "vix_level": "NORMAL", "score_adjustment": 0}
        signal, _ = engine._determine_signal(7.5, 7, tech_data, regime)
        assert signal == "WATCH"

    def test_sell_signal_unchanged(self, engine):
        """SELL logic unchanged: total<=3 AND tech<=4."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(2.5, 3)
        assert signal == "SELL"

    def test_hold_when_total_high_but_tech_low(self, engine):
        """total=7 but tech=5 -> HOLD (tech<6)."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(7, 5)
        assert signal == "HOLD"

    def test_hold_when_total_low_but_tech_high(self, engine):
        """total=3 but tech=5 -> HOLD (tech>4)."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(3, 5)
        assert signal == "HOLD"

    def test_hold_in_middle(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(5, 5)
        assert signal == "HOLD"

    def test_buy_threshold_exact(self, engine):
        """total=7 AND tech=6 with all filters -> BUY."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        tech_data = {"price_vs_ema200": "above"}
        regime = {"vix": 15, "vix_level": "NORMAL", "score_adjustment": 0}
        signal, _ = engine._determine_signal(7, 6, tech_data, regime)
        assert signal == "BUY"

    def test_sell_threshold_exact(self, engine):
        """total=3 AND tech=4 -> SELL."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(3, 4)
        assert signal == "SELL"

    def test_just_below_buy(self, engine):
        """total=6.9, tech=6 -> HOLD."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(6.9, 6)
        assert signal == "HOLD"

    def test_just_above_sell(self, engine):
        """total=3.1, tech=4 -> HOLD."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(3.1, 4)
        assert signal == "HOLD"

    def test_fii_score_adjustment_applied(self, engine):
        """FII bearish reduces total by 1, can change BUY to HOLD."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        tech_data = {"price_vs_ema200": "above"}
        # total=7.0 - 1 = 6.0 -> HOLD (below 7 threshold)
        regime = {"vix": 15, "vix_level": "NORMAL", "score_adjustment": -1}
        signal, _ = engine._determine_signal(7.0, 6, tech_data, regime)
        assert signal == "HOLD"

    def test_fii_score_adjustment_not_enough_to_block(self, engine):
        """FII -1 on total=8.0 -> adjusted 7.0 still BUY."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        tech_data = {"price_vs_ema200": "above"}
        regime = {"vix": 15, "vix_level": "NORMAL", "score_adjustment": -1}
        signal, _ = engine._determine_signal(8.0, 7, tech_data, regime)
        assert signal == "BUY"

    def test_no_ema200_data_does_not_block(self, engine):
        """When EMA200 is N/A (insufficient data), don't block BUY."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        tech_data = {"price_vs_ema200": "N/A"}
        regime = {"vix": 15, "vix_level": "NORMAL", "score_adjustment": 0}
        signal, _ = engine._determine_signal(7.5, 7, tech_data, regime)
        assert signal == "BUY"

    def test_no_tech_data_does_not_block(self, engine):
        """No tech_data at all should not block BUY."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(7.5, 7, None, None)
        assert signal == "BUY"

    def test_strong_buy_requires_vix_below_20(self, engine):
        """VIX=22 (ELEVATED, not HIGH) -> BUY not STRONG BUY."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        tech_data = {"price_vs_ema200": "above"}
        regime = {"vix": 22, "vix_level": "ELEVATED", "score_adjustment": 0}
        signal, _ = engine._determine_signal(9.0, 8, tech_data, regime)
        assert signal == "BUY"  # Not STRONG BUY because VIX >= 20

    # --- Confidence (int 1-10, based on distance from neutral 5) ---
    def test_high_confidence_when_total_high(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        _, confidence = engine._determine_signal(8.5, 8)
        assert isinstance(confidence, int)
        assert confidence == 7  # distance=3.5, round(3.5*2)=7

    def test_high_confidence_when_total_low(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        _, confidence = engine._determine_signal(1.5, 2)
        assert isinstance(confidence, int)
        assert confidence == 7  # distance=3.5, round(3.5*2)=7

    def test_medium_confidence_buy_range(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        _, confidence = engine._determine_signal(7, 7)
        assert isinstance(confidence, int)
        assert confidence == 4  # distance=2, round(2*2)=4

    def test_medium_confidence_sell_range(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        _, confidence = engine._determine_signal(3, 3)
        assert isinstance(confidence, int)
        assert confidence == 4  # distance=2, round(2*2)=4

    def test_low_confidence_middle(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        _, confidence = engine._determine_signal(5, 5)
        assert isinstance(confidence, int)
        assert confidence == 1  # distance=0, clamped to 1

    def test_max_confidence_extreme(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        _, confidence = engine._determine_signal(10, 10)
        assert confidence == 10  # distance=5, round(5*2)=10

    def test_confidence_always_int(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        for total in [0, 2.5, 5, 7.5, 10]:
            _, confidence = engine._determine_signal(total, 5)
            assert isinstance(confidence, int)
            assert 1 <= confidence <= 10

    # --- Total score ---
    def test_total_score_weighted(self, engine):
        total = engine._calculate_total_score(8, 6, 4)
        assert total == pytest.approx(8 * 0.5 + 6 * 0.3 + 4 * 0.2)

    def test_total_score_all_5(self, engine):
        total = engine._calculate_total_score(5, 5, 5)
        assert total == 5.0

    def test_total_score_max(self, engine):
        total = engine._calculate_total_score(10, 10, 10)
        assert total == 10.0

    def test_total_score_min(self, engine):
        total = engine._calculate_total_score(0, 0, 0)
        assert total == 0.0


# ===========================================================================
# Market Regime (10+ tests)
# ===========================================================================

class TestMarketRegime:
    """Test _fetch_market_regime with mocked VIX/FII data."""

    @patch("agents.python_engine.TradingEngine._fetch_market_regime")
    def test_regime_risk_off_high_vix(self, mock_regime, engine):
        """VIX >= 25 -> RISK-OFF."""
        mock_regime.return_value = {
            "vix": 28.0, "vix_level": "HIGH", "regime": "RISK-OFF",
            "fii_net_cr": None, "fii_stance": "UNKNOWN",
            "position_scale": 1.0, "score_adjustment": 0,
            "bad_day": False, "max_picks": None, "reasons": [],
        }
        regime = engine._fetch_market_regime()
        assert regime["regime"] == "RISK-OFF"
        assert regime["vix_level"] == "HIGH"

    @patch("agents.python_engine.TradingEngine._fetch_market_regime")
    def test_regime_cautious_elevated_vix(self, mock_regime, engine):
        """VIX 20-25 -> CAUTIOUS, 50% position."""
        mock_regime.return_value = {
            "vix": 22.0, "vix_level": "ELEVATED", "regime": "CAUTIOUS",
            "position_scale": 0.5, "score_adjustment": 0,
            "fii_net_cr": None, "fii_stance": "UNKNOWN",
            "bad_day": False, "max_picks": None, "reasons": [],
        }
        regime = engine._fetch_market_regime()
        assert regime["position_scale"] == 0.5

    def test_regime_with_real_fetch_mocked_vix(self, engine):
        """Test actual _fetch_market_regime with mocked India indicators."""
        with patch("data.india_indicators.fetch_india_vix") as mock_vix, \
             patch("data.india_indicators.fetch_fii_dii_data") as mock_fii:
            mock_vix.return_value = {"india_vix": 28.0}
            mock_fii.return_value = {
                "fii_derivative_net_cr": -6000.0,
                "fii_stance": "BEARISH (net short futures)",
            }
            regime = engine._fetch_market_regime()
            assert regime["vix"] == 28.0
            assert regime["vix_level"] == "HIGH"
            assert regime["regime"] == "RISK-OFF"
            assert regime["score_adjustment"] == -1  # FII net < -5000
            assert regime["bad_day"] is True
            assert regime["max_picks"] == 2

    def test_regime_normal_vix(self, engine):
        """VIX 15-20 -> NEUTRAL."""
        with patch("data.india_indicators.fetch_india_vix") as mock_vix, \
             patch("data.india_indicators.fetch_fii_dii_data") as mock_fii:
            mock_vix.return_value = {"india_vix": 17.0}
            mock_fii.return_value = {"fii_derivative_net_cr": 2000.0, "fii_stance": "NEUTRAL"}
            regime = engine._fetch_market_regime()
            assert regime["vix_level"] == "NORMAL"
            assert regime["regime"] == "NEUTRAL"
            assert regime["score_adjustment"] == 0
            assert regime["position_scale"] == 1.0

    def test_regime_risk_on_low_vix(self, engine):
        """VIX < 15 -> RISK-ON."""
        with patch("data.india_indicators.fetch_india_vix") as mock_vix, \
             patch("data.india_indicators.fetch_fii_dii_data") as mock_fii:
            mock_vix.return_value = {"india_vix": 12.0}
            mock_fii.return_value = {"fii_derivative_net_cr": 3000.0, "fii_stance": "BULLISH (net long futures)"}
            regime = engine._fetch_market_regime()
            assert regime["vix_level"] == "LOW"
            assert regime["regime"] == "RISK-ON"

    def test_regime_fii_bearish_score_adjustment(self, engine):
        """FII net short > -5000 Cr -> score -1."""
        with patch("data.india_indicators.fetch_india_vix") as mock_vix, \
             patch("data.india_indicators.fetch_fii_dii_data") as mock_fii:
            mock_vix.return_value = {"india_vix": 17.0}
            mock_fii.return_value = {"fii_derivative_net_cr": -7000.0, "fii_stance": "BEARISH (net short futures)"}
            regime = engine._fetch_market_regime()
            assert regime["score_adjustment"] == -1

    def test_regime_fii_not_bearish_enough(self, engine):
        """FII net -3000 (above -5000 threshold) -> no adjustment."""
        with patch("data.india_indicators.fetch_india_vix") as mock_vix, \
             patch("data.india_indicators.fetch_fii_dii_data") as mock_fii:
            mock_vix.return_value = {"india_vix": 17.0}
            mock_fii.return_value = {"fii_derivative_net_cr": -3000.0, "fii_stance": "NEUTRAL"}
            regime = engine._fetch_market_regime()
            assert regime["score_adjustment"] == 0

    def test_regime_bad_day_vix_elevated_fii_bearish(self, engine):
        """VIX elevated + FII bearish -> bad day."""
        with patch("data.india_indicators.fetch_india_vix") as mock_vix, \
             patch("data.india_indicators.fetch_fii_dii_data") as mock_fii:
            mock_vix.return_value = {"india_vix": 22.0}
            mock_fii.return_value = {"fii_derivative_net_cr": -8000.0, "fii_stance": "BEARISH (net short futures)"}
            regime = engine._fetch_market_regime()
            assert regime["bad_day"] is True
            assert regime["max_picks"] == 2

    def test_regime_not_bad_day_when_fii_neutral(self, engine):
        """VIX elevated but FII neutral -> not bad day."""
        with patch("data.india_indicators.fetch_india_vix") as mock_vix, \
             patch("data.india_indicators.fetch_fii_dii_data") as mock_fii:
            mock_vix.return_value = {"india_vix": 22.0}
            mock_fii.return_value = {"fii_derivative_net_cr": 1000.0, "fii_stance": "NEUTRAL"}
            regime = engine._fetch_market_regime()
            assert regime["bad_day"] is False

    def test_regime_handles_fetch_failure(self, engine):
        """If VIX/FII fetch fails, return safe defaults."""
        with patch("data.india_indicators.fetch_india_vix", side_effect=Exception("network")), \
             patch("data.india_indicators.fetch_fii_dii_data", side_effect=Exception("network")):
            regime = engine._fetch_market_regime()
            assert regime["vix"] is None
            assert regime["regime"] == "NORMAL"
            assert regime["score_adjustment"] == 0

    def test_regime_handles_none_vix(self, engine):
        """VIX returns None."""
        with patch("data.india_indicators.fetch_india_vix") as mock_vix, \
             patch("data.india_indicators.fetch_fii_dii_data") as mock_fii:
            mock_vix.return_value = None
            mock_fii.return_value = {"fii_derivative_net_cr": None, "fii_stance": "UNKNOWN"}
            regime = engine._fetch_market_regime()
            assert regime["vix"] is None
            assert regime["vix_level"] == "UNKNOWN"


# ===========================================================================
# Trend Determination (5+ tests)
# ===========================================================================

class TestTrend:
    """Test _determine_trend."""

    def test_uptrend(self, engine):
        assert engine._determine_trend({"price_vs_ema200": "above"}) == "UPTREND"

    def test_downtrend(self, engine):
        assert engine._determine_trend({"price_vs_ema200": "below"}) == "DOWNTREND"

    def test_no_data(self, engine):
        assert engine._determine_trend(None) == "N/A"

    def test_ema200_not_available(self, engine):
        assert engine._determine_trend({"price_vs_ema200": "N/A"}) == "N/A"

    def test_missing_key(self, engine):
        assert engine._determine_trend({}) == "N/A"


# ===========================================================================
# Entry Window (5+ tests)
# ===========================================================================

class TestEntryWindow:
    """Test _get_entry_window."""

    def test_no_window_for_hold(self, engine):
        assert engine._get_entry_window("HOLD") is None

    def test_no_window_for_sell(self, engine):
        assert engine._get_entry_window("SELL") is None

    def test_no_window_for_watch(self, engine):
        assert engine._get_entry_window("WATCH") is None

    def test_window_for_buy(self, engine):
        result = engine._get_entry_window("BUY")
        assert result is not None
        assert "9:45" in result

    def test_window_for_strong_buy(self, engine):
        result = engine._get_entry_window("STRONG BUY")
        assert result is not None
        assert "9:45" in result


# ===========================================================================
# Signal Filters (5+ tests)
# ===========================================================================

class TestSignalFilters:
    """Test _get_signal_filters transparency dict."""

    def test_all_filters_pass(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False, "low_volume": False}
        filters = engine._get_signal_filters(
            {"price_vs_ema200": "above", "volume_ratio": 1.5},
            {"vix_level": "NORMAL"},
        )
        assert filters["trend_ok"] is True
        assert filters["macd_ok"] is True
        assert filters["vix_ok"] is True
        assert filters["volume_ok"] is True

    def test_trend_filter_fails(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        filters = engine._get_signal_filters(
            {"price_vs_ema200": "below", "volume_ratio": 1.5},
            {"vix_level": "NORMAL"},
        )
        assert filters["trend_ok"] is False

    def test_vix_filter_fails(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        filters = engine._get_signal_filters(
            {"price_vs_ema200": "above", "volume_ratio": 1.5},
            {"vix_level": "HIGH"},
        )
        assert filters["vix_ok"] is False

    def test_macd_filter_fails(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": True}
        filters = engine._get_signal_filters(
            {"price_vs_ema200": "above", "volume_ratio": 1.5},
            {"vix_level": "NORMAL"},
        )
        assert filters["macd_ok"] is False

    def test_volume_filter_fails(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        filters = engine._get_signal_filters(
            {"price_vs_ema200": "above", "volume_ratio": 0.5},
            {"vix_level": "NORMAL"},
        )
        assert filters["volume_ok"] is False

    def test_no_data_filters_pass(self, engine):
        """Missing data should not block filters."""
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        filters = engine._get_signal_filters(None, None)
        assert filters["trend_ok"] is True  # N/A treated as pass
        assert filters["macd_ok"] is True
        assert filters["vix_ok"] is True

    def test_weekly_trend_filter_bearish(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        filters = engine._get_signal_filters(
            {"price_vs_ema200": "above", "volume_ratio": 1.5, "weekly_trend": "BEARISH"},
            {"vix_level": "NORMAL"},
        )
        assert filters["weekly_trend_ok"] is False
        assert filters["weekly_trend"] == "BEARISH"

    def test_weekly_trend_filter_bullish(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        filters = engine._get_signal_filters(
            {"price_vs_ema200": "above", "volume_ratio": 1.5, "weekly_trend": "BULLISH"},
            {"vix_level": "NORMAL"},
        )
        assert filters["weekly_trend_ok"] is True

    def test_weekly_trend_na_passes(self, engine):
        engine._tech_flags = {"rsi_oversold_macd_bearish": False}
        filters = engine._get_signal_filters(
            {"price_vs_ema200": "above", "volume_ratio": 1.5},
            {"vix_level": "NORMAL"},
        )
        assert filters["weekly_trend_ok"] is True


class TestWeeklyTrendSignal:
    """Test that bearish weekly trend blocks BUY signals."""

    def test_bearish_weekly_blocks_buy(self, engine):
        """Score qualifies for BUY but weekly trend is bearish -> WATCH."""
        tech_data = {"price_vs_ema200": "above", "weekly_trend": "BEARISH"}
        flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(8.0, 7, tech_data, {"vix_level": "NORMAL"}, flags)
        assert signal == "WATCH"

    def test_bullish_weekly_allows_buy(self, engine):
        """Score qualifies for BUY and weekly trend is bullish -> BUY."""
        tech_data = {"price_vs_ema200": "above", "weekly_trend": "BULLISH"}
        flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(8.0, 7, tech_data, {"vix_level": "NORMAL"}, flags)
        assert signal in ("BUY", "STRONG BUY")

    def test_weekly_na_allows_buy(self, engine):
        """N/A weekly trend should not block BUY."""
        tech_data = {"price_vs_ema200": "above", "weekly_trend": "N/A"}
        flags = {"rsi_oversold_macd_bearish": False}
        signal, _ = engine._determine_signal(8.0, 7, tech_data, {"vix_level": "NORMAL"}, flags)
        assert signal in ("BUY", "STRONG BUY")


# ===========================================================================
# Risk Levels (10+ tests)
# ===========================================================================

class TestRiskLevels:
    """Test _calculate_risk_levels with ATR-based stops."""

    def test_no_price_returns_empty(self, engine):
        result = engine._calculate_risk_levels(None, None, "BUY")
        assert result == {}

    def test_zero_price_returns_empty(self, engine):
        result = engine._calculate_risk_levels(0, None, "BUY")
        assert result == {}

    def test_buy_with_atr(self, engine):
        result = engine._calculate_risk_levels(100, 5.0, "BUY")
        assert result["entry_price"] == 100
        assert result["stop_loss"] is not None
        assert result["stop_loss"] < 100
        assert result["target_price"] is not None
        assert result["target_price"] > 100

    def test_sell_with_atr(self, engine):
        result = engine._calculate_risk_levels(100, 5.0, "SELL")
        assert result["entry_price"] == 100
        assert result["stop_loss"] is not None
        assert result["stop_loss"] > 100

    def test_hold_with_atr(self, engine):
        """HOLD still calculates levels (for informational purposes)."""
        result = engine._calculate_risk_levels(100, 5.0, "HOLD")
        assert "entry_price" in result

    def test_no_atr_uses_percentage(self, engine):
        result = engine._calculate_risk_levels(100, None, "BUY")
        assert result["entry_price"] == 100
        assert result["stop_loss"] is not None

    def test_risk_reward_ratio_present(self, engine):
        result = engine._calculate_risk_levels(100, 5.0, "BUY")
        assert result.get("risk_reward_ratio") is not None

    def test_position_size_present(self, engine):
        result = engine._calculate_risk_levels(100, 5.0, "BUY")
        assert result.get("position_size_percent") is not None

    def test_entry_price_rounded(self, engine):
        result = engine._calculate_risk_levels(123.456, 5.0, "BUY")
        assert result["entry_price"] == 123.46

    def test_large_price(self, engine):
        result = engine._calculate_risk_levels(5000, 100, "BUY")
        assert result["entry_price"] == 5000
        assert result["stop_loss"] < 5000

    def test_atr_stop_minimum_floor(self, engine):
        """ATR too small -> stop should be at least 1.5% away."""
        # ATR=0.1, 1.5*0.1=0.15 which is < 1.5% of 100 (1.5), so floor kicks in
        result = engine._calculate_risk_levels(100, 0.1, "BUY")
        assert result["stop_loss"] is not None
        distance_pct = abs(result["entry_price"] - result["stop_loss"]) / result["entry_price"] * 100
        assert distance_pct >= 1.4  # Allow tiny float tolerance

    def test_atr_stop_maximum_ceiling(self, engine):
        """ATR too large -> stop should be at most 5% away."""
        # ATR=50, 1.5*50=75 which is > 5% of 100 (5), so ceiling kicks in
        result = engine._calculate_risk_levels(100, 50, "BUY")
        assert result["stop_loss"] is not None
        distance_pct = abs(result["entry_price"] - result["stop_loss"]) / result["entry_price"] * 100
        assert distance_pct <= 5.1  # Allow tiny float tolerance

    def test_position_size_scaled_by_regime(self, engine):
        """VIX elevated -> position size halved."""
        regime_normal = {"position_scale": 1.0}
        regime_cautious = {"position_scale": 0.5}

        result_normal = engine._calculate_risk_levels(100, 5.0, "BUY", regime_normal)
        result_cautious = engine._calculate_risk_levels(100, 5.0, "BUY", regime_cautious)

        assert result_normal["position_size_percent"] is not None
        assert result_cautious["position_size_percent"] is not None
        assert result_cautious["position_size_percent"] == pytest.approx(
            result_normal["position_size_percent"] * 0.5, rel=0.01)


# ===========================================================================
# Integration Tests (10+ tests)
# ===========================================================================

MOCK_TECH = {
    "current_price": 2500.0,
    "rsi": 45.0,
    "macd_histogram": 0.5,
    "macd_line": 5.0,
    "macd_signal": 4.5,
    "volume_ratio": 2.5,
    "bb_lower": 2400.0,
    "bb_upper": 2600.0,
    "price_vs_ma50": "above",
    "price_vs_ma200": "above",
    "price_vs_ema200": "above",
    "ema50": 2450.0,
    "ema200": 2350.0,
    "ma50": 2400.0,
    "ma200": 2300.0,
    "atr": 50.0,
    "price_change_5d": 2.5,
}

MOCK_FUND = {
    "pe_ratio": 20.0,
    "revenue_growth": 0.15,
    "debt_to_equity": 80.0,
    "roe": 0.18,
    "company_name": "Test Corp",
}

MOCK_LIVE = {
    "last_price": 2500.0,
    "previous_close": 2475.0,
    "change": 25.0,
    "change_percent": 1.01,
    "source": "yfinance",
}

MOCK_NEWS = [
    {"title": "Test Corp reports strong growth", "description": "Revenue surges 15%", "source": "Test"},
]

MOCK_SENTIMENT = {"score": 0.4, "positive": 3, "negative": 0, "neutral": 1, "total": 4, "data_available": True}

MOCK_REGIME_NORMAL = {
    "vix": 15.0, "vix_level": "NORMAL", "regime": "NEUTRAL",
    "fii_net_cr": 1000.0, "fii_stance": "NEUTRAL",
    "position_scale": 1.0, "score_adjustment": 0,
    "bad_day": False, "max_picks": None, "reasons": [],
}

MOCK_REGIME_HIGH_VIX = {
    "vix": 28.0, "vix_level": "HIGH", "regime": "RISK-OFF",
    "fii_net_cr": -7000.0, "fii_stance": "BEARISH (net short futures)",
    "position_scale": 1.0, "score_adjustment": -1,
    "bad_day": True, "max_picks": 2,
    "reasons": ["VIX high", "FII bearish", "Bad day"],
}


class TestAnalyzeIntegration:
    """Test full analyze() with mocked data fetchers."""

    @patch("agents.python_engine.TradingEngine._fetch_market_regime", return_value=MOCK_REGIME_NORMAL)
    @patch("agents.python_engine.fetch_news", return_value=MOCK_NEWS)
    @patch("agents.python_engine.score_sentiment", return_value=MOCK_SENTIMENT)
    @patch("agents.python_engine.fetch_fundamentals", return_value=MOCK_FUND)
    @patch("agents.python_engine.fetch_live_price", return_value=MOCK_LIVE)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_analyze_returns_all_fields(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, mock_regime, engine):
        result = engine.analyze("TEST.NS")

        assert result["ticker"] == "TEST.NS"
        assert result["signal"] in ("BUY", "SELL", "HOLD", "WATCH", "STRONG BUY")
        assert isinstance(result["confidence"], int)
        assert 1 <= result["confidence"] <= 10
        assert 0 <= result["technical_score"] <= 10
        assert 0 <= result["fundamental_score"] <= 10
        assert 0 <= result["sentiment_score"] <= 10
        assert 0 <= result["total_score"] <= 10
        assert isinstance(result["technical_reasons"], list)
        assert isinstance(result["fundamental_reasons"], list)
        assert isinstance(result["sentiment_reasons"], list)
        # New fields
        assert result["trend"] in ("UPTREND", "DOWNTREND", "N/A")
        assert result["market_regime"] is not None
        assert result["signal_filters"] is not None

    @patch("agents.python_engine.TradingEngine._fetch_market_regime", return_value=MOCK_REGIME_NORMAL)
    @patch("agents.python_engine.fetch_news", return_value=MOCK_NEWS)
    @patch("agents.python_engine.score_sentiment", return_value=MOCK_SENTIMENT)
    @patch("agents.python_engine.fetch_fundamentals", return_value=MOCK_FUND)
    @patch("agents.python_engine.fetch_live_price", return_value=MOCK_LIVE)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_analyze_risk_levels_present(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, mock_regime, engine):
        result = engine.analyze("TEST.NS")
        assert result["entry_price"] is not None
        assert result["stop_loss"] is not None
        assert result["target_price"] is not None

    @patch("agents.python_engine.TradingEngine._fetch_market_regime", return_value=MOCK_REGIME_NORMAL)
    @patch("agents.python_engine.fetch_news", return_value=None)
    @patch("agents.python_engine.score_sentiment", return_value=None)
    @patch("agents.python_engine.fetch_fundamentals", return_value=None)
    @patch("agents.python_engine.fetch_live_price", return_value=MOCK_LIVE)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_analyze_handles_missing_news_and_fund(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, mock_regime, engine):
        result = engine.analyze("TEST.NS")
        assert result["signal"] in ("BUY", "SELL", "HOLD", "WATCH", "STRONG BUY")
        assert result["fundamental_score"] == 5
        assert result["sentiment_score"] == 5

    @patch("agents.python_engine.TradingEngine._fetch_market_regime", return_value=MOCK_REGIME_NORMAL)
    @patch("agents.python_engine.fetch_news", return_value=None)
    @patch("agents.python_engine.score_sentiment", return_value=None)
    @patch("agents.python_engine.fetch_fundamentals", return_value=None)
    @patch("agents.python_engine.fetch_live_price", return_value=None)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=None)
    def test_analyze_all_data_missing(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, mock_regime, engine):
        result = engine.analyze("NODATA.NS")
        assert result["signal"] == "HOLD"
        assert result["technical_score"] == 5
        assert result["fundamental_score"] == 5
        assert result["sentiment_score"] == 5

    @patch("agents.python_engine.TradingEngine._fetch_market_regime", return_value=MOCK_REGIME_NORMAL)
    @patch("agents.python_engine.fetch_news", return_value=None)
    @patch("agents.python_engine.score_sentiment", return_value=None)
    @patch("agents.python_engine.fetch_fundamentals", return_value=MOCK_FUND)
    @patch("agents.python_engine.fetch_live_price", return_value=MOCK_LIVE)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_analyze_company_name_from_fundamentals(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, mock_regime, engine):
        result = engine.analyze("TEST.NS")
        assert result["company_name"] == "Test Corp"

    @patch("agents.python_engine.TradingEngine._fetch_market_regime", return_value=MOCK_REGIME_HIGH_VIX)
    @patch("agents.python_engine.fetch_news", return_value=MOCK_NEWS)
    @patch("agents.python_engine.score_sentiment", return_value=MOCK_SENTIMENT)
    @patch("agents.python_engine.fetch_fundamentals", return_value=MOCK_FUND)
    @patch("agents.python_engine.fetch_live_price", return_value=MOCK_LIVE)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_analyze_high_vix_blocks_buy(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, mock_regime, engine):
        """High VIX should convert potential BUY to WATCH."""
        result = engine.analyze("TEST.NS")
        assert result["signal"] in ("WATCH", "HOLD")
        assert result["market_regime"]["bad_day"] is True

    @patch("agents.python_engine.TradingEngine._fetch_market_regime", return_value=MOCK_REGIME_NORMAL)
    @patch("agents.python_engine.fetch_news", return_value=MOCK_NEWS)
    @patch("agents.python_engine.score_sentiment", return_value=MOCK_SENTIMENT)
    @patch("agents.python_engine.fetch_fundamentals", return_value=MOCK_FUND)
    @patch("agents.python_engine.fetch_live_price", return_value=MOCK_LIVE)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_analyze_trend_field(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, mock_regime, engine):
        result = engine.analyze("TEST.NS")
        assert result["trend"] == "UPTREND"


class TestQuickScanIntegration:
    """Test quick_scan() with mocked data fetchers."""

    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_quick_scan_returns_all_fields(self, mock_tech, engine):
        result = engine.quick_scan("TEST.NS")
        assert result["ticker"] == "TEST.NS"
        assert "score" in result
        assert "signal" in result
        assert "current_price" in result
        assert "rsi" in result
        assert "reasons" in result
        assert "trend" in result
        assert "ema200" in result

    @patch("agents.python_engine.fetch_technical_indicators", return_value=None)
    def test_quick_scan_no_data(self, mock_tech, engine):
        result = engine.quick_scan("NODATA.NS")
        assert result["score"] == 0
        assert "error" in result

    @patch("agents.python_engine.fetch_technical_indicators", return_value={
        "current_price": 100, "rsi": 25, "macd_histogram": 0.5,
        "volume_ratio": 3.5, "price_vs_ma50": "above",
        "price_vs_ema200": "above",
    })
    def test_quick_scan_bullish_with_filters(self, mock_tech, engine):
        """High score + above EMA200 + MACD bullish -> BUY."""
        result = engine.quick_scan("BULL.NS")
        assert result["score"] > 5
        assert result["signal"] in ("BUY", "WATCH")  # Depends on exact score

    @patch("agents.python_engine.fetch_technical_indicators", return_value={
        "current_price": 100, "rsi": 80, "macd_histogram": -0.5,
        "volume_ratio": 0.3, "price_vs_ma50": "below",
        "price_vs_ema200": "below",
    })
    def test_quick_scan_bearish(self, mock_tech, engine):
        result = engine.quick_scan("BEAR.NS")
        assert result["score"] < 5

    @patch("agents.python_engine.fetch_technical_indicators", return_value={
        "current_price": 100, "rsi": 25, "macd_histogram": 0.5,
        "volume_ratio": 3.5, "price_vs_ma50": "above",
        "price_vs_ema200": "below",  # Below EMA200 -> WATCH not BUY
    })
    def test_quick_scan_high_score_below_ema200_gives_watch(self, mock_tech, engine):
        """High tech score but below EMA200 -> WATCH."""
        result = engine.quick_scan("DOWNTREND.NS")
        assert result["signal"] == "WATCH"

    @patch("agents.python_engine.fetch_technical_indicators", return_value={
        "current_price": 100, "rsi": 25, "macd_histogram": -0.5,
        "volume_ratio": 3.5, "price_vs_ma50": "above",
        "price_vs_ema200": "above",  # Above EMA200 but MACD bearish
    })
    def test_quick_scan_high_score_macd_bearish_gives_watch(self, mock_tech, engine):
        """High tech score but MACD bearish -> WATCH."""
        result = engine.quick_scan("CONFLICT.NS")
        # Score: 5 + 3(rsi) - 2(macd) + 2(vol) = 8, but macd_bearish -> WATCH
        assert result["signal"] == "WATCH"


# ===========================================================================
# Support/Resistance (5+ tests)
# ===========================================================================

class TestSupportResistance:
    """Test _find_support_resistance from MAs + BB bands."""

    def test_none_tech(self, engine):
        support, resistance = engine._find_support_resistance(None)
        assert support is None
        assert resistance is None

    def test_no_price(self, engine):
        support, resistance = engine._find_support_resistance({})
        assert support is None
        assert resistance is None

    def test_ma_based_support(self, engine):
        support, resistance = engine._find_support_resistance({
            "current_price": 100, "ma50": 95, "ma200": 90,
            "bb_lower": 92, "bb_upper": 108,
        })
        assert support is not None
        assert support < 100

    def test_ma_based_resistance(self, engine):
        support, resistance = engine._find_support_resistance({
            "current_price": 100, "ma50": 105, "ma200": 110,
            "bb_lower": 92, "bb_upper": 108,
        })
        assert resistance is not None
        assert resistance > 100

    def test_all_below_price_gives_support_only(self, engine):
        support, resistance = engine._find_support_resistance({
            "current_price": 200, "ma50": 190, "ma200": 180,
            "bb_lower": 185, "bb_upper": 195,
        })
        assert support is not None
        assert resistance is None  # all levels below price

    def test_all_above_price_gives_resistance_only(self, engine):
        support, resistance = engine._find_support_resistance({
            "current_price": 100, "ma50": 110, "ma200": 120,
            "bb_lower": 105, "bb_upper": 130,
        })
        assert resistance is not None
        assert support is None  # all levels above price

    def test_support_is_highest_below(self, engine):
        """Support should be the highest level below current price."""
        support, _ = engine._find_support_resistance({
            "current_price": 100, "ma50": 95, "ma200": 85, "bb_lower": 90,
        })
        assert support == 95.0  # MA50 is closest below


# ===========================================================================
# Engine Weight Config Tests
# ===========================================================================

class TestEngineWeights:
    """Test that engine weights work correctly with config values."""

    def test_weights_sum_to_1(self):
        from config import ENGINE_WEIGHT_TECHNICAL, ENGINE_WEIGHT_FUNDAMENTAL, ENGINE_WEIGHT_SENTIMENT
        total = ENGINE_WEIGHT_TECHNICAL + ENGINE_WEIGHT_FUNDAMENTAL + ENGINE_WEIGHT_SENTIMENT
        assert total == pytest.approx(1.0)

    def test_technical_weight_dominates(self, engine):
        """With tech=10, fund=0, sent=0, total should be 5.0 (0.5*10)."""
        total = engine._calculate_total_score(10, 0, 0)
        assert total == pytest.approx(5.0)

    def test_equal_scores_give_same_total(self, engine):
        total = engine._calculate_total_score(7, 7, 7)
        assert total == pytest.approx(7.0)
