"""
Comprehensive tests for the Python scoring engine.
100+ tests covering technical, fundamental, sentiment scoring,
signal/confidence determination, risk levels, integration, and support/resistance.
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
        score, reasons = engine._calculate_technical_score(None)
        assert score == 5
        assert "No technical data" in reasons[0]

    def test_empty_tech_returns_5(self, engine):
        score, reasons = engine._calculate_technical_score({})
        assert score == 5

    # --- RSI ---
    def test_rsi_oversold_below_30(self, engine):
        score, reasons = engine._calculate_technical_score({"rsi": 25})
        assert score == 8  # 5 + 3
        assert any("oversold" in r for r in reasons)

    def test_rsi_low_30_to_40(self, engine):
        score, reasons = engine._calculate_technical_score({"rsi": 35})
        assert score == 6  # 5 + 1
        assert any("low" in r.lower() for r in reasons)

    def test_rsi_overbought_above_70(self, engine):
        score, reasons = engine._calculate_technical_score({"rsi": 75})
        assert score == 2  # 5 - 3
        assert any("overbought" in r for r in reasons)

    def test_rsi_elevated_60_to_70(self, engine):
        score, reasons = engine._calculate_technical_score({"rsi": 65})
        assert score == 4  # 5 - 1
        assert any("elevated" in r.lower() for r in reasons)

    def test_rsi_neutral_no_change(self, engine):
        score, _ = engine._calculate_technical_score({"rsi": 50})
        assert score == 5

    def test_rsi_exactly_30(self, engine):
        """RSI=30 should be in the 30-40 range, +1."""
        score, _ = engine._calculate_technical_score({"rsi": 30})
        assert score == 6

    def test_rsi_exactly_70(self, engine):
        """RSI=70 should be in the 60-70 range, -1."""
        score, _ = engine._calculate_technical_score({"rsi": 70})
        assert score == 4

    def test_rsi_none_no_effect(self, engine):
        score, _ = engine._calculate_technical_score({"rsi": None})
        assert score == 5

    # --- MACD ---
    def test_macd_bullish(self, engine):
        score, reasons = engine._calculate_technical_score({"macd_histogram": 0.5})
        assert score == 7  # 5 + 2
        assert any("MACD bullish" in r for r in reasons)

    def test_macd_bearish(self, engine):
        score, reasons = engine._calculate_technical_score({"macd_histogram": -0.3})
        assert score == 3  # 5 - 2
        assert any("MACD bearish" in r for r in reasons)

    def test_macd_zero_is_bearish(self, engine):
        """MACD histogram exactly 0 → not > 0, so bearish branch."""
        score, _ = engine._calculate_technical_score({"macd_histogram": 0})
        assert score == 3

    def test_macd_none_no_effect(self, engine):
        score, _ = engine._calculate_technical_score({"macd_histogram": None})
        assert score == 5

    # --- Volume ---
    def test_volume_spike_above_3x(self, engine):
        score, reasons = engine._calculate_technical_score({"volume_ratio": 3.5})
        assert score == 7  # 5 + 2
        assert any("spike" in r.lower() for r in reasons)

    def test_volume_high_above_2x(self, engine):
        score, reasons = engine._calculate_technical_score({"volume_ratio": 2.5})
        assert score == 6  # 5 + 1
        assert any("volume" in r.lower() for r in reasons)

    def test_volume_low_below_05x(self, engine):
        score, reasons = engine._calculate_technical_score({"volume_ratio": 0.3})
        assert score == 4  # 5 - 1
        assert any("Low volume" in r for r in reasons)

    def test_volume_normal_no_effect(self, engine):
        score, _ = engine._calculate_technical_score({"volume_ratio": 1.5})
        assert score == 5

    def test_volume_none_no_effect(self, engine):
        score, _ = engine._calculate_technical_score({"volume_ratio": None})
        assert score == 5

    # --- Bollinger Bands ---
    def test_below_lower_bb(self, engine):
        score, reasons = engine._calculate_technical_score({
            "current_price": 100, "bb_lower": 105, "bb_upper": 120
        })
        assert score == 7  # 5 + 2
        assert any("Below lower BB" in r for r in reasons)

    def test_above_upper_bb(self, engine):
        score, reasons = engine._calculate_technical_score({
            "current_price": 125, "bb_lower": 100, "bb_upper": 120
        })
        assert score == 3  # 5 - 2
        assert any("Above upper BB" in r for r in reasons)

    def test_within_bb_no_effect(self, engine):
        score, _ = engine._calculate_technical_score({
            "current_price": 110, "bb_lower": 100, "bb_upper": 120
        })
        assert score == 5

    # --- Moving Averages ---
    def test_above_ma50_and_ma200(self, engine):
        score, reasons = engine._calculate_technical_score({
            "price_vs_ma50": "above", "price_vs_ma200": "above"
        })
        assert score == 6  # 5 + 1
        assert any("MA50 & MA200" in r for r in reasons)

    def test_below_ma50_and_ma200(self, engine):
        score, reasons = engine._calculate_technical_score({
            "price_vs_ma50": "below", "price_vs_ma200": "below"
        })
        assert score == 4  # 5 - 1
        assert any("Below" in r and "MA" in r for r in reasons)

    def test_mixed_ma_no_effect(self, engine):
        score, _ = engine._calculate_technical_score({
            "price_vs_ma50": "above", "price_vs_ma200": "below"
        })
        assert score == 5

    # --- Clamping ---
    def test_clamp_at_10(self, engine):
        """All bullish indicators should clamp at 10."""
        score, _ = engine._calculate_technical_score({
            "rsi": 20, "macd_histogram": 1.0, "volume_ratio": 4.0,
            "current_price": 90, "bb_lower": 95,
            "price_vs_ma50": "above", "price_vs_ma200": "above",
        })
        assert score == 10

    def test_clamp_at_0(self, engine):
        """All bearish indicators should clamp at 0."""
        score, _ = engine._calculate_technical_score({
            "rsi": 80, "macd_histogram": -1.0, "volume_ratio": 0.2,
            "current_price": 130, "bb_upper": 120,
            "price_vs_ma50": "below", "price_vs_ma200": "below",
        })
        assert score == 0

    # --- Combinations ---
    def test_rsi_oversold_macd_bullish(self, engine):
        score, _ = engine._calculate_technical_score({"rsi": 25, "macd_histogram": 0.5})
        assert score == 10  # 5 + 3 + 2 = 10

    def test_rsi_overbought_macd_bearish(self, engine):
        score, _ = engine._calculate_technical_score({"rsi": 75, "macd_histogram": -0.5})
        assert score == 0  # 5 - 3 - 2 = 0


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
        assert score == 10  # 5 + 3 + 2 + 2 + 2 = 14 → clamp 10

    def test_all_bearish_fundamentals(self, engine):
        score, _ = engine._calculate_fundamental_score({
            "pe_ratio": 60, "revenue_growth": -0.10,
            "debt_to_equity": 300, "roe": 0.02,
        })
        assert score == 0  # 5 - 3 - 2 - 2 - 2 = -4 → clamp 0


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
# Signal + Confidence (15+ tests)
# ===========================================================================

class TestSignalAndConfidence:
    """Test _determine_signal and _calculate_total_score."""

    def test_buy_signal(self, engine):
        signal, _ = engine._determine_signal(7.5, 7)
        assert signal == "BUY"

    def test_sell_signal(self, engine):
        signal, _ = engine._determine_signal(2.5, 3)
        assert signal == "SELL"

    def test_hold_when_total_high_but_tech_low(self, engine):
        """total=7 but tech=5 → HOLD (tech<6)."""
        signal, _ = engine._determine_signal(7, 5)
        assert signal == "HOLD"

    def test_hold_when_total_low_but_tech_high(self, engine):
        """total=3 but tech=5 → HOLD (tech>4)."""
        signal, _ = engine._determine_signal(3, 5)
        assert signal == "HOLD"

    def test_hold_in_middle(self, engine):
        signal, _ = engine._determine_signal(5, 5)
        assert signal == "HOLD"

    def test_buy_threshold_exact(self, engine):
        """total=7 AND tech=6 → BUY."""
        signal, _ = engine._determine_signal(7, 6)
        assert signal == "BUY"

    def test_sell_threshold_exact(self, engine):
        """total=3 AND tech=4 → SELL."""
        signal, _ = engine._determine_signal(3, 4)
        assert signal == "SELL"

    def test_just_below_buy(self, engine):
        """total=6.9, tech=6 → HOLD."""
        signal, _ = engine._determine_signal(6.9, 6)
        assert signal == "HOLD"

    def test_just_above_sell(self, engine):
        """total=3.1, tech=4 → HOLD."""
        signal, _ = engine._determine_signal(3.1, 4)
        assert signal == "HOLD"

    # --- Confidence (int 1-10, based on distance from neutral 5) ---
    def test_high_confidence_when_total_high(self, engine):
        _, confidence = engine._determine_signal(8.5, 8)
        assert isinstance(confidence, int)
        assert confidence == 7  # distance=3.5, round(3.5*2)=7

    def test_high_confidence_when_total_low(self, engine):
        _, confidence = engine._determine_signal(1.5, 2)
        assert isinstance(confidence, int)
        assert confidence == 7  # distance=3.5, round(3.5*2)=7

    def test_medium_confidence_buy_range(self, engine):
        _, confidence = engine._determine_signal(7, 7)
        assert isinstance(confidence, int)
        assert confidence == 4  # distance=2, round(2*2)=4

    def test_medium_confidence_sell_range(self, engine):
        _, confidence = engine._determine_signal(3, 3)
        assert isinstance(confidence, int)
        assert confidence == 4  # distance=2, round(2*2)=4

    def test_low_confidence_middle(self, engine):
        _, confidence = engine._determine_signal(5, 5)
        assert isinstance(confidence, int)
        assert confidence == 1  # distance=0, clamped to 1

    def test_max_confidence_extreme(self, engine):
        _, confidence = engine._determine_signal(10, 10)
        assert confidence == 10  # distance=5, round(5*2)=10

    def test_confidence_always_int(self, engine):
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
# Risk Levels (10+ tests)
# ===========================================================================

class TestRiskLevels:
    """Test _calculate_risk_levels delegates to risk_manager correctly."""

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


# ===========================================================================
# Integration Tests (10+ tests)
# ===========================================================================

MOCK_TECH = {
    "current_price": 2500.0,
    "rsi": 45.0,
    "macd_histogram": 0.5,
    "volume_ratio": 2.5,
    "bb_lower": 2400.0,
    "bb_upper": 2600.0,
    "price_vs_ma50": "above",
    "price_vs_ma200": "above",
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


class TestAnalyzeIntegration:
    """Test full analyze() with mocked data fetchers."""

    @patch("agents.python_engine.fetch_news", return_value=MOCK_NEWS)
    @patch("agents.python_engine.score_sentiment", return_value=MOCK_SENTIMENT)
    @patch("agents.python_engine.fetch_fundamentals", return_value=MOCK_FUND)
    @patch("agents.python_engine.fetch_live_price", return_value=MOCK_LIVE)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_analyze_returns_all_fields(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, engine):
        result = engine.analyze("TEST.NS")

        assert result["ticker"] == "TEST.NS"
        assert result["signal"] in ("BUY", "SELL", "HOLD")
        assert isinstance(result["confidence"], int)
        assert 1 <= result["confidence"] <= 10
        assert 0 <= result["technical_score"] <= 10
        assert 0 <= result["fundamental_score"] <= 10
        assert 0 <= result["sentiment_score"] <= 10
        assert 0 <= result["total_score"] <= 10
        assert isinstance(result["technical_reasons"], list)
        assert isinstance(result["fundamental_reasons"], list)
        assert isinstance(result["sentiment_reasons"], list)

    @patch("agents.python_engine.fetch_news", return_value=MOCK_NEWS)
    @patch("agents.python_engine.score_sentiment", return_value=MOCK_SENTIMENT)
    @patch("agents.python_engine.fetch_fundamentals", return_value=MOCK_FUND)
    @patch("agents.python_engine.fetch_live_price", return_value=MOCK_LIVE)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_analyze_risk_levels_present(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, engine):
        result = engine.analyze("TEST.NS")
        assert result["entry_price"] is not None
        assert result["stop_loss"] is not None
        assert result["target_price"] is not None

    @patch("agents.python_engine.fetch_news", return_value=None)
    @patch("agents.python_engine.score_sentiment", return_value=None)
    @patch("agents.python_engine.fetch_fundamentals", return_value=None)
    @patch("agents.python_engine.fetch_live_price", return_value=MOCK_LIVE)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_analyze_handles_missing_news_and_fund(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, engine):
        result = engine.analyze("TEST.NS")
        assert result["signal"] in ("BUY", "SELL", "HOLD")
        assert result["fundamental_score"] == 5
        assert result["sentiment_score"] == 5

    @patch("agents.python_engine.fetch_news", return_value=None)
    @patch("agents.python_engine.score_sentiment", return_value=None)
    @patch("agents.python_engine.fetch_fundamentals", return_value=None)
    @patch("agents.python_engine.fetch_live_price", return_value=None)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=None)
    def test_analyze_all_data_missing(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, engine):
        result = engine.analyze("NODATA.NS")
        assert result["signal"] == "HOLD"
        assert result["technical_score"] == 5
        assert result["fundamental_score"] == 5
        assert result["sentiment_score"] == 5

    @patch("agents.python_engine.fetch_news", return_value=None)
    @patch("agents.python_engine.score_sentiment", return_value=None)
    @patch("agents.python_engine.fetch_fundamentals", return_value=MOCK_FUND)
    @patch("agents.python_engine.fetch_live_price", return_value=MOCK_LIVE)
    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_analyze_company_name_from_fundamentals(self, mock_tech, mock_live, mock_fund, mock_sent, mock_news, engine):
        result = engine.analyze("TEST.NS")
        assert result["company_name"] == "Test Corp"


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

    @patch("agents.python_engine.fetch_technical_indicators", return_value=None)
    def test_quick_scan_no_data(self, mock_tech, engine):
        result = engine.quick_scan("NODATA.NS")
        assert result["score"] == 0
        assert "error" in result

    @patch("agents.python_engine.fetch_technical_indicators", return_value={
        "current_price": 100, "rsi": 25, "macd_histogram": 0.5,
        "volume_ratio": 3.5, "price_vs_ma50": "above",
    })
    def test_quick_scan_bullish(self, mock_tech, engine):
        result = engine.quick_scan("BULL.NS")
        assert result["score"] > 5

    @patch("agents.python_engine.fetch_technical_indicators", return_value={
        "current_price": 100, "rsi": 80, "macd_histogram": -0.5,
        "volume_ratio": 0.3, "price_vs_ma50": "below",
    })
    def test_quick_scan_bearish(self, mock_tech, engine):
        result = engine.quick_scan("BEAR.NS")
        assert result["score"] < 5

    @patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH)
    def test_quick_scan_signal_matches_score(self, mock_tech, engine):
        result = engine.quick_scan("TEST.NS")
        if result["score"] >= 7:
            assert result["signal"] == "BUY"
        elif result["score"] <= 3:
            assert result["signal"] == "SELL"
        else:
            assert result["signal"] == "HOLD"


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
