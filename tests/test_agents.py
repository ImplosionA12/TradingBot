"""
Tests for the 5 focused Claude agents.
Tests data slicing, prompt building, error handling, and verifier rules.
All Claude API calls are mocked.
"""
import sys
import os
import pytest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# --- Shared mock engine data ---

MOCK_ENGINE_DATA = {
    "ticker": "RELIANCE.NS",
    "company_name": "Reliance Industries",
    "live_price": {"last_price": 2500, "change_percent": 1.5, "source": "yfinance"},
    "signal": "BUY",
    "confidence": 5,
    "total_score": 7.5,
    "technical_score": 8,
    "technical_reasons": ["RSI oversold (28)", "MACD bullish"],
    "fundamental_score": 6,
    "fundamental_reasons": ["Good revenue growth (15%)"],
    "sentiment_score": 7,
    "sentiment_reasons": ["Strong positive sentiment (+0.40)"],
    "news_sentiment": {"score": 0.4, "data_available": True, "positive": 3, "negative": 1,
                       "neutral": 2, "total": 6},
    "news_headlines": [
        {"title": "Reliance beats Q3 estimates", "published_at": "2026-03-20", "source": "ET"},
        {"title": "Jio adds 10M subscribers", "published_at": "2026-03-19", "source": "Moneycontrol"},
    ],
    "support": 2400,
    "resistance": 2600,
    "entry_price": 2500,
    "stop_loss": 2425,
    "target_price": 2650,
    "risk_reward_ratio": 2.0,
    "position_size_percent": 10,
    "technicals_raw": {
        "rsi": 28, "macd_histogram": 0.5, "macd_line": 5.2, "macd_signal": 4.7,
        "atr": 35, "current_price": 2500, "volume_ratio": 2.5,
        "price_vs_ma50": "above", "price_vs_ma200": "above", "ma50_vs_ma200": "above",
        "ma20": 2480, "ma50": 2450, "ma100": 2420, "ma200": 2350,
        "bb_lower": 2380, "bb_middle": 2470, "bb_upper": 2560,
        "current_volume": 5000000, "avg_volume_20": 2000000,
        "price_change_5d": 3.2, "price_change_20d": 5.5,
    },
    "fundamentals_raw": {
        "pe_ratio": 20, "forward_pe": 18, "pb_ratio": 2.5, "eps": 125,
        "forward_eps": 139, "revenue": 500000000000, "revenue_growth": 0.15,
        "profit_margins": 0.12, "operating_margins": 0.18,
        "debt_to_equity": 80, "current_ratio": 1.5,
        "roe": 0.18, "roa": 0.08, "free_cashflow": 50000000000,
        "market_cap": 17000000000000, "dividend_yield": 0.008,
        "book_value": 1000, "beta": 1.1,
        "sector": "Energy", "industry": "Oil & Gas",
        "fifty_two_week_high": 2700, "fifty_two_week_low": 2100,
        "company_name": "Reliance Industries",
    },
}

MOCK_MACRO = {
    "repo_rate": 6.5, "inflation_cpi_yoy": 4.8,
    "us_10y_yield": 4.2, "usd_inr": 83.5,
}

MOCK_INDIA_INDICATORS = {
    "india_vix": {"india_vix": 14.5, "vix_change": -2.1, "interpretation": "Low volatility"},
    "fii_dii": {"fii_net_value": "Net Long 50,000 contracts", "dii_net_value": "Net Long 30,000 contracts", "fii_stance": "BULLISH (net long futures)", "fii_derivative_net_cr": 1500},
    "market_breadth": {"breadth": "POSITIVE", "advance_decline_ratio": 1.8,
                       "advances": 1200, "declines": 650},
}


# === Technical Agent Tests ===

class TestTechnicalAgent:

    def test_data_slice_contains_key_indicators(self):
        from agents.technical import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "RSI(14): 28" in data
        assert "MACD Histogram: 0.5" in data
        assert "Volume Ratio: 2.5" in data
        assert "price_vs_ma50: above" in data
        assert "Support: 2400" in data
        assert "Python Tech Score: 8/10" in data

    def test_data_slice_includes_price(self):
        from agents.technical import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "Current Price: 2500" in data

    def test_data_slice_no_fundamentals(self):
        from agents.technical import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "P/E" not in data
        assert "Revenue" not in data
        assert "ROE" not in data

    def test_data_slice_no_news(self):
        from agents.technical import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "headline" not in data.lower()
        assert "sentiment" not in data.lower() or "Sentiment" not in data

    def test_data_slice_handles_missing_tech(self):
        from agents.technical import _build_data_slice
        minimal = {"ticker": "TEST.NS", "technicals_raw": None, "live_price": None}
        data = _build_data_slice(minimal)
        assert "TEST.NS" in data

    def test_data_slice_includes_bollinger_bands(self):
        from agents.technical import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "bb_lower: 2380" in data
        assert "bb_upper: 2560" in data

    def test_data_slice_includes_moving_averages(self):
        from agents.technical import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "MA50: 2450" in data
        assert "MA200: 2350" in data

    def test_data_slice_includes_engine_reasons(self):
        from agents.technical import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "RSI oversold (28)" in data
        assert "MACD bullish" in data

    @patch("agents.technical.call_claude_with_retry")
    def test_analyze_calls_claude(self, mock_call):
        mock_call.return_value = {
            "signal": "BUY", "confidence_score": 8, "reasoning": "Strong momentum",
            "trend_direction": "BULLISH", "stop_loss_level": 2425,
            "agent": "technical", "is_error": False,
        }
        from agents.technical import analyze
        result = analyze(MOCK_ENGINE_DATA)
        assert result["signal"] == "BUY"
        mock_call.assert_called_once()
        args = mock_call.call_args
        assert args[1]["agent_name"] == "technical"
        assert args[1]["tool_schema"] is not None

    @patch("agents.technical.call_claude_with_retry")
    def test_analyze_returns_error_result(self, mock_call):
        mock_call.return_value = {
            "signal": "HOLD", "confidence_score": 0,
            "agent": "technical", "is_error": True, "error": "API failed",
        }
        from agents.technical import analyze
        result = analyze(MOCK_ENGINE_DATA)
        assert result["is_error"] is True


# === Fundamental Agent Tests ===

class TestFundamentalAgent:

    def test_data_slice_contains_valuation(self):
        from agents.fundamental import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "P/E (trailing): 20" in data
        assert "P/E (forward): 18" in data
        assert "EPS: 125" in data

    def test_data_slice_contains_growth(self):
        from agents.fundamental import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "Revenue Growth: 15.0%" in data

    def test_data_slice_contains_balance_sheet(self):
        from agents.fundamental import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "D/E Ratio (%): 80" in data
        assert "Current Ratio: 1.5" in data

    def test_data_slice_contains_profitability(self):
        from agents.fundamental import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "ROE:" in data
        assert "Profit Margin:" in data

    def test_data_slice_no_technicals(self):
        from agents.fundamental import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "RSI" not in data
        assert "MACD" not in data
        assert "Bollinger" not in data

    def test_data_slice_no_news(self):
        from agents.fundamental import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "headline" not in data.lower()

    def test_data_slice_includes_engine_score(self):
        from agents.fundamental import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "Python Fund Score: 6/10" in data

    def test_data_slice_handles_missing_fundamentals(self):
        from agents.fundamental import _build_data_slice
        minimal = {"ticker": "TEST.NS", "company_name": "Test", "fundamentals_raw": None}
        data = _build_data_slice(minimal)
        assert "TEST.NS" in data

    @patch("agents.fundamental.call_claude_with_retry")
    def test_analyze_calls_claude(self, mock_call):
        mock_call.return_value = {
            "signal": "BUY", "confidence_score": 7, "reasoning": "Fair value",
            "pe_vs_sector": "UNDERVALUED", "debt_health": "HEALTHY",
            "agent": "fundamental", "is_error": False,
        }
        from agents.fundamental import analyze
        result = analyze(MOCK_ENGINE_DATA)
        assert result["signal"] == "BUY"
        mock_call.assert_called_once()

    def test_data_slice_includes_52w_range(self):
        from agents.fundamental import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "52W High: 2700" in data
        assert "52W Low: 2100" in data


# === Sentiment Agent Tests ===

class TestSentimentAgent:

    def test_data_slice_contains_sentiment_score(self):
        from agents.sentiment import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "Sentiment Score: +0.40" in data

    def test_data_slice_contains_article_counts(self):
        from agents.sentiment import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "Positive articles: 3" in data
        assert "Negative articles: 1" in data
        assert "Total articles: 6" in data

    def test_data_slice_contains_headlines(self):
        from agents.sentiment import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "Reliance beats Q3 estimates" in data
        assert "Jio adds 10M subscribers" in data

    def test_data_slice_contains_volume_context(self):
        from agents.sentiment import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "Volume Ratio: 2.5x" in data

    def test_data_slice_contains_market_indicators(self):
        from agents.sentiment import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA, MOCK_INDIA_INDICATORS)
        assert "India VIX: 14.5" in data
        assert "FII Stance:" in data
        assert "Market Breadth: POSITIVE" in data

    def test_data_slice_no_fundamentals(self):
        from agents.sentiment import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "P/E" not in data
        assert "ROE" not in data

    def test_data_slice_no_technical_indicators(self):
        from agents.sentiment import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "RSI" not in data
        assert "MACD" not in data
        assert "Bollinger" not in data

    def test_data_slice_handles_no_sentiment(self):
        from agents.sentiment import _build_data_slice
        minimal = {"ticker": "TEST.NS", "company_name": "Test",
                    "news_sentiment": None, "news_headlines": None,
                    "technicals_raw": {}}
        data = _build_data_slice(minimal)
        assert "No data available" in data

    def test_data_slice_handles_no_india_indicators(self):
        from agents.sentiment import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA, None)
        assert "RELIANCE.NS" in data

    @patch("agents.sentiment.call_claude_with_retry")
    def test_analyze_passes_india_indicators(self, mock_call):
        mock_call.return_value = {
            "signal": "BUY", "confidence_score": 7, "reasoning": "Positive",
            "overall_sentiment": "POSITIVE", "agent": "sentiment", "is_error": False,
        }
        from agents.sentiment import analyze
        result = analyze(MOCK_ENGINE_DATA, MOCK_INDIA_INDICATORS)
        assert result["signal"] == "BUY"
        # Verify the prompt includes VIX data
        user_prompt = mock_call.call_args[1]["user_prompt"]
        assert "VIX" in user_prompt


# === Risk Agent Tests ===

class TestRiskAgent:

    def test_data_slice_contains_trade_levels(self):
        from agents.risk import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "Entry Price: 2500" in data
        assert "Stop Loss: 2425" in data
        assert "Target Price: 2650" in data
        assert "Risk/Reward Ratio: 2.0" in data

    def test_data_slice_contains_atr(self):
        from agents.risk import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "ATR(14): 35" in data
        assert "ATR as % of price:" in data

    def test_data_slice_contains_stop_distance_in_atrs(self):
        from agents.risk import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "Stop distance in ATRs:" in data

    def test_data_slice_contains_macro(self):
        from agents.risk import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA, MOCK_MACRO)
        assert "RBI Repo Rate (%): 6.5" in data
        assert "US 10Y Yield (%): 4.2" in data
        assert "USD/INR: 83.5" in data

    def test_data_slice_contains_vix(self):
        from agents.risk import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA, None, MOCK_INDIA_INDICATORS)
        assert "India VIX: 14.5" in data

    def test_data_slice_contains_52w_context(self):
        from agents.risk import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "52W High: 2700" in data
        assert "from high" in data

    def test_data_slice_contains_engine_signal(self):
        from agents.risk import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "Python Signal: BUY" in data
        assert "Python Total Score: 7.5/10" in data

    def test_data_slice_no_news(self):
        from agents.risk import _build_data_slice
        data = _build_data_slice(MOCK_ENGINE_DATA)
        assert "headline" not in data.lower()

    def test_data_slice_handles_no_trade_levels(self):
        from agents.risk import _build_data_slice
        minimal = {"ticker": "TEST.NS", "live_price": {"last_price": 100},
                    "technicals_raw": {}, "fundamentals_raw": {},
                    "signal": "HOLD", "total_score": 5}
        data = _build_data_slice(minimal)
        assert "TEST.NS" in data

    @patch("agents.risk.call_claude_with_retry")
    def test_analyze_passes_macro_and_india(self, mock_call):
        mock_call.return_value = {
            "signal": "BUY", "confidence_score": 6, "reasoning": "OK risk",
            "risk_category": "MODERATE", "overall_risk_level": 4,
            "agent": "risk", "is_error": False,
        }
        from agents.risk import analyze
        result = analyze(MOCK_ENGINE_DATA, MOCK_MACRO, MOCK_INDIA_INDICATORS)
        assert result["signal"] == "BUY"
        user_prompt = mock_call.call_args[1]["user_prompt"]
        assert "Repo Rate" in user_prompt
        assert "VIX" in user_prompt


# === Verifier Agent Tests ===

class TestVerifierAgent:

    def _make_agent(self, signal="BUY", conf=7, error=False, **kwargs):
        result = {
            "signal": signal, "confidence_score": conf,
            "reasoning": f"{signal} signal", "is_error": error,
            "agent": "test",
        }
        result.update(kwargs)
        return result

    def test_build_verifier_input_contains_all_agents(self):
        from agents.verifier import _build_verifier_input
        tech = self._make_agent("BUY", 8, trend_direction="BULLISH")
        fund = self._make_agent("BUY", 7, pe_vs_sector="FAIR")
        sent = self._make_agent("BUY", 7, overall_sentiment="POSITIVE")
        risk = self._make_agent("BUY", 6, risk_category="MODERATE", overall_risk_level=4)

        text = _build_verifier_input(MOCK_ENGINE_DATA, tech, fund, sent, risk)
        assert "TECHNICAL AGENT" in text
        assert "FUNDAMENTAL AGENT" in text
        assert "SENTIMENT AGENT" in text
        assert "RISK AGENT" in text
        assert "CONSENSUS SUMMARY" in text
        assert "BUY votes: 4/4" in text

    def test_build_verifier_input_shows_consensus(self):
        from agents.verifier import _build_verifier_input
        tech = self._make_agent("BUY", 8)
        fund = self._make_agent("HOLD", 5)
        sent = self._make_agent("BUY", 7)
        risk = self._make_agent("BUY", 6, risk_category="MODERATE")

        text = _build_verifier_input(MOCK_ENGINE_DATA, tech, fund, sent, risk)
        assert "BUY votes: 3/4" in text
        assert "BUY eligible" in text

    def test_build_verifier_input_no_consensus(self):
        from agents.verifier import _build_verifier_input
        tech = self._make_agent("BUY", 8)
        fund = self._make_agent("HOLD", 5)
        sent = self._make_agent("SELL", 3)
        risk = self._make_agent("HOLD", 5, risk_category="HIGH")

        text = _build_verifier_input(MOCK_ENGINE_DATA, tech, fund, sent, risk)
        assert "BUY votes: 1/4" in text
        assert "HOLD" in text

    def test_build_verifier_input_risk_blocks(self):
        from agents.verifier import _build_verifier_input
        tech = self._make_agent("BUY", 8)
        fund = self._make_agent("BUY", 7)
        sent = self._make_agent("BUY", 7)
        risk = self._make_agent("SELL", 2, risk_category="EXTREME")

        text = _build_verifier_input(MOCK_ENGINE_DATA, tech, fund, sent, risk)
        assert "EXTREME" in text

    def test_build_verifier_input_handles_error_agent(self):
        from agents.verifier import _build_verifier_input
        tech = self._make_agent("HOLD", 0, error=True)
        fund = self._make_agent("BUY", 7)
        sent = self._make_agent("BUY", 7)
        risk = self._make_agent("BUY", 6, risk_category="MODERATE")

        text = _build_verifier_input(MOCK_ENGINE_DATA, tech, fund, sent, risk)
        assert "ERROR" in text

    def test_build_verifier_input_contains_trade_levels(self):
        from agents.verifier import _build_verifier_input
        tech = self._make_agent("BUY")
        fund = self._make_agent("BUY")
        sent = self._make_agent("BUY")
        risk = self._make_agent("BUY", risk_category="MODERATE")

        text = _build_verifier_input(MOCK_ENGINE_DATA, tech, fund, sent, risk)
        assert "Entry: 2500" in text
        assert "Stop Loss: 2425" in text
        assert "Target: 2650" in text

    # --- Enforce rules tests ---

    def test_enforce_rules_buy_with_3_agree(self):
        from agents.verifier import _enforce_rules
        result = {"final_signal": "BUY", "verdict_reasoning": "OK", "is_error": False}
        tech = self._make_agent("BUY")
        fund = self._make_agent("BUY")
        sent = self._make_agent("BUY")
        risk = self._make_agent("BUY", risk_category="MODERATE")

        enforced = _enforce_rules(result, tech, fund, sent, risk)
        assert enforced["final_signal"] == "BUY"

    def test_enforce_rules_buy_blocked_less_than_3(self):
        from agents.verifier import _enforce_rules
        result = {"final_signal": "BUY", "verdict_reasoning": "OK", "is_error": False}
        tech = self._make_agent("BUY")
        fund = self._make_agent("HOLD")
        sent = self._make_agent("HOLD")
        risk = self._make_agent("HOLD", risk_category="MODERATE")

        enforced = _enforce_rules(result, tech, fund, sent, risk)
        assert enforced["final_signal"] == "HOLD"
        assert "Downgraded" in enforced["verdict_reasoning"]

    def test_enforce_rules_sell_blocked_less_than_3(self):
        from agents.verifier import _enforce_rules
        result = {"final_signal": "SELL", "verdict_reasoning": "OK", "is_error": False}
        tech = self._make_agent("SELL")
        fund = self._make_agent("HOLD")
        sent = self._make_agent("HOLD")
        risk = self._make_agent("HOLD", risk_category="MODERATE")

        enforced = _enforce_rules(result, tech, fund, sent, risk)
        assert enforced["final_signal"] == "HOLD"
        assert "Downgraded" in enforced["verdict_reasoning"]

    def test_enforce_rules_risk_extreme_blocks_buy(self):
        from agents.verifier import _enforce_rules
        result = {"final_signal": "BUY", "verdict_reasoning": "OK", "is_error": False}
        tech = self._make_agent("BUY")
        fund = self._make_agent("BUY")
        sent = self._make_agent("BUY")
        risk = self._make_agent("HOLD", risk_category="EXTREME")

        enforced = _enforce_rules(result, tech, fund, sent, risk)
        assert enforced["final_signal"] == "HOLD"
        assert "risk" in enforced["verdict_reasoning"].lower()

    def test_enforce_rules_risk_sell_blocks_buy(self):
        from agents.verifier import _enforce_rules
        result = {"final_signal": "BUY", "verdict_reasoning": "OK", "is_error": False}
        tech = self._make_agent("BUY")
        fund = self._make_agent("BUY")
        sent = self._make_agent("BUY")
        risk = self._make_agent("SELL", risk_category="HIGH")

        enforced = _enforce_rules(result, tech, fund, sent, risk)
        assert enforced["final_signal"] == "HOLD"

    def test_enforce_rules_sell_with_3_agree(self):
        from agents.verifier import _enforce_rules
        result = {"final_signal": "SELL", "verdict_reasoning": "Sell off", "is_error": False}
        tech = self._make_agent("SELL")
        fund = self._make_agent("SELL")
        sent = self._make_agent("SELL")
        risk = self._make_agent("SELL", risk_category="HIGH")

        enforced = _enforce_rules(result, tech, fund, sent, risk)
        assert enforced["final_signal"] == "SELL"

    def test_enforce_rules_hold_passes_through(self):
        from agents.verifier import _enforce_rules
        result = {"final_signal": "HOLD", "verdict_reasoning": "Mixed signals", "is_error": False}
        tech = self._make_agent("BUY")
        fund = self._make_agent("HOLD")
        sent = self._make_agent("SELL")
        risk = self._make_agent("HOLD", risk_category="MODERATE")

        enforced = _enforce_rules(result, tech, fund, sent, risk)
        assert enforced["final_signal"] == "HOLD"

    def test_enforce_rules_error_result_passes_through(self):
        from agents.verifier import _enforce_rules
        result = {"final_signal": "BUY", "verdict_reasoning": "OK", "is_error": True}
        enforced = _enforce_rules(
            result,
            self._make_agent("BUY"), self._make_agent("BUY"),
            self._make_agent("BUY"), self._make_agent("BUY", risk_category="MODERATE"),
        )
        assert enforced["final_signal"] == "BUY"  # error results pass through

    def test_enforce_rules_error_agents_count_as_hold(self):
        from agents.verifier import _enforce_rules
        result = {"final_signal": "BUY", "verdict_reasoning": "OK", "is_error": False}
        tech = self._make_agent("HOLD", error=True)  # error → counted as HOLD
        fund = self._make_agent("BUY")
        sent = self._make_agent("BUY")
        risk = self._make_agent("HOLD", risk_category="MODERATE")

        # Only 2 BUY votes (fund, sent), not 3
        enforced = _enforce_rules(result, tech, fund, sent, risk)
        assert enforced["final_signal"] == "HOLD"

    @patch("agents.verifier.call_claude_with_retry")
    def test_verify_calls_claude_then_enforces(self, mock_call):
        mock_call.return_value = {
            "final_signal": "BUY", "final_confidence": 7,
            "verdict_reasoning": "All agree", "is_error": False,
            "agent": "verifier",
        }
        from agents.verifier import verify

        tech = self._make_agent("BUY")
        fund = self._make_agent("BUY")
        sent = self._make_agent("BUY")
        risk = self._make_agent("BUY", risk_category="MODERATE")

        result = verify(MOCK_ENGINE_DATA, tech, fund, sent, risk)
        assert result["final_signal"] == "BUY"
        mock_call.assert_called_once()

    @patch("agents.verifier.call_claude_with_retry")
    def test_verify_enforces_rules_even_if_claude_says_buy(self, mock_call):
        """Claude returns BUY but only 2 agents agree → enforced to HOLD."""
        mock_call.return_value = {
            "final_signal": "BUY", "final_confidence": 7,
            "verdict_reasoning": "Looks good", "is_error": False,
            "agent": "verifier",
        }
        from agents.verifier import verify

        tech = self._make_agent("BUY")
        fund = self._make_agent("HOLD")  # disagrees
        sent = self._make_agent("HOLD")  # disagrees
        risk = self._make_agent("BUY", risk_category="MODERATE")

        result = verify(MOCK_ENGINE_DATA, tech, fund, sent, risk)
        assert result["final_signal"] == "HOLD"  # enforced


# === Base Agent Tests ===

class TestBaseAgent:

    def test_parse_json_response_direct(self):
        from agents.base_agent import parse_json_response
        result = parse_json_response('{"signal": "BUY"}')
        assert result["signal"] == "BUY"

    def test_parse_json_response_code_block(self):
        from agents.base_agent import parse_json_response
        result = parse_json_response('```json\n{"signal": "SELL"}\n```')
        assert result["signal"] == "SELL"

    def test_parse_json_response_embedded(self):
        from agents.base_agent import parse_json_response
        result = parse_json_response('Here is the analysis: {"signal": "HOLD"} done.')
        assert result["signal"] == "HOLD"

    def test_parse_json_response_fails_on_garbage(self):
        from agents.base_agent import parse_json_response
        import json
        with pytest.raises(json.JSONDecodeError):
            parse_json_response("not json at all")

    def test_make_error_result(self):
        from agents.base_agent import make_error_result
        result = make_error_result("test", "something broke")
        assert result["is_error"] is True
        assert result["signal"] == "HOLD"
        assert result["agent"] == "test"

    def test_make_error_result_with_extra(self):
        from agents.base_agent import make_error_result
        result = make_error_result("test", "err", {"risk_category": "HIGH"})
        assert result["risk_category"] == "HIGH"


# === Schema Tests ===

class TestSchemas:
    """Verify tool schemas are well-formed."""

    def test_technical_schema_has_required_fields(self):
        from agents.base_agent import TECHNICAL_SCHEMA
        assert "signal" in TECHNICAL_SCHEMA["required"]
        assert "confidence_score" in TECHNICAL_SCHEMA["required"]
        assert "reasoning" in TECHNICAL_SCHEMA["required"]

    def test_fundamental_schema_has_required_fields(self):
        from agents.base_agent import FUNDAMENTAL_SCHEMA
        assert "signal" in FUNDAMENTAL_SCHEMA["required"]
        assert "pe_vs_sector" in FUNDAMENTAL_SCHEMA["required"]

    def test_sentiment_schema_has_required_fields(self):
        from agents.base_agent import SENTIMENT_SCHEMA
        assert "signal" in SENTIMENT_SCHEMA["required"]
        assert "overall_sentiment" in SENTIMENT_SCHEMA["required"]

    def test_risk_schema_has_required_fields(self):
        from agents.base_agent import RISK_SCHEMA
        assert "signal" in RISK_SCHEMA["required"]
        assert "risk_category" in RISK_SCHEMA["required"]

    def test_verifier_schema_has_required_fields(self):
        from agents.base_agent import VERIFIER_SCHEMA
        assert "final_signal" in VERIFIER_SCHEMA["required"]
        assert "final_confidence" in VERIFIER_SCHEMA["required"]
        assert "verdict_reasoning" in VERIFIER_SCHEMA["required"]

    def test_all_schemas_are_objects(self):
        from agents.base_agent import (TECHNICAL_SCHEMA, FUNDAMENTAL_SCHEMA,
                                        SENTIMENT_SCHEMA, RISK_SCHEMA, VERIFIER_SCHEMA)
        for schema in [TECHNICAL_SCHEMA, FUNDAMENTAL_SCHEMA, SENTIMENT_SCHEMA,
                        RISK_SCHEMA, VERIFIER_SCHEMA]:
            assert schema["type"] == "object"
            assert "properties" in schema
