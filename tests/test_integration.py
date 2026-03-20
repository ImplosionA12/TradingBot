"""
Integration test — full analysis cycle with mocked APIs.
Tests the 5-agent pipeline: engine → 4 parallel agents → verifier → result.
"""
import sys
import os
import asyncio
from datetime import date
from unittest.mock import patch, MagicMock, AsyncMock
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# --- Mock data ---

MOCK_ENGINE_RESULT = {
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
    "news_sentiment": {"score": 0.4, "data_available": True},
    "news_headlines": [{"title": "Reliance beats estimates", "published_at": "2026-03-20", "source": "ET"}],
    "support": 2400,
    "resistance": 2600,
    "entry_price": 2500,
    "stop_loss": 2425,
    "target_price": 2650,
    "risk_reward_ratio": 2.0,
    "position_size_percent": 10,
    "technicals_raw": {"rsi": 28, "macd_histogram": 0.5, "atr": 35, "current_price": 2500,
                       "volume_ratio": 2.5, "price_vs_ma50": "above", "price_vs_ma200": "above"},
    "fundamentals_raw": {"pe_ratio": 20, "revenue_growth": 0.15, "debt_to_equity": 80,
                         "roe": 0.18, "sector": "Energy"},
}

MOCK_TECH_AGENT = {
    "signal": "BUY", "confidence_score": 8, "reasoning": "Strong momentum",
    "trend_direction": "BULLISH", "trend_strength": "STRONG",
    "stop_loss_level": 2425, "agent": "technical", "is_error": False,
}

MOCK_FUND_AGENT = {
    "signal": "BUY", "confidence_score": 7, "reasoning": "Fair valuation with growth",
    "pe_vs_sector": "FAIR", "debt_health": "MODERATE",
    "agent": "fundamental", "is_error": False,
}

MOCK_SENT_AGENT = {
    "signal": "BUY", "confidence_score": 7, "reasoning": "Positive news flow",
    "overall_sentiment": "POSITIVE", "agent": "sentiment", "is_error": False,
}

MOCK_RISK_AGENT = {
    "signal": "BUY", "confidence_score": 6, "reasoning": "Acceptable risk/reward",
    "risk_category": "MODERATE", "overall_risk_level": 4,
    "stop_loss_price": 2425, "target_price": 2650,
    "recommended_position_size_percent": 10,
    "agent": "risk", "is_error": False,
}

MOCK_VERIFIER = {
    "final_signal": "BUY", "final_confidence": 7,
    "verdict_reasoning": "3/4 agents agree on BUY with moderate risk.",
    "entry_price": 2500, "stop_loss": 2425, "target_price": 2650,
    "risk_reward_ratio": 2.0, "position_size_percent": 10,
    "key_monitoring_points": ["Watch RSI for reversal", "Earnings next week"],
    "agent": "verifier", "is_error": False,
}

MOCK_QUICK_SCAN = {
    "ticker": "RELIANCE.NS",
    "score": 7,
    "signal": "BUY",
    "current_price": 2500,
    "rsi": 35,
    "macd_signal": "bullish",
    "trend": "above",
    "volume_ratio": 2.0,
    "reasons": ["RSI low (35)", "MACD bullish"],
    "change_5d": 2.5,
}

MOCK_TECH_INDICATORS = {
    "rsi": 45,
    "macd_histogram": 0.5,
    "price_vs_ma50": "above",
    "sma_20": 2500,
    "sma_50": 2400,
}


# --- Integration tests ---

class TestDiscoveryPipeline:
    """Test the discovery pipeline with mocked engine."""

    @pytest.mark.asyncio
    async def test_full_discovery_flow(self):
        """End-to-end: discover_opportunities scans all 50 stocks."""
        with patch("agents.python_engine.fetch_technical_indicators", return_value=MOCK_TECH_INDICATORS):
            from agents.stock_discovery import discover_opportunities
            results = await discover_opportunities(top_n=5)

            assert len(results) >= 3
            for r in results:
                assert "score" in r
                assert "ticker" in r

    @pytest.mark.asyncio
    async def test_discovery_handles_all_failures(self):
        """Pipeline should return empty list when all scans fail."""
        with patch("agents.python_engine.fetch_technical_indicators", return_value=None):
            from agents.stock_discovery import discover_opportunities
            results = await discover_opportunities()
            assert isinstance(results, list)


class TestScoringIntegration:
    """Test that scoring produces correct rankings."""

    def test_higher_sentiment_ranks_higher(self):
        from config import SCORING_WEIGHT_NEWS, SCORING_WEIGHT_VOLUME, SCORING_WEIGHT_MOMENTUM

        stock_a_news = (8 + 10) / 20.0
        stock_b_news = (2 + 10) / 20.0

        same_vol = 0.5
        same_tech = 0.5

        score_a = stock_a_news * SCORING_WEIGHT_NEWS + same_vol * SCORING_WEIGHT_VOLUME + same_tech * SCORING_WEIGHT_MOMENTUM
        score_b = stock_b_news * SCORING_WEIGHT_NEWS + same_vol * SCORING_WEIGHT_VOLUME + same_tech * SCORING_WEIGHT_MOMENTUM

        assert score_a > score_b

    def test_volume_spike_boosts_ranking(self):
        from config import SCORING_WEIGHT_VOLUME

        vol_score_3x = min(max((3.0 - 1.0) / 2.0, 0), 1.0)
        vol_score_1x = min(max((1.0 - 1.0) / 2.0, 0), 1.0)

        boost = (vol_score_3x - vol_score_1x) * SCORING_WEIGHT_VOLUME
        assert boost == pytest.approx(0.3)


class TestOrchestratorPipeline:
    """Test the orchestrator with mocked engine + 5 agents."""

    @pytest.mark.asyncio
    async def test_full_analysis_buy_signal(self):
        """End-to-end: engine → 4 agents → verifier → final result."""
        with patch("agents.python_engine.TradingEngine.analyze", return_value=MOCK_ENGINE_RESULT), \
             patch("agents.technical.analyze", return_value=MOCK_TECH_AGENT), \
             patch("agents.fundamental.analyze", return_value=MOCK_FUND_AGENT), \
             patch("agents.sentiment.analyze", return_value=MOCK_SENT_AGENT), \
             patch("agents.risk.analyze", return_value=MOCK_RISK_AGENT), \
             patch("agents.verifier.verify", return_value=MOCK_VERIFIER), \
             patch("memory.db.save_analysis"):

            from agents.orchestrator import run_full_analysis
            result = await run_full_analysis("RELIANCE.NS", auto_trade=False)

            assert result["status"] == "success"
            assert result["final_signal"] == "BUY"
            assert result["final_confidence"] == 7
            assert result["entry_price"] == 2500
            assert result["stop_loss"] == 2425
            assert result["target_price"] == 2650
            assert result["ticker"] == "RELIANCE.NS"
            assert "analysis_time_seconds" in result
            assert "3/4 agents" in result["verdict_reasoning"]

    @pytest.mark.asyncio
    async def test_analysis_engine_failure(self):
        """Pipeline should return HOLD when engine crashes."""
        with patch("agents.python_engine.TradingEngine.analyze", side_effect=Exception("Engine crash")):
            from agents.orchestrator import run_full_analysis
            result = await run_full_analysis("RELIANCE.NS", auto_trade=False)

            assert result["status"] == "failed"
            assert result["final_signal"] == "HOLD"
            assert result["final_confidence"] == 0

    @pytest.mark.asyncio
    async def test_analysis_agent_failure_still_works(self):
        """Pipeline should still return a valid result when some agents fail."""
        failed_agent = {"signal": "HOLD", "confidence_score": 0, "reasoning": "API down",
                        "is_error": True, "agent": "technical"}

        with patch("agents.python_engine.TradingEngine.analyze", return_value=MOCK_ENGINE_RESULT), \
             patch("agents.technical.analyze", return_value=failed_agent), \
             patch("agents.fundamental.analyze", return_value=MOCK_FUND_AGENT), \
             patch("agents.sentiment.analyze", return_value=MOCK_SENT_AGENT), \
             patch("agents.risk.analyze", return_value=MOCK_RISK_AGENT), \
             patch("agents.verifier.verify", return_value={
                 **MOCK_VERIFIER, "final_signal": "HOLD",
                 "verdict_reasoning": "Technical agent failed. Defaulting to HOLD."}), \
             patch("memory.db.save_analysis"):

            from agents.orchestrator import run_full_analysis
            result = await run_full_analysis("RELIANCE.NS", auto_trade=False)

            assert result["status"] == "success"
            assert result["verdict_reasoning"]  # should have reasoning

    @pytest.mark.asyncio
    async def test_verifier_failure_uses_engine_signal(self):
        """When verifier fails, use engine signal as fallback."""
        with patch("agents.python_engine.TradingEngine.analyze", return_value=MOCK_ENGINE_RESULT), \
             patch("agents.technical.analyze", return_value=MOCK_TECH_AGENT), \
             patch("agents.fundamental.analyze", return_value=MOCK_FUND_AGENT), \
             patch("agents.sentiment.analyze", return_value=MOCK_SENT_AGENT), \
             patch("agents.risk.analyze", return_value=MOCK_RISK_AGENT), \
             patch("agents.verifier.verify", side_effect=Exception("Verifier crash")), \
             patch("memory.db.save_analysis"):

            from agents.orchestrator import run_full_analysis
            result = await run_full_analysis("RELIANCE.NS", auto_trade=False)

            assert result["status"] == "success"
            assert result["final_signal"] == "BUY"  # fallback to engine signal
            assert "Verifier failed" in result["verdict_reasoning"]

    @pytest.mark.asyncio
    async def test_auto_trade_opens_position_on_buy(self):
        """Auto-trade should open a paper position on BUY signal."""
        mock_open = MagicMock(return_value={"success": True, "trade_id": 42})

        with patch("agents.python_engine.TradingEngine.analyze", return_value=MOCK_ENGINE_RESULT), \
             patch("agents.technical.analyze", return_value=MOCK_TECH_AGENT), \
             patch("agents.fundamental.analyze", return_value=MOCK_FUND_AGENT), \
             patch("agents.sentiment.analyze", return_value=MOCK_SENT_AGENT), \
             patch("agents.risk.analyze", return_value=MOCK_RISK_AGENT), \
             patch("agents.verifier.verify", return_value=MOCK_VERIFIER), \
             patch("memory.db.save_analysis"), \
             patch("trading.paper_trade.open_position", mock_open), \
             patch("trading.risk_manager.calculate_position_size", return_value={"quantity": 10}):

            from agents.orchestrator import run_full_analysis
            result = await run_full_analysis("RELIANCE.NS", auto_trade=True)

            assert result["final_signal"] == "BUY"
            assert result["auto_trade"]["opened"] is True
            assert result["auto_trade"]["trade_id"] == 42
            mock_open.assert_called_once()

    @pytest.mark.asyncio
    async def test_hold_signal_no_auto_trade(self):
        """HOLD signal should NOT trigger auto-trade."""
        hold_verifier = {**MOCK_VERIFIER, "final_signal": "HOLD"}

        with patch("agents.python_engine.TradingEngine.analyze", return_value=MOCK_ENGINE_RESULT), \
             patch("agents.technical.analyze", return_value=MOCK_TECH_AGENT), \
             patch("agents.fundamental.analyze", return_value=MOCK_FUND_AGENT), \
             patch("agents.sentiment.analyze", return_value=MOCK_SENT_AGENT), \
             patch("agents.risk.analyze", return_value=MOCK_RISK_AGENT), \
             patch("agents.verifier.verify", return_value=hold_verifier), \
             patch("memory.db.save_analysis"):

            from agents.orchestrator import run_full_analysis
            result = await run_full_analysis("RELIANCE.NS", auto_trade=True)

            assert result["final_signal"] == "HOLD"
            assert "auto_trade" not in result

    @pytest.mark.asyncio
    async def test_result_contains_agent_details(self):
        """Result should include all agent details for formatter."""
        with patch("agents.python_engine.TradingEngine.analyze", return_value=MOCK_ENGINE_RESULT), \
             patch("agents.technical.analyze", return_value=MOCK_TECH_AGENT), \
             patch("agents.fundamental.analyze", return_value=MOCK_FUND_AGENT), \
             patch("agents.sentiment.analyze", return_value=MOCK_SENT_AGENT), \
             patch("agents.risk.analyze", return_value=MOCK_RISK_AGENT), \
             patch("agents.verifier.verify", return_value=MOCK_VERIFIER), \
             patch("memory.db.save_analysis"):

            from agents.orchestrator import run_full_analysis
            result = await run_full_analysis("RELIANCE.NS", auto_trade=False)

            # Check agent results are embedded
            assert result["technical"]["agent"]["signal"] == "BUY"
            assert result["fundamental"]["agent"]["signal"] == "BUY"
            assert result["sentiment"]["agent"]["signal"] == "BUY"
            assert result["risk"]["agent"]["signal"] == "BUY"
            assert result["verifier"]["final_signal"] == "BUY"

            # Check engine scores preserved
            assert result["technical"]["score"] == 8
            assert result["fundamental"]["score"] == 6
            assert result["sentiment"]["score"] == 7

            # Check key monitoring points
            assert len(result["key_monitoring_points"]) > 0


class TestQuickScreenIntegration:
    """Test quick screening delegates to engine."""

    def test_quick_screen_delegates_to_engine(self):
        with patch("agents.python_engine.TradingEngine.quick_scan", return_value=MOCK_QUICK_SCAN):
            from agents.orchestrator import run_quick_screen
            result = run_quick_screen("RELIANCE.NS")
            assert result["ticker"] == "RELIANCE.NS"
            assert result["score"] == 7

    def test_quick_screen_handles_error(self):
        with patch("agents.python_engine.TradingEngine.quick_scan", side_effect=Exception("fail")):
            from agents.orchestrator import run_quick_screen
            result = run_quick_screen("FAIL.NS")
            assert result["score"] == 0
            assert "error" in result


class TestBriefingFormatting:
    """Test morning/closing briefing message formatting."""

    def test_morning_briefing_format_with_results(self):
        from utils.scheduler import _format_morning_briefing

        analyzed = [{
            "ticker": "RELIANCE.NS",
            "final_signal": "BUY",
            "final_confidence": 7,
            "total_score": 7.5,
            "technical": {"score": 8, "reasons": ["RSI oversold"]},
            "fundamental": {"score": 6, "reasons": ["Good revenue growth"]},
            "sentiment": {"score": 7, "reasons": []},
            "entry_price": 2500,
            "stop_loss": 2425,
            "target_price": 2650,
            "risk_reward_ratio": "2.0",
            "position_size_percent": 10,
            "verdict_reasoning": "3/4 agents agree BUY.",
        }]
        kill_switch = {"triggered": False}

        msg = _format_morning_briefing(analyzed, [], None, kill_switch, 100000)

        assert "Good Morning" in msg
        assert "RELIANCE.NS" in msg
        assert "BUY" in msg
        assert "8/10" in msg  # tech score
        assert "Kill switch" in msg
        assert "3/4 agents" in msg

    def test_morning_briefing_format_no_results(self):
        from utils.scheduler import _format_morning_briefing

        msg = _format_morning_briefing([], [], None, {"triggered": False}, 100000)
        assert "No strong opportunities" in msg

    def test_morning_briefing_with_verdict_reasoning(self):
        from utils.scheduler import _format_morning_briefing

        analyzed = [{
            "ticker": "TCS.NS",
            "final_signal": "HOLD",
            "final_confidence": 5,
            "total_score": 5.0,
            "technical": {"score": 5, "reasons": []},
            "fundamental": {"score": 5, "reasons": []},
            "sentiment": {"score": 5, "reasons": []},
            "verdict_reasoning": "No consensus among agents.",
        }]

        msg = _format_morning_briefing(analyzed, [], None, {"triggered": False}, 100000)
        assert "No consensus" in msg

    def test_closing_briefing_format(self):
        from utils.scheduler import _format_closing_briefing

        positions = [{
            "ticker": "RELIANCE.NS",
            "entry_price": 2500,
            "current_price": 2550,
            "direction": "BUY",
            "pnl_pct": 2.0,
            "recommendation": "HOLD",
            "reason": "momentum strong",
            "new_trailing_sl": 2475,
            "stop_loss": 2425,
        }]

        msg = _format_closing_briefing(positions, 5000, 5.0, 3, 4)

        assert "Closing Briefing" in msg
        assert "RELIANCE.NS" in msg
        assert "Bought" in msg
        assert "₹+5,000" in msg
        assert "3/4" in msg


class TestMessageSplitting:
    def test_short_message_no_split(self):
        from utils.scheduler import _split_message
        chunks = _split_message("Hello world")
        assert len(chunks) == 1

    def test_long_message_splits(self):
        from utils.scheduler import _split_message
        long_msg = "Line\n" * 2000
        chunks = _split_message(long_msg, max_len=4096)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 4096


class TestClosingBriefingLogic:
    """Test closing briefing position recommendation logic."""

    def test_profitable_position_with_momentum(self):
        from utils.scheduler import _format_closing_briefing

        positions = [{
            "ticker": "TCS.NS",
            "entry_price": 3500,
            "current_price": 3600,
            "direction": "BUY",
            "pnl_pct": 2.9,
            "recommendation": "HOLD",
            "reason": "momentum strong",
            "new_trailing_sl": 3492,
            "stop_loss": 3400,
        }]

        msg = _format_closing_briefing(positions, 10000, 2.0, 5, 7)
        assert "TCS.NS" in msg
        assert "Hold" in msg
        assert "overnight" in msg

    def test_short_position_formatting(self):
        from utils.scheduler import _format_closing_briefing

        positions = [{
            "ticker": "SBIN.NS",
            "entry_price": 600,
            "current_price": 580,
            "direction": "SELL",
            "pnl_pct": 3.3,
            "recommendation": "HOLD",
            "reason": "trend intact",
            "new_trailing_sl": 597,
            "stop_loss": 620,
        }]

        msg = _format_closing_briefing(positions, 2000, 1.0, 1, 2)
        assert "Sold" in msg
        assert "SBIN.NS" in msg

    def test_no_open_positions(self):
        from utils.scheduler import _format_closing_briefing
        msg = _format_closing_briefing([], 0, 0.0, 0, 0)
        assert "No open positions" in msg
        assert "No closed trades" in msg


class TestKillSwitchIntegration:
    """Test kill switch logic in briefing context."""

    def test_kill_switch_not_triggered(self):
        from trading.risk_manager import check_kill_switch
        result = check_kill_switch(-1000, 100000)
        assert result["triggered"] is False

    def test_kill_switch_triggered_on_large_loss(self):
        from trading.risk_manager import check_kill_switch
        from config import MAX_DAILY_LOSS
        big_loss = -(100000 * MAX_DAILY_LOSS + 1)
        result = check_kill_switch(big_loss, 100000)
        assert result["triggered"] is True

    def test_kill_switch_in_morning_briefing_format(self):
        from utils.scheduler import _format_morning_briefing

        msg = _format_morning_briefing([], [], None, {"triggered": False}, 100000)
        assert "Kill switch" in msg
        assert "Active" in msg

        msg = _format_morning_briefing([], [], None, {"triggered": True}, 100000)
        assert "TRIGGERED" in msg


class TestFormatterWithAgents:
    """Test formatter with 5-agent result structure."""

    def test_format_full_analysis_with_agents(self):
        from bot.formatter import format_full_analysis

        analysis = {
            "ticker": "RELIANCE.NS",
            "status": "success",
            "final_signal": "BUY",
            "final_confidence": 7,
            "total_score": 7.5,
            "data": {
                "company_name": "Reliance Industries",
                "live_price": {"last_price": 2500, "change_percent": 1.5, "source": "yfinance"},
            },
            "technical": {
                "score": 8, "reasons": ["RSI oversold", "MACD bullish"],
                "agent": {"signal": "BUY", "confidence_score": 8, "trend_direction": "BULLISH", "is_error": False},
            },
            "fundamental": {
                "score": 6, "reasons": ["Good growth"],
                "agent": {"signal": "BUY", "confidence_score": 7, "pe_vs_sector": "FAIR", "is_error": False},
            },
            "sentiment": {
                "score": 7, "reasons": ["Positive news"],
                "agent": {"signal": "BUY", "confidence_score": 7, "overall_sentiment": "POSITIVE", "is_error": False},
            },
            "risk": {
                "agent": {"signal": "BUY", "confidence_score": 6, "risk_category": "MODERATE", "is_error": False},
            },
            "verifier": MOCK_VERIFIER,
            "verdict_reasoning": "3/4 agents agree on BUY.",
            "entry_price": 2500,
            "stop_loss": 2425,
            "target_price": 2650,
            "risk_reward_ratio": 2.0,
            "position_size_percent": 10,
            "support": 2400,
            "resistance": 2600,
            "key_monitoring_points": ["Watch RSI"],
            "errors": [],
            "analysis_time_seconds": 8.5,
        }

        messages = format_full_analysis("RELIANCE.NS", analysis)
        full_msg = "\n".join(messages)

        assert "VERDICT: BUY" in full_msg
        assert "AGENT CONSENSUS" in full_msg
        assert "Technical: BUY" in full_msg
        assert "Fundamental: BUY" in full_msg
        assert "Sentiment: BUY" in full_msg
        assert "Risk: BUY" in full_msg
        assert "BULLISH" in full_msg
        assert "TRADE PLAN" in full_msg
        assert "₹2,500" in full_msg
        assert "WATCH FOR" in full_msg
        assert "5 AI agents" in full_msg

    def test_format_analysis_with_agent_error(self):
        from bot.formatter import format_full_analysis

        analysis = {
            "ticker": "TCS.NS",
            "status": "success",
            "final_signal": "HOLD",
            "final_confidence": 5,
            "total_score": 5.0,
            "data": {"company_name": "TCS", "live_price": {"last_price": 3500}},
            "technical": {
                "score": 5, "reasons": [],
                "agent": {"signal": "HOLD", "is_error": True},
            },
            "fundamental": {
                "score": 5, "reasons": [],
                "agent": {"signal": "HOLD", "confidence_score": 5, "is_error": False},
            },
            "sentiment": {
                "score": 5, "reasons": [],
                "agent": {"signal": "HOLD", "confidence_score": 5, "is_error": False},
            },
            "risk": {
                "agent": {"signal": "HOLD", "confidence_score": 5, "is_error": False},
            },
            "verifier": {},
            "verdict_reasoning": "No consensus.",
            "errors": [],
            "analysis_time_seconds": 5.0,
        }

        messages = format_full_analysis("TCS.NS", analysis)
        full_msg = "\n".join(messages)
        assert "ERROR" in full_msg
        assert "HOLD" in full_msg

    def test_format_analysis_no_trade_plan_for_hold(self):
        from bot.formatter import format_full_analysis

        analysis = {
            "ticker": "INFY.NS",
            "status": "success",
            "final_signal": "HOLD",
            "final_confidence": 5,
            "total_score": 5.5,
            "data": {"company_name": "Infosys", "live_price": {}},
            "technical": {"score": 5, "reasons": [], "agent": {}},
            "fundamental": {"score": 6, "reasons": ["Low P/E"], "agent": {}},
            "sentiment": {"score": 5, "reasons": [], "agent": {}},
            "risk": {"agent": {}},
            "verifier": {},
            "verdict_reasoning": "Mixed signals.",
            "errors": [],
            "analysis_time_seconds": 6.0,
        }

        messages = format_full_analysis("INFY.NS", analysis)
        full_msg = "\n".join(messages)
        assert "TRADE PLAN" not in full_msg
