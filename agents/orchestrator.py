"""
Orchestrator — 3-step pipeline: Python Engine → 4 Parallel Claude Agents → Verifier.
Supports auto-execution of paper trades on BUY/SELL signals.
"""
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from utils.logger import get_logger
from memory.db import save_analysis
from config import DEFAULT_CAPITAL, MAX_LOSS_PER_TRADE

log = get_logger(__name__)

_executor = ThreadPoolExecutor(max_workers=8)


def _build_result(ticker: str, engine_data: dict, verifier_result: dict,
                  agent_results: dict) -> dict:
    """Map engine data + verifier verdict → structure that formatter expects."""
    live = engine_data.get("live_price") or {}

    result = {
        "ticker": ticker,
        "status": "success",
        "errors": [],
        "data": {
            "live_price": live,
            "company_name": engine_data.get("company_name", ticker),
        },
        "final_signal": verifier_result.get("final_signal", "HOLD"),
        "final_confidence": verifier_result.get("final_confidence", 0),
        "entry_price": verifier_result.get("entry_price") or engine_data.get("entry_price"),
        "stop_loss": verifier_result.get("stop_loss") or engine_data.get("stop_loss"),
        "target_price": verifier_result.get("target_price") or engine_data.get("target_price"),
        "risk_reward_ratio": verifier_result.get("risk_reward_ratio") or engine_data.get("risk_reward_ratio"),
        "position_size_percent": verifier_result.get("position_size_percent") or engine_data.get("position_size_percent"),
        "verdict_reasoning": verifier_result.get("verdict_reasoning", ""),
        "key_monitoring_points": verifier_result.get("key_monitoring_points", []),
        "technical": {
            "score": engine_data.get("technical_score", 5),
            "reasons": engine_data.get("technical_reasons", []),
            "raw": engine_data.get("technicals_raw"),
            "agent": agent_results.get("technical", {}),
        },
        "fundamental": {
            "score": engine_data.get("fundamental_score", 5),
            "reasons": engine_data.get("fundamental_reasons", []),
            "raw": engine_data.get("fundamentals_raw"),
            "agent": agent_results.get("fundamental", {}),
        },
        "sentiment": {
            "score": engine_data.get("sentiment_score", 5),
            "reasons": engine_data.get("sentiment_reasons", []),
            "news_sentiment": engine_data.get("news_sentiment"),
            "agent": agent_results.get("sentiment", {}),
        },
        "risk": {
            "agent": agent_results.get("risk", {}),
        },
        "verifier": agent_results.get("verifier", {}),
        "total_score": engine_data.get("total_score", 5.0),
        "support": engine_data.get("support"),
        "resistance": engine_data.get("resistance"),
    }
    return result


async def run_full_analysis(ticker: str, auto_trade: bool = True) -> dict:
    """
    3-step pipeline:
    1. Python Engine — pure scoring (~5s)
    2. 4 Claude Agents in parallel — technical, fundamental, sentiment, risk (~3s)
    3. Verifier Agent — final decision (~2s)
    """
    start_time = time.time()
    log.info(f"=== Starting 5-agent analysis for {ticker} ===")

    loop = asyncio.get_running_loop()

    # Step 1: Python Engine (pure Python, zero Claude calls)
    log.info(f"[1/3] Running Python scoring engine for {ticker}")
    try:
        from agents.python_engine import TradingEngine
        engine = TradingEngine()
        engine_data = await loop.run_in_executor(_executor, engine.analyze, ticker)
    except Exception as e:
        log.error(f"Engine failed for {ticker}: {e}")
        return {
            "ticker": ticker,
            "status": "failed",
            "errors": [f"Engine failed: {e}"],
            "final_signal": "HOLD",
            "final_confidence": 0,
            "verdict_reasoning": "Unable to analyze. Engine error.",
            "data": {"live_price": {}, "company_name": ticker},
            "technical": {"score": 5, "reasons": [], "raw": None, "agent": {}},
            "fundamental": {"score": 5, "reasons": [], "raw": None, "agent": {}},
            "sentiment": {"score": 5, "reasons": [], "news_sentiment": None, "agent": {}},
            "risk": {"agent": {}},
            "verifier": {},
            "total_score": 5.0,
            "support": None,
            "resistance": None,
            "analysis_time_seconds": round(time.time() - start_time, 1),
        }

    # Step 1.5: Fetch macro + India indicators in parallel
    log.info(f"[1.5/3] Fetching macro + India indicators for {ticker}")

    async def _fetch_macro():
        try:
            from data.macro import fetch_india_macro
            return await loop.run_in_executor(_executor, fetch_india_macro)
        except Exception as e:
            log.warning(f"Macro fetch failed: {e}")
            return None

    async def _fetch_india():
        try:
            from data.india_indicators import fetch_all_india_indicators
            return await loop.run_in_executor(_executor, fetch_all_india_indicators)
        except Exception as e:
            log.warning(f"India indicators fetch failed: {e}")
            return None

    macro_data, india_indicators = await asyncio.gather(_fetch_macro(), _fetch_india())

    # Step 2: 4 Claude Agents in PARALLEL
    log.info(f"[2/3] Running 4 Claude agents in parallel for {ticker}")

    async def _run_technical():
        try:
            from agents.technical import analyze as tech_analyze
            return await loop.run_in_executor(_executor, tech_analyze, engine_data)
        except Exception as e:
            log.warning(f"Technical agent failed: {e}")
            return {"signal": "HOLD", "confidence_score": 0, "reasoning": str(e),
                    "is_error": True, "agent": "technical"}

    async def _run_fundamental():
        try:
            from agents.fundamental import analyze as fund_analyze
            return await loop.run_in_executor(_executor, fund_analyze, engine_data)
        except Exception as e:
            log.warning(f"Fundamental agent failed: {e}")
            return {"signal": "HOLD", "confidence_score": 0, "reasoning": str(e),
                    "is_error": True, "agent": "fundamental"}

    async def _run_sentiment():
        try:
            from agents.sentiment import analyze as sent_analyze
            return await loop.run_in_executor(
                _executor, sent_analyze, engine_data, india_indicators)
        except Exception as e:
            log.warning(f"Sentiment agent failed: {e}")
            return {"signal": "HOLD", "confidence_score": 0, "reasoning": str(e),
                    "is_error": True, "agent": "sentiment"}

    async def _run_risk():
        try:
            from agents.risk import analyze as risk_analyze
            return await loop.run_in_executor(
                _executor, risk_analyze, engine_data, macro_data, india_indicators)
        except Exception as e:
            log.warning(f"Risk agent failed: {e}")
            return {"signal": "HOLD", "confidence_score": 0, "reasoning": str(e),
                    "risk_category": "MODERATE", "overall_risk_level": 5,
                    "is_error": True, "agent": "risk"}

    tech_result, fund_result, sent_result, risk_result = await asyncio.gather(
        _run_technical(), _run_fundamental(), _run_sentiment(), _run_risk()
    )

    # Step 3: Verifier — final decision
    log.info(f"[3/3] Running verifier for {ticker}")
    try:
        from agents.verifier import verify
        verifier_result = await loop.run_in_executor(
            _executor, verify, engine_data, tech_result, fund_result,
            sent_result, risk_result)
    except Exception as e:
        log.warning(f"Verifier failed for {ticker}: {e}")
        # Fallback: use engine signal
        verifier_result = {
            "final_signal": engine_data.get("signal", "HOLD"),
            "final_confidence": engine_data.get("confidence", 5),
            "verdict_reasoning": f"Verifier failed. Using engine signal: {engine_data.get('signal', 'HOLD')}",
            "is_error": True,
        }

    agent_results = {
        "technical": tech_result,
        "fundamental": fund_result,
        "sentiment": sent_result,
        "risk": risk_result,
        "verifier": verifier_result,
    }

    result = _build_result(ticker, engine_data, verifier_result, agent_results)

    elapsed = time.time() - start_time
    result["analysis_time_seconds"] = round(elapsed, 1)

    # Save to database
    try:
        summary = f"{result['final_signal']} | Confidence: {result['final_confidence']}/10 | {result['verdict_reasoning'][:200]}"
        await loop.run_in_executor(
            _executor, save_analysis, ticker, result["final_signal"],
            result["final_confidence"], result.get("entry_price"),
            result.get("stop_loss"), result.get("target_price"),
            {"technical": result["technical"], "fundamental": result["fundamental"],
             "sentiment": result["sentiment"]},
            summary)
    except Exception as e:
        log.error(f"DB save failed: {e}")
        result["errors"].append(f"DB save failed: {e}")

    # Auto-execute paper trade on BUY/SELL signal
    if auto_trade and result["final_signal"] in ("BUY", "SELL"):
        trade_result = await _auto_open_trade(result)
        result["auto_trade"] = trade_result

    log.info(f"=== Analysis complete for {ticker}: {result['final_signal']} in {elapsed:.1f}s ===")
    return result


async def _auto_open_trade(analysis: dict) -> dict:
    """Auto-open a paper trade based on analysis results."""
    try:
        from trading.trade_bridge import execute_trade
        from trading.risk_manager import calculate_position_size

        entry = analysis.get("entry_price")
        sl = analysis.get("stop_loss")
        target = analysis.get("target_price")
        signal = analysis.get("final_signal")
        ticker = analysis["ticker"]

        if not entry or not sl:
            return {"opened": False, "reason": "No entry/stop loss prices"}

        # Prevent duplicate positions in the same ticker
        from memory.db import get_open_trades
        open_trades = get_open_trades()
        if any(t["ticker"] == ticker for t in open_trades):
            return {"opened": False, "reason": f"Already have an open position in {ticker}"}

        entry = float(entry)
        sl = float(sl)
        target = float(target) if target else None

        # Use available capital (not full capital) to prevent over-allocation
        from trading.paper_trade import get_portfolio_summary
        loop = asyncio.get_running_loop()
        portfolio = await loop.run_in_executor(_executor, get_portfolio_summary)
        available_capital = portfolio.get("available_capital", DEFAULT_CAPITAL)
        if available_capital <= 0:
            return {"opened": False, "reason": "No available capital"}

        pos = calculate_position_size(available_capital, MAX_LOSS_PER_TRADE, entry, sl)

        if pos.get("error"):
            return {"opened": False, "reason": f"Position sizing failed: {pos['error']}"}

        qty = pos.get("quantity", 0)
        if qty <= 0:
            return {"opened": False, "reason": "Position size too small"}

        result = await loop.run_in_executor(
            _executor, lambda: execute_trade(
                analysis["ticker"], signal, entry, sl, target or 0, qty,
                auto_confirmed=True))

        if result.get("success"):
            mode = result.get("mode", "PAPER")
            log.info(f"[{mode}] Auto-opened trade: {signal} {qty}x {analysis['ticker']} @ {entry}")
            return {"opened": True, "trade_id": result.get("trade_id"), "quantity": qty, "mode": mode}
        return {"opened": False, "reason": result.get("error", "Unknown")}

    except Exception as e:
        log.error(f"Auto-trade failed: {e}")
        return {"opened": False, "reason": str(e)}


def run_quick_screen(ticker: str) -> dict:
    """
    Quick screening — delegates to TradingEngine.quick_scan().
    Synchronous — used in screening loop.
    """
    try:
        from agents.python_engine import TradingEngine
        engine = TradingEngine()
        return engine.quick_scan(ticker)
    except Exception as e:
        log.error(f"Quick screen failed for {ticker}: {e}")
        return {"ticker": ticker, "score": 0, "error": str(e)}
