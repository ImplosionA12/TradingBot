"""
Technical Analysis Agent — Citadel quantitative trader persona.
Receives ONLY technical data. Returns structured JSON verdict.
Max 200 tokens output via tool_use.
"""
from agents.base_agent import call_claude_with_retry, TECHNICAL_SCHEMA
from utils.logger import get_logger

log = get_logger(__name__)

SYSTEM_PROMPT = """You are a Citadel quantitative trader analyzing Indian equities.
You receive ONLY technical indicators — no fundamentals, no news.
Your job: read the price action, momentum, volume, and trend data to give a technical verdict.

Rules:
- RSI < 30 = oversold (bullish), > 70 = overbought (bearish)
- MACD histogram > 0 = bullish momentum, < 0 = bearish
- Price below lower Bollinger Band = potential bounce
- Price above both MA50 & MA200 = strong uptrend
- Volume ratio > 2x confirms the move
- Always provide specific price levels for entry zone and stop loss

Be decisive. No hedging. Give a clear BUY/SELL/HOLD signal with confidence 1-10."""


def _build_data_slice(engine_data: dict) -> str:
    """Extract ONLY technical data for this agent."""
    tech = engine_data.get("technicals_raw") or {}
    live = engine_data.get("live_price") or {}

    lines = [
        f"Ticker: {engine_data.get('ticker', '?')}",
        f"Current Price: {live.get('last_price') or tech.get('current_price', 'N/A')}",
        f"Change: {live.get('change_percent', 'N/A')}%",
    ]

    # Core indicators
    for key, label in [
        ("rsi", "RSI(14)"),
        ("macd_line", "MACD Line"),
        ("macd_signal", "MACD Signal"),
        ("macd_histogram", "MACD Histogram"),
        ("atr", "ATR(14)"),
        ("volume_ratio", "Volume Ratio"),
    ]:
        val = tech.get(key)
        if val is not None:
            lines.append(f"{label}: {val}")

    # Moving averages
    for ma in ["ma20", "ma50", "ma100", "ma200"]:
        val = tech.get(ma)
        if val is not None:
            lines.append(f"{ma.upper()}: {val}")

    # MA position
    for key in ["price_vs_ma50", "price_vs_ma200", "ma50_vs_ma200"]:
        val = tech.get(key)
        if val:
            lines.append(f"{key}: {val}")

    # Bollinger Bands
    for key in ["bb_lower", "bb_middle", "bb_upper"]:
        val = tech.get(key)
        if val is not None:
            lines.append(f"{key}: {val}")

    # Price changes
    for key in ["price_change_5d", "price_change_20d"]:
        val = tech.get(key)
        if val is not None:
            lines.append(f"{key}: {val}%")

    # Volume
    for key in ["current_volume", "avg_volume_20"]:
        val = tech.get(key)
        if val is not None:
            lines.append(f"{key}: {val}")

    # Support/resistance from engine
    if engine_data.get("support"):
        lines.append(f"Support: {engine_data['support']}")
    if engine_data.get("resistance"):
        lines.append(f"Resistance: {engine_data['resistance']}")

    # Python engine's technical score for reference
    lines.append(f"Python Tech Score: {engine_data.get('technical_score', 'N/A')}/10")
    reasons = engine_data.get("technical_reasons", [])
    if reasons:
        lines.append(f"Engine Signals: {', '.join(reasons)}")

    return "\n".join(lines)


def analyze(engine_data: dict) -> dict:
    """Run technical analysis via Claude. Returns structured JSON."""
    data_slice = _build_data_slice(engine_data)
    ticker = engine_data.get("ticker", "?")

    log.info(f"[Technical Agent] Analyzing {ticker}")

    result = call_claude_with_retry(
        agent_name="technical",
        system_prompt=SYSTEM_PROMPT,
        user_prompt=f"Analyze the technical setup for {ticker}:\n\n{data_slice}",
        tool_schema=TECHNICAL_SCHEMA,
    )

    return result
