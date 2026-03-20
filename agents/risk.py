"""
Risk Assessment Agent — Bridgewater risk analyst persona.
Receives ONLY risk-related data (prices, stop loss, position sizing, macro).
Returns structured JSON verdict.
Max 200 tokens output via tool_use.
"""
from agents.base_agent import call_claude_with_retry, RISK_SCHEMA
from utils.logger import get_logger

log = get_logger(__name__)

SYSTEM_PROMPT = """You are a Bridgewater risk analyst assessing trade risk for Indian equities.
You receive ONLY risk-related data — entry/exit levels, position sizing, volatility, and macro conditions.
Your job: evaluate whether the risk/reward is acceptable and the position sizing is appropriate.

Rules:
- Risk/Reward < 1.5 = poor setup, reject
- Position size > 15% of capital = too concentrated
- ATR-based stop loss is preferred over arbitrary levels
- India VIX > 25 = reduce position sizes by 50%
- If stop loss is too tight (< 1 ATR), it will get stopped out on noise
- If stop loss is too wide (> 3 ATR), risk is too large
- Macro headwinds (rising rates, FII selling) = reduce risk appetite

risk_category: LOW (safe), MODERATE (acceptable), HIGH (caution), EXTREME (avoid)
Signal: BUY = risk acceptable, HOLD = borderline, SELL = risk too high (avoid trade)

Be decisive. Give clear risk assessment with confidence 1-10."""


def _build_data_slice(engine_data: dict, macro_data: dict | None = None,
                      india_indicators: dict | None = None) -> str:
    """Extract ONLY risk-related data for this agent."""
    lines = [
        f"Ticker: {engine_data.get('ticker', '?')}",
    ]

    # Current price
    live = engine_data.get("live_price") or {}
    tech = engine_data.get("technicals_raw") or {}
    price = live.get("last_price") or tech.get("current_price")
    if price:
        lines.append(f"Current Price: {price}")

    # Trade levels from engine
    entry = engine_data.get("entry_price")
    sl = engine_data.get("stop_loss")
    target = engine_data.get("target_price")
    rr = engine_data.get("risk_reward_ratio")
    pos_pct = engine_data.get("position_size_percent")

    if entry:
        lines.append(f"Entry Price: {entry}")
    if sl:
        lines.append(f"Stop Loss: {sl}")
    if target:
        lines.append(f"Target Price: {target}")
    if rr:
        lines.append(f"Risk/Reward Ratio: {rr}")
    if pos_pct:
        lines.append(f"Position Size: {pos_pct}% of capital")

    # Volatility
    atr = tech.get("atr")
    if atr:
        lines.append(f"ATR(14): {atr}")
        if price and atr:
            lines.append(f"ATR as % of price: {atr/float(price)*100:.1f}%")
        if sl and entry:
            try:
                sl_distance = abs(float(entry) - float(sl))
                if atr > 0:
                    lines.append(f"Stop distance in ATRs: {sl_distance/float(atr):.1f}")
            except (ValueError, TypeError):
                pass

    vol_ratio = tech.get("volume_ratio")
    if vol_ratio is not None:
        lines.append(f"Volume Ratio: {vol_ratio:.1f}x")

    # 52-week context
    fund = engine_data.get("fundamentals_raw") or {}
    high_52 = fund.get("fifty_two_week_high")
    low_52 = fund.get("fifty_two_week_low")
    if high_52 and price:
        try:
            pct_from_high = (float(price) - float(high_52)) / float(high_52) * 100
            lines.append(f"52W High: {high_52} ({pct_from_high:+.1f}% from high)")
        except (ValueError, TypeError):
            pass
    if low_52:
        lines.append(f"52W Low: {low_52}")

    # Python engine signal for context
    lines.append(f"\nPython Signal: {engine_data.get('signal', 'HOLD')}")
    lines.append(f"Python Total Score: {engine_data.get('total_score', 'N/A')}/10")

    # Macro conditions
    if macro_data:
        lines.append("\nMacro Conditions:")
        for key, label in [
            ("repo_rate", "RBI Repo Rate (%)"),
            ("inflation_cpi_yoy", "India CPI YoY (%)"),
            ("us_10y_yield", "US 10Y Yield (%)"),
            ("usd_inr", "USD/INR"),
        ]:
            val = macro_data.get(key)
            if val is not None:
                lines.append(f"  {label}: {val}")

    # Market indicators
    if india_indicators:
        vix = india_indicators.get("india_vix", {})
        if vix.get("india_vix"):
            lines.append(f"India VIX: {vix['india_vix']}")

        fii = india_indicators.get("fii_dii", {})
        if fii.get("fii_stance"):
            lines.append(f"FII Stance: {fii['fii_stance']}")
            lines.append(f"FII: {fii.get('fii_net_value', 'N/A')}")
        if fii.get("fii_derivative_net_cr") is not None:
            lines.append(f"FII Derivative Net: ₹{fii['fii_derivative_net_cr']:,.0f} Cr")

    return "\n".join(lines)


def analyze(engine_data: dict, macro_data: dict | None = None,
            india_indicators: dict | None = None) -> dict:
    """Run risk assessment via Claude. Returns structured JSON."""
    data_slice = _build_data_slice(engine_data, macro_data, india_indicators)
    ticker = engine_data.get("ticker", "?")

    log.info(f"[Risk Agent] Analyzing {ticker}")

    result = call_claude_with_retry(
        agent_name="risk",
        system_prompt=SYSTEM_PROMPT,
        user_prompt=f"Assess the risk for this trade on {ticker}:\n\n{data_slice}",
        tool_schema=RISK_SCHEMA,
    )

    return result
