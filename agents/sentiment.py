"""
Sentiment Analysis Agent — JPMorgan research analyst persona.
Receives ONLY news/sentiment data + market indicators. Returns structured JSON verdict.
Max 200 tokens output via tool_use.
"""
from agents.base_agent import call_claude_with_retry, SENTIMENT_SCHEMA
from utils.logger import get_logger

log = get_logger(__name__)

SYSTEM_PROMPT = """You are a JPMorgan research analyst analyzing Indian market sentiment.
You receive ONLY news headlines, sentiment scores, and market flow data — no technicals, no fundamentals.
Your job: gauge market mood, identify catalysts, and spot red flags from news flow.

Rules:
- Sentiment score > +0.3 = strong positive, < -0.3 = strong negative
- FII buying = institutional confidence, FII selling = caution
- India VIX > 20 = elevated fear, < 15 = complacency
- Recent negative headlines about governance/fraud = major red flag
- Volume + sentiment alignment = high conviction signal

Be decisive. No hedging. Give a clear BUY/SELL/HOLD signal with confidence 1-10."""


def _build_data_slice(engine_data: dict, india_indicators: dict | None = None) -> str:
    """Extract ONLY sentiment/news data for this agent."""
    lines = [
        f"Ticker: {engine_data.get('ticker', '?')}",
        f"Company: {engine_data.get('company_name', 'N/A')}",
    ]

    # News sentiment from engine
    sentiment = engine_data.get("news_sentiment") or {}
    if sentiment.get("data_available"):
        lines.append(f"Sentiment Score: {sentiment.get('score', 0):+.2f} (range: -1 to +1)")
        lines.append(f"Positive articles: {sentiment.get('positive', 0)}")
        lines.append(f"Negative articles: {sentiment.get('negative', 0)}")
        lines.append(f"Neutral articles: {sentiment.get('neutral', 0)}")
        lines.append(f"Total articles: {sentiment.get('total', 0)}")
    else:
        lines.append("Sentiment: No data available")

    # News headlines
    headlines = engine_data.get("news_headlines") or []
    if headlines:
        lines.append("\nRecent Headlines:")
        for h in headlines[:5]:
            date_str = h.get("published_at", "")[:10] if h.get("published_at") else "?"
            source = h.get("source", "?")
            title = h.get("title", "")[:100]
            lines.append(f"  [{date_str}] [{source}] {title}")
    else:
        lines.append("No recent headlines available.")

    # Engine sentiment reasons
    sent_reasons = engine_data.get("sentiment_reasons", [])
    if sent_reasons:
        lines.append(f"Engine Sentiment Signals: {', '.join(sent_reasons)}")

    # Volume context (for sentiment confirmation)
    tech = engine_data.get("technicals_raw") or {}
    vol_ratio = tech.get("volume_ratio")
    if vol_ratio is not None:
        lines.append(f"Volume Ratio: {vol_ratio:.1f}x average")

    # Market indicators (FII/DII, VIX)
    if india_indicators:
        vix = india_indicators.get("india_vix", {})
        if vix.get("india_vix"):
            lines.append(f"\nIndia VIX: {vix['india_vix']} (Change: {vix.get('vix_change', 'N/A')}%)")
            lines.append(f"VIX Interpretation: {vix.get('interpretation', 'N/A')}")

        fii = india_indicators.get("fii_dii", {})
        if fii.get("fii_stance"):
            lines.append(f"FII Stance: {fii['fii_stance']}")
        if fii.get("fii_derivative_net_cr") is not None:
            lines.append(f"FII Derivative Net: ₹{fii['fii_derivative_net_cr']:,.0f} Cr")
        if fii.get("dii_net_value"):
            lines.append(f"DII: {fii['dii_net_value']}")

        breadth = india_indicators.get("market_breadth")
        if breadth:
            lines.append(f"Market Breadth: {breadth.get('breadth', 'N/A')} (A/D: {breadth.get('advance_decline_ratio', 'N/A')})")

    # Python engine's sentiment score
    lines.append(f"\nPython Sentiment Score: {engine_data.get('sentiment_score', 'N/A')}/10")

    return "\n".join(lines)


def analyze(engine_data: dict, india_indicators: dict | None = None) -> dict:
    """Run sentiment analysis via Claude. Returns structured JSON."""
    data_slice = _build_data_slice(engine_data, india_indicators)
    ticker = engine_data.get("ticker", "?")

    log.info(f"[Sentiment Agent] Analyzing {ticker}")

    result = call_claude_with_retry(
        agent_name="sentiment",
        system_prompt=SYSTEM_PROMPT,
        user_prompt=f"Analyze the sentiment for {ticker}:\n\n{data_slice}",
        tool_schema=SENTIMENT_SCHEMA,
    )

    return result
