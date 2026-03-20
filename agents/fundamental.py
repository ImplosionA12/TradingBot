"""
Fundamental Analysis Agent — Morgan Stanley investment banker persona.
Receives ONLY fundamental data. Returns structured JSON verdict.
Max 200 tokens output via tool_use.
"""
from agents.base_agent import call_claude_with_retry, FUNDAMENTAL_SCHEMA
from utils.logger import get_logger

log = get_logger(__name__)

SYSTEM_PROMPT = """You are a Morgan Stanley investment banker analyzing Indian equities.
You receive ONLY fundamental data — no technicals, no news.
Your job: assess valuation, growth quality, balance sheet health, and earnings power.

Rules:
- P/E < 15 = cheap, > 40 = expensive (for Indian large-caps)
- Revenue growth > 20% = strong, < 0% = concerning
- D/E > 200% = high leverage risk
- ROE > 20% = excellent capital allocation
- Free cash flow positive = healthy business
- Compare forward PE vs trailing PE for growth trajectory

Be decisive. No hedging. Give a clear BUY/SELL/HOLD signal with confidence 1-10."""


def _build_data_slice(engine_data: dict) -> str:
    """Extract ONLY fundamental data for this agent."""
    fund = engine_data.get("fundamentals_raw") or {}

    lines = [
        f"Ticker: {engine_data.get('ticker', '?')}",
        f"Company: {engine_data.get('company_name', 'N/A')}",
    ]

    # Valuation
    for key, label in [
        ("pe_ratio", "P/E (trailing)"),
        ("forward_pe", "P/E (forward)"),
        ("pb_ratio", "P/B Ratio"),
        ("eps", "EPS"),
        ("forward_eps", "Forward EPS"),
        ("market_cap", "Market Cap"),
        ("book_value", "Book Value"),
    ]:
        val = fund.get(key)
        if val is not None:
            lines.append(f"{label}: {val}")

    # Growth
    rev_growth = fund.get("revenue_growth")
    if rev_growth is not None:
        lines.append(f"Revenue Growth: {rev_growth*100:.1f}%" if abs(rev_growth) < 5 else f"Revenue Growth: {rev_growth}%")
    revenue = fund.get("revenue")
    if revenue is not None:
        lines.append(f"Revenue: {revenue}")

    # Profitability
    for key, label in [
        ("profit_margins", "Profit Margin"),
        ("operating_margins", "Operating Margin"),
        ("roe", "ROE"),
        ("roa", "ROA"),
    ]:
        val = fund.get(key)
        if val is not None:
            lines.append(f"{label}: {val*100:.1f}%" if isinstance(val, float) and abs(val) < 5 else f"{label}: {val}")

    # Balance sheet
    for key, label in [
        ("debt_to_equity", "D/E Ratio (%)"),
        ("current_ratio", "Current Ratio"),
        ("free_cashflow", "Free Cash Flow"),
    ]:
        val = fund.get(key)
        if val is not None:
            lines.append(f"{label}: {val}")

    # Other
    for key, label in [
        ("dividend_yield", "Dividend Yield"),
        ("beta", "Beta"),
        ("sector", "Sector"),
        ("industry", "Industry"),
        ("fifty_two_week_high", "52W High"),
        ("fifty_two_week_low", "52W Low"),
    ]:
        val = fund.get(key)
        if val is not None:
            lines.append(f"{label}: {val}")

    # Python engine's fundamental score for reference
    lines.append(f"Python Fund Score: {engine_data.get('fundamental_score', 'N/A')}/10")
    reasons = engine_data.get("fundamental_reasons", [])
    if reasons:
        lines.append(f"Engine Signals: {', '.join(reasons)}")

    return "\n".join(lines)


def analyze(engine_data: dict) -> dict:
    """Run fundamental analysis via Claude. Returns structured JSON."""
    data_slice = _build_data_slice(engine_data)
    ticker = engine_data.get("ticker", "?")

    log.info(f"[Fundamental Agent] Analyzing {ticker}")

    result = call_claude_with_retry(
        agent_name="fundamental",
        system_prompt=SYSTEM_PROMPT,
        user_prompt=f"Analyze the fundamentals for {ticker}:\n\n{data_slice}",
        tool_schema=FUNDAMENTAL_SCHEMA,
    )

    return result
