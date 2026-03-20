"""
Verifier Agent — Goldman Sachs senior strategist persona.
Receives ALL 4 agent outputs + Python engine scores.
Makes final trading decision with strict consensus rules.
Max 300 tokens output via tool_use.

Strict Rules:
- BUY requires 3+ agents agreeing on BUY
- SELL requires 3+ agents agreeing on SELL
- Risk agent AVOID/EXTREME blocks BUY (forces HOLD)
- If agents disagree → HOLD
- Verifier can ONLY downgrade signals, never upgrade
  (e.g., agents say BUY but risk is HIGH → can downgrade to HOLD)
"""
from agents.base_agent import call_claude_with_retry, VERIFIER_SCHEMA
from utils.logger import get_logger

log = get_logger(__name__)

SYSTEM_PROMPT = """You are a Goldman Sachs senior strategist making the final trading decision.
You receive analysis from 4 specialized agents (technical, fundamental, sentiment, risk) plus the Python engine's scores.

YOUR STRICT RULES — you MUST follow these:
1. BUY requires 3+ agents signaling BUY
2. SELL requires 3+ agents signaling SELL
3. If risk agent says SELL (avoid) or risk_category is EXTREME → you CANNOT signal BUY, force HOLD
4. If agents disagree (no 3+ consensus) → HOLD
5. You can ONLY downgrade signals (BUY→HOLD, SELL→HOLD), NEVER upgrade (HOLD→BUY)
6. Confidence = average of agreeing agents' confidence, capped by risk agent's confidence

Provide:
- final_signal: The definitive BUY/SELL/HOLD
- final_confidence: 1-10
- verdict_reasoning: 2-3 sentences explaining the decision
- entry_price, stop_loss, target_price from the risk agent's levels
- key_monitoring_points: what would change this call

Be the adult in the room. Protect capital first."""


def _build_verifier_input(engine_data: dict, tech_result: dict, fund_result: dict,
                          sent_result: dict, risk_result: dict) -> str:
    """Build the verifier's input from all 4 agents + engine scores."""
    lines = [
        f"Ticker: {engine_data.get('ticker', '?')}",
        f"Company: {engine_data.get('company_name', 'N/A')}",
        "",
        "=== PYTHON ENGINE SCORES ===",
        f"Technical: {engine_data.get('technical_score', 'N/A')}/10",
        f"Fundamental: {engine_data.get('fundamental_score', 'N/A')}/10",
        f"Sentiment: {engine_data.get('sentiment_score', 'N/A')}/10",
        f"Total: {engine_data.get('total_score', 'N/A')}/10",
        f"Engine Signal: {engine_data.get('signal', 'HOLD')} (confidence: {engine_data.get('confidence', 0)}/10)",
        "",
    ]

    # Agent results
    for name, result in [("TECHNICAL", tech_result), ("FUNDAMENTAL", fund_result),
                         ("SENTIMENT", sent_result), ("RISK", risk_result)]:
        lines.append(f"=== {name} AGENT ===")
        if result.get("is_error"):
            lines.append(f"Status: ERROR — {result.get('error', 'Unknown')}")
            lines.append(f"Signal: HOLD (default)")
        else:
            lines.append(f"Signal: {result.get('signal', 'HOLD')}")
            lines.append(f"Confidence: {result.get('confidence_score', 0)}/10")
            lines.append(f"Reasoning: {result.get('reasoning', 'N/A')}")

            # Agent-specific details
            if name == "TECHNICAL":
                lines.append(f"Trend: {result.get('trend_direction', 'N/A')} ({result.get('trend_strength', 'N/A')})")
                if result.get("stop_loss_level"):
                    lines.append(f"Stop Loss: {result['stop_loss_level']}")
            elif name == "FUNDAMENTAL":
                lines.append(f"Valuation: {result.get('pe_vs_sector', 'N/A')}")
                lines.append(f"Debt: {result.get('debt_health', 'N/A')}")
            elif name == "SENTIMENT":
                lines.append(f"Sentiment: {result.get('overall_sentiment', 'N/A')}")
            elif name == "RISK":
                lines.append(f"Risk Level: {result.get('overall_risk_level', 'N/A')}/10")
                lines.append(f"Risk Category: {result.get('risk_category', 'N/A')}")
                if result.get("stop_loss_price"):
                    lines.append(f"Recommended SL: {result['stop_loss_price']}")
                if result.get("target_price"):
                    lines.append(f"Recommended Target: {result['target_price']}")
                if result.get("recommended_position_size_percent"):
                    lines.append(f"Position Size: {result['recommended_position_size_percent']}%")
        lines.append("")

    # Consensus summary
    signals = []
    for r in [tech_result, fund_result, sent_result, risk_result]:
        if not r.get("is_error"):
            signals.append(r.get("signal", "HOLD"))
        else:
            signals.append("HOLD")

    buy_count = signals.count("BUY")
    sell_count = signals.count("SELL")
    hold_count = signals.count("HOLD")

    risk_signal = risk_result.get("signal", "HOLD")
    risk_category = risk_result.get("risk_category", "MODERATE")

    lines.append("=== CONSENSUS SUMMARY ===")
    lines.append(f"BUY votes: {buy_count}/4")
    lines.append(f"SELL votes: {sell_count}/4")
    lines.append(f"HOLD votes: {hold_count}/4")
    lines.append(f"Risk agent signal: {risk_signal}")
    lines.append(f"Risk category: {risk_category}")

    if buy_count >= 3 and risk_signal != "SELL" and risk_category != "EXTREME":
        lines.append("→ Consensus: BUY eligible (3+ agree, risk acceptable)")
    elif sell_count >= 3:
        lines.append("→ Consensus: SELL eligible (3+ agree)")
    else:
        lines.append("→ Consensus: HOLD (no 3+ agreement or risk blocks)")

    # Trade levels from engine
    lines.append("")
    lines.append("=== TRADE LEVELS (from engine) ===")
    lines.append(f"Entry: {engine_data.get('entry_price', 'N/A')}")
    lines.append(f"Stop Loss: {engine_data.get('stop_loss', 'N/A')}")
    lines.append(f"Target: {engine_data.get('target_price', 'N/A')}")
    lines.append(f"R:R: {engine_data.get('risk_reward_ratio', 'N/A')}")
    lines.append(f"Position: {engine_data.get('position_size_percent', 'N/A')}%")

    return "\n".join(lines)


def verify(engine_data: dict, tech_result: dict, fund_result: dict,
           sent_result: dict, risk_result: dict) -> dict:
    """Run verification via Claude. Returns final structured verdict."""
    verifier_input = _build_verifier_input(engine_data, tech_result, fund_result,
                                           sent_result, risk_result)
    ticker = engine_data.get("ticker", "?")

    log.info(f"[Verifier Agent] Making final call on {ticker}")

    result = call_claude_with_retry(
        agent_name="verifier",
        system_prompt=SYSTEM_PROMPT,
        user_prompt=f"Make the final trading decision for {ticker}:\n\n{verifier_input}",
        tool_schema=VERIFIER_SCHEMA,
    )

    # Enforce strict rules in code (don't rely on Claude alone)
    result = _enforce_rules(result, tech_result, fund_result, sent_result, risk_result)

    return result


def _enforce_rules(result: dict, tech: dict, fund: dict, sent: dict, risk: dict) -> dict:
    """
    Enforce strict verifier rules in code.
    Claude may not always follow them perfectly, so we enforce in Python.
    """
    if result.get("is_error"):
        return result

    signals = []
    for r in [tech, fund, sent, risk]:
        if not r.get("is_error"):
            signals.append(r.get("signal", "HOLD"))
        else:
            signals.append("HOLD")

    buy_count = signals.count("BUY")
    sell_count = signals.count("SELL")
    risk_signal = risk.get("signal", "HOLD")
    risk_category = risk.get("risk_category", "MODERATE")
    final = result.get("final_signal", "HOLD")

    # Rule 1: BUY requires 3+ agents agreeing
    if result.get("final_signal") == "BUY" and buy_count < 3:
        result["final_signal"] = "HOLD"
        result["verdict_reasoning"] = (
            f"Downgraded to HOLD: only {buy_count}/4 agents agreed on BUY (need 3+). "
            + result.get("verdict_reasoning", "")
        )

    # Rule 2: SELL requires 3+ agents agreeing
    if result.get("final_signal") == "SELL" and sell_count < 3:
        result["final_signal"] = "HOLD"
        result["verdict_reasoning"] = (
            f"Downgraded to HOLD: only {sell_count}/4 agents agreed on SELL (need 3+). "
            + result.get("verdict_reasoning", "")
        )

    # Rule 3: Risk SELL/EXTREME blocks BUY
    if result.get("final_signal") == "BUY" and (risk_signal == "SELL" or risk_category == "EXTREME"):
        result["final_signal"] = "HOLD"
        result["verdict_reasoning"] = (
            f"Downgraded to HOLD: risk agent blocked BUY (risk={risk_category}). "
            + result.get("verdict_reasoning", "")
        )

    return result
