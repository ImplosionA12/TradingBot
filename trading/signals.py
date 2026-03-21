"""
Signal combiner module.
Combines agent outputs into a final weighted signal with trade plan.
"""
from trading.risk_manager import calculate_position_size, calculate_target
from config import DEFAULT_CAPITAL, MAX_LOSS_PER_TRADE
from utils.logger import get_logger

log = get_logger(__name__)

# Agent weights for signal combination
AGENT_WEIGHTS = {
    "technical": 0.35,
    "fundamental": 0.30,
    "sentiment": 0.20,
    "risk": 0.15,
}

SIGNAL_VALUES = {"STRONG BUY": 1, "BUY": 1, "HOLD": 0, "WATCH": 0, "SELL": -1}


def _safe_float(value) -> float | None:
    """Safely convert a value to float."""
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def combine_signals(analysis: dict) -> dict:
    """
    Combine all agent signals into a weighted composite score and trade plan.
    The verifier has the final say, but this provides an independent check.
    """
    try:
        tech = analysis.get("technical") or {}
        fund = analysis.get("fundamental") or {}
        sent = analysis.get("sentiment") or {}
        risk_agent = analysis.get("risk") or {}
        verifier_result = analysis.get("verifier") or {}

        # Calculate weighted score
        agents = {
            "technical": tech,
            "fundamental": fund,
            "sentiment": sent,
            "risk": risk_agent,
        }

        weighted_score = 0
        total_weight = 0
        agent_signals = {}

        for agent_name, agent_output in agents.items():
            signal = agent_output.get("signal", "HOLD")
            confidence = agent_output.get("confidence_score", 0)

            # Clamp confidence to valid range
            if isinstance(confidence, (int, float)):
                original_confidence = confidence
                confidence = min(max(confidence, 0), 10)
                if original_confidence > 10:
                    log.warning(f"{agent_name} reported overconfident score: {original_confidence}")
            else:
                confidence = 0

            signal_val = SIGNAL_VALUES.get(signal, 0)
            weight = AGENT_WEIGHTS.get(agent_name, 0)

            # Weight by both assigned weight and confidence
            effective_weight = weight * (confidence / 10)
            weighted_score += signal_val * effective_weight
            total_weight += effective_weight

            agent_signals[agent_name] = {
                "signal": signal,
                "confidence": confidence,
                "weight": weight,
                "effective_weight": round(effective_weight, 3),
            }

        # Normalize score to -1 to 1
        if total_weight > 0:
            normalized_score = weighted_score / total_weight
        else:
            normalized_score = 0

        # Determine composite signal
        if normalized_score > 0.3:
            composite_signal = "BUY"
        elif normalized_score < -0.3:
            composite_signal = "SELL"
        else:
            composite_signal = "HOLD"

        # Build trade plan if signal is actionable
        trade_plan = None
        final_signal = verifier_result.get("final_signal", composite_signal)

        if final_signal in ("BUY", "SELL"):
            entry = _safe_float(verifier_result.get("entry_price")) or _safe_float(analysis.get("entry_price"))
            sl = _safe_float(verifier_result.get("stop_loss")) or _safe_float(analysis.get("stop_loss"))

            if entry is not None and sl is not None and entry > 0 and sl > 0:
                target_info = calculate_target(entry, sl)
                position = calculate_position_size(DEFAULT_CAPITAL, MAX_LOSS_PER_TRADE, entry, sl)

                verifier_target = _safe_float(verifier_result.get("target_price"))
                computed_target = _safe_float(target_info.get("target_price"))

                trade_plan = {
                    "direction": final_signal,
                    "entry_price": entry,
                    "stop_loss": sl,
                    "target_price": verifier_target or computed_target,
                    "quantity": position.get("quantity", 0),
                    "investment_amount": position.get("investment_amount", 0),
                    "total_risk": position.get("total_risk_amount", 0),
                    "risk_reward_ratio": _safe_float(verifier_result.get("risk_reward_ratio")) or target_info.get("risk_reward_ratio"),
                    "potential_return_percent": target_info.get("potential_return_percent"),
                }
            else:
                log.warning(f"Cannot build trade plan: entry={entry}, stop_loss={sl}")

        return {
            "composite_score": round(normalized_score, 3),
            "composite_signal": composite_signal,
            "final_signal": final_signal,
            "agent_signals": agent_signals,
            "trade_plan": trade_plan,
            "verifier_agrees": final_signal == composite_signal,
        }
    except Exception as e:
        log.error(f"Signal combination failed: {e}")
        return {
            "composite_score": 0,
            "composite_signal": "HOLD",
            "final_signal": "HOLD",
            "error": str(e),
        }
