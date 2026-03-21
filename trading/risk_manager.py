"""
Risk management module.
Position sizing, stop loss calculation, kill switch, and target computation.
"""
from config import (
    MAX_LOSS_PER_TRADE, MAX_DAILY_LOSS, MAX_POSITION_SIZE, DEFAULT_CAPITAL,
    ATR_STOP_MULTIPLIER, ATR_STOP_MIN_PCT, ATR_STOP_MAX_PCT,
)
from utils.logger import get_logger

log = get_logger(__name__)


def calculate_position_size(capital: float, risk_percent: float,
                            entry_price: float, stop_loss: float) -> dict:
    """
    Calculate position size based on risk parameters.

    Args:
        capital: Total available capital in INR
        risk_percent: Maximum risk as decimal (e.g., 0.03 for 3%)
        entry_price: Planned entry price
        stop_loss: Planned stop loss price

    Returns:
        Dict with quantity, investment amount, and risk details
    """
    try:
        # Validate all inputs
        if capital is None or capital <= 0:
            return {"error": "Invalid capital amount", "quantity": 0}
        if risk_percent is None or risk_percent <= 0 or risk_percent > 1.0:
            return {"error": f"Invalid risk percent: {risk_percent}", "quantity": 0}
        if entry_price is None or entry_price <= 0:
            return {"error": "Invalid entry price", "quantity": 0}
        if stop_loss is None or stop_loss <= 0:
            return {"error": "Invalid stop loss price", "quantity": 0}

        risk_per_share = abs(entry_price - stop_loss)
        if risk_per_share < 0.01:
            return {"error": "Entry and stop loss are too close (< 0.01)", "quantity": 0}

        # Max amount we can risk
        max_risk_amount = capital * risk_percent

        # Max shares based on risk
        max_shares_by_risk = int(max_risk_amount / risk_per_share)

        # Max shares based on position size limit
        max_position_value = capital * MAX_POSITION_SIZE
        max_shares_by_position = int(max_position_value / entry_price)

        # Take the smaller of the two limits
        quantity = min(max_shares_by_risk, max_shares_by_position)
        quantity = max(quantity, 0)

        if quantity == 0:
            return {
                "error": "Position size too small — risk parameters too tight for this price",
                "quantity": 0,
                "max_by_risk": max_shares_by_risk,
                "max_by_position": max_shares_by_position,
            }

        investment = round(quantity * entry_price, 2)
        total_risk = round(quantity * risk_per_share, 2)

        return {
            "quantity": quantity,
            "investment_amount": investment,
            "risk_per_share": round(risk_per_share, 2),
            "total_risk_amount": total_risk,
            "risk_percent_of_capital": round((total_risk / capital) * 100, 2),
            "position_percent_of_capital": round((investment / capital) * 100, 2),
        }
    except Exception as e:
        log.error(f"Position size calculation failed: {e}")
        return {"error": str(e), "quantity": 0}


def check_kill_switch(daily_pnl: float, capital: float = DEFAULT_CAPITAL) -> dict:
    """
    Check if the daily loss kill switch should be triggered.
    Kill switch activates when daily loss exceeds MAX_DAILY_LOSS threshold.

    Returns:
        Dict with triggered status and details
    """
    try:
        if capital is None or capital <= 0:
            return {"triggered": True, "error": "Invalid capital", "message": "Capital invalid — halting for safety"}

        threshold = capital * MAX_DAILY_LOSS

        if daily_pnl is None:
            daily_pnl = 0.0

        is_loss = daily_pnl < 0
        loss_amount = abs(daily_pnl) if is_loss else 0.0
        daily_loss_percent = (loss_amount / capital) * 100

        triggered = is_loss and loss_amount >= threshold

        return {
            "triggered": triggered,
            "daily_pnl": round(daily_pnl, 2),
            "daily_loss_percent": round(daily_loss_percent, 2),
            "threshold_amount": round(threshold, 2),
            "threshold_percent": MAX_DAILY_LOSS * 100,
            "remaining_before_trigger": round(threshold - loss_amount, 2) if is_loss else round(threshold, 2),
            "message": "KILL SWITCH TRIGGERED — Stop all trading!" if triggered else "Within limits",
        }
    except Exception as e:
        log.error(f"Kill switch check failed: {e}")
        return {"triggered": True, "error": str(e), "message": "Error in kill switch — halting for safety"}


def calculate_stop_loss(entry_price: float, direction: str = "BUY",
                        atr: float = None, method: str = "auto") -> dict:
    """
    Calculate stop loss using ATR-based or fixed percentage method.

    For BUY (long): stop loss is BELOW entry price.
    For SELL (short): stop loss is ABOVE entry price.

    Args:
        entry_price: Entry price
        direction: BUY or SELL
        atr: Average True Range value (optional)
        method: "atr", "percentage", or "auto"
    """
    try:
        if entry_price is None or entry_price <= 0:
            return {"error": "Invalid entry price", "recommended_stop": 0}

        direction = direction.upper()
        results = {}

        # ATR-based stop (1.5x ATR, clamped between 1.5% and 5% of entry)
        if atr is not None and atr > 0:
            atr_distance = atr * ATR_STOP_MULTIPLIER
            min_distance = entry_price * ATR_STOP_MIN_PCT  # 1.5% floor
            max_distance = entry_price * ATR_STOP_MAX_PCT  # 5% ceiling
            clamped_distance = max(min_distance, min(atr_distance, max_distance))

            if direction == "BUY":
                atr_stop = entry_price - clamped_distance
            else:
                atr_stop = entry_price + clamped_distance
            results["atr_stop"] = round(atr_stop, 2)
            results["atr_raw_distance"] = round(atr_distance, 2)
            results["atr_clamped_distance"] = round(clamped_distance, 2)
            results["atr_distance_percent"] = round(clamped_distance / entry_price * 100, 2)

        # Percentage-based fallback stop (MAX_LOSS_PER_TRADE, default 3%)
        pct = MAX_LOSS_PER_TRADE
        if direction == "BUY":
            pct_stop = entry_price * (1 - pct)
        else:
            pct_stop = entry_price * (1 + pct)
        results["percentage_stop"] = round(pct_stop, 2)
        results["percentage_distance"] = pct * 100

        # Choose method: prefer ATR-based (already clamped), fall back to percentage
        if method == "auto":
            if "atr_stop" in results:
                results["recommended_stop"] = results["atr_stop"]
                results["method_used"] = "atr"
            else:
                results["recommended_stop"] = results["percentage_stop"]
                results["method_used"] = "percentage"
        elif method == "atr" and "atr_stop" in results:
            results["recommended_stop"] = results["atr_stop"]
            results["method_used"] = "atr"
        else:
            results["recommended_stop"] = results["percentage_stop"]
            results["method_used"] = "percentage"

        # Validate stop loss makes sense
        if direction == "BUY" and results["recommended_stop"] >= entry_price:
            log.warning(f"Stop loss {results['recommended_stop']} >= entry {entry_price} for BUY. Using percentage stop.")
            results["recommended_stop"] = results["percentage_stop"]
            results["method_used"] = "percentage_fallback"
        elif direction == "SELL" and results["recommended_stop"] <= entry_price:
            log.warning(f"Stop loss {results['recommended_stop']} <= entry {entry_price} for SELL. Using percentage stop.")
            results["recommended_stop"] = results["percentage_stop"]
            results["method_used"] = "percentage_fallback"

        return results
    except Exception as e:
        log.error(f"Stop loss calculation failed: {e}")
        # Conservative fallback: 3% stop
        if entry_price and entry_price > 0:
            fallback = entry_price * (0.97 if direction == "BUY" else 1.03)
            return {"recommended_stop": round(fallback, 2), "method_used": "fallback", "error": str(e)}
        return {"recommended_stop": 0, "method_used": "error", "error": str(e)}


def calculate_target(entry_price: float, stop_loss: float,
                     risk_reward: float = 2.0) -> dict:
    """
    Calculate target price based on risk/reward ratio.

    Args:
        entry_price: Entry price
        stop_loss: Stop loss price
        risk_reward: Desired risk/reward ratio (default 2.0 = 2:1 reward:risk)
    """
    try:
        if entry_price is None or entry_price <= 0:
            return {"error": "Invalid entry price"}
        if stop_loss is None or stop_loss <= 0:
            return {"error": "Invalid stop loss price"}
        if risk_reward is None or risk_reward <= 0:
            return {"error": "Invalid risk/reward ratio"}

        risk = abs(entry_price - stop_loss)
        if risk < 0.01:
            return {"error": "Risk too small — entry and stop loss nearly identical"}

        reward = risk * risk_reward

        if entry_price > stop_loss:  # Long position (BUY)
            target = entry_price + reward
        else:  # Short position (SELL)
            target = entry_price - reward

        return {
            "target_price": round(target, 2),
            "risk_amount": round(risk, 2),
            "reward_amount": round(reward, 2),
            "risk_reward_ratio": risk_reward,
            "potential_return_percent": round((reward / entry_price) * 100, 2),
        }
    except Exception as e:
        log.error(f"Target calculation failed: {e}")
        return {"error": str(e)}
